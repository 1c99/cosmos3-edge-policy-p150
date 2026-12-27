"""Which `fast` field costs the und K/V rows and the gripper row (a diagnosis, not a gate).

Each variant is the `fast` model with some of its precision fields set to the `accurate` value, separately for the
und tower (the prefill) and the gen tower (the gen passes). `accuracy` runs the record's gate and held-out samples
(ALREADY SEEN rows: this selects candidates and decides nothing), scores them with the port's own gate code
against the existing ref_fp32 and ref_bf16 files (read only), and checks the `fast` and all-accurate variants
against the record's device outputs bit for bit. `speed` times one variant traced, as code/scripts/bench.py does.

    D=<data dir with samples/ refs/ ttnn_cache/fast>; R=<record's device/ dir>
    flock -n ~/.p150.lock timeout 3600 nice -n 10 python dev/fast_profile_diag.py accuracy --data $D --record $R \
        --out <dir> [--variants fast und:all ...]
    flock -n ~/.p150.lock timeout 900 nice -n 10 python dev/fast_profile_diag.py speed --data $D --variant fast \
        --out <file.json>
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from tt_cosmos3_policy.arch import ARCH  # noqa: E402
from tt_cosmos3_policy.tt.profiles import PROFILES, kernel  # noqa: E402

if hasattr(PROFILES["fast"], "und_sdpa_fidelity"):
    # 4ed8674 gave the und prefill its own SDPA config, which DiagModel does not swap: results would be wrong.
    sys.exit("dev/fast_profile_diag.py is valid only on code before 4ed8674 (its evidence ran at 4c469fc)")

SEED = 0
FIELDS = ("matmul_fidelity", "sdpa_fidelity", "sdpa_exp_approx", "rope_fp32")
ALL = FIELDS
SHORT = {"matmul_fidelity": "matmul_hifi4", "sdpa_fidelity": "sdpa_hifi4", "sdpa_exp_approx": "exp_exact",
         "rope_fp32": "rope_fp32"}


def _v(und=(), gen=()):
    return tuple(und), tuple(gen)


# name -> (fields at their accurate value in the und tower, the same for the gen tower); every other field = fast
VARIANTS: dict[str, tuple[tuple, tuple]] = {
    "fast": _v(),
    "both:all": _v(ALL, ALL),
    **{f"both:{SHORT[f]}": _v((f,), (f,)) for f in FIELDS},
    "und:all": _v(ALL, ()),
    "gen:all": _v((), ALL),
    **{f"und:{SHORT[f]}": _v((f,), ()) for f in FIELDS},
    **{f"und:all-{SHORT[f]}": _v(tuple(x for x in ALL if x != f), ()) for f in FIELDS},
    **{f"gen:{SHORT[f]}": _v((), (f,)) for f in FIELDS},
    # combinations picked from the single-field results above (round 2)
    "und:matmul_hifi4+exp_exact": _v(("matmul_fidelity", "sdpa_exp_approx"), ()),
    "cand:und3+gen_mm": _v(("matmul_fidelity", "sdpa_fidelity", "sdpa_exp_approx"), ("matmul_fidelity",)),
    "cand:und_all+gen_mm": _v(ALL, ("matmul_fidelity",)),
    "cand:und2+gen_mm": _v(("matmul_fidelity", "sdpa_exp_approx"), ("matmul_fidelity",)),
    "cand:und3+gen_mm_sdpa": _v(("matmul_fidelity", "sdpa_fidelity", "sdpa_exp_approx"),
                                ("matmul_fidelity", "sdpa_fidelity")),
}


def knobs(fields) -> dict:
    fast, acc = PROFILES["fast"], PROFILES["accurate"]
    return {f: getattr(acc if f in fields else fast, f) for f in FIELDS}


def describe(name: str) -> dict:
    und, gen = VARIANTS[name]
    return {"und": knobs(und), "gen": knobs(gen)}


def diag_model_class():
    from tt_cosmos3_policy.tt.model import CHUNK, GEN_ROWS, BranchState, TtCosmos3, gen_tokens, und_rows

    class DiagModel(TtCosmos3):
        """TtCosmos3 built as `fast`, with per-tower precision knobs. Same ops and order as TtCosmos3."""

        initial_variant = "fast"

        def __init__(self, mesh, w, profile: str = "fast", layers: int = ARCH.layers, cache_dir=None):
            super().__init__(mesh, w, "fast", layers=layers, cache_dir=cache_dir)
            self._rot_dev = self.rot
            self._grid = mesh.compute_with_storage_grid_size()
            self.set_variant(self.initial_variant)

        def _bundle(self, k: dict) -> dict:
            ttnn = self.ttnn
            return {"mm": kernel(k["matmul_fidelity"]), "sdpa_k": kernel(k["sdpa_fidelity"]),
                    "sdpa": ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self._grid, q_chunk_size=CHUNK,
                                                   k_chunk_size=CHUNK, exp_approx_mode=k["sdpa_exp_approx"]),
                    "rope_dtype": ttnn.float32 if k["rope_fp32"] else ttnn.bfloat16,
                    "rot": None if k["rope_fp32"] else self._rot_dev}

        def set_variant(self, name: str) -> None:
            und, gen = VARIANTS[name]
            self.variant = name
            self._und, self._gen = self._bundle(knobs(und)), self._bundle(knobs(gen))
            self._use(self._gen)

        def _use(self, b: dict) -> None:
            for k, v in b.items():
                setattr(self, k, v)

        def und_stack(self, x, cos, sin):
            self._use(self._und)
            try:
                return super().und_stack(x, cos, sin)
            finally:
                self._use(self._gen)

        def prefill(self, br, rows=None):
            """TtCosmos3.prefill with the und rope tables in the und tower's rope dtype."""
            L = br.und_len
            U = rows or und_rows(L)
            emb = torch.nn.functional.pad(self.embed[torch.tensor(br.ids)].float(), (0, 0, 0, U - L))
            x = self.upload(emb[None, None], self.res_dtype)
            self._use(self._und)
            cos, sin = self.rope_inputs(br.positions[:, :L], U)
            self._use(self._gen)
            ks, vs = self.und_stack(x, cos, sin)
            g = gen_tokens()
            gpos = torch.nn.functional.pad(br.positions[:, L:], (0, GEN_ROWS - g))
            gcos, gsin = self.rope_inputs(gpos, GEN_ROWS)
            mask = self.upload(self.gen_mask(L, U))
            return BranchState(L, U, ks, vs, gcos, gsin, mask)

    return DiagModel


def diag_policy_class():
    from tt_cosmos3_policy.tt import pipeline as pl
    from tt_cosmos3_policy.tt.model import GEN_ROWS, BranchState

    class DiagPolicy(pl.DevicePolicy):
        """DevicePolicy whose traced und rope buffers take the und tower's rope dtype; otherwise its _capture."""

        def _capture(self) -> None:
            m, ttnn = self.model, self.model.ttnn
            a = ARCH
            und_rope = m._und["rope_dtype"]
            bufs, states = {}, {}
            for name, rows in pl.BRANCH_ROWS.items():
                bufs[name] = {"emb": self._buffer((1, 1, rows, a.hidden), m.res_dtype),
                              "und_cos": self._buffer((1, 1, rows, a.head_dim), und_rope),
                              "und_sin": self._buffer((1, 1, rows, a.head_dim), und_rope),
                              "x": self._buffer((1, 1, GEN_ROWS, a.hidden), m.res_dtype),
                              "cos": self._buffer((1, 1, GEN_ROWS, a.head_dim), m.rope_dtype),
                              "sin": self._buffer((1, 1, GEN_ROWS, a.head_dim), m.rope_dtype),
                              "mask": self._buffer((1, 1, GEN_ROWS, rows + GEN_ROWS), ttnn.bfloat16),
                              "k": [self._buffer((1, a.kv_heads, rows, a.head_dim), ttnn.bfloat16)
                                    for _ in range(m.n)],
                              "v": [self._buffer((1, a.kv_heads, rows, a.head_dim), ttnn.bfloat16)
                                    for _ in range(m.n)]}
                b = bufs[name]
                states[name] = BranchState(0, rows, b["k"], b["v"], b["cos"], b["sin"], b["mask"])
            bufs["uncond"]["x"] = bufs["cond"]["x"]
            for name in pl.BRANCH_ROWS:
                self._prefill_into(bufs[name])
                m.gen_pass(bufs[name]["x"], states[name])
            ttnn.synchronize_device(self.device)
            for name, rows in pl.BRANCH_ROWS.items():
                pid = ttnn.begin_trace_capture(self.device, cq_id=0)
                self._prefill_into(bufs[name])
                ttnn.end_trace_capture(self.device, pid, cq_id=0)
                gid = ttnn.begin_trace_capture(self.device, cq_id=0)
                out = m.gen_pass(bufs[name]["x"], states[name])
                ttnn.end_trace_capture(self.device, gid, cq_id=0)
                self.traces[name] = {"buf": bufs[name], "prefill": pid, "gen": gid, "out": out, "rows": rows}

    return DiagPolicy


def kv_pcc_layers(policy, base: dict | None) -> tuple[dict, dict | None]:
    """All 28 cond-branch und K/V of the last request; PCC per layer against `base` (another device variant)."""
    taps = policy.engine.und_taps(layers=tuple(range(ARCH.layers)))
    if base is None:
        return taps, None
    from tt_cosmos3_policy._vendor.tt_med_common.metrics import pcc

    return taps, {k: 1.0 - pcc(base[k], v) for k, v in taps.items()}


def accuracy(a) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import eval_gates as eg
    import ttnn  # noqa: F401

    from tt_cosmos3_policy import gates
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.tt import pipeline

    data = a.data
    ns = SimpleNamespace(refs=data / "refs", samples=data / "samples")
    doc = json.loads(a.manifest.read_text())
    report = {"label": "DIAGNOSIS on already-seen rows (record gate + heldout); selects candidates, decides nothing",
              "manifest_problems": rm.verify(doc, ns.refs), "variants": {}, "x0_equal_record": {},
              "kv_layers_vs_both_all_sample": None}
    splits = {}
    for split in ("gate", "heldout"):
        names, fp32, e, ref32, ref16 = eg.split_rows(ns, doc, split)
        splits[split] = {"names": names, "fp32": fp32, "e": e, "ref32": ref32, "ref16": ref16}
    record = {p: {n: torch.load(a.record / p / "eager" / f"{n}.pt", weights_only=False)
                  for s in splits.values() for n in s["names"]} for p in ("fast", "accurate")}
    variants = a.variants or list(VARIANTS)
    if "both:all" in variants:  # first, so the per-layer K/V comparison has its base
        variants = ["both:all"] + [v for v in variants if v != "both:all"]
    a.out.mkdir(parents=True, exist_ok=True)
    DiagModel = diag_model_class()
    pipeline.TtCosmos3 = DiagModel
    with open_p150() as dev:
        policy = Cosmos3Policy.from_pretrained("tt", "fast", traced=False, device=dev, cache_dir=data / "ttnn_cache" /
                                               "fast")
        m = policy.engine.model
        x0s = {}
        for s in splits.values():
            for n in s["names"]:
                obs, _ = samples.load(ns.samples, n)
                x0s[n] = policy.vae.encode(policy.prepare(obs, SEED).pixels)
                report["x0_equal_record"][n] = bool(torch.equal(x0s[n], record["fast"][n]["taps"]["latent_frame0"]))
        kv_base, kv_rows = None, {}
        first = splits["gate"]["names"][0]
        try:
            for var in variants:
                m.set_variant(var)
                t_var = time.perf_counter()
                vrep = {"knobs": describe(var), "per_sample": {}, "rows": [], "equal_record": {}}
                actions = {}
                for split, s in splits.items():
                    per = []
                    for n in s["names"]:
                        obs, _ = samples.load(ns.samples, n)
                        req = policy.prepare(obs, SEED)
                        roll = policy.run(req, x0s[n], taps=True)
                        taps = {k: v for k, v in roll.taps.items() if k != "timing_ms"}
                        taps["latent_frame0"] = x0s[n]
                        out = {"actions": roll.actions, "taps": taps}
                        if n == first:
                            layers, kv = kv_pcc_layers(policy, kv_base)
                            if var == "both:all":
                                kv_base = layers
                            if kv is not None:
                                kv_rows[var] = {k: kv[k] for k in sorted(kv, key=lambda x: int(x.split("l")[-1]))}
                        met = gates.sample_metrics(out, s["fp32"][n])
                        vrep["per_sample"][n] = met
                        per.append(met)
                        actions[n] = roll.actions.clone()
                        for p in ("fast", "accurate"):
                            rec = record[p][n]
                            vrep["equal_record"].setdefault(p, {})[n] = bool(
                                torch.equal(rec["actions"], roll.actions)
                                and all(torch.equal(rec["taps"][k].float(), taps[k].float())
                                        for k in ("und_kv_l0", "und_kv_l13", "und_kv_l27")))
                    d = gates.worst(per)
                    res = gates.evaluate(gates.rows(var, split, d, s["e"], s["ref32"], s["ref16"]))
                    vrep["rows"] += [{**gates.result_dict(r), "ratio": (r.d_device / r.bound) if r.bound else None}
                                     for r in res]
                vrep["seconds"] = round(time.perf_counter() - t_var, 1)
                vrep["equal_record_all"] = {p: all(v.values()) for p, v in vrep["equal_record"].items()}
                report["variants"][var] = vrep
                torch.save(actions, a.out / f"actions.{var.replace(':', '_')}.pt")
                fails = [r["key"].split("/", 1)[1] for r in vrep["rows"] if r["verdict"] != "PASS"]
                print(json.dumps({"variant": var, "s": vrep["seconds"], "fails": fails,
                                  "equal_record": vrep["equal_record_all"]}), flush=True)
                report["kv_layers_vs_both_all_sample"] = {"sample": first, "metric": "1 - pcc vs both:all device",
                                                          "rows": kv_rows}
                (a.out / "accuracy.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
        finally:
            policy.close()


def speed(a) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import ttnn

    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.tt import pipeline

    name = samples.names(a.data / "samples", "gate")[0]
    obs, _ = samples.load(a.data / "samples", name)
    DiagModel = diag_model_class()
    DiagModel.initial_variant = a.variant  # before DevicePolicy captures its traces
    pipeline.TtCosmos3 = DiagModel
    pipeline.DevicePolicy = diag_policy_class()
    rows: dict[str, list[float]] = {}
    load1 = os.getloadavg()[0]
    with open_p150(trace_region_size=pipeline.TRACE_REGION) as dev:
        t0 = time.perf_counter()
        policy = Cosmos3Policy.from_pretrained("tt", "fast", traced=True, device=dev,
                                               cache_dir=a.data / "ttnn_cache" / "fast")
        load_s = time.perf_counter() - t0
        assert policy.engine.model.variant == a.variant
        try:
            for i in range(a.warmup + a.n):
                t0 = time.perf_counter()
                chunk = policy(obs, seed=SEED)
                ttnn.synchronize_device(dev)
                total = 1e3 * (time.perf_counter() - t0)
                if i < a.warmup:
                    continue
                rows.setdefault("python_call_total", []).append(total)
                for k, v in chunk.timing_ms.items():
                    rows.setdefault(k, []).append(v)
                last = chunk.actions.clone()
        finally:
            policy.close()
    from tt_cosmos3_policy._vendor.tt_med_common.refmanifest import tensor_sha256

    summary = {k: {"p50": round(statistics.median(v), 2), "min": round(min(v), 2), "n": len(v)}
               for k, v in rows.items()}
    out = {"variant": a.variant, "knobs": describe(a.variant), "sample": name, "traced": True, "warmup": a.warmup,
           "load_s": round(load_s, 1), "load1_before": load1, "load1_after": os.getloadavg()[0], "rows": summary,
           "actions_sha256_last": tensor_sha256(last), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    text = json.dumps(out)
    print(text, flush=True)
    if a.out:
        with a.out.open("a") as f:
            f.write(text + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    acc = sub.add_parser("accuracy")
    acc.add_argument("--data", type=Path, required=True)
    acc.add_argument("--record", type=Path, required=True)
    acc.add_argument("--manifest", type=Path,
                     default=ROOT / "packaging/evidence/p150/wavefive-r7-9700x/reference_manifest.v2.json")
    acc.add_argument("--out", type=Path, required=True)
    acc.add_argument("--variants", nargs="*", choices=list(VARIANTS))
    sp = sub.add_parser("speed")
    sp.add_argument("--data", type=Path, required=True)
    sp.add_argument("--variant", default="fast", choices=list(VARIANTS))
    sp.add_argument("--n", type=int, default=10)
    sp.add_argument("--warmup", type=int, default=2)
    sp.add_argument("--out", type=Path)
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "list":
        for k in VARIANTS:
            print(k, json.dumps(describe(k)))
    elif a.cmd == "accuracy":
        accuracy(a)
    else:
        speed(a)


if __name__ == "__main__":
    main()
