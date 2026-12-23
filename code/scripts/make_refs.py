"""Compute the v2 CPU references (GATES_V2_PREREG.md section 5) for the gate and held-out samples.

Runs in the port's reference venv (diffusers 0.43.0, torch 2.11.0+cpu) with the canonical environment set before
Python starts (ATEN_CPU_CAPABILITY=avx2, MKL_CBWR=AVX2,STRICT, ONEDNN_MAX_CPU_ISA=AVX2, OMP/MKL threads 8). One
file per (role, sample) holds the [32, 8] action chunk and every stage tap; `--manifest` writes
reference_manifest.v2.json over all files present.

    python code/scripts/make_refs.py --role fp32 --samples $D/samples --out $D/refs
    python code/scripts/make_refs.py --manifest --samples $D/samples --out $D/refs --write evidence/...json
    python code/scripts/make_refs.py --probe --role bf16 ...      # time one transformer pass, write nothing
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cosmos3_policy.arch import REPO_ID, REVISION  # noqa: E402
from tt_cosmos3_policy.host import request as rq  # noqa: E402
from tt_cosmos3_policy.host import samples  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
SEED = 0


def snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=[
        "transformer/*", "vae/*", "text_tokenizer/*", "scheduler/*", "model_index.json"]))


def tokenizer(snap: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snap / "text_tokenizer")


def ref_path(out: Path, role: str, name: str) -> Path:
    return out / role / f"{name}.pt"


def port_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def compute(a) -> None:
    from tt_cosmos3_policy.reference import model as ref
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm

    host = rm.host_env()
    if host["deviations"] and not a.allow_off_canonical:
        sys.exit(f"off the canonical environment: {host['deviations']}")
    snap = snapshot()
    tok = tokenizer(snap)
    t0 = time.perf_counter()
    tr, vae = ref.load(snap, DTYPES[a.role])
    load_s = time.perf_counter() - t0
    names = a.names or samples.names(a.samples)
    index = json.loads((a.samples / "index.json").read_text())
    for name in names:
        dest = ref_path(a.out, a.role, name)
        if dest.exists() and not a.force:
            print(f"{name}: exists, skipped", flush=True)
            continue
        obs, meta = samples.load(a.samples, name)
        req = rq.prepare(obs, tok, seed=SEED)
        t0 = time.perf_counter()
        roll = ref.run(tr, vae, req)
        dt = time.perf_counter() - t0
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actions": roll.actions, "action_latents": roll.action_latents, "latents": roll.latents,
                    "timesteps": roll.timesteps, "taps": roll.taps, "role": a.role, "sample": name,
                    "split": index[name], "seed": SEED, "cond_len": req.cond.und_len,
                    "uncond_len": req.uncond.und_len, "seconds": dt, "load_seconds": load_s, "host": host}, dest)
        print(f"{name} {a.role}: {dt:.1f} s", flush=True)


def probe(a) -> None:
    from tt_cosmos3_policy.reference import model as ref

    snap = snapshot()
    tok = tokenizer(snap)
    tr, vae = ref.load(snap, DTYPES[a.role])
    name = samples.names(a.samples, "gate")[0]
    obs, _ = samples.load(a.samples, name)
    req = rq.prepare(obs, tok, seed=SEED)
    t0 = time.perf_counter()
    x0 = ref.encode_frame(vae, req.pixels)
    t_vae = time.perf_counter() - t0
    lat = torch.zeros_like(req.noise_vision)
    lat[:, :, :1] = x0
    lat[:, :, 1:] = req.noise_vision[:, :, 1:]
    t0 = time.perf_counter()
    with torch.no_grad():
        tr(**ref.forward_kwargs(req.cond, lat, req.noise_action, 999.0, DTYPES[a.role]))
    t_pass = time.perf_counter() - t0
    print(json.dumps({"role": a.role, "vae_s": round(t_vae, 1), "pass_s": round(t_pass, 1),
                      "est_sample_s": round(t_vae + 8 * t_pass, 1), "threads": torch.get_num_threads(),
                      "capability": torch.backends.cpu.get_cpu_capability()}))


def manifest(a) -> None:
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm

    entries, host = [], None
    for role in DTYPES:
        for name in samples.names(a.samples):
            p = ref_path(a.out, role, name)
            if not p.exists():
                continue
            d = torch.load(p, weights_only=False)
            entries.append(rm.entry(a.out, p, role=role, sample=name, split=d["split"], tensor=d["actions"]))
            host = d.get("host", host)
    doc = rm.build("cosmos3-edge-policy-p150", a.port_commit or port_commit(), entries,
                   host=json.loads(a.host.read_text()) if a.host else host)
    doc["reference"] = {"model": f"{REPO_ID}@{REVISION}", "code": "diffusers 0.43.0 Cosmos3OmniTransformer + "
                        "AutoencoderKLWan, port glue tt_cosmos3_policy.host (DROID contract)", "seed": SEED,
                        "compared_tensor": "actions [32, 8]",
                        "code_files": ["code/tt_cosmos3_policy/reference/model.py", "code/tt_cosmos3_policy/host/request.py",
                                       "code/tt_cosmos3_policy/host/sampler.py", "code/tt_cosmos3_policy/host/samples.py",
                                       "code/tt_cosmos3_policy/arch.py", "code/scripts/make_refs.py"]}
    a.write.parent.mkdir(parents=True, exist_ok=True)
    a.write.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(entries)} entries -> {a.write}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=tuple(DTYPES), default="fp32")
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--write", type=Path)
    ap.add_argument("--host", type=Path, help="host_env JSON recorded by the reference run")
    ap.add_argument("--allow-off-canonical", action="store_true")
    ap.add_argument("--port-commit", help="the commit whose code made the references (default: HEAD)")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if a.probe:
        probe(a)
    elif a.manifest:
        manifest(a)
    else:
        compute(a)


if __name__ == "__main__":
    main()
