"""Evaluate the v2 gates (docs/GATES_PREREG.md) from the reference files, the manifest and the device outputs.

    python code/scripts/eval_gates.py --refs $D/refs --device $D/device --samples $D/samples \
        --manifest packaging/evidence/p150/wavefive-r7-9700x/reference_manifest.v2.json \
        --out packaging/evidence/p150/wavefive-r7-9700x/gates_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cosmos3_policy import gates  # noqa: E402
from tt_cosmos3_policy._vendor.tt_med_common import gates_v2 as g2  # noqa: E402
from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm  # noqa: E402
from tt_cosmos3_policy.host import samples  # noqa: E402

PROFILES = ("accurate", "fast")
SPLITS = ("gate", "heldout")


def load(p: Path) -> dict | None:
    return torch.load(p, weights_only=False) if p.exists() else None


def split_rows(a, doc, split: str):
    names = samples.names(a.samples, split)
    fp32 = {n: load(a.refs / "fp32" / f"{n}.pt") for n in names}
    bf16 = {n: load(a.refs / "bf16" / f"{n}.pt") for n in names}
    ref32 = gates.split_ref([rm.ref_for(doc, a.refs, role="fp32", sample=n, split=split) for n in names])
    ref16 = gates.split_ref([rm.ref_for(doc, a.refs, role="bf16", sample=n, split=split) for n in names])
    e = gates.worst([gates.sample_metrics(bf16[n], fp32[n]) for n in names]) if all(
        fp32[n] is not None and bf16[n] is not None for n in names) else {}
    return names, fp32, e, ref32, ref16


def device_metrics(outs: dict, fp32: dict, names: list[str], actions_only: bool = False) -> dict:
    """Worst case over the split; `actions_only` for the controls, whose taps need not match the reference's
    shapes (another prompt has another und length)."""
    if any(outs.get(n) is None or fp32.get(n) is None for n in names):
        return {}
    if actions_only:
        return gates.worst([gates.action_metrics(outs[n]["actions"], fp32[n]["actions"]) for n in names])
    return gates.worst([gates.sample_metrics(outs[n], fp32[n]) for n in names])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--device", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    doc = json.loads(a.manifest.read_text())
    report = {"prereg": "docs/GATES_PREREG.md", "manifest_problems": rm.verify(doc, a.refs), "rows": [],
              "per_sample": {}, "controls": {}, "trace": {}}
    results = []
    bounds = {}
    for split in SPLITS:
        names, fp32, e, ref32, ref16 = split_rows(a, doc, split)
        report["per_sample"].setdefault("ref_bf16", {}).update(
            {n: gates.sample_metrics(load(a.refs / "bf16" / f"{n}.pt"), fp32[n]) for n in names
             if fp32[n] is not None and (a.refs / "bf16" / f"{n}.pt").exists()})
        for prof in PROFILES:
            outs = {n: load(a.device / prof / "eager" / f"{n}.pt") for n in names}
            d = device_metrics(outs, fp32, names)
            report["per_sample"].setdefault(prof, {}).update(
                {n: gates.sample_metrics(outs[n], fp32[n]) for n in names
                 if outs[n] is not None and fp32[n] is not None})
            res = gates.evaluate(gates.rows(prof, split, d, e, ref32, ref16))
            results += res
            if prof == "accurate" and split == "gate":
                bounds = {"e": e, "ref32": ref32, "ref16": ref16, "names": names, "fp32": fp32}
    report["rows"] = [gates.result_dict(r) for r in results]
    report["verdict"] = g2.port_verdict(results)
    if bounds:
        for c in gates.CONTROLS:
            outs = {n: load(a.device / "accurate" / "controls" / c / f"{n}.pt") for n in bounds["names"]}
            d = device_metrics(outs, bounds["fp32"], bounds["names"], actions_only=True)
            res = gates.evaluate(gates.rows(c, "gate", d, bounds["e"], bounds["ref32"], bounds["ref16"],
                                            metrics=gates.S4))
            report["controls"][c] = {"fails_as_required": gates.control_fails(res),
                                     "rows": [gates.result_dict(r) for r in res]}
    for prof in PROFILES:
        logp = a.device / prof / "log_traced_gate.json"
        if logp.exists():
            runs = json.loads(logp.read_text())["runs"]
            report["trace"][prof] = {"trace_eager_actions_equal": all(r.get("equal_to_eager") for r in runs),
                                     "n": len(runs)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(report["verdict"], {k: v["fails_as_required"] for k, v in report["controls"].items()}, report["trace"])
    for r in report["rows"]:
        print(f"{r['verdict']:12s} {r['key']:42s} d={r['d_device']} e={r['e_ref']} bound={r['bound']}")


if __name__ == "__main__":
    main()
