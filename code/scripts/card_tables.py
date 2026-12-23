"""Markdown tables for the card's performance field, from the committed evidence: the v2 gate rows
(gates_v2.json), the speed runs (speed/bench.<profile>.json).

    python code/scripts/card_tables.py packaging/evidence/p150/wavefive-r7-9700x
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

S4 = {"action_pcc": "Action chunk PCC to the fp32 reference, worst observation",
      "action_nrmse": "Action chunk NRMSE (rmse / std of the reference), worst observation",
      "joint_err_deg_max": "Joint position, worst absolute error over 32 steps x 7 joints, degrees",
      "gripper_abs_err": "Gripper, worst absolute error over 32 steps"}
STAGES = {"latent_pcc": "S1 VAE latent of the observation (host fp32)",
          "und_kv_l0_pcc": "S2 und keys and values, layer 0", "und_kv_l13_pcc": "S2 und keys and values, layer 13",
          "und_kv_l27_pcc": "S2 und keys and values, layer 27",
          "velocity_video_pcc": "S3 first-step video velocity (cond)",
          "velocity_action_pcc": "S3 first-step action velocity (cond)"}
SPLIT = {"gate": "gate", "heldout": "held-out"}


def fmt(row: dict | None, kind: str) -> str:
    if row is None or row["d_device"] is None:
        return "–"
    v = 1.0 - row["d_device"] if kind == "pcc" else row["d_device"]
    mark = "" if row["verdict"] == "PASS" else f" ({row['verdict']})"
    return (f"{v:.6f}" if kind == "pcc" else f"{v:.4g}") + mark


def bound(row: dict, kind: str) -> str:
    return f">= {1.0 - row['bound']:.6f}" if kind == "pcc" else f"<= {row['bound']:.4g}"


def ref_bf16(row: dict, kind: str) -> str:
    return f"{1.0 - row['e_ref']:.6f}" if kind == "pcc" else f"{row['e_ref']:.4g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence", type=Path)
    a = ap.parse_args()
    g = json.loads((a.evidence / "gates_v2.json").read_text())
    rows = {r["key"]: r for r in g["rows"]}
    n = {"gate": 8, "heldout": 8}
    print("| eval | split | this package, fast (p150) | this package, accurate (p150) | fp32 CPU reference | N |")
    print("| --- | --- | --- | --- | --- | --- |")
    for m, label in S4.items():
        kind = "pcc" if m.endswith("pcc") else "err"
        for s in SPLIT:
            acc, fast = rows.get(f"accurate/{s}/{m}"), rows.get(f"fast/{s}/{m}")
            print(f"| {label} (v2 bound {bound(acc, kind)}; bf16 CPU {ref_bf16(acc, kind)}) | {SPLIT[s]} | "
                  f"{fmt(fast, kind)} | {fmt(acc, kind)} | {'1' if kind == 'pcc' else '0'} | {n[s]} |")
    print()
    print("| stage | PCC gate | fast (p150) | accurate (p150) | N |")
    print("| --- | --- | --- | --- | --- |")
    for m, label in STAGES.items():
        worst = {}
        for p in ("fast", "accurate"):
            vals = [rows.get(f"{p}/{s}/{m}") for s in SPLIT]
            worst[p] = min((r for r in vals if r and r["d_device"] is not None),
                           key=lambda r: 1.0 - r["d_device"], default=None)
        gates = " / ".join(f"{1.0 - rows[f'accurate/{s}/{m}']['bound']:.6f}" for s in SPLIT)
        print(f"| {label} | {gates} | {fmt(worst['fast'], 'pcc')} | {fmt(worst['accurate'], 'pcc')} | 16 |")
    print()
    for p in ("fast", "accurate"):
        f = a.evidence / "speed" / f"bench.{p}.json"
        if f.exists():
            b = json.loads(f.read_text())["rows"]
            print(p, {k: (v["p50"], v["p90"]) for k, v in b.items()})
    print("verdict", g["verdict"], "controls", {k: v["fails_as_required"] for k, v in g["controls"].items()},
          "trace", g["trace"])


if __name__ == "__main__":
    main()
