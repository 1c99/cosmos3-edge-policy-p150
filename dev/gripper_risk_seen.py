"""Seen-data estimate of the chance that a fresh split fails `gripper_abs_err` (docs/PREREG_FAST_FRESH_2026-12-26.md
section 7). Host only; reads committed files: the record's per-sample bf16 reference metrics (gates_v2.json) and the
diagnosis rounds' per-sample device metrics (already-seen samples, 25 variants).

A split of 8 fails the row when max(device err) > 1.5 * max(bf16 err) + 0.002 (the frozen v2 rule, abs_unitless).
Fresh splits are modelled as draws of the 16 seen samples, each sample keeping its own (bf16, device) pair:
  - exact: every 8-subset (one split) and every partition into two 8-sets (the row fails on either split);
  - bootstrap: 16 draws with replacement, split 8 + 8, 200,000 times, seed 0.
This treats the 16 seen samples as the population, so it is rough; it says nothing about the cause of a failure.
The candidate was chosen on these samples, so its own errors overstate its margin. `perturbed` therefore also draws,
for each drawn sample, the device error of a random variant from a pool: the 8 variants with HiFi4 gen matmuls (the
candidate's error class) or all 25. It models "which gripper outcome a sample lands on" as luck at that error level.

    python dev/gripper_risk_seen.py --write packaging/evidence/.../prereg-fast-fresh-2026-12-26/gripper_risk_seen.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "packaging/evidence/p150/wavefive-r7-9700x"
DIAG = EV / "diag-fast-profile-2026-12-26"
K, FLOOR = 1.5, 2e-3
TAGS = {"fast_base": "fast", "fast_fix": "cand:und3+gen_mm", "accurate": "both:all"}


def load() -> tuple[dict, dict]:
    rec = json.loads((EV / "gates_v2.json").read_text())
    bf16 = {n: m["gripper_abs_err"] for n, m in rec["per_sample"]["ref_bf16"].items()}
    dev = {}
    for f in ("accuracy.round1.json", "accuracy.round2.json"):
        for name, v in json.loads((DIAG / f).read_text())["variants"].items():
            per = {n: m["gripper_abs_err"] for n, m in v["per_sample"].items()}
            if name in dev and dev[name] != per:
                raise SystemExit(f"{name}: rounds disagree")
            dev[name] = per
    return bf16, dev


def fails(idx, names, bf16, dev) -> bool:
    return max(dev[names[i]] for i in idx) > K * max(bf16[names[i]] for i in idx) + FLOOR


def estimate(names, bf16, dev, draws: int, seed: int = 0) -> dict:
    n = len(names)
    subsets = list(itertools.combinations(range(n), n // 2))
    one = sum(fails(s, names, bf16, dev) for s in subsets) / len(subsets)
    parts = [s for s in subsets if 0 in s]
    two = sum(fails(s, names, bf16, dev) or fails(tuple(set(range(n)) - set(s)), names, bf16, dev)
              for s in parts) / len(parts)
    rng = random.Random(seed)
    hit = 0
    for _ in range(draws):
        d = [rng.randrange(n) for _ in range(n)]
        hit += fails(d[:n // 2], names, bf16, dev) or fails(d[n // 2:], names, bf16, dev)
    return {"one_split_exact": one, "two_splits_exact": two, "two_splits_bootstrap": hit / draws}


def perturbed(names, bf16, dev, pool, draws: int, seed: int = 0) -> float:
    rng = random.Random(seed)
    n, hit = len(names), 0
    for _ in range(draws):
        d = [(rng.randrange(n), rng.choice(pool)) for _ in range(n)]
        err = [dev[v][names[i]] for i, v in d]
        ref = [bf16[names[i]] for i, _ in d]
        h = n // 2
        hit += max(err[:h]) > K * max(ref[:h]) + FLOOR or max(err[h:]) > K * max(ref[h:]) + FLOOR
    return hit / draws


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", type=Path)
    ap.add_argument("--draws", type=int, default=200_000)
    a = ap.parse_args()
    bf16, dev = load()
    names = sorted(bf16)
    gate, held = names[:8], names[8:]
    bound = {s: K * max(bf16[n] for n in ns) + FLOOR for s, ns in (("gate", gate), ("heldout", held))}
    excursions = {}
    for n in names:
        b = bound["gate" if n in gate else "heldout"]
        over = sorted(round(dev[v][n], 3) for v in dev if dev[v][n] > bound["gate"])
        if over:
            excursions[n] = {"variants_above_0.186": f"{len(over)}/{len(dev)}", "range": [over[0], over[-1]],
                             "own_split_bound": round(b, 3), "bf16_ref": round(bf16[n], 3)}
    out = {"label": "SEEN-DATA ESTIMATE on the record's 16 samples; not a result",
           "bounds_on_record": {k: round(v, 4) for k, v in bound.items()},
           "bf16_ref_max": {n: round(bf16[n], 4) for n in names if bf16[n] > 0.15},
           "excursions_above_the_gate_bound": excursions, "per_tag": {}}
    for tag, var in TAGS.items():
        out["per_tag"][tag] = {"variant": var, **estimate(names, bf16, dev[var], a.draws)}
    for t in ("fast_base", "fast_fix", "accurate"):
        out["per_tag"][t]["per_sample_err"] = {n: round(dev[TAGS[t]][n], 4) for n in names}
    # "Any profile": the row fails for at least one of fast_base, fast_fix and accurate on the same draw.
    worst = {n: max(dev[TAGS[t]][n] for t in TAGS) for n in names}
    out["any_of_the_three"] = estimate(names, bf16, worst, a.draws)
    every = sorted(estimate(names, bf16, dev[v], 20_000)["two_splits_exact"] for v in dev)
    gen_mm = [v for v in dev if v in ("both:all", "both:matmul_hifi4", "gen:all", "gen:matmul_hifi4")
              or v.startswith("cand:")]
    assert len(gen_mm) == 8, gen_mm
    out["perturbed_two_splits"] = {"pool_hifi4_gen_matmuls": perturbed(names, bf16, dev, gen_mm, a.draws),
                                   "pool_all_25": perturbed(names, bf16, dev, sorted(dev), a.draws),
                                   "pool_hifi4_gen_matmuls_variants": gen_mm}
    out["all_25_variants_two_splits_exact"] = {"min": every[0], "median": every[len(every) // 2], "max": every[-1]}
    text = json.dumps(out, indent=1) + "\n"
    if a.write:
        if a.write.exists():
            raise SystemExit(f"{a.write} exists")
        a.write.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
