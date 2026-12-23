#!/usr/bin/env python3
"""Smoke test of a running cosmos3-edge-policy-p150 server. Standard library only.

    python3 code/tt_cosmos3_policy/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 \
        --expect-backend tt --profile accurate --out smoke.json

Prints one line, `PASS ...` or `FAIL ...`, exit code 0 or 1. Checks:
  * `/health` is ok within `--wait` seconds; `/info` reports `--expect-backend` and `--profile`;
  * `POST /predict` of the shipped sample (seed 0) returns 200, the documented keys and a finite [32, 8] chunk;
  * the chunk agrees with the sample's fp32 CPU reference (`<sample>.reference.json`, same seed): worst joint error
    in degrees and worst gripper error, within `--max-joint-deg` and `--max-gripper` (defaults: the accurate
    held-out v2 bounds recorded in the reference file);
  * the same request twice gives the same chunk;
  * a body that is not base64, a missing view and a wrong joint count return 4xx.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "droid_000016_0058"
KEYS = ("model", "backend", "profile", "seed", "fps", "actions", "timing_ms")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=900.0)
    ap.add_argument("--expect-backend", default="tt")
    ap.add_argument("--profile")
    ap.add_argument("--max-joint-deg", type=float)
    ap.add_argument("--max-gripper", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fails, res = [], {"url": a.url}
    deadline = time.monotonic() + a.wait
    while client.get(a.url, "/health")[0] != 200:
        if time.monotonic() > deadline:
            print(f"FAIL /health not ok after {a.wait:.0f} s")
            return 1
        time.sleep(5)
    code, info = client.get(a.url, "/info")
    if code != 200 or info.get("backend") != a.expect_backend or (a.profile and info.get("profile") != a.profile):
        fails.append(f"/info {code} {info.get('backend')}/{info.get('profile')}")
    ref = json.loads(SAMPLE.with_suffix(".reference.json").read_text())
    body = client.build(SAMPLE, seed=ref["seed"])
    t0 = time.perf_counter()
    code, r1 = client.post(a.url, "/predict", body)
    res["predict_ms"] = round(1e3 * (time.perf_counter() - t0), 1)
    if code != 200 or any(k not in r1 for k in KEYS):
        fails.append(f"/predict {code} keys {sorted(r1)}")
    else:
        acts = r1["actions"]
        if len(acts) != 32 or any(len(row) != 8 for row in acts) or not all(math.isfinite(x) for r in acts for x in r):
            fails.append("chunk is not a finite [32, 8]")
        else:
            joint = max(abs(x - y) for ra, rr in zip(acts, ref["actions"]) for x, y in zip(ra[:7], rr[:7]))
            grip = max(abs(ra[7] - rr[7]) for ra, rr in zip(acts, ref["actions"]))
            res["joint_err_deg_max"] = math.degrees(joint)
            res["gripper_abs_err"] = grip
            lim_j = a.max_joint_deg if a.max_joint_deg is not None else ref["bounds"]["joint_err_deg_max"]
            lim_g = a.max_gripper if a.max_gripper is not None else ref["bounds"]["gripper_abs_err"]
            if res["joint_err_deg_max"] > lim_j or grip > lim_g:
                fails.append(f"vs fp32 reference: joint {res['joint_err_deg_max']:.3f} deg (<= {lim_j}), "
                             f"gripper {grip:.4f} (<= {lim_g})")
        code2, r2 = client.post(a.url, "/predict", body)
        if code2 != 200 or r2.get("actions") != r1.get("actions"):
            fails.append("the same request twice gave another chunk")
        res["timing_ms"] = r1.get("timing_ms")
    bad = dict(body, images={**body["images"], "wrist": "%%%"})
    missing = dict(body, images={k: v for k, v in body["images"].items() if k != "wrist"})
    short = dict(body, joint_position=body["joint_position"][:6])
    for name, b in (("bad base64", bad), ("missing view", missing), ("6 joints", short)):
        code, _ = client.post(a.url, "/predict", b)
        if not 400 <= code < 500:
            fails.append(f"{name}: {code}")
    res["fails"] = fails
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(("FAIL " + "; ".join(fails)) if fails else f"PASS {json.dumps(res)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
