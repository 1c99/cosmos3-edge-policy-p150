"""Bring-up smoke on a request that is not a gate input (gate sample 0's image and state, seed 123): the twin's
full CPU rollout, then the device eager and traced rollouts of the same request.

    python dev/smoke.py twin   --samples $D/samples --out $D/smoke            # CPU, tt-metal env
    flock ~/.p150.lock python dev/smoke.py device --samples $D/samples --out $D/smoke [--profile fast]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

SEED = 123


def request(policy, a):
    from tt_cosmos3_policy.host import samples

    obs, _ = samples.load(a.samples, samples.names(a.samples, "gate")[0])
    return policy.prepare(obs, SEED)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("twin", "device"))
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--cache", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    a.out.mkdir(parents=True, exist_ok=True)
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy._vendor.tt_med_common.metrics import nrmse, pcc
    from tt_cosmos3_policy.gates import action_metrics

    if a.mode == "twin":
        policy = Cosmos3Policy.from_pretrained("cpu")
        req = request(policy, a)
        x0 = policy.vae.encode(req.pixels)
        t0 = time.perf_counter()
        roll = policy.run(req, x0, taps=True)
        torch.save({"actions": roll.actions, "taps": roll.taps, "x0": x0, "seconds": time.perf_counter() - t0},
                   a.out / "twin.pt")
        print(f"twin rollout {time.perf_counter() - t0:.0f} s")
        return

    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

    twin = torch.load(a.out / "twin.pt", weights_only=False)
    report = {"profile": a.profile, "seed": SEED}
    with open_p150(trace_region_size=TRACE_REGION) as dev:
        for traced in (False, True):
            policy = Cosmos3Policy.from_pretrained("tt", a.profile, traced=traced, device=dev, cache_dir=a.cache)
            req = request(policy, a)
            runs = []
            for _ in range(2):
                t0 = time.perf_counter()
                roll = policy.run(req, twin["x0"], taps=True)
                runs.append((roll, 1e3 * (time.perf_counter() - t0)))
            policy.close()
            roll = runs[-1][0]
            key = "traced" if traced else "eager"
            report[key] = {"vs_twin": action_metrics(roll.actions, twin["actions"]),
                           "velocity_vision_pcc": pcc(twin["taps"]["velocity_cond_vision"],
                                                      roll.taps["velocity_cond_vision"]),
                           "velocity_action_nrmse": nrmse(twin["taps"]["velocity_cond_action"],
                                                          roll.taps["velocity_cond_action"]),
                           "policy_ms": [round(r[1], 1) for r in runs],
                           "timing_ms": {k: round(v, 1) for k, v in roll.taps["timing_ms"].items()},
                           "repeat_equal": bool(torch.equal(runs[0][0].actions, runs[1][0].actions))}
            report[f"{key}_actions"] = roll.actions
            del policy
    report["trace_equals_eager"] = bool(torch.equal(report.pop("eager_actions"), report.pop("traced_actions")))
    text = json.dumps(report, indent=1)
    print(text)
    (a.out / f"device_{a.profile}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
