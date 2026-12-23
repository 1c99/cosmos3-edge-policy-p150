"""Run the shipped DROID observation through the policy and print the [32, 8] action chunk.

    python examples/quickstart.py --backend tt --profile accurate      # one p150
    python examples/quickstart.py --backend cpu                         # plain-torch fp32 twin, slow
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="tt", choices=("tt", "cpu"))
ap.add_argument("--profile", default="accurate", choices=("accurate", "fast"))
ap.add_argument("--trace", action="store_true")
a = ap.parse_args()

from tt_cosmos3_policy.api import Cosmos3Policy
from tt_cosmos3_policy.host import samples

obs, meta = samples.load(ROOT / "code/tt_cosmos3_policy/samples", "droid_000016_0058")
if a.backend == "tt":
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

    with open_p150(trace_region_size=TRACE_REGION if a.trace else 0) as dev:
        policy = Cosmos3Policy.from_pretrained("tt", a.profile, traced=a.trace, device=dev)
        chunk = policy(obs, seed=0)
        policy.close()
else:
    chunk = Cosmos3Policy.from_pretrained("cpu")(obs, seed=0)
print(f"task: {obs.prompt}")
print("first 4 of 32 rows (7 joint positions in rad, gripper):")
for row in chunk.actions[:4].tolist():
    print("  " + " ".join(f"{x:+.4f}" for x in row))
print({k: round(v, 1) for k, v in chunk.timing_ms.items()})
