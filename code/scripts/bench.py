"""Speed on one p150 (docs/GATES_PREREG.md section 5): warm p50 and p90 of N requests after W warm-up requests on
one gate sample, traced, one profile per run.

Rows: the Python call end to end (request transform, host VAE encode, policy), its parts, and the device part of
the policy (prefill and the 8 gen passes, read back included).

    flock ~/.p150.lock python code/scripts/bench.py --samples $D/samples --profile accurate --out bench.accurate.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cosmos3_policy.host import samples  # noqa: E402


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import ttnn

    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

    name = samples.names(a.samples, "gate")[0]
    obs, _ = samples.load(a.samples, name)
    rows: dict[str, list[float]] = {}
    with open_p150(trace_region_size=TRACE_REGION) as dev:
        t0 = time.perf_counter()
        policy = Cosmos3Policy.from_pretrained("tt", a.profile, traced=True, device=dev, cache_dir=a.cache)
        load_s = time.perf_counter() - t0
        try:
            for i in range(a.warmup + a.n):
                t0 = time.perf_counter()
                chunk = policy(obs, seed=0)
                ttnn.synchronize_device(dev)
                total = 1e3 * (time.perf_counter() - t0)
                if i < a.warmup:
                    continue
                rows.setdefault("python_call_total", []).append(total)
                for k, v in chunk.timing_ms.items():
                    rows.setdefault(k, []).append(v)
        finally:
            policy.close()
    summary = {k: {"p50": round(statistics.median(v), 1), "p90": round(pct(v, 0.9), 1), "n": len(v)}
               for k, v in rows.items()}
    out = {"profile": a.profile, "sample": name, "traced": True, "warmup": a.warmup, "load_s": round(load_s, 1),
           "rows": summary, "date": time.strftime("%Y-%m-%d")}
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
