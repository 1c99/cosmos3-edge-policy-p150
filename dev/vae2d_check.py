"""host/vae2d.py against diffusers' AutoencoderKLWan encode on one frame: max abs difference of the normalized
latent and the time of each, fp32 CPU.

    python dev/vae2d_check.py --samples $D/samples
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from tt_cosmos3_policy.api import HostVae, snapshot
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.host.vae2d import encode_mu

    v = HostVae(snapshot())
    out = {}
    for name in samples.names(a.samples)[:4]:
        obs, _ = samples.load(a.samples, name)
        px = rq.canvas_pixels(obs.image)
        t0 = time.perf_counter()
        with torch.no_grad():
            ref = v.vae.encode(px).latent_dist.mode()
        t1 = time.perf_counter()
        got = encode_mu(v.vae, px)
        t2 = time.perf_counter()
        out[name] = {"maxabs": float((ref - got).abs().max()), "ref_absmax": float(ref.abs().max()),
                     "diffusers_s": round(t1 - t0, 2), "vae2d_s": round(t2 - t1, 2)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
