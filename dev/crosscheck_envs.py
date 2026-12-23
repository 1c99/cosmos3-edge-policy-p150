"""The device path runs the host VAE encode and the UniPC scheduler with the tt-metal environment's diffusers
(0.38.0); the reference runs diffusers 0.43.0. This dumps both pieces in one environment so the two dumps can be
compared, and checks that a 1-frame encode equals latent frame 0 of the full 33-frame encode the upstream pipeline
runs (the Wan2.2 encoder is causal in time).

    <env python> dev/crosscheck_envs.py dump --samples $D/samples --out a.pt [--full-clip]
    python dev/crosscheck_envs.py compare a.pt b.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def dump(a) -> None:
    import diffusers
    from diffusers import AutoencoderKLWan

    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples, sampler
    from tt_cosmos3_policy.reference.model import encode_frame
    from tt_cosmos3_policy.arch import REPO_ID, REVISION
    from huggingface_hub import snapshot_download

    torch.manual_seed(0)
    snap = Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=["vae/*"]))
    out = {"diffusers": diffusers.__version__}
    s = sampler.make_scheduler()
    out["timesteps"] = s.timesteps.clone()
    out["sigmas"] = s.sigmas.clone()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 48, 9, 33, 40, generator=g)
    steps = []
    for t in s.timesteps:
        v = torch.randn(1, 48, 9, 33, 40, generator=g)
        x = s.step(v.unsqueeze(0), t, x.unsqueeze(0), return_dict=False)[0].squeeze(0)
        steps.append(x.clone())
    out["unipc_steps"] = torch.stack(steps)
    vae = AutoencoderKLWan.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float32).eval()
    obs, _ = samples.load(a.samples, samples.names(a.samples, "gate")[0])
    px = rq.canvas_pixels(obs.image)
    out["latent"] = encode_frame(vae, px)
    if a.full_clip:
        clip = px.expand(-1, -1, 33, -1, -1).clone()
        with torch.no_grad():
            mu = vae.encode(clip).latent_dist.mode()
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        inv = (1.0 / torch.tensor(vae.config.latents_std)).view(1, -1, 1, 1, 1)
        out["latent_full_clip_frame0"] = ((mu - mean) * inv)[:, :, :1, :33, :40].contiguous()
    torch.save(out, a.out)
    print(f"dumped {a.out} with diffusers {diffusers.__version__}")


def compare(a) -> None:
    x, y = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
    res = {"versions": [x["diffusers"], y["diffusers"]]}
    for k in ("timesteps", "sigmas", "unipc_steps", "latent"):
        res[f"{k}_equal"] = bool(torch.equal(x[k], y[k]))
        res[f"{k}_maxabs"] = float((x[k].double() - y[k].double()).abs().max())
    for d in (x, y):
        if "latent_full_clip_frame0" in d:
            diff = (d["latent"].double() - d["latent_full_clip_frame0"].double()).abs().max()
            res[f"one_frame_vs_clip_maxabs_{d['diffusers']}"] = float(diff)
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--samples", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--full-clip", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else compare(a)


if __name__ == "__main__":
    main()
