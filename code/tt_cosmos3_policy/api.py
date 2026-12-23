"""Python API: one DROID observation in, a [32, 8] joint-position action chunk out (and, on request, the imagined
video latents of the 33-frame rollout).

    policy = Cosmos3Policy.from_pretrained(backend="tt", profile="accurate", traced=True)
    chunk = policy(Observation(image, joint_position, gripper_position, prompt), seed=0)
    policy.close()

backend "tt" runs both towers on the p150; "cpu" runs the plain-torch twin in fp32 (slow, for checks). The VAE
encode of the observation frame, the input projections, the output heads and the UniPC loop run on the host in
fp32 for both.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from tt_cosmos3_policy.arch import ARCH, DROID, REPO_ID, REVISION
from tt_cosmos3_policy.host import request as rq
from tt_cosmos3_policy.host import sampler
from tt_cosmos3_policy.host.embed import GenIO, Weights

ALLOW = ["transformer/*", "vae/*", "text_tokenizer/*", "scheduler/*", "model_index.json"]


@dataclass
class ActionChunk:
    actions: torch.Tensor  # [32, 8]: 7 joint positions (rad), gripper position (0 open, 1 closed)
    seed: int
    timing_ms: dict
    latents: torch.Tensor | None = None  # [1, 48, 9, 33, 40] imagined rollout latents (frame 0 = observation)
    taps: dict = field(default_factory=dict)


def snapshot(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=ALLOW))


class HostVae:
    """The Wan2.2 VAE on the host in fp32: encode of the observation frame, decode of imagined rollouts. Needs
    diffusers >= 0.35 (AutoencoderKLWan with the Wan2.2 residual blocks)."""

    def __init__(self, snap: Path):
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float32).eval()
        self.mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        self.inv_std = (1.0 / torch.tensor(self.vae.config.latents_std)).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """One frame through the encoder as 2D convolutions (host/vae2d.py), normalized, padding cropped."""
        from tt_cosmos3_policy.host.vae2d import encode_mu

        mu = encode_mu(self.vae, pixels)
        lh, lw = DROID.latent_hw
        return ((mu - self.mean) * self.inv_std)[:, :, :, :lh, :lw].contiguous()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[1, 48, T, 33, 40] -> uint8 video [4T-3, 528, 640, 3] of the content region."""
        z = latents.float() / self.inv_std + self.mean
        video = self.vae.decode(z).sample[0]
        return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0)


class Cosmos3Policy:
    def __init__(self, backend: str, profile: str, snap: Path, device=None, traced: bool = False,
                 cache_dir: Path | None = None):
        from transformers import AutoTokenizer

        self.backend, self.profile, self.traced = backend, profile, traced
        self.snap = snap
        self.tokenizer = AutoTokenizer.from_pretrained(snap / "text_tokenizer")
        self.weights = Weights(snap)
        self.vae = HostVae(snap)
        self.device = device
        if backend == "tt":
            from tt_cosmos3_policy.tt.pipeline import DevicePolicy

            self.engine = DevicePolicy(device, self.weights, profile, cache_dir=cache_dir, traced=traced)
        elif backend == "cpu":
            from tt_cosmos3_policy.reference.twin import Twin

            self.engine = Twin(self.weights, stream=True)
        else:
            raise ValueError(f"backend {backend!r}: expected 'tt' or 'cpu'")

    @classmethod
    def from_pretrained(cls, backend: str = "tt", profile: str = "accurate", traced: bool = False, device=None,
                        snapshot_dir: str | Path | None = None, cache_dir: Path | None = None) -> "Cosmos3Policy":
        return cls(backend, profile, snapshot(snapshot_dir), device=device, traced=traced, cache_dir=cache_dir)

    def prepare(self, obs: rq.Observation, seed: int = 0) -> rq.PolicyRequest:
        return rq.prepare(obs, self.tokenizer, seed=seed)

    def run(self, req: rq.PolicyRequest, x0: torch.Tensor, taps: bool = False,
            io: GenIO | None = None) -> sampler.Rollout:
        if self.backend == "tt":
            return self.engine(req, x0, taps=taps, io=io)
        velocity, _ = self.engine.velocity_fn({"cond": req.cond, "uncond": req.uncond})
        recorded = {}
        out = sampler.denoise(req, x0, velocity,
                              tap=(lambda k, v: recorded.__setitem__(k, v.clone())) if taps else None)
        out.taps = recorded
        return out

    def __call__(self, obs: rq.Observation, seed: int = 0, return_latents: bool = False) -> ActionChunk:
        t0 = time.perf_counter()
        req = self.prepare(obs, seed)
        t1 = time.perf_counter()
        x0 = self.vae.encode(req.pixels)
        t2 = time.perf_counter()
        out = self.run(req, x0)
        t3 = time.perf_counter()
        timing = {"request_ms": 1e3 * (t1 - t0), "vae_encode_ms": 1e3 * (t2 - t1), "policy_ms": 1e3 * (t3 - t2),
                  "total_ms": 1e3 * (t3 - t0), **{f"{k}_ms": v for k, v in out.taps.get("timing_ms", {}).items()}}
        return ActionChunk(actions=out.actions, seed=seed, timing_ms=timing,
                           latents=out.latents if return_latents else None)

    def close(self) -> None:
        if self.backend == "tt":
            self.engine.close()


def describe() -> dict:
    return {"model": f"{REPO_ID}@{REVISION}", "action_chunk": [DROID.chunk, DROID.raw_action_dim],
            "fps": DROID.fps, "steps": DROID.steps, "guidance": DROID.guidance, "layers": ARCH.layers}
