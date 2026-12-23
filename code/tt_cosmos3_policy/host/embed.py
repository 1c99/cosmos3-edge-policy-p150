"""Host math around the two towers, in fp32: weights by name, rope tables, the input projections of the gen
stream and the output heads. The device path and the torch twin both call these, so only the decoder stacks
differ between them.

Layout of the gen stream (G = 3,060 vision tokens + 33 action rows = 3,093 tokens): vision tokens frame-major
(t, h, w) over the 9 x 17 x 20 patch grid, then the action rows. Frame 0 and action row 0 are clean (no timestep
embedding); every other token gets the timestep embedding of the current step.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tt_cosmos3_policy.arch import ARCH, DROID


class Weights:
    """The transformer's safetensors by name, upcast to fp32 on read (the checkpoint is bf16, so exactly)."""

    def __init__(self, snapshot: Path):
        self.dir = Path(snapshot) / "transformer"
        index = json.loads((self.dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
        self.files = index["weight_map"]
        self._open = {}

    def raw(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        f = self.files[name]
        if f not in self._open:
            self._open[f] = safe_open(str(self.dir / f), framework="pt")
        return self._open[f].get_tensor(name)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.raw(name).float()

    def names(self) -> list[str]:
        return list(self.files)


def rope_tables(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [3, S] fp32 -> cos, sin [S, 128] fp32 with the interleaved 3D mRoPE layout (T, H, W sections
    24, 20, 20 over the 64 frequencies), as Cosmos3VLTextRotaryEmbedding computes them."""
    d = ARCH.head_dim
    inv = 1.0 / (ARCH.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    freqs = positions.float()[:, :, None] * inv[None, None, :]
    out = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        idx = slice(offset, ARCH.rope_axes[axis] * 3, 3)
        out[..., idx] = freqs[axis, ..., idx]
    emb = torch.cat((out, out), dim=-1)
    return emb.cos(), emb.sin()


def timestep_embedding(w: Weights, t: float) -> torch.Tensor:
    """[2048]: sinusoid of t * 0.001 (256 channels, cos first), then linear, SiLU, linear in fp32."""
    half = 128
    ts = torch.tensor([t], dtype=torch.float32) * ARCH.timestep_scale
    exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32) / half
    arg = ts[:, None] * torch.exp(exponent)[None]
    emb = torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)
    h = F.linear(emb, w["time_embedder.linear_1.weight"], w["time_embedder.linear_1.bias"])
    return F.linear(F.silu(h), w["time_embedder.linear_2.weight"], w["time_embedder.linear_2.bias"])[0]


def domain_linear(w: Weights, prefix: str, d_in: int, d_out: int,
                  domain: int = DROID.domain_id) -> tuple[torch.Tensor, torch.Tensor]:
    """One domain's slice of a DomainAwareLinear: weight [d_in, d_out] and bias [d_out]."""
    wt = w.raw(f"{prefix}.fc.weight")[domain].float().view(d_in, d_out)
    b = w.raw(f"{prefix}.bias.weight")[domain].float()
    return wt, b


def patchify(latents: torch.Tensor) -> torch.Tensor:
    """[1, 48, T, 33, 40] -> [T*17*20, 192]: zero-pad H to 34, 2x2 patches, channel-last inside each patch."""
    p = ARCH.patch
    x = latents[0]
    c, t, h, wd = x.shape
    hp, wp = -(-h // p) * p, -(-wd // p) * p
    x = F.pad(x, (0, wp - wd, 0, hp - h))
    x = x.reshape(c, t, hp // p, p, wp // p, p)
    return torch.einsum("cthpwq->thwpqc", x).reshape(-1, p * p * c)


def unpatchify(tokens: torch.Tensor, frames: int) -> torch.Tensor:
    """[frames*17*20, 192] -> [48, frames, 33, 40]."""
    p, c = ARCH.patch, ARCH.latent_channels
    ph, pw = DROID.patch_hw
    lh, lw = DROID.latent_hw
    x = tokens.reshape(frames, ph, pw, p, p, c)
    x = torch.einsum("thwpqc->cthpwq", x).reshape(c, frames, ph * p, pw * p)
    return x[:, :, :lh, :lw]


class GenIO:
    """The gen-stream input projection and output heads with the DROID domain weights, all fp32 on the host."""

    def __init__(self, w: Weights, domain: int = DROID.domain_id):
        self.w = w
        self.proj_in = (w["proj_in.weight"], w["proj_in.bias"])
        self.proj_out = (w["proj_out.weight"], w["proj_out.bias"])
        self.act_in = domain_linear(w, "action_proj_in", ARCH.action_dim, ARCH.hidden, domain)
        self.act_out = domain_linear(w, "action_proj_out", ARCH.hidden, ARCH.action_dim, domain)
        self.act_embed = w["action_modality_embed"]
        self._temb: dict[float, torch.Tensor] = {}

    def temb(self, t: float) -> torch.Tensor:
        if t not in self._temb:
            self._temb[t] = timestep_embedding(self.w, t)
        return self._temb[t]

    def tokens(self, latents: torch.Tensor, actions: torch.Tensor, t: float) -> torch.Tensor:
        """[G, 2048] fp32 gen-stream input for one step."""
        frame = DROID.patch_hw[0] * DROID.patch_hw[1]
        vis = F.linear(patchify(latents.float()), *self.proj_in)
        act = actions.float() @ self.act_in[0] + self.act_in[1] + self.act_embed
        e = self.temb(t)
        vis[frame:] += e
        act[1:] += e
        return torch.cat([vis, act], dim=0)

    def outputs(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Final normed gen hidden [G, 2048] -> vision velocity [1, 48, 9, 33, 40] (frame 0 zero) and action
        velocity [33, 64] (row 0 zero)."""
        frame = DROID.patch_hw[0] * DROID.patch_hw[1]
        nv = DROID.vision_tokens
        v = F.linear(hidden[frame:nv].float(), *self.proj_out)
        vel_v = torch.zeros(1, ARCH.latent_channels, DROID.latent_frames, *DROID.latent_hw)
        vel_v[0, :, 1:] = unpatchify(v, DROID.latent_frames - 1)
        vel_a = torch.zeros(DROID.rows, ARCH.action_dim)
        vel_a[1:] = hidden[nv + 1: nv + DROID.rows].float() @ self.act_out[0] + self.act_out[1]
        return vel_v, vel_a


def gen_positions(positions: torch.Tensor, und_len: int) -> torch.Tensor:
    return positions[:, und_len:]
