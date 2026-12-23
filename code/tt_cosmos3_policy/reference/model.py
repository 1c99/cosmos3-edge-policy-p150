"""The CPU reference: diffusers 0.43.0's Cosmos3OmniTransformer and AutoencoderKLWan with the checkpoint's weights,
driven by the shared host request and loop. fp32 is the upcast bf16 checkpoint; bf16 is `model.to(torch.bfloat16)`.

Needs diffusers 0.43.0 (the first release with Cosmos3), so it runs in the port's reference venv, not in the
tt-metal environment.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tt_cosmos3_policy.arch import ARCH, DROID
from tt_cosmos3_policy.host import sampler
from tt_cosmos3_policy.host.request import Branch, PolicyRequest

TAP_LAYERS = (0, 13, 27)


def load(snapshot: Path, dtype: torch.dtype):
    from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer

    tr = Cosmos3OmniTransformer.from_pretrained(snapshot, subfolder="transformer", torch_dtype=dtype).eval()
    vae = AutoencoderKLWan.from_pretrained(snapshot, subfolder="vae", torch_dtype=dtype).eval()
    return tr.to(dtype), vae.to(dtype)


@torch.no_grad()
def encode_frame(vae, pixels: torch.Tensor) -> torch.Tensor:
    """[1, 3, 1, 544, 736] -> [1, 48, 1, 33, 40] normalized latent, padding cropped (diffusers' _encode_video and
    _remove_action_video_padding_from_latent)."""
    dtype = vae.dtype
    mu = vae.encode(pixels.to(dtype)).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean, dtype=dtype).view(1, -1, 1, 1, 1)
    inv_std = (1.0 / torch.tensor(vae.config.latents_std, dtype=dtype)).view(1, -1, 1, 1, 1)
    z = ((mu - mean) * inv_std).float()
    lh, lw = DROID.latent_hw
    return z[:, :, :, :lh, :lw].contiguous()


def forward_kwargs(br: Branch, latents: torch.Tensor, actions: torch.Tensor, t: float, dtype: torch.dtype) -> dict:
    ph, pw = DROID.patch_hw
    n_vis = DROID.vision_tokens
    und = br.und_len
    frame = ph * pw
    vis_idx = torch.arange(und, und + n_vis)
    act_idx = torch.arange(und + n_vis, und + n_vis + DROID.rows)
    noisy_v = torch.arange(1, DROID.latent_frames)
    noisy_a = torch.arange(1, DROID.rows)
    return dict(
        input_ids=torch.tensor(br.ids, dtype=torch.long), text_indexes=torch.arange(und),
        position_ids=br.positions, und_len=und, sequence_length=und + n_vis + DROID.rows,
        vision_tokens=[latents.to(dtype)], vision_token_shapes=[(DROID.latent_frames, ph, pw)],
        vision_sequence_indexes=vis_idx, vision_mse_loss_indexes=vis_idx[frame:],
        vision_timesteps=torch.full((len(noisy_v) * frame,), t), vision_noisy_frame_indexes=[noisy_v],
        action_tokens=[actions.to(dtype)], action_token_shapes=[(DROID.rows, 1, 1)],
        action_sequence_indexes=act_idx, action_mse_loss_indexes=act_idx[noisy_a],
        action_timesteps=torch.full((len(noisy_a),), t), action_noisy_frame_indexes=[noisy_a],
        action_domain_ids=[torch.tensor([DROID.domain_id])], return_dict=False)


class KvTap:
    """Records, on the first call of each tapped layer, the und keys as the gen stream sees them (k_norm_und_for_gen,
    then rope) and the und values: [S_und, 8, 128] each, concatenated along heads."""

    def __init__(self, tr):
        self.tr, self.out, self.handles = tr, {}, []
        for i in TAP_LAYERS:
            self.handles.append(tr.layers[i].self_attn.register_forward_pre_hook(self._hook(i)))
        self.rope = None

    def _hook(self, i):
        def fn(mod, args):
            if i in self.out:
                return
            und_norm, _, rotary = args
            k = mod.to_k(und_norm).view(-1, mod.num_key_value_heads, mod.head_dim)
            v = mod.to_v(und_norm).view(-1, mod.num_key_value_heads, mod.head_dim)
            k = mod.k_norm_und_for_gen(k)
            cos, sin = rotary[0].unsqueeze(1), rotary[1].unsqueeze(1)
            half = k.shape[-1] // 2
            k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
            self.out[i] = torch.cat([k, v], dim=1).float().clone()
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def run(tr, vae, req: PolicyRequest, *, taps: bool = True) -> sampler.Rollout:
    dtype = next(tr.parameters()).dtype
    recorded: dict[str, torch.Tensor] = {}
    x0 = encode_frame(vae, req.pixels)
    recorded["latent_frame0"] = x0.clone()
    branches = {"cond": req.cond, "uncond": req.uncond}
    kv = KvTap(tr) if taps else None

    def velocity(name, step, t, latents, actions):
        if kv is not None and (name != "cond" or step != 0):
            kv.close()
        preds_v, _, preds_a = tr(**forward_kwargs(branches[name], latents, actions, t, dtype))
        return preds_v[0].float(), preds_a[0].float()

    def tap(name, value):
        recorded[name] = value.clone()

    try:
        out = sampler.denoise(req, x0, velocity, tap=tap)
    finally:
        if kv is not None:
            kv.close()
    if kv is not None:
        for i, t in kv.out.items():
            recorded[f"und_kv_l{i}"] = t
    out.taps = recorded
    return out


def describe() -> dict:
    return {"layers": ARCH.layers, "tap_layers": list(TAP_LAYERS), "vision_tokens": DROID.vision_tokens,
            "action_rows": DROID.rows}
