"""The Wan2.2 VAE encoder for one frame as 2D convolutions, on the host in fp32.

diffusers' AutoencoderKLWan encodes a 1-frame clip with causal 3D convolutions that pad two zero frames in front,
so two of every three temporal taps multiply zeros. With one frame:
  * a causal 3x3x3 convolution is a 3x3 Conv2d with the kernel's last temporal slice;
  * the temporal downsample convolutions are skipped (first chunk);
  * AvgDown3D pads one zero frame in front, so with a temporal factor every even output channel is 0 and every odd
    one the 2x2 average of input channel c//2; without it, the 2x2 average.
The result equals diffusers' encode up to fp32 summation order (dev/vae2d_check.py) at a third of the work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _conv(m, x, stride=1):
    w = m.weight
    if w.dim() == 5:
        w = w[:, :, -1]
    pad = w.shape[-1] // 2 if stride == 1 else 0
    return F.conv2d(x, w, m.bias, stride=stride, padding=pad)


def _rms(m, x):
    bias = m.bias.view(1, -1, 1, 1) if isinstance(m.bias, torch.Tensor) else m.bias
    return F.normalize(x, dim=1) * m.scale * m.gamma.view(1, -1, 1, 1) + bias


def _resblock(b, x):
    h = _conv(b.conv_shortcut, x) if not isinstance(b.conv_shortcut, torch.nn.Identity) else x
    x = F.silu(_rms(b.norm1, x))
    x = _conv(b.conv1, x)
    x = F.silu(_rms(b.norm2, x))
    return _conv(b.conv2, x) + h


def _avgdown(a, x):
    """AvgDown3D has no weights; run diffusers' own module on the one-frame clip."""
    return a(x[:, :, None])[:, :, 0]


def _attention(blk, x):
    b, c, h, w = x.shape
    y = _rms(blk.norm, x)
    qkv = F.conv2d(y, blk.to_qkv.weight, blk.to_qkv.bias).reshape(b, c * 3, h * w).transpose(1, 2)
    q, k, v = qkv.chunk(3, dim=-1)
    o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
    o = o.transpose(1, 2).reshape(b, c, h, w)
    return F.conv2d(o, blk.proj.weight, blk.proj.bias) + x


@torch.no_grad()
def encode_mu(vae, pixels: torch.Tensor) -> torch.Tensor:
    """pixels [1, 3, 1, H, W] in [-1, 1] -> raw posterior mean [1, 48, 1, H/16, W/16] (before normalization)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    enc = vae.encoder
    x = patchify(pixels.float(), vae.config.patch_size)[:, :, 0]
    x = _conv(enc.conv_in, x)
    for blk in enc.down_blocks:
        skip = x
        for r in blk.resnets:
            x = _resblock(r, x)
        if blk.downsampler is not None:
            x = blk.downsampler.resample(x)
        x = x + _avgdown(blk.avg_shortcut, skip)
    mid = enc.mid_block
    x = _resblock(mid.resnets[0], x)
    x = _attention(mid.attentions[0], x)
    x = _resblock(mid.resnets[1], x)
    x = F.silu(_rms(enc.norm_out, x))
    x = _conv(enc.conv_out, x)
    x = F.conv2d(x, vae.quant_conv.weight[:, :, 0], vae.quant_conv.bias)
    return x[:, : vae.config.z_dim, None]
