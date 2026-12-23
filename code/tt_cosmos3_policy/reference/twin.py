"""A plain-torch twin of Cosmos3OmniTransformer for the DROID request, split the way the device runs it: the und
tower once per CFG branch (its keys and values for the gen stream), then one gen pass per step over the 3,093 gen
tokens attending to [und ; gen]. The und tower never attends to gen tokens, so the split is exact; dev/twin_check.py
compares the twin with diffusers' joint forward.

It loads the safetensors directly (no diffusers), so it runs in the tt-metal environment: it is the CPU backend of
the API and the layer-by-layer oracle of the device bring-up. The v2 gates use diffusers' forward, not the twin.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tt_cosmos3_policy.arch import ARCH
from tt_cosmos3_policy.host.embed import GenIO, Weights, rope_tables
from tt_cosmos3_policy.host.request import Branch

UND = {"q": "self_attn.to_q", "k": "self_attn.to_k", "v": "self_attn.to_v", "o": "self_attn.to_out",
       "up": "mlp.up_proj", "down": "mlp.down_proj", "ln1": "input_layernorm", "ln2": "post_attention_layernorm",
       "knorm": "self_attn.k_norm_und_for_gen"}
GEN = {"q": "self_attn.add_q_proj", "k": "self_attn.add_k_proj", "v": "self_attn.add_v_proj",
       "o": "self_attn.to_add_out", "up": "mlp_moe_gen.up_proj", "down": "mlp_moe_gen.down_proj",
       "ln1": "input_layernorm_moe_gen", "ln2": "post_attention_layernorm_moe_gen", "qnorm": "self_attn.norm_added_q",
       "knorm": "self_attn.norm_added_k"}


def layer_weights(w: Weights, i: int, table: dict, dtype=torch.float32) -> dict:
    return {key: w.raw(f"layers.{i}.{name}.weight").to(dtype) for key, name in table.items()}


def rms(x: torch.Tensor, weight: torch.Tensor, eps: float = ARCH.eps) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * xf).to(dt)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [S, heads, 128], cos/sin [S, 128]."""
    c, s = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    return x * c + rotate_half(x) * s


def mlp(x: torch.Tensor, lw: dict) -> torch.Tensor:
    return F.linear(torch.relu(F.linear(x, lw["up"])).square(), lw["down"])


@dataclass
class UndCache:
    """Per layer, the und keys as the gen stream sees them (k_norm_und_for_gen, then rope) and the und values,
    [L, 8, 128] each."""
    k: list[torch.Tensor]
    v: list[torch.Tensor]


class LazyLayers:
    """Layer weights read from the safetensors on each access, so a full fp32 pass needs one layer of RAM."""

    def __init__(self, w: Weights, table: dict, n: int, dtype):
        self.w, self.table, self.n, self.dtype = w, table, n, dtype

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return (layer_weights(self.w, i, self.table, self.dtype) for i in range(self.n))


class Twin:
    def __init__(self, w: Weights, layers: int = ARCH.layers, dtype=torch.float32, stream: bool = False):
        self.w, self.dtype, self.n = w, dtype, layers
        if stream:
            self.und, self.gen = LazyLayers(w, UND, layers, dtype), LazyLayers(w, GEN, layers, dtype)
        else:
            self.und = [layer_weights(w, i, UND, dtype) for i in range(layers)]
            self.gen = [layer_weights(w, i, GEN, dtype) for i in range(layers)]
        self.norm_gen = w.raw("norm_moe_gen.weight").to(dtype)
        self.embed = w.raw("embed_tokens.weight")
        self.io = GenIO(w)

    def heads(self, x: torch.Tensor, n: int) -> torch.Tensor:
        return x.view(x.shape[0], n, ARCH.head_dim)

    @torch.no_grad()
    def prefill(self, br: Branch) -> UndCache:
        a = ARCH
        x = self.embed[torch.tensor(br.ids)].to(self.dtype)
        cos, sin = rope_tables(br.positions[:, : br.und_len])
        ks, vs = [], []
        for i, lw in enumerate(self.und):
            y = rms(x, lw["ln1"])
            q = self.heads(F.linear(y, lw["q"]), a.heads)
            k = self.heads(F.linear(y, lw["k"]), a.kv_heads)
            v = self.heads(F.linear(y, lw["v"]), a.kv_heads)
            ks.append(rope(rms(k, lw["knorm"]), cos, sin))
            vs.append(v)
            if i == self.n - 1:
                break
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.transpose(0, 1)[None], is_causal=True, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(x.shape[0], -1), lw["o"])
            x = x + mlp(rms(x, lw["ln2"]), lw)
        return UndCache(ks, vs)

    @torch.no_grad()
    def gen_pass(self, tokens: torch.Tensor, gen_pos: torch.Tensor, cache: UndCache,
                 keep=None) -> torch.Tensor:
        """tokens [G, 2048] -> final normed gen hidden [G, 2048]."""
        a = ARCH
        x = tokens.to(self.dtype)
        cos, sin = rope_tables(gen_pos)
        for i, lw in enumerate(self.gen):
            y = rms(x, lw["ln1"])
            q = rope(rms(self.heads(F.linear(y, lw["q"]), a.heads), lw["qnorm"]), cos, sin)
            k = rope(rms(self.heads(F.linear(y, lw["k"]), a.kv_heads), lw["knorm"]), cos, sin)
            v = self.heads(F.linear(y, lw["v"]), a.kv_heads)
            kk = torch.cat([cache.k[i], k], dim=0).transpose(0, 1)[None]
            vv = torch.cat([cache.v[i], v], dim=0).transpose(0, 1)[None]
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk, vv, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(x.shape[0], -1), lw["o"])
            x = x + mlp(rms(x, lw["ln2"]), lw)
            if keep is not None:
                keep(i, x)
        return rms(x, self.norm_gen)

    def velocity_fn(self, branches: dict[str, Branch]):
        caches = {name: self.prefill(br) for name, br in branches.items()}

        def velocity(name, step, t, latents, actions):
            br = branches[name]
            hidden = self.gen_pass(self.io.tokens(latents, actions, t), br.positions[:, br.und_len:], caches[name])
            return self.io.outputs(hidden.float())

        return velocity, caches
