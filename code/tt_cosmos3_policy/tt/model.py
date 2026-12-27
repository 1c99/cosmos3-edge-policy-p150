"""The two Cosmos3 towers in TTNN on one p150. The math is reference/twin.py; the layout choices are below.

  und prefill  once per request and CFG branch: the text tokens (padded to a multiple of 128 at the end, which a
               causal tower ignores) run through the und tower; each layer keeps its keys as the gen stream sees
               them (k_norm_und_for_gen, then rope) and its values, [1, 8, U, 128].
  gen pass     once per step and branch: 3,093 gen tokens padded to 3,200 rows. Per layer: RMSNorm, fused q/k/v
               linear, per-head RMSNorm on q and k, rope, SDPA over [und ; gen] keys with an additive mask that
               hides the und and gen padding, output projection, the relu^2 MLP. The residual stream is fp32.
  rope         rotate_half is exact either way: with `rope_fp32` it is a slice, a negate and a concat in fp32 (fp32
               cos/sin tables, cast to bf16 for SDPA); otherwise a bf16 matmul with a fixed +-1 matrix.
  host side    input projections, timestep embedding and output heads stay on the host in fp32 (host/embed.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from tt_cosmos3_policy.arch import ARCH, DROID
from tt_cosmos3_policy.host.embed import Weights, rope_tables
from tt_cosmos3_policy.host.request import Branch
from tt_cosmos3_policy.reference.twin import GEN, UND
from tt_cosmos3_policy.tt.profiles import PROFILES, kernel

GEN_ROWS = 3200
UND_ALIGN = 128
NEG = -1e9
CHUNK = 128


def und_rows(n: int) -> int:
    return -(-n // UND_ALIGN) * UND_ALIGN


def gen_tokens() -> int:
    return DROID.vision_tokens + DROID.rows


@dataclass
class BranchState:
    """Per request and CFG branch: the und cache, the gen rope tables and the gen attention mask, on device."""
    und_len: int
    rows: int
    k: list
    v: list
    cos: object
    sin: object
    mask: object


class TtCosmos3:
    def __init__(self, mesh, w: Weights, profile: str = "accurate", layers: int = ARCH.layers,
                 cache_dir: Path | None = None):
        import ttnn

        self.ttnn, self.mesh, self.n = ttnn, mesh, layers
        self.p = PROFILES[profile]
        self.mm = kernel(self.p.matmul_fidelity)
        self.sdpa_k = kernel(self.p.sdpa_fidelity)
        self.und_sdpa_k = kernel(self.p.und_sdpa_fidelity)
        self.norm_k = kernel("HiFi4")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.res_dtype = ttnn.float32 if self.p.residual_fp32 else ttnn.bfloat16
        self.rope_dtype = ttnn.float32 if self.p.rope_fp32 else ttnn.bfloat16
        proj = getattr(ttnn, self.p.proj_weights)
        mlpw = getattr(ttnn, self.p.mlp_weights)
        self.und = [self._layer(w, i, UND, f"und{i}", ttnn.bfloat16, ttnn.bfloat16) for i in range(layers)]
        self.gen = [self._layer(w, i, GEN, f"gen{i}", proj, mlpw) for i in range(layers)]
        self.norm_gen = self._vec(w.raw("norm_moe_gen.weight"), "norm_moe_gen")
        self.embed = w.raw("embed_tokens.weight")
        grid = mesh.compute_with_storage_grid_size()
        self.sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=CHUNK,
                                           k_chunk_size=CHUNK, exp_approx_mode=self.p.sdpa_exp_approx)
        self.und_sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=CHUNK,
                                               k_chunk_size=CHUNK, exp_approx_mode=self.p.und_sdpa_exp_approx)
        self.scale = ARCH.head_dim ** -0.5
        h = ARCH.head_dim // 2
        rot = torch.zeros(ARCH.head_dim, ARCH.head_dim)
        rot[torch.arange(h) + h, torch.arange(h)] = -1.0
        rot[torch.arange(h), torch.arange(h) + h] = 1.0
        self.rot = None if self.p.rope_fp32 else self.upload(rot[None, None])

    # ------------------------------------------------------------------ weights
    def _cache(self, name: str, dtype) -> str | None:
        if self.cache_dir is None:
            return None
        return str(self.cache_dir / f"{name}_{dtype}")

    def _mat(self, t: torch.Tensor, name: str, dtype):
        ttnn = self.ttnn
        return ttnn.as_tensor(t.contiguous().reshape(1, 1, *t.shape).to(torch.bfloat16), dtype=dtype,
                              layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              cache_file_name=self._cache(name, dtype))

    def _vec(self, t: torch.Tensor, name: str):
        ttnn = self.ttnn
        return ttnn.as_tensor(t.reshape(1, 1, 1, -1).to(torch.bfloat16), dtype=ttnn.bfloat16,
                              layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              cache_file_name=self._cache(name, ttnn.bfloat16))

    def _layer(self, w: Weights, i: int, table: dict, tag: str, proj, mlpw) -> dict:
        def get(key):
            return w.raw(f"layers.{i}.{table[key]}.weight")

        out = {
            "qkv": self._mat(torch.cat([get("q"), get("k"), get("v")], 0).T, f"{tag}_qkv", proj),
            "o": self._mat(get("o").T, f"{tag}_o", proj),
            "up": self._mat(get("up").T, f"{tag}_up", mlpw),
            "down": self._mat(get("down").T, f"{tag}_down", mlpw),
            "ln1": self._vec(get("ln1"), f"{tag}_ln1"),
            "ln2": self._vec(get("ln2"), f"{tag}_ln2"),
            "knorm": self._vec(get("knorm"), f"{tag}_knorm"),
        }
        if "qnorm" in table:
            out["qnorm"] = self._vec(get("qnorm"), f"{tag}_qnorm")
        return out

    # ------------------------------------------------------------------ host -> device
    def upload(self, t: torch.Tensor, dtype=None):
        ttnn = self.ttnn
        dtype = dtype or ttnn.bfloat16
        host = t.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh)

    def rope_inputs(self, positions: torch.Tensor, rows: int):
        cos, sin = rope_tables(positions)
        pad = (0, 0, 0, rows - cos.shape[0])
        cos, sin = torch.nn.functional.pad(cos, pad), torch.nn.functional.pad(sin, pad)
        return self.upload(cos[None, None], self.rope_dtype), self.upload(sin[None, None], self.rope_dtype)

    def gen_mask(self, und_len: int, und_rows_: int) -> torch.Tensor:
        g = gen_tokens()
        keys = torch.zeros(und_rows_ + GEN_ROWS)
        keys[und_len:und_rows_] = NEG
        keys[und_rows_ + g:] = NEG
        return keys[None, None, None, :].expand(1, 1, GEN_ROWS, -1).contiguous()

    # ------------------------------------------------------------------ building blocks
    def _norm(self, x, weight):
        ttnn = self.ttnn
        if x.dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        return ttnn.rms_norm(x, epsilon=ARCH.eps, weight=weight, compute_kernel_config=self.norm_k)

    def _rope(self, x, cos, sin):
        ttnn = self.ttnn
        if self.rot is not None:
            r = ttnn.matmul(x, self.rot, compute_kernel_config=self.norm_k)
            return ttnn.add(ttnn.mul(x, cos), ttnn.mul(r, sin))
        if x.dtype != self.rope_dtype:
            x = ttnn.typecast(x, self.rope_dtype)
        h, s, d = x.shape[1], x.shape[2], x.shape[3]
        x1 = ttnn.slice(x, [0, 0, 0, 0], [1, h, s, d // 2])
        x2 = ttnn.slice(x, [0, 0, 0, d // 2], [1, h, s, d])
        rot = ttnn.concat([ttnn.neg(x2), x1], dim=-1)
        out = ttnn.add(ttnn.mul(x, cos), ttnn.mul(rot, sin))
        return ttnn.typecast(out, ttnn.bfloat16) if out.dtype != ttnn.bfloat16 else out

    def _heads(self, y, lw):
        ttnn = self.ttnn
        qkv = ttnn.linear(y, lw["qkv"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=ARCH.heads, num_kv_heads=ARCH.kv_heads,
                                                         transpose_k_heads=False)
        ttnn.deallocate(qkv)
        return q, k, v

    def _residual(self, x, y):
        ttnn = self.ttnn
        if y.dtype != x.dtype:
            y = ttnn.typecast(y, x.dtype)
        return ttnn.add(x, y)

    def _mlp(self, x, lw):
        ttnn = self.ttnn
        h = ttnn.linear(self._norm(x, lw["ln2"]), lw["up"], compute_kernel_config=self.mm, activation="relu")
        h2 = ttnn.mul(h, h)
        ttnn.deallocate(h)
        out = ttnn.linear(h2, lw["down"], compute_kernel_config=self.mm)
        ttnn.deallocate(h2)
        return out

    # ------------------------------------------------------------------ und prefill
    def und_stack(self, x, cos, sin) -> tuple[list, list]:
        """x: device [1, 1, U, 2048] prompt embeddings (res dtype) -> per layer the gen-facing und keys and the
        und values, [1, 8, U, 128] bf16."""
        ttnn = self.ttnn
        ks, vs = [], []
        for i, lw in enumerate(self.und):
            q, k, v = self._heads(self._norm(x, lw["ln1"]), lw)
            ks.append(self._rope(self._norm(k, lw["knorm"]), cos, sin))
            vs.append(v)
            if i == self.n - 1:
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                break
            q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale,
                                                              program_config=self.und_sdpa,
                                                              compute_kernel_config=self.und_sdpa_k)
            o = ttnn.experimental.nlp_concat_heads(o)
            x = self._residual(x, ttnn.linear(o, lw["o"], compute_kernel_config=self.mm))
            x = self._residual(x, self._mlp(x, lw))
        return ks, vs

    def prefill(self, br: Branch, rows: int | None = None) -> BranchState:
        L = br.und_len
        U = rows or und_rows(L)
        emb = torch.nn.functional.pad(self.embed[torch.tensor(br.ids)].float(), (0, 0, 0, U - L))
        x = self.upload(emb[None, None], self.res_dtype)
        cos, sin = self.rope_inputs(br.positions[:, :L], U)
        ks, vs = self.und_stack(x, cos, sin)
        g = gen_tokens()
        gpos = torch.nn.functional.pad(br.positions[:, L:], (0, GEN_ROWS - g))
        gcos, gsin = self.rope_inputs(gpos, GEN_ROWS)
        mask = self.upload(self.gen_mask(L, U))
        return BranchState(L, U, ks, vs, gcos, gsin, mask)

    # ------------------------------------------------------------------ gen pass
    def gen_pass(self, x, st: BranchState, keep=None):
        """x: device [1, 1, 3200, 2048] gen tokens (res dtype) -> final normed hidden, bf16."""
        ttnn = self.ttnn
        for i, lw in enumerate(self.gen):
            q, k, v = self._heads(self._norm(x, lw["ln1"]), lw)
            q = self._rope(self._norm(q, lw["qnorm"]), st.cos, st.sin)
            k = self._rope(self._norm(k, lw["knorm"]), st.cos, st.sin)
            kk = ttnn.concat([st.k[i], k], dim=2)
            vv = ttnn.concat([st.v[i], v], dim=2)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            o = ttnn.transformer.scaled_dot_product_attention(q, kk, vv, is_causal=False, attn_mask=st.mask,
                                                              scale=self.scale, program_config=self.sdpa,
                                                              compute_kernel_config=self.sdpa_k)
            ttnn.deallocate(q)
            ttnn.deallocate(kk)
            ttnn.deallocate(vv)
            o2 = ttnn.experimental.nlp_concat_heads(o)
            ttnn.deallocate(o)
            x = self._residual(x, ttnn.linear(o2, lw["o"], compute_kernel_config=self.mm))
            ttnn.deallocate(o2)
            x = self._residual(x, self._mlp(x, lw))
            if keep is not None:
                keep(i, x)
        return self._norm(x, self.norm_gen)

    def tokens_in(self, tokens: torch.Tensor):
        pad = torch.nn.functional.pad(tokens.float(), (0, 0, 0, GEN_ROWS - tokens.shape[0]))
        return self.upload(pad[None, None], self.res_dtype)

    def hidden_out(self, y) -> torch.Tensor:
        return self.ttnn.to_torch(y).float()[0, 0, : gen_tokens()]
