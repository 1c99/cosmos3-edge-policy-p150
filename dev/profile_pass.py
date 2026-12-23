"""Where one gen pass spends its time: the ops of one gen layer, each synchronised and timed (median of 5), on
random inputs of the real shapes. Not a gate; a guide for the speed work.

    flock ~/.p150.lock python dev/profile_pass.py --profile accurate --cache $D/ttnn_cache/accurate
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--q-chunk", type=int, default=128)
    ap.add_argument("--k-chunk", type=int, default=128)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import ttnn

    from tt_cosmos3_policy.api import snapshot
    from tt_cosmos3_policy.host.embed import Weights
    from tt_cosmos3_policy.tt import model as tm
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150

    w = Weights(snapshot())
    res = {}
    with open_p150() as dev:
        m = tm.TtCosmos3(dev, w, a.profile, layers=1, cache_dir=a.cache)
        grid = dev.compute_with_storage_grid_size()
        m.sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=a.q_chunk,
                                        k_chunk_size=a.k_chunk, exp_approx_mode=False)
        lw = m.gen[0]
        R_, U = tm.GEN_ROWS, 256
        R = R_
        x = m.upload(torch.randn(1, 1, R, 2048), m.res_dtype)
        cos = m.upload(torch.rand(1, 1, R, 128), m.rope_dtype)
        sin = m.upload(torch.rand(1, 1, R, 128), m.rope_dtype)
        kc = m.upload(torch.randn(1, 8, U, 128))
        vc = m.upload(torch.randn(1, 8, U, 128))
        mask = m.upload(m.gen_mask(150, U))

        def timed(name, fn, n=5):
            out = fn()
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                out = fn()
                ttnn.synchronize_device(dev)
                ts.append(1e3 * (time.perf_counter() - t0))
            res[name] = round(statistics.median(ts), 3)
            return out

        R = torch.zeros(128, 128)
        R[torch.arange(64) + 64, torch.arange(64)] = -1.0
        R[torch.arange(64), torch.arange(64) + 64] = 1.0
        rot = m.upload(R[None, None])
        cos_b = m.upload(torch.rand(1, 1, tm.GEN_ROWS, 128))
        sin_b = m.upload(torch.rand(1, 1, tm.GEN_ROWS, 128))

        def rope_mm(t, c, s_):
            r = ttnn.matmul(t, rot, compute_kernel_config=m.mm)
            return ttnn.add(ttnn.mul(t, c), ttnn.mul(r, s_))

        y = timed("norm_in", lambda: m._norm(x, lw["ln1"]))
        qkv = timed("qkv_linear", lambda: ttnn.linear(y, lw["qkv"], compute_kernel_config=m.mm, dtype=ttnn.bfloat16))
        q, k, v = timed("create_heads", lambda: ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=16, num_kv_heads=8, transpose_k_heads=False))
        qn = timed("q_norm", lambda: m._norm(q, lw["qnorm"]))
        qr = timed("q_rope", lambda: m._rope(qn, cos, sin))
        timed("alt_q_rope_bf16_mm", lambda: rope_mm(qn, cos_b, sin_b))
        timed("alt_q_rope_bf16_slice", lambda: ttnn.add(ttnn.mul(qn, cos_b), ttnn.mul(ttnn.concat(
            [ttnn.neg(ttnn.slice(qn, [0, 0, 0, 64], [1, 16, R_, 128])), ttnn.slice(qn, [0, 0, 0, 0], [1, 16, R_, 64])],
            dim=-1), sin_b)))
        kr = timed("k_norm_rope", lambda: m._rope(m._norm(k, lw["knorm"]), cos, sin))
        kk = timed("k_concat", lambda: ttnn.concat([kc, kr], dim=2))
        vv = timed("v_concat", lambda: ttnn.concat([vc, v], dim=2))
        o = timed("sdpa", lambda: ttnn.transformer.scaled_dot_product_attention(
            qr, kk, vv, is_causal=False, attn_mask=mask, scale=m.scale, program_config=m.sdpa,
            compute_kernel_config=m.sdpa_k))
        from tt_cosmos3_policy.tt.profiles import kernel
        for fid in ("HiFi2", "LoFi"):
            timed(f"alt_sdpa_{fid}", lambda: ttnn.transformer.scaled_dot_product_attention(
                qr, kk, vv, is_causal=False, attn_mask=mask, scale=m.scale, program_config=m.sdpa,
                compute_kernel_config=kernel(fid)))
        timed("alt_sdpa_nomask", lambda: ttnn.transformer.scaled_dot_product_attention(
            qr, kk, vv, is_causal=False, scale=m.scale, program_config=m.sdpa, compute_kernel_config=m.sdpa_k))
        approx = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=a.q_chunk,
                                        k_chunk_size=a.k_chunk, exp_approx_mode=True)
        timed("alt_sdpa_approx_hifi2", lambda: ttnn.transformer.scaled_dot_product_attention(
            qr, kk, vv, is_causal=False, attn_mask=mask, scale=m.scale, program_config=approx,
            compute_kernel_config=kernel("HiFi2")))
        for qc, kc_ in ((64, 128), (128, 512), (256, 128), (64, 256)):
            cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc_,
                                         exp_approx_mode=False)
            timed(f"alt_sdpa_q{qc}_k{kc_}", lambda: ttnn.transformer.scaled_dot_product_attention(
                qr, kk, vv, is_causal=False, attn_mask=mask, scale=m.scale, program_config=cfg,
                compute_kernel_config=m.sdpa_k))
        kk16 = ttnn.repeat_interleave(kk, 2, dim=1)
        vv16 = ttnn.repeat_interleave(vv, 2, dim=1)
        timed("alt_sdpa_mha_mask", lambda: ttnn.transformer.scaled_dot_product_attention(
            qr, kk16, vv16, is_causal=False, attn_mask=mask, scale=m.scale, program_config=m.sdpa,
            compute_kernel_config=m.sdpa_k))
        o2 = timed("concat_heads", lambda: ttnn.experimental.nlp_concat_heads(o))
        ol = timed("o_linear", lambda: ttnn.linear(o2, lw["o"], compute_kernel_config=m.mm))
        x2 = timed("residual_add", lambda: m._residual(x, ol))
        hn = timed("norm_post", lambda: m._norm(x2, lw["ln2"]))
        h = timed("mlp_up_relu", lambda: ttnn.linear(hn, lw["up"], compute_kernel_config=m.mm, activation="relu"))
        h2 = timed("square", lambda: ttnn.mul(h, h))
        timed("mlp_down", lambda: ttnn.linear(h2, lw["down"], compute_kernel_config=m.mm))
        timed("alt_mlp_up_hifi2", lambda: ttnn.linear(hn, lw["up"], compute_kernel_config=kernel("HiFi2"),
                                                       activation="relu"))
        timed("alt_mlp_down_hifi2", lambda: ttnn.linear(h2, lw["down"], compute_kernel_config=kernel("HiFi2")))
        res["layer_sum"] = round(sum(v for k, v in res.items() if not k.startswith("alt_")), 3)
        res["x28"] = round(28 * res["layer_sum"], 1)
    res.update({"profile": a.profile, "q_chunk": a.q_chunk, "k_chunk": a.k_chunk})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
