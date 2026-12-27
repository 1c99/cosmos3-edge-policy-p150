"""Precision profiles, one table. The device code reads every precision knob from here.

  accurate  bf16 weights (the checkpoint dtype), every matmul and SDPA at HiFi4 with fp32 accumulation and the
            exact exponential, fp32 residual stream, rope in fp32.
  fast      bf16 weights, every matmul at HiFi4 with fp32 accumulation; the und prefill's causal SDPA at HiFi4 with
            the exact exponential; the gen passes' SDPA at HiFi2 with the approximate exponential; rope in bf16
            (rotate_half as a matmul with a fixed +-1 matrix); fp32 residual stream.

`sdpa_fidelity` and `sdpa_exp_approx` set the gen passes' SDPA, `und_sdpa_*` the und prefill's. Until 2026-12-26
`fast` ran the und SDPA like the gen SDPA and every matmul at HiFi2: its v2 und K/V rows were 4.8-5.7x their bounds,
and the HiFi2 matmuls, which saved 132 ms per action chunk, dominated the gen-side error (diagnosis on already-seen
samples; the fresh check is docs/PREREG_FAST_FRESH_2026-12-26.md). Measured on one gen layer (dev/profile_pass.py):
the approximate exponential takes SDPA from 3.6 to 2.1 ms and bf16 rope saves about 1 ms per layer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    proj_weights: str
    mlp_weights: str
    matmul_fidelity: str
    sdpa_fidelity: str
    residual_fp32: bool
    rope_fp32: bool
    sdpa_exp_approx: bool
    und_sdpa_fidelity: str
    und_sdpa_exp_approx: bool


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", "bfloat16", "bfloat16", "HiFi4", "HiFi4", residual_fp32=True, rope_fp32=True,
                        sdpa_exp_approx=False, und_sdpa_fidelity="HiFi4", und_sdpa_exp_approx=False),
    "fast": Profile("fast", "bfloat16", "bfloat16", "HiFi4", "HiFi2", residual_fp32=True, rope_fp32=False,
                    sdpa_exp_approx=True, und_sdpa_fidelity="HiFi4", und_sdpa_exp_approx=False),
}


def kernel(fidelity: str):
    import ttnn

    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                                            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
