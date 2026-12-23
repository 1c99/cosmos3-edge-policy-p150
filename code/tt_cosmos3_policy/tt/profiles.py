"""Precision profiles, one table. The device code reads every precision knob from here.

  accurate  bf16 weights (the checkpoint dtype), every matmul and SDPA at HiFi4 with fp32 accumulation and the
            exact exponential, fp32 residual stream, rope in fp32.
  fast      bf16 weights, matmuls at HiFi2 with fp32 accumulation, SDPA at HiFi2 with the approximate exponential,
            rope in bf16 (rotate_half as a matmul with a fixed +-1 matrix); fp32 residual stream.

Measured on one gen layer (dev/profile_pass.py): bfloat8_b weights and HiFi2 save little on the matmuls (not
fidelity bound at 3,200 rows); the approximate exponential takes SDPA from 3.6 to 2.1 ms and bf16 rope saves about
1 ms per layer.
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


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", "bfloat16", "bfloat16", "HiFi4", "HiFi4", residual_fp32=True, rope_fp32=True,
                        sdpa_exp_approx=False),
    "fast": Profile("fast", "bfloat16", "bfloat16", "HiFi2", "HiFi2", residual_fp32=True, rope_fp32=False,
                    sdpa_exp_approx=True),
}


def kernel(fidelity: str):
    import ttnn

    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                                            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
