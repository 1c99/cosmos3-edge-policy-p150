"""The precision profiles and where the device code reads them (docs/PREREG_FAST_FRESH_2026-12-26.md section 2).

`accurate` must keep every value it had at 4c469fc, and its und SDPA must be configured like its gen SDPA (that is
what makes `accurate` bit-identical across the change). `fast` changes only in its matmul fidelity and its und SDPA.
"""

from types import SimpleNamespace

from tt_cosmos3_policy.tt.model import TtCosmos3
from tt_cosmos3_policy.tt.profiles import PROFILES

BEFORE = {  # 4c469fc, code/tt_cosmos3_policy/tt/profiles.py
    "accurate": dict(name="accurate", proj_weights="bfloat16", mlp_weights="bfloat16", matmul_fidelity="HiFi4",
                     sdpa_fidelity="HiFi4", residual_fp32=True, rope_fp32=True, sdpa_exp_approx=False),
    "fast": dict(name="fast", proj_weights="bfloat16", mlp_weights="bfloat16", matmul_fidelity="HiFi2",
                 sdpa_fidelity="HiFi2", residual_fp32=True, rope_fp32=False, sdpa_exp_approx=True),
}


def fields(p) -> dict:
    return {k: getattr(p, k) for k in BEFORE["accurate"]}


def test_accurate_is_unchanged():
    acc = PROFILES["accurate"]
    assert fields(acc) == BEFORE["accurate"]
    # Before the change the und prefill used the profile's one SDPA config; it must stay that config.
    assert (acc.und_sdpa_fidelity, acc.und_sdpa_exp_approx) == (acc.sdpa_fidelity, acc.sdpa_exp_approx)


def test_fast_changes_only_matmuls_and_und_sdpa():
    fast = PROFILES["fast"]
    changed = {k for k, v in fields(fast).items() if v != BEFORE["fast"][k]}
    assert changed == {"matmul_fidelity"}
    assert fast.matmul_fidelity == "HiFi4"
    assert (fast.und_sdpa_fidelity, fast.und_sdpa_exp_approx) == ("HiFi4", False)
    # What `fast` keeps: the gen passes' SDPA (HiFi2, approximate exponential) and bf16 rope.
    assert (fast.sdpa_fidelity, fast.sdpa_exp_approx, fast.rope_fp32) == ("HiFi2", True, False)


def test_only_two_profiles():
    assert set(PROFILES) == {"accurate", "fast"}


class FakeTtnn:
    """Records the SDPA calls; every other op passes its first argument through."""

    def __init__(self):
        self.calls = []
        self.transformer = SimpleNamespace(scaled_dot_product_attention=self._sdpa)
        self.experimental = SimpleNamespace(nlp_concat_heads=lambda o: o)

    def _sdpa(self, q, k, v, **kw):
        self.calls.append(kw)
        return q

    def __getattr__(self, name):
        return lambda x, *a, **kw: x


def fake_model(layers: int = 3):
    m = SimpleNamespace(ttnn=FakeTtnn(), n=layers, scale=1.0, mm="mm",
                        sdpa="gen_cfg", sdpa_k="gen_kernel", und_sdpa="und_cfg", und_sdpa_k="und_kernel")
    m.und = m.gen = [{"ln1": None, "knorm": None, "qnorm": None, "o": None}] * layers
    m._norm = lambda x, w: x
    m._rope = lambda x, cos, sin: x
    m._heads = lambda y, lw: ("q", "k", "v")
    m._residual = lambda x, y: x
    m._mlp = lambda x, lw: x
    return m


def test_und_prefill_uses_the_und_sdpa_config():
    m = fake_model()
    TtCosmos3.und_stack(m, "x", "cos", "sin")
    assert len(m.ttnn.calls) == m.n - 1  # the last layer only computes its K/V
    assert all(c["program_config"] == "und_cfg" and c["compute_kernel_config"] == "und_kernel" and c["is_causal"]
               for c in m.ttnn.calls)


def test_gen_pass_uses_the_gen_sdpa_config():
    m = fake_model()
    st = SimpleNamespace(k=["k"] * m.n, v=["v"] * m.n, cos=None, sin=None, mask="mask")
    m.norm_gen = None
    TtCosmos3.gen_pass(m, "x", st)
    assert len(m.ttnn.calls) == m.n
    assert all(c["program_config"] == "gen_cfg" and c["compute_kernel_config"] == "gen_kernel"
               and not c["is_causal"] for c in m.ttnn.calls)
