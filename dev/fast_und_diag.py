"""Where the fast profile's und keys/values lose accuracy (a diagnostic, not a gate): the und prefill of the first
gate sample in `fast`, then again with each fast knob set back to its accurate value (matmul fidelity, rope in fp32,
the exact exponential), against the fp32 reference's und taps.

    flock ~/.p150.lock python dev/fast_und_diag.py --samples $D/samples --refs $D/refs --cache $D/ttnn_cache/fast
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import ttnn
    from transformers import AutoTokenizer

    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy._vendor.tt_med_common.metrics import pcc
    from tt_cosmos3_policy.api import snapshot
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.host.embed import Weights
    from tt_cosmos3_policy.tt.model import TtCosmos3
    from tt_cosmos3_policy.tt.profiles import kernel

    name = samples.names(a.samples, "gate")[0]
    ref = torch.load(a.refs / "fp32" / f"{name}.pt", weights_only=False)["taps"]
    snap = snapshot()
    obs, _ = samples.load(a.samples, name)
    req = rq.prepare(obs, AutoTokenizer.from_pretrained(snap / "text_tokenizer"), seed=0)
    out = {"sample": name, "note": "diagnostic; the gated fast profile is unchanged"}
    with open_p150() as dev:
        m = TtCosmos3(dev, Weights(snap), "fast", cache_dir=a.cache)
        grid = dev.compute_with_storage_grid_size()
        base = {"mm": m.mm, "sdpa": m.sdpa, "sdpa_k": m.sdpa_k, "rot": m.rot, "rope_dtype": m.rope_dtype}
        exact = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=128, k_chunk_size=128,
                                       exp_approx_mode=False)
        variants = {"fast": {}, "fast+hifi4_matmul": {"mm": kernel("HiFi4")},
                    "fast+fp32_rope": {"rot": None, "rope_dtype": ttnn.float32},
                    "fast+exact_exp_hifi4_sdpa": {"sdpa": exact, "sdpa_k": kernel("HiFi4")},
                    "fast+all_accurate_knobs": {"mm": kernel("HiFi4"), "rot": None, "rope_dtype": ttnn.float32,
                                                "sdpa": exact, "sdpa_k": kernel("HiFi4")}}
        for label, knobs in variants.items():
            for k, v in {**base, **knobs}.items():
                setattr(m, k, v)
            st = m.prefill(req.cond)
            L = req.cond.und_len
            row = {}
            for i in (0, 13, 27):
                k = ttnn.to_torch(st.k[i]).float()[0, :, :L].transpose(0, 1)
                v = ttnn.to_torch(st.v[i]).float()[0, :, :L].transpose(0, 1)
                row[f"und_kv_l{i}_pcc"] = pcc(ref[f"und_kv_l{i}"], torch.cat([k, v], dim=1))
            out[label] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
