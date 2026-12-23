"""The plain-torch twin (split towers: und prefill once, gen pass per step) against diffusers' joint forward: the
twin's und keys/values and first-step cond velocities for a gate sample, compared with the taps the fp32 reference
(make_refs.py, diffusers 0.43.0) saved for the same request. fp32 on the CPU; the twin streams its layer weights, so
it needs about 4 GB of RAM.

    python dev/twin_check.py --samples $D/samples --refs $D/refs [--name droid_000001_0088]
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
    ap.add_argument("--name")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    from tt_cosmos3_policy._vendor.tt_med_common.metrics import nrmse, pcc
    from tt_cosmos3_policy.api import snapshot
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.host.embed import Weights
    from tt_cosmos3_policy.reference.twin import Twin

    name = a.name or samples.names(a.samples, "gate")[0]
    ref = torch.load(a.refs / "fp32" / f"{name}.pt", weights_only=False)
    snap = snapshot()
    obs, _ = samples.load(a.samples, name)
    req = rq.prepare(obs, AutoTokenizer.from_pretrained(snap / "text_tokenizer"), seed=ref["seed"])
    twin = Twin(Weights(snap), stream=True)
    cache = twin.prefill(req.cond)
    out = {"sample": name}
    for i in (0, 13, 27):
        kv = torch.cat([cache.k[i], cache.v[i]], dim=1)
        out[f"und_kv_l{i}"] = {"pcc": pcc(ref["taps"][f"und_kv_l{i}"], kv),
                               "maxabs": float((ref["taps"][f"und_kv_l{i}"] - kv).abs().max())}
    x0 = ref["taps"]["latent_frame0"]
    lat = req.noise_vision.clone()
    lat[:, :, :1] = x0
    acts = req.noise_action.clone()
    acts[0] = req.x0_action[0]
    acts[:, 8:] = 0
    t = ref["timesteps"][0]
    hidden = twin.gen_pass(twin.io.tokens(lat, acts, t), req.cond.positions[:, req.cond.und_len:], cache)
    v, va = twin.io.outputs(hidden)
    v = v * (torch.arange(9) > 0).float().view(1, 1, 9, 1, 1)
    va[:, 8:] = 0
    for key, mine in (("velocity_cond_vision", v), ("velocity_cond_action", va)):
        out[key] = {"pcc": pcc(ref["taps"][key], mine), "nrmse": nrmse(ref["taps"][key], mine),
                    "maxabs": float((ref["taps"][key] - mine).abs().max())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
