"""Device bring-up and stage check against the torch twin (not a v2 gate): und K/V caches, the gen hidden after
each layer and the first-step velocities of one request, for the first `--layers` layers of both towers.

    flock ~/.p150.lock python code/scripts/stage_device.py --samples $D/samples --layers 2 --out stage.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cosmos3_policy.arch import REPO_ID, REVISION  # noqa: E402
from tt_cosmos3_policy.host import request as rq  # noqa: E402
from tt_cosmos3_policy.host import samples  # noqa: E402
from tt_cosmos3_policy.host.embed import Weights  # noqa: E402
from tt_cosmos3_policy._vendor.tt_med_common.metrics import nrmse, pcc  # noqa: E402


def snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=[
        "transformer/*", "text_tokenizer/*"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.manual_seed(0)
    from transformers import AutoTokenizer

    snap = snapshot()
    tok = AutoTokenizer.from_pretrained(snap / "text_tokenizer")
    w = Weights(snap)
    name = samples.names(a.samples, "gate")[0]
    obs, _ = samples.load(a.samples, name)
    req = rq.prepare(obs, tok, seed=0)

    from tt_cosmos3_policy.reference.twin import Twin

    twin = Twin(w, layers=a.layers, stream=True)
    lat = req.noise_vision.clone()
    lat[:, :, :1] = torch.randn(1, 48, 1, 33, 40) * 0.8
    tokens = twin.io.tokens(lat, req.x0_action * 0 + req.noise_action * (torch.arange(33) > 0)[:, None], 999.0)
    ref_cache = twin.prefill(req.cond)
    ref_layers = {}
    ref_hidden = twin.gen_pass(tokens, req.cond.positions[:, req.cond.und_len:], ref_cache,
                               keep=lambda i, x: ref_layers.__setitem__(i, x.clone()))
    ref_v, ref_a = twin.io.outputs(ref_hidden)
    del twin

    import ttnn
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.tt.model import TtCosmos3

    report = {"sample": name, "layers": a.layers, "profile": a.profile}
    with open_p150() as mesh:
        t0 = time.perf_counter()
        model = TtCosmos3(mesh, w, a.profile, layers=a.layers, cache_dir=a.cache)
        report["load_s"] = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()
        st = model.prefill(req.cond)
        ttnn.synchronize_device(mesh)
        report["prefill_ms"] = round(1e3 * (time.perf_counter() - t0), 1)
        L = req.cond.und_len
        kv = {}
        for i in sorted({0, a.layers - 1}):
            k = ttnn.to_torch(st.k[i]).float()[0, :, :L].transpose(0, 1)
            v = ttnn.to_torch(st.v[i]).float()[0, :, :L].transpose(0, 1)
            kv[f"und_k_l{i}"] = {"pcc": pcc(ref_cache.k[i], k), "nrmse": nrmse(ref_cache.k[i], k)}
            kv[f"und_v_l{i}"] = {"pcc": pcc(ref_cache.v[i], v), "nrmse": nrmse(ref_cache.v[i], v)}
        report["und"] = kv
        dev_layers = {}
        x = model.tokens_in(tokens)
        t0 = time.perf_counter()
        y = model.gen_pass(x, st, keep=lambda i, t: dev_layers.__setitem__(i, model.ttnn.to_torch(t).float()))
        ttnn.synchronize_device(mesh)
        report["gen_pass_ms_with_taps"] = round(1e3 * (time.perf_counter() - t0), 1)
        g = tokens.shape[0]
        report["gen_layers"] = {i: {"pcc": pcc(ref_layers[i], dev_layers[i][0, 0, :g]),
                                    "nrmse": nrmse(ref_layers[i], dev_layers[i][0, 0, :g])}
                                for i in sorted(ref_layers)}
        hidden = model.hidden_out(y)
        dv, da = model_outputs(w, hidden)
        report["velocity_vision"] = {"pcc": pcc(ref_v, dv), "nrmse": nrmse(ref_v, dv)}
        report["velocity_action"] = {"pcc": pcc(ref_a[1:], da[1:]), "nrmse": nrmse(ref_a[1:], da[1:])}
        x = model.tokens_in(tokens)
        t0 = time.perf_counter()
        y = model.gen_pass(x, st)
        ttnn.synchronize_device(mesh)
        report["gen_pass_ms"] = round(1e3 * (time.perf_counter() - t0), 1)
    text = json.dumps(report, indent=1, default=float)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


def model_outputs(w, hidden):
    from tt_cosmos3_policy.host.embed import GenIO

    return GenIO(w).outputs(hidden)


if __name__ == "__main__":
    main()
