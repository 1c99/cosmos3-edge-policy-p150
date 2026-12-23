"""tt_dit's Wan2.2 single-frame VAE encoder (models/tt_dit/models/vae/vae_wan_2d.py, tt-metal 18b718f8) on the
p150 against the host fp32 encode: PCC and NRMSE of the normalized latent, and the time of each. Not a gate.

    flock ~/.p150.lock python dev/vae_device_check.py --samples $D/samples
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--dump-after", type=int, default=240)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import faulthandler

    faulthandler.dump_traceback_later(a.dump_after, repeat=True)
    import ttnn
    from models.tt_dit.models.vae.vae_wan_2d import WanVaeEncoder2DAdapter
    from models.tt_dit.parallel.config import VaeHWParallelConfig
    from models.tt_dit.parallel.manager import CCLManager

    from tt_cosmos3_policy.api import HostVae, snapshot
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy._vendor.tt_med_common.metrics import nrmse, pcc

    snap = snapshot()
    host = HostVae(snap)
    names = samples.names(a.samples)[:3]
    px = {n: rq.canvas_pixels(samples.load(a.samples, n)[0].image) for n in names}
    ref = {n: host.encode(px[n]) for n in names}
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=50 << 20,
                                 dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.WORKER))
    out = {}
    try:
        ccl = CCLManager(mesh, topology=ttnn.Topology.Linear)
        par = VaeHWParallelConfig.from_axes(mesh, h_axis=0, w_axis=1)
        print("building encoder", flush=True)
        t0 = time.perf_counter()
        enc = WanVaeEncoder2DAdapter(checkpoint_name=str(snap), parallel_config=par, ccl_manager=ccl,
                                     use_torch=False)
        out["load_s"] = round(time.perf_counter() - t0, 1)
        print("loaded", out["load_s"], flush=True)
        lh, lw = 33, 40
        for traced in (False, True):
            for n in names:
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    z = enc.encode(px[n][:, :, 0], traced=traced)
                    ts.append(1e3 * (time.perf_counter() - t0))
                z = z.permute(0, 3, 1, 2)[:, :, None, :lh, :lw].float()
                out[f"{n}_{'traced' if traced else 'eager'}"] = {
                    "pcc": pcc(ref[n], z), "nrmse": nrmse(ref[n], z), "ms_median": round(statistics.median(ts), 1)}
    finally:
        ttnn.close_mesh_device(mesh)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
