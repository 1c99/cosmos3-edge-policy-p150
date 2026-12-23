"""Run the gate and held-out samples on the p150 and save each output with its stage taps (docs/GATES_PREREG.md).

    flock ~/.p150.lock python code/scripts/e2e_device.py --samples $D/samples --out $D/device --profile accurate
    ... --mode traced --splits gate --check-eager $D/device/accurate/eager     # trace == eager on the gate split
    ... --controls --splits gate                                               # the four negative controls

Outputs: <out>/<profile>/<mode>/<sample>.pt and <out>/<profile>/controls/<control>/<sample>.pt (actions + taps).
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

from tt_cosmos3_policy.arch import ARCH, DROID  # noqa: E402
from tt_cosmos3_policy.host import request as rq  # noqa: E402
from tt_cosmos3_policy.host import samples  # noqa: E402
from tt_cosmos3_policy.host.embed import GenIO  # noqa: E402

SEED = 0


def control_io(policy, name: str) -> GenIO | None:
    if name == "control_domain_7":
        return GenIO(policy.weights, domain=7)
    if name == "control_head_permuted":
        io = GenIO(policy.weights)
        w, b = io.act_out
        n = DROID.raw_action_dim
        perm = torch.roll(torch.arange(n), 1)
        w, b = w.clone(), b.clone()
        w[:, :n], b[:n] = w[:, perm], b[perm]
        io.act_out = (w, b)
        return io
    return None


def control_request(policy, name: str, names: list[str], idx: int, a) -> rq.PolicyRequest:
    obs, _ = samples.load(a.samples, names[idx])
    if name == "control_prompt_swap":
        other, _ = samples.load(a.samples, names[(idx + 1) % len(names)])
        obs = rq.Observation(obs.image, obs.joint_position, obs.gripper_position, other.prompt)
    req = policy.prepare(obs, SEED)
    if name == "control_state_zero":
        req.x0_action[0] = 0.0
    return req


def run_one(policy, req, io=None) -> dict:
    t0 = time.perf_counter()
    x0 = policy.vae.encode(req.pixels)
    t_vae = 1e3 * (time.perf_counter() - t0)
    roll = policy.run(req, x0, taps=True, io=io)
    taps = {k: v for k, v in roll.taps.items() if k != "timing_ms"}
    taps["latent_frame0"] = x0
    return {"actions": roll.actions, "action_latents": roll.action_latents, "taps": taps,
            "timing_ms": {"vae_encode": t_vae, **roll.taps.get("timing_ms", {})}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--mode", choices=("eager", "traced"), default="eager")
    ap.add_argument("--splits", nargs="*", default=["gate", "heldout"])
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--check-eager", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

    log = {"profile": a.profile, "mode": a.mode, "seed": SEED, "layers": ARCH.layers, "runs": []}
    with open_p150(trace_region_size=TRACE_REGION if a.mode == "traced" else 0) as dev:
        t0 = time.perf_counter()
        policy = Cosmos3Policy.from_pretrained("tt", a.profile, traced=a.mode == "traced", device=dev,
                                               cache_dir=a.cache)
        log["load_s"] = time.perf_counter() - t0
        try:
            for split in a.splits:
                names = samples.names(a.samples, split)
                jobs = []
                if a.controls:
                    for c in ("control_domain_7", "control_state_zero", "control_prompt_swap",
                              "control_head_permuted"):
                        jobs += [(c, i) for i in range(len(names))]
                else:
                    jobs = [(None, i) for i in range(len(names))]
                for control, i in jobs:
                    name = names[i]
                    if control:
                        req = control_request(policy, control, names, i, a)
                        dest = a.out / a.profile / "controls" / control / f"{name}.pt"
                    else:
                        obs, _ = samples.load(a.samples, name)
                        req = policy.prepare(obs, SEED)
                        dest = a.out / a.profile / a.mode / f"{name}.pt"
                    out = run_one(policy, req, control_io(policy, control) if control else None)
                    out.update({"sample": name, "split": split, "control": control, "profile": a.profile,
                                "mode": a.mode})
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(out, dest)
                    rec = {"sample": name, "split": split, "control": control,
                           "timing_ms": {k: round(v, 1) for k, v in out["timing_ms"].items()}}
                    if a.check_eager and not control:
                        ref = torch.load(a.check_eager / f"{name}.pt", weights_only=False)
                        rec["equal_to_eager"] = bool(torch.equal(ref["actions"], out["actions"]))
                    log["runs"].append(rec)
                    print(json.dumps(rec), flush=True)
        finally:
            policy.close()
    tag = "controls" if a.controls else a.mode
    (a.out / a.profile / f"log_{tag}_{'_'.join(a.splits)}.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
