"""The denoising loop on the host in fp32: condition masks, CFG and UniPC (diffusers' scheduler, flow prediction,
bh2, order 2, flow shift 5, the native flow sigma grid), one scheduler per modality.

`velocity(name, step, timestep, latents, actions)` is the model: for branch `name` ("cond" or "uncond") it returns
the vision velocity [1, C, T, H, W] and the action velocity [R, 64], both fp32. The reference and the device path
plug their own model in and share everything else, so the loop is identical by construction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from tt_cosmos3_policy.arch import DROID
from tt_cosmos3_policy.host.request import PolicyRequest

SCHEDULER_CONFIG = {
    "num_train_timesteps": 1000, "beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear",
    "trained_betas": None, "solver_order": 2, "prediction_type": "flow_prediction", "thresholding": False,
    "dynamic_thresholding_ratio": 0.995, "sample_max_value": 1.0, "predict_x0": True, "solver_type": "bh2",
    "lower_order_final": True, "disable_corrector": [], "solver_p": None, "use_karras_sigmas": False,
    "use_exponential_sigmas": False, "use_beta_sigmas": False, "use_flow_sigmas": True, "flow_shift": 5.0,
    "timestep_spacing": "linspace", "steps_offset": 0, "final_sigmas_type": "zero",
    "rescale_betas_zero_snr": False, "use_dynamic_shifting": False, "time_shift_type": "exponential",
}

Velocity = Callable[[str, int, float, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def make_scheduler(steps: int = DROID.steps):
    from diffusers import UniPCMultistepScheduler

    s = UniPCMultistepScheduler(**SCHEDULER_CONFIG)
    n = s.config.num_train_timesteps
    s.set_timesteps(steps, sigmas=np.linspace(1.0 - 1.0 / n, 0.0, steps + 1)[:-1])
    return s


@dataclass
class Rollout:
    actions: torch.Tensor  # [32, 8] joint positions and gripper, DROID convention
    action_latents: torch.Tensor  # [R, 64] final denoised action rows, model convention
    latents: torch.Tensor  # [1, C, T, H, W] final video latents (frame 0 = the conditioning frame)
    timesteps: list[float]
    taps: dict = field(default_factory=dict)


def vision_mask(latents: torch.Tensor) -> torch.Tensor:
    m = torch.zeros(latents.shape[2], 1, 1)
    m[0] = 1.0
    return m


def action_mask() -> torch.Tensor:
    m = torch.zeros(DROID.rows, 1)
    m[0] = 1.0
    return m


def denoise(req: PolicyRequest, x0_frame: torch.Tensor, velocity: Velocity, *, steps: int = DROID.steps,
            guidance: float = DROID.guidance, tap: Callable[[str, torch.Tensor], None] | None = None) -> Rollout:
    """x0_frame: [1, C, 1, H, W] normalized latent of the conditioning frame."""
    raw = DROID.raw_action_dim
    x0 = torch.zeros_like(req.noise_vision)
    x0[:, :, :1] = x0_frame.float()
    mv, ma = vision_mask(x0), action_mask()
    latents = mv * x0 + (1.0 - mv) * req.noise_vision
    actions = ma * req.x0_action + (1.0 - ma) * req.noise_action
    actions[:, raw:] = 0
    sched_v = make_scheduler(steps)
    sched_a = copy.deepcopy(sched_v)
    timesteps = [float(t) for t in sched_v.timesteps]
    for i, t in enumerate(sched_v.timesteps):
        tv = float(t)
        vc_v, vc_a = velocity("cond", i, tv, latents, actions)
        vu_v, vu_a = velocity("uncond", i, tv, latents, actions)
        vc_v, vu_v = vc_v.float() * (1.0 - mv), vu_v.float() * (1.0 - mv)
        vc_a, vu_a = vc_a.float() * (1.0 - ma), vu_a.float() * (1.0 - ma)
        vc_a[:, raw:] = 0
        vu_a[:, raw:] = 0
        if tap is not None and i == 0:
            tap("velocity_cond_vision", vc_v)
            tap("velocity_cond_action", vc_a)
        v_v = vu_v + guidance * (vc_v - vu_v)
        v_a = vu_a + guidance * (vc_a - vu_a)
        latents = sched_v.step(v_v.unsqueeze(0), t, latents.unsqueeze(0), return_dict=False)[0].squeeze(0)
        actions = sched_a.step(v_a.unsqueeze(0), t, actions.unsqueeze(0), return_dict=False)[0].squeeze(0)
        actions[:, raw:] = 0
    return Rollout(actions=to_droid(actions), action_latents=actions, latents=latents, timesteps=timesteps)


def to_droid(action_rows: torch.Tensor) -> torch.Tensor:
    """[R, 64] -> [32, 8]: drop the state row and the padding channels, flip the gripper back (1 - g)."""
    out = action_rows[1:, : DROID.raw_action_dim].clone().float()
    out[:, -1] = 1.0 - out[:, -1]
    return out
