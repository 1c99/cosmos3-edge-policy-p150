"""The host half of one DROID policy request, shared by the fp32 reference and the device path.

It reproduces the request transform of NVIDIA's cosmos-framework DROID policy server for this checkpoint: the view
composition, the 480-tier canvas with reflection padding, the JSON prompt (`--format-prompt-as-json True`), the
state row, the sequence plan of a `wam` request with one state row (action row 0 clean, aligned with video frame 0)
and the unified 3D mRoPE positions. The model sequence and the denoising loop follow diffusers 0.43.0
(`Cosmos3OmniPipeline`), the Apache-2.0 port of the same model.

Shapes (C = 48 latent channels, T = 9 latent frames, H x W = 33 x 40 latent grid, R = 33 action rows):
  pixels          [1, 3, 1, 544, 736] fp32 in [-1, 1]   frame 0 on the padded canvas
  x0_action       [R, 64] fp32                          row 0 = state, rows 1.. zero
  noise_vision    [1, C, T, H, W] fp32
  noise_action    [R, 64] fp32
  Branch.positions [3, und_len + T*17*20 + R] fp32      text, then vision, then action
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from tt_cosmos3_policy.arch import ARCH, CONCAT_VIEW_DESCRIPTION, DROID, VIEWPOINT_CONCAT


@dataclass(frozen=True)
class Observation:
    """One DROID observation: the 640x540 composite (wrist on top, the two exterior views below), the 7 joint
    positions, the gripper position in DROID's convention (0 open, 1 closed) and the task prompt."""
    image: np.ndarray
    joint_position: tuple[float, ...]
    gripper_position: float
    prompt: str

    def __post_init__(self):
        if self.image.dtype != np.uint8 or self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(f"image must be uint8 [H, W, 3], got {self.image.dtype} {self.image.shape}")
        if len(self.joint_position) != 7:
            raise ValueError(f"joint_position needs 7 values, got {len(self.joint_position)}")
        if not all(math.isfinite(v) for v in (*self.joint_position, self.gripper_position)):
            raise ValueError("joint_position and gripper_position must be finite")
        if not self.prompt or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")


def resize_uint8(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a uint8 [H, W, 3] image with the server's truncating cast back to uint8."""
    t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t[0].permute(1, 2, 0).numpy().astype(np.uint8)


def compose_views(wrist: np.ndarray, exterior_1: np.ndarray, exterior_2: np.ndarray) -> np.ndarray:
    """Wrist view on top; both exterior views resized to half the wrist size, side by side below."""
    half = (wrist.shape[0] // 2, wrist.shape[1] // 2)
    bottom = np.concatenate([resize_uint8(exterior_1, half), resize_uint8(exterior_2, half)], axis=1)
    return np.concatenate([np.ascontiguousarray(wrist), bottom], axis=0)


def observation_image(image: np.ndarray) -> np.ndarray:
    """The composite at the contract size (640 wide, 540 high)."""
    if image.shape[:2] != (DROID.image_h, DROID.image_w):
        image = resize_uint8(image, (DROID.image_h, DROID.image_w))
    return image


def canvas_pixels(image: np.ndarray) -> torch.Tensor:
    """[1, 3, 1, 544, 736] fp32 in [-1, 1]: the composite reflection-padded at the bottom and right (the 480 tier's
    4:3 bucket for a 540x640 frame needs no resize), then x / 127.5 - 1."""
    image = observation_image(image)
    t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()[None]
    t = F.pad(t, (0, DROID.canvas_w - DROID.image_w, 0, DROID.canvas_h - DROID.image_h), mode="reflect")
    return (t / 127.5 - 1.0)[:, :, None]


def caption(prompt: str) -> str:
    """The JSON prompt of the DROID server: concat-view framing, one action entry over the 33-frame clip at 15 fps,
    the padded canvas size and its bucket label, serialized with json.dumps."""
    desc = prompt.strip()
    if not desc.endswith((".", "!", "?")):
        desc = f"{desc}."
    seconds = DROID.rows / DROID.fps
    minutes, secs = divmod(round(seconds), 60)
    doc = {
        "cinematography": {"framing": f"{VIEWPOINT_CONCAT} {CONCAT_VIEW_DESCRIPTION}"},
        "actions": [{"time": f"0:00-{minutes}:{secs:02d}", "description": desc}],
        "duration": f"{int(seconds)}s",
        "fps": float(DROID.fps),
        "resolution": {"H": DROID.canvas_h, "W": DROID.canvas_w},
        "aspect_ratio": "4,3",
    }
    return json.dumps(doc)


def token_ids(tokenizer, text: str) -> list[int]:
    """Chat template with no system prompt, then EOS and <|vision_start|> (the start-of-generation token)."""
    enc = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                        add_generation_prompt=True, add_vision_id=False, return_dict=True)
    return list(enc["input_ids"]) + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|vision_start|>")]


def state_row(obs: Observation) -> torch.Tensor:
    """[64] fp32: the 7 joint positions, then 1 - gripper (the model's gripper convention), zero padding."""
    row = torch.zeros(ARCH.action_dim)
    row[:7] = torch.tensor(obs.joint_position, dtype=torch.float32)
    row[7] = 1.0 - torch.tensor(obs.gripper_position, dtype=torch.float32)
    return row


def text_positions(n: int) -> torch.Tensor:
    return (torch.arange(n, dtype=torch.float32))[None].expand(3, -1).contiguous()


def grid_positions(grid_t: int, grid_h: int, grid_w: int, offset: float, temporal_compression: int,
                   base_compression: int, start_frame: int) -> torch.Tensor:
    """Unified 3D mRoPE ids with fps modulation: time scaled to the base fps, spatial ids reset per segment."""
    tps = DROID.fps / temporal_compression
    base_tps = ARCH.base_fps / base_compression
    t = (torch.arange(grid_t, dtype=torch.float32) + start_frame) / tps * base_tps + offset
    t = t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
    h = torch.arange(grid_h).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten().float()
    w = torch.arange(grid_w).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten().float()
    return torch.stack([t, h, w])


@dataclass(frozen=True)
class Branch:
    """One CFG branch of the joint sequence: the text prefix and the positions of every token."""
    ids: tuple[int, ...]
    positions: torch.Tensor

    @property
    def und_len(self) -> int:
        return len(self.ids)


def branch(ids: list[int]) -> Branch:
    n = len(ids)
    offset = float(n + ARCH.modality_margin)
    ph, pw = DROID.patch_hw
    vision = grid_positions(DROID.latent_frames, ph, pw, offset, DROID.vae_temporal, DROID.vae_temporal, 0)
    action = grid_positions(DROID.rows, 1, 1, offset, 1, DROID.vae_temporal, 0)
    return Branch(tuple(ids), torch.cat([text_positions(n), vision, action], dim=1))


@dataclass
class PolicyRequest:
    obs: Observation
    seed: int
    caption: str
    cond: Branch
    uncond: Branch
    pixels: torch.Tensor
    x0_action: torch.Tensor
    noise_vision: torch.Tensor
    noise_action: torch.Tensor
    extras: dict = field(default_factory=dict)


def noise(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The vision noise, then the action noise, from one CPU generator seeded with `seed`."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    lh, lw = DROID.latent_hw
    v = torch.randn((1, ARCH.latent_channels, DROID.latent_frames, lh, lw), generator=g, dtype=torch.float32)
    a = torch.randn((DROID.rows, ARCH.action_dim), generator=g, dtype=torch.float32)
    return v, a


def prepare(obs: Observation, tokenizer, seed: int = 0) -> PolicyRequest:
    text = caption(obs.prompt)
    x0 = torch.zeros(DROID.rows, ARCH.action_dim)
    x0[0] = state_row(obs)
    nv, na = noise(seed)
    return PolicyRequest(obs=obs, seed=int(seed), caption=text, cond=branch(token_ids(tokenizer, text)),
                         uncond=branch(token_ids(tokenizer, "")), pixels=canvas_pixels(obs.image), x0_action=x0,
                         noise_vision=nv, noise_action=na)
