"""Cosmos3-Edge-Policy-DROID: the pinned checkpoint, the model geometry and the DROID request contract.

The contract constants come from NVIDIA's cosmos-framework DROID policy server (the robolab server and the NIM DROID
schema): one 640x540 composite observation, joint positions plus the gripper as action row 0, a 32-step joint
position chunk at 15 fps, 4 UniPC steps, guidance 3.0, flow shift 5, the 480 resolution tier and a JSON prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

REPO_ID = "nvidia/Cosmos3-Edge-Policy-DROID"
REVISION = "acdc72b2dec7057255a43b9a9c35f8e1d5bd69ab"


@dataclass(frozen=True)
class TowerArch:
    layers: int = 28
    hidden: int = 2048
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    mlp: int = 9216
    eps: float = 1e-5
    rope_theta: float = 1e8
    rope_axes: tuple[int, int, int] = (24, 20, 20)
    vocab: int = 131072
    latent_channels: int = 48
    patch: int = 2
    action_dim: int = 64
    domains: int = 32
    timestep_scale: float = 0.001
    base_fps: float = 24.0
    modality_margin: int = 15000


@dataclass(frozen=True)
class DroidContract:
    chunk: int = 32
    raw_action_dim: int = 8
    image_h: int = 540
    image_w: int = 640
    canvas_h: int = 544
    canvas_w: int = 736
    fps: float = 15.0
    steps: int = 4
    guidance: float = 3.0
    flow_shift: float = 5.0
    domain_name: str = "droid_lerobot"
    domain_id: int = 8
    vae_spatial: int = 16
    vae_temporal: int = 4

    @property
    def rows(self) -> int:
        """Action rows in the sequence: the state row plus the chunk."""
        return self.chunk + 1

    @property
    def latent_frames(self) -> int:
        return (self.rows - 1) // self.vae_temporal + 1

    @property
    def latent_hw(self) -> tuple[int, int]:
        """Latent grid of the image content once the canvas padding is cropped away."""
        return self.image_h // self.vae_spatial, self.image_w // self.vae_spatial

    @property
    def patch_hw(self) -> tuple[int, int]:
        h, w = self.latent_hw
        return (h + 1) // 2, (w + 1) // 2

    @property
    def vision_tokens(self) -> int:
        ph, pw = self.patch_hw
        return self.latent_frames * ph * pw


ARCH = TowerArch()
DROID = DroidContract()

VIEWPOINT_CONCAT = "This video contains concatenated views from multiple camera perspectives."
CONCAT_VIEW_DESCRIPTION = (
    "The top row is from the wrist-mounted camera. "
    "The bottom row contains two horizontally concatenated third-person perspective views of the scene from opposite "
    "sides, with the robot visible."
)
