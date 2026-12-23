"""Evaluation samples written by scripts/prepare_droid.py: three camera PNGs and a JSON sidecar per observation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from tt_cosmos3_policy.host.request import Observation, compose_views

CAMERAS = ("wrist", "exterior_1", "exterior_2")


def names(root: Path, split: str | None = None) -> list[str]:
    index = json.loads((Path(root) / "index.json").read_text())
    return [n for n, s in index.items() if split is None or s == split]


def load(root: Path, name: str, prompt: str | None = None) -> tuple[Observation, dict]:
    root = Path(root)
    meta = json.loads((root / f"{name}.json").read_text())
    views = [np.array(Image.open(root / f"{name}_{c}.png").convert("RGB")) for c in CAMERAS]
    obs = Observation(image=compose_views(*views), joint_position=tuple(meta["joint_position"]),
                      gripper_position=float(meta["gripper_position"]), prompt=prompt or meta["prompt"])
    return obs, meta
