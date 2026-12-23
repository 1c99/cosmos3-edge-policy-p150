"""Extract the evaluation observations from DROID 1.0.1 (the LeRobot copy `cadene/droid_1.0.1`, CC-BY-4.0 upstream).

Pre-registered selection (docs/GATES_PREREG.md): episodes in index order whose task string is non-empty and whose
length is at least 99 frames; the first 8 form the gate split, the next 8 the held-out split; the observation is
frame `length // 3` of each episode. Writes, per sample, the three camera frames as PNG and a JSON sidecar with
the joint positions, the gripper position and the task. The files stay under the data directory; only metrics
derived from them are committed.

    python code/scripts/prepare_droid.py --root ~/data/cosmos3-edge-policy-p150/droid101 --out ~/data/.../samples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

REVISION = "56b622ac23335c2bb5909e1e3c72416033c65acf"
CAMERAS = {"wrist": "observation.images.wrist_left", "exterior_1": "observation.images.exterior_1_left",
           "exterior_2": "observation.images.exterior_2_left"}
PER_SPLIT = 8
MIN_LEN = 99


def select(episodes: list[dict]) -> dict[str, list[dict]]:
    good = [e for e in sorted(episodes, key=lambda e: e["episode_index"])
            if e["tasks"] and e["tasks"][0].strip() and e["length"] >= MIN_LEN]
    return {"gate": good[:PER_SPLIT], "heldout": good[PER_SPLIT:2 * PER_SPLIT]}


def frame_at(path: Path, index: int) -> np.ndarray:
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i == index:
                return f.to_ndarray(format="rgb24")
    raise IndexError(f"{path}: no frame {index}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    episodes = [json.loads(line) for line in (a.root / "meta/episodes.jsonl").read_text().splitlines()[:400]]
    a.out.mkdir(parents=True, exist_ok=True)
    index = {}
    for split, eps in select(episodes).items():
        for e in eps:
            ep, n = e["episode_index"], e["length"]
            frame = n // 3
            name = f"droid_{ep:06d}_{frame:04d}"
            df = pd.read_parquet(a.root / f"data/chunk-000/episode_{ep:06d}.parquet")
            row = df[df["frame_index"] == frame].iloc[0]
            for cam, key in CAMERAS.items():
                img = frame_at(a.root / f"videos/chunk-000/{key}/episode_{ep:06d}.mp4", frame)
                Image.fromarray(img).save(a.out / f"{name}_{cam}.png")
            meta = {"episode": ep, "frame": frame, "split": split, "prompt": e["tasks"][0].strip(),
                    "joint_position": [float(v) for v in row["observation.state.joint_position"]],
                    "gripper_position": float(row["observation.state.gripper_position"]),
                    "source": f"cadene/droid_1.0.1@{REVISION}"}
            (a.out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
            index[name] = split
            print(name, split, meta["prompt"])
    (a.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    main()
