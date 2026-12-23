"""Demo still: observation -> predicted action chunk + imagined frames, for the shipped sample.

Renders one PNG: the 640x540 observation composite, five frames of the imagined rollout (decoded on the host from
the policy's video latents: frames 0, 8, 16, 24, 32), and the 32-step joint-position chunk as 8 line plots. Writes
media/demo_<sample>.png and rewrites media/ATTRIBUTION.md.

    flock ~/.p150.lock python code/scripts/make_demo.py --backend tt --profile accurate
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
SAMPLE = "droid_000016_0058"
FRAMES = (0, 8, 16, 24, 32)
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
          (227, 119, 194), (90, 90, 90)]


def plot(actions: np.ndarray, state: np.ndarray, w: int = 640, h: int = 300) -> Image.Image:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    cell_w, cell_h = w // 4, h // 2
    for j in range(8):
        x0, y0 = (j % 4) * cell_w, (j // 4) * cell_h
        series = np.concatenate([[state[j]], actions[:, j]])
        lo, hi = float(series.min()), float(series.max())
        span = max(hi - lo, 1e-3)
        pts = [(x0 + 8 + i * (cell_w - 16) / (len(series) - 1), y0 + cell_h - 14 - (v - lo) / span * (cell_h - 30))
               for i, v in enumerate(series)]
        d.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 2, y0 + cell_h - 2], outline=(200, 200, 200))
        d.line(pts, fill=COLORS[j], width=2)
        d.text((x0 + 8, y0 + 4), "gripper" if j == 7 else f"joint {j + 1}", fill=(0, 0, 0))
        d.text((x0 + 8, y0 + cell_h - 13), f"{lo:+.2f} .. {hi:+.2f}", fill=(90, 90, 90))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="tt", choices=("tt", "cpu"))
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--cache", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples

    obs, meta = samples.load(ROOT / "code/tt_cosmos3_policy/samples", SAMPLE)
    if a.backend == "tt":
        from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150

        with open_p150() as dev:
            policy = Cosmos3Policy.from_pretrained("tt", a.profile, device=dev, cache_dir=a.cache)
            chunk = policy(obs, seed=0, return_latents=True)
            policy.close()
    else:
        policy = Cosmos3Policy.from_pretrained("cpu")
        chunk = policy(obs, seed=0, return_latents=True)
    video = policy.vae.decode(chunk.latents).numpy()
    comp = rq.observation_image(obs.image)
    state = np.array([*obs.joint_position, obs.gripper_position], dtype=np.float32)
    thumbs = [Image.fromarray(video[i]).resize((256, 211)) for i in FRAMES]
    canvas = Image.new("RGB", (640 + 16 + 256 * 3 + 16, 540 + 300 + 40), (255, 255, 255))
    canvas.paste(Image.fromarray(comp), (0, 20))
    d = ImageDraw.Draw(canvas)
    d.text((4, 4), f"observation: {obs.prompt}", fill=(0, 0, 0))
    for k, (t, im) in enumerate(zip(FRAMES, thumbs)):
        x, y = 656 + (k % 3) * 256, 20 + (k // 3) * 230
        canvas.paste(im, (x, y))
        d.text((x + 4, y + 213), f"imagined frame {t} (+{t / 15:.2f} s)", fill=(0, 0, 0))
    canvas.paste(plot(chunk.actions.numpy(), state), (0, 20 + 540 + 10))
    d.text((4, 20 + 540), "predicted 32-step chunk at 15 Hz (first point: current state)", fill=(0, 0, 0))
    out = ROOT / "media" / f"demo_{SAMPLE}.png"
    out.parent.mkdir(exist_ok=True)
    canvas.save(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "media" / "ATTRIBUTION.md").write_text(
        "# media/: sources and licences\n\n"
        "| file | source | licence | changes | backend, profile | machine |\n| --- | --- | --- | --- | --- | --- |\n"
        f"| `demo_{SAMPLE}.png` (sha256 `{digest[:16]}`) | DROID 1.0.1 episode {meta['episode']}, frame "
        f"{meta['frame']} (the three cameras of `code/tt_cosmos3_policy/samples/{SAMPLE}_*.png`), and the policy's "
        "output for it, seed 0 | DROID: CC BY 4.0; rendering: Apache-2.0 | composite as the DROID server builds it, "
        "imagined frames decoded on the host, joint plots drawn | "
        f"{a.backend}, {a.profile} | {platform.machine()} host"
        f"{', one p150a' if a.backend == 'tt' else ''} |\n\n"
        "Research use only. The imagined frames are model output, not observations.\n")
    print(out, digest)


if __name__ == "__main__":
    main()
