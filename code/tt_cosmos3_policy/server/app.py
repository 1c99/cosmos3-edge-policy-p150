"""FastAPI server: POST /predict with one DROID observation -> a [32, 8] joint-position action chunk at 15 fps.
POST /rollout returns the same chunk plus the imagined video of the rollout, decoded on the host.

Env: COSMOS3_POLICY_BACKEND (tt | cpu, default tt), COSMOS3_POLICY_PROFILE (accurate | fast), COSMOS3_POLICY_TRACE
(1: four metal traces captured at start-up), COSMOS3_POLICY_WEIGHTS_DIR (a local snapshot, else the Hub at the
pinned revision), COSMOS3_POLICY_CACHE (tilized weight cache directory), TT_MESH_SHAPE (1x1 only).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from tt_cosmos3_policy import PACKAGE_REPO, __version__
from tt_cosmos3_policy.arch import DROID, REVISION

MODEL = PACKAGE_REPO.split("/")[-1]
MAX_BYTES = 8 << 20
MAX_SIDE = 4096
VIEWS = ("wrist", "exterior_1", "exterior_2")
STATE: dict = {}
LOCK = threading.Lock()


def parse_mesh_shape(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2:
        raise ValueError(f"mesh shape {text!r}: expected two integers")
    if tuple(nums) != (1, 1):
        raise ValueError(f"mesh shape {text!r}: this package runs on one p150 (1x1)")
    return nums[0], nums[1]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image: str | None = None
    images: dict[str, str] | None = None
    joint_position: list[float] = Field(min_length=7, max_length=7)
    gripper_position: float
    prompt: str
    seed: int = 0


def decode_image(name: str, b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"{name} is not valid base64: {e}") from e
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"{name} is over {MAX_BYTES} bytes")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("PNG", "JPEG"):
            raise HTTPException(400, f"{name} format {im.format}: expected PNG or JPEG")
        if max(im.size) > MAX_SIDE:
            raise HTTPException(413, f"{name} is {im.size[0]} x {im.size[1]}; the limit is {MAX_SIDE} a side")
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"{name} cannot be decoded: {e}") from e
    return np.asarray(im, dtype=np.uint8)


def observation(req: PredictRequest):
    from tt_cosmos3_policy.host.request import Observation, compose_views

    if (req.image is None) == (req.images is None):
        raise HTTPException(422, "give either `image` (the 640x540 composite) or `images` (wrist, exterior_1, "
                                 "exterior_2)")
    if req.images is not None:
        missing = [v for v in VIEWS if v not in req.images]
        extra = [v for v in req.images if v not in VIEWS]
        if missing or extra:
            raise HTTPException(422, f"images takes {list(VIEWS)}; missing {missing}, unknown {extra}")
        img = compose_views(*(decode_image(f"images.{v}", req.images[v]) for v in VIEWS))
    else:
        img = decode_image("image", req.image)
    if not all(math.isfinite(x) for x in (*req.joint_position, req.gripper_position)):
        raise HTTPException(422, "joint_position and gripper_position must be finite")
    if not req.prompt.strip():
        raise HTTPException(422, "prompt is empty")
    return Observation(image=img, joint_position=tuple(req.joint_position), gripper_position=req.gripper_position,
                       prompt=req.prompt)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        from tt_cosmos3_policy.api import Cosmos3Policy

        backend = os.environ.get("COSMOS3_POLICY_BACKEND", "tt")
        profile = os.environ.get("COSMOS3_POLICY_PROFILE", "accurate")
        parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        cache = os.environ.get("COSMOS3_POLICY_CACHE")
        with contextlib.ExitStack() as stack:
            device = None
            traced = os.environ.get("COSMOS3_POLICY_TRACE", "0") == "1" and backend == "tt"
            if backend == "tt":
                from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
                from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

                device = stack.enter_context(open_p150(trace_region_size=TRACE_REGION if traced else 0))
            policy = Cosmos3Policy.from_pretrained(backend, profile, traced=traced, device=device,
                                                   snapshot_dir=os.environ.get("COSMOS3_POLICY_WEIGHTS_DIR"),
                                                   cache_dir=Path(cache) if cache else None)
            stack.callback(policy.close)
            STATE["model"] = policy
            yield
            STATE.clear()
            return
    yield


app = FastAPI(title=MODEL, version=__version__, lifespan=lifespan)


def model():
    m = STATE.get("model")
    if m is None:
        raise HTTPException(503, "starting")
    return m


@app.get("/health")
def health():
    model()
    return {"status": "ok"}


@app.get("/info")
def info():
    m = model()
    return {"model": MODEL, "version": __version__, "backend": m.backend, "profile": m.profile, "traced": m.traced,
            "revision": REVISION, "inputs": {"image": "640x540 composite: wrist on top, exterior 1 and 2 below",
                                             "images": list(VIEWS), "joint_position": 7, "gripper_position": 1,
                                             "prompt": "task"},
            "action_chunk": [DROID.chunk, DROID.raw_action_dim], "fps": DROID.fps, "steps": DROID.steps,
            "guidance": DROID.guidance}


def _run(req: PredictRequest, frames: bool):
    t0 = time.perf_counter()
    m = model()
    obs = observation(req)
    t1 = time.perf_counter()
    with LOCK:
        t2 = time.perf_counter()
        try:
            chunk = m(obs, seed=req.seed, return_latents=frames)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        video = m.vae.decode(chunk.latents) if frames else None
    t3 = time.perf_counter()
    timing = {"request": 1e3 * (t1 - t0), "lock_wait": 1e3 * (t2 - t1), "model_call": 1e3 * (t3 - t2)}
    timing.update({f"model_call.{k}": v for k, v in chunk.timing_ms.items()})
    timing["total"] = 1e3 * (time.perf_counter() - t0)
    actions = chunk.actions.numpy().astype(np.float32)
    if not np.isfinite(actions).all():
        raise HTTPException(500, "the action chunk holds a non-finite value")
    body = {"model": MODEL, "backend": m.backend, "profile": m.profile, "seed": chunk.seed, "fps": DROID.fps,
            "actions": actions.tolist(), "timing_ms": {k: round(v, 2) for k, v in timing.items()}}
    return body, video


@app.post("/predict")
def predict(req: PredictRequest):
    return _run(req, frames=False)[0]


@app.post("/rollout")
def rollout(req: PredictRequest):
    """The chunk plus the imagined video (33 frames, 528x640, the observation first) as base64 PNG frames."""
    body, video = _run(req, frames=True)
    out = []
    for frame in video.numpy():
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    body["frames"] = out
    return body
