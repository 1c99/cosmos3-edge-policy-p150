#!/usr/bin/env python3
"""Standard-library client: build a /predict request from a sample (three camera PNGs and a JSON sidecar), write
it, or send it.

    python3 code/tt_cosmos3_policy/server/client.py --sample code/tt_cosmos3_policy/samples/droid_000016_0058 \
        --url http://127.0.0.1:20000 [--rollout] [--out req.json]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

VIEWS = ("wrist", "exterior_1", "exterior_2")


def build(sample: Path, seed: int = 0) -> dict:
    meta = json.loads(sample.with_suffix(".json").read_text())
    images = {v: base64.b64encode(Path(f"{sample}_{v}.png").read_bytes()).decode() for v in VIEWS}
    return {"images": images, "joint_position": meta["joint_position"], "gripper_position": meta["gripper_position"],
            "prompt": meta["prompt"], "seed": seed}


def get(url: str, path: str, timeout: float = 10.0) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {}
    except (urllib.error.URLError, OSError, ValueError):
        return 0, {}


def post(url: str, path: str, body: dict | bytes, timeout: float = 600.0) -> tuple[int, dict]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True, help="path prefix: <prefix>.json and <prefix>_<view>.png")
    ap.add_argument("--url")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    body = build(a.sample, a.seed)
    if a.out:
        a.out.write_text(json.dumps(body))
    if a.url:
        code, resp = post(a.url, "/rollout" if a.rollout else "/predict", body)
        resp.pop("frames", None)
        print(code, json.dumps(resp)[:2000])
        return 0 if code == 200 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
