import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from tt_cosmos3_policy.api import ActionChunk
from tt_cosmos3_policy.server import app as srv


class StubVae:
    def decode(self, latents):
        return torch.zeros(33, 8, 8, 3, dtype=torch.uint8)


class StubPolicy:
    backend, profile, traced = "cpu", "accurate", False

    def __init__(self, nan=False):
        self.vae, self.calls, self.nan = StubVae(), [], nan

    def __call__(self, obs, seed=0, return_latents=False):
        self.calls.append(obs)
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(32, 8, generator=g)
        if self.nan:
            a[3, 2] = float("nan")
        return ActionChunk(actions=a, seed=seed, timing_ms={"total_ms": 1.0},
                           latents=torch.zeros(1, 48, 9, 33, 40) if return_latents else None)


def png(w=320, h=180, color=(10, 20, 30), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color if mode == "RGB" else 1000).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def body(**kw):
    b = {"images": {"wrist": png(), "exterior_1": png(color=(1, 2, 3)), "exterior_2": png(color=(4, 5, 6))},
         "joint_position": [0.0, -0.4, 0.4, -2.4, 0.0, 2.0, 0.6], "gripper_position": 0.0, "prompt": "Open the drawer",
         "seed": 3}
    b.update(kw)
    return b


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    stub = StubPolicy()
    srv.STATE["model"] = stub
    with TestClient(srv.app) as c:
        yield c, stub
    srv.STATE.clear()


def test_predict_returns_a_seeded_chunk(client):
    c, stub = client
    r = c.post("/predict", json=body())
    assert r.status_code == 200
    d = r.json()
    assert np.array(d["actions"]).shape == (32, 8) and d["seed"] == 3 and d["fps"] == 15.0
    assert d["actions"] == c.post("/predict", json=body()).json()["actions"]
    obs = stub.calls[0]
    assert obs.image.shape == (270, 320, 3) and obs.prompt == "Open the drawer"


def test_composite_image_is_accepted(client):
    c, stub = client
    b = body()
    b.pop("images")
    b["image"] = png(640, 540)
    assert c.post("/predict", json=b).status_code == 200
    assert stub.calls[0].image.shape == (540, 640, 3)


@pytest.mark.parametrize("change,code", [
    (dict(images={"wrist": "%%%", "exterior_1": "a", "exterior_2": "b"}), 400),
    (dict(images={"wrist": png(), "exterior_1": png()}), 422),
    (dict(joint_position=[0.0] * 6), 422),
    (dict(prompt="   "), 422),
    (dict(gripper_position=float("inf")), 422),
])
def test_bad_requests_are_4xx(client, change, code):
    c, _ = client
    r = c.post("/predict", content=__import__("json").dumps(body(**change), allow_nan=True),
               headers={"Content-Type": "application/json"})
    assert r.status_code == code


def test_both_image_forms_are_refused(client):
    c, _ = client
    assert c.post("/predict", json=body(image=png(640, 540))).status_code == 422


def test_non_finite_chunk_is_500():
    from fastapi.testclient import TestClient

    srv.STATE["model"] = StubPolicy(nan=True)
    with TestClient(srv.app) as c:
        assert c.post("/predict", json=body()).status_code == 500
    srv.STATE.clear()


def test_rollout_returns_frames(client):
    c, _ = client
    d = c.post("/rollout", json=body()).json()
    assert len(d["frames"]) == 33 and len(d["actions"]) == 32


def test_info_and_mesh_shape(client):
    c, _ = client
    assert c.get("/info").json()["action_chunk"] == [32, 8]
    assert srv.parse_mesh_shape("1x1") == (1, 1)
    with pytest.raises(ValueError):
        srv.parse_mesh_shape("2x1")
