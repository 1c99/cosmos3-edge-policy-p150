import json

import numpy as np
import pytest
import torch

from tt_cosmos3_policy.arch import DROID
from tt_cosmos3_policy.host import request as rq
from tt_cosmos3_policy.host.sampler import to_droid


def obs(**kw):
    base = dict(image=np.full((540, 640, 3), 100, np.uint8), joint_position=(0.1, -0.4, 0.4, -2.4, 0.0, 2.0, 0.6),
                gripper_position=0.25, prompt="Put the marker in the pot")
    base.update(kw)
    return rq.Observation(**base)


def test_geometry_matches_the_contract():
    assert DROID.rows == 33 and DROID.latent_frames == 9
    assert DROID.latent_hw == (33, 40) and DROID.patch_hw == (17, 20)
    assert DROID.vision_tokens == 9 * 17 * 20


def test_caption_is_the_servers_json_prompt():
    doc = json.loads(rq.caption("Put the marker in the pot"))
    assert list(doc) == ["cinematography", "actions", "duration", "fps", "resolution", "aspect_ratio"]
    assert doc["actions"] == [{"time": "0:00-0:02", "description": "Put the marker in the pot."}]
    assert doc["duration"] == "2s" and doc["fps"] == 15.0
    assert doc["resolution"] == {"H": 544, "W": 736} and doc["aspect_ratio"] == "4,3"
    assert doc["cinematography"]["framing"].startswith("This video contains concatenated views")
    assert doc["cinematography"]["framing"].endswith("with the robot visible.")
    assert rq.caption("Open the drawer!").count("Open the drawer!\"") == 1


def test_state_row_flips_the_gripper_and_pads():
    row = rq.state_row(obs())
    assert torch.allclose(row[:7], torch.tensor((0.1, -0.4, 0.4, -2.4, 0.0, 2.0, 0.6)))
    assert row[7].item() == pytest.approx(0.75)
    assert torch.count_nonzero(row[8:]) == 0


def test_output_drops_the_state_row_and_flips_back():
    rows = torch.zeros(33, 64)
    rows[1:, :8] = torch.arange(8.0)
    out = to_droid(rows)
    assert out.shape == (32, 8)
    assert torch.equal(out[:, :7], torch.arange(7.0).expand(32, 7))
    assert torch.all(out[:, 7] == 1.0 - 7.0)


def test_canvas_reflects_bottom_and_right():
    img = np.random.default_rng(0).integers(0, 256, (540, 640, 3), dtype=np.uint8)
    px = rq.canvas_pixels(img)
    assert px.shape == (1, 3, 1, 544, 736)
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0
    assert torch.equal(px[0, :, 0, :540, :640], t)
    assert torch.equal(px[0, :, 0, :540, 640], t[:, :, 638])
    assert torch.equal(px[0, :, 0, 540, :640], t[:, 538, :])


def test_compose_puts_wrist_on_top():
    wrist = np.full((180, 320, 3), 10, np.uint8)
    e1 = np.full((180, 320, 3), 20, np.uint8)
    e2 = np.full((180, 320, 3), 30, np.uint8)
    c = rq.compose_views(wrist, e1, e2)
    assert c.shape == (270, 320, 3)
    assert (c[:180] == 10).all() and (c[180:, :160] == 20).all() and (c[180:, 160:] == 30).all()
    assert rq.observation_image(c).shape == (540, 640, 3)


def test_positions_align_actions_with_video_frames():
    br = rq.branch(list(range(100)))
    n_vis = DROID.vision_tokens
    pos = br.positions
    assert pos.shape == (3, 100 + n_vis + 33)
    assert torch.equal(pos[:, :100], torch.arange(100.0).expand(3, 100))
    start = 100 + 15000
    vis_t = pos[0, 100:100 + n_vis].view(9, -1)[:, 0]
    act_t = pos[0, 100 + n_vis:]
    assert vis_t[0].item() == start and act_t[0].item() == start
    assert torch.allclose(vis_t, act_t[::4])
    assert abs((act_t[1] - act_t[0]).item() - 24.0 / 4 / 15.0) < 2e-3
    assert torch.all(pos[1:, 100 + n_vis:] == 0)


def test_noise_is_seeded():
    a, b = rq.noise(7), rq.noise(7)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(rq.noise(8)[1], a[1])
    assert a[0].shape == (1, 48, 9, 33, 40) and a[1].shape == (33, 64)


@pytest.mark.parametrize("bad", [dict(prompt=" "), dict(joint_position=(0.0,) * 6),
                                 dict(gripper_position=float("nan")), dict(image=np.zeros((4, 4), np.uint8))])
def test_observation_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        obs(**bad)
