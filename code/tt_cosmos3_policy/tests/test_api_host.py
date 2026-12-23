import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_cosmos3_policy import api
from tt_cosmos3_policy.arch import DROID
from tt_cosmos3_policy.host import request as rq
from tt_cosmos3_policy.host import sampler, samples

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


class FakeTokenizer:
    eos_token_id = 11

    def apply_chat_template(self, conv, **kw):
        return {"input_ids": [1, 2, 3] + [ord(c) % 100 for c in conv[0]["content"][:40]]}

    def convert_tokens_to_ids(self, tok):
        return 20


class FakeVae:
    def __init__(self):
        self.calls = 0

    def encode(self, pixels):
        self.calls += 1
        assert pixels.shape == (1, 3, 1, DROID.canvas_h, DROID.canvas_w)
        return torch.zeros(1, 48, 1, *DROID.latent_hw)


def fake_policy(velocity_scale=0.0):
    p = object.__new__(api.Cosmos3Policy)
    p.backend, p.profile, p.traced = "cpu", "accurate", False
    p.tokenizer, p.vae = FakeTokenizer(), FakeVae()

    def run(req, x0, taps=False, io=None):
        def velocity(name, step, t, latents, actions):
            return torch.zeros_like(latents), torch.full_like(actions, velocity_scale)
        return sampler.denoise(req, x0, velocity)

    p.run = run
    return p


def sample_obs():
    obs, meta = samples.load(SAMPLES, "droid_000016_0058")
    return obs, meta


def test_shipped_sample_loads_as_the_contract_composite():
    obs, meta = sample_obs()
    assert obs.image.shape == (270, 320, 3) and obs.image.dtype == np.uint8
    assert obs.prompt == meta["prompt"] and len(obs.joint_position) == 7
    ref = json.loads((SAMPLES / "droid_000016_0058.reference.json").read_text())
    assert np.array(ref["actions"]).shape == (32, 8) and ref["seed"] == 0


def test_call_runs_prepare_encode_and_policy_once():
    p = fake_policy()
    obs, _ = sample_obs()
    chunk = p(obs, seed=5)
    assert chunk.actions.shape == (32, 8) and chunk.seed == 5 and p.vae.calls == 1
    assert {"request_ms", "vae_encode_ms", "policy_ms", "total_ms"} <= set(chunk.timing_ms)


def test_zero_velocity_keeps_the_state_and_noise():
    p = fake_policy()
    obs, _ = sample_obs()
    chunk = p(obs, seed=1)
    req = rq.prepare(obs, FakeTokenizer(), seed=1)
    expect = sampler.to_droid(torch.cat([req.x0_action[:1], req.noise_action[1:]]) * (
        torch.arange(64) < 8).float())
    assert torch.allclose(chunk.actions, expect, atol=1e-5)


def test_seed_changes_the_chunk_and_repeats_exactly():
    p = fake_policy(velocity_scale=0.1)
    obs, _ = sample_obs()
    a, b, c = p(obs, seed=2), p(obs, seed=2), p(obs, seed=3)
    assert torch.equal(a.actions, b.actions) and not torch.equal(a.actions, c.actions)


def test_unknown_backend_is_refused(monkeypatch):
    monkeypatch.setattr(api, "HostVae", lambda snap: FakeVae())
    monkeypatch.setattr(api, "Weights", lambda snap: None)
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    with pytest.raises(ValueError):
        api.Cosmos3Policy("gpu", "accurate", Path("."))
