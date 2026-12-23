# Python API: Cosmos3-Edge-Policy-DROID (nvidia/Cosmos3-Edge-Policy-DROID) on Blackhole

Use the API from Python code (a robot control loop, a notebook, an offline evaluation). The HTTP server calls the
same `Cosmos3Policy` object once per request.

## Install

The `tt` backend needs an environment with `ttnn` (a tt-metal `python_env` at
`18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). The `cpu` backend (the
plain-torch fp32 twin of the two towers) needs PyTorch, transformers and diffusers only. From the repository root:

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the host tests
```

Weights: `nvidia/Cosmos3-Edge-Policy-DROID` (OpenMDW-1.1) at `acdc72b2dec7057255a43b9a9c35f8e1d5bd69ab`: the
transformer, the VAE, the tokenizer and the scheduler config, about 8.2 GB, from the Hub on first use or from a
local snapshot (`snapshot_dir=`).

## Call

```python
from tt_cosmos3_policy import Observation
from tt_cosmos3_policy.api import Cosmos3Policy
from tt_cosmos3_policy.host.request import compose_views
from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

obs = Observation(image=compose_views(wrist, exterior_1, exterior_2),   # uint8 [H, W, 3] each
                  joint_position=(0.04, -0.41, 0.42, -2.43, -0.03, 1.98, 0.64), gripper_position=0.0,
                  prompt="Put the marker in the pot")
with open_p150(trace_region_size=TRACE_REGION) as device:
    policy = Cosmos3Policy.from_pretrained(backend="tt", profile="accurate", traced=True, device=device)
    chunk = policy(obs, seed=0)                 # chunk.actions: torch [32, 8]
    chunk = policy(obs, seed=0, return_latents=True)
    video = policy.vae.decode(chunk.latents)    # uint8 [33, 528, 640, 3], the imagined rollout, on the host
    policy.close()
```

- `chunk.actions[t]` is the target for step `t + 1` at 15 Hz: 7 joint positions in radians and the gripper
  position (0 open, 1 closed), DROID's conventions.
- `chunk.timing_ms` splits the call: request transform, VAE encode (host), prefill, gen passes, host loop.
- The same seed gives the same chunk. Traced and eager calls return the same chunk bit for bit.
- A prompt longer than 256 tokens after the JSON caption is refused in traced mode (`ValueError`).

## Lower level

`policy.prepare(obs, seed)` returns the `PolicyRequest` (tokens, positions, noise, state row);
`policy.vae.encode(req.pixels)` the conditioning latent; `policy.run(req, x0, taps=True)` the rollout with the
stage taps the gates compare (`docs/GATES_PREREG.md`).
