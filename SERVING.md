# Serving Cosmos3-Edge-Policy-DROID (nvidia/Cosmos3-Edge-Policy-DROID) on Blackhole with tt-model-manager

This repo is the authoring source of the tt-model container package `1c99/cosmos3-edge-policy-p150` (`kind:
tt-dit-server`, schema 5.1): `tt-model.yaml` is the manifest, `code/` the port, and
`code/tt_cosmos3_policy/server/app.py` the ASGI app uvicorn runs. Weights are a pinned pointer, never baked into
the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unmodified; the port uses ttnn ops only |
| weights | `nvidia/Cosmos3-Edge-Policy-DROID` @ `acdc72b2dec7057255a43b9a9c35f8e1d5bd69ab` (OpenMDW-1.1): transformer, VAE, tokenizer, scheduler config |
| app | `tt_cosmos3_policy.server.app:app` (the lifespan reads or downloads the weights, opens the device, uploads the towers and captures the traces) |
| device recipe | `ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=200 MiB)`; `TT_DISPATCH_CORE_TYPE=worker` (the default on a card with the pinned tt-metal: 11 x 10 grid) or `eth` |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| backends | `COSMOS3_POLICY_BACKEND=tt` (pinned in the manifest) or `cpu` (the fp32 plain-torch twin, slow) |
| trace | `COSMOS3_POLICY_TRACE=1` (pinned): four traces captured at start-up; replays equal the eager graph bit for bit |

## 1. Run on the host (no Docker)

```bash
pip install -e ".[server,test]"            # into a tt-metal python_env at the pin
COSMOS3_POLICY_BACKEND=tt COSMOS3_POLICY_PROFILE=accurate COSMOS3_POLICY_TRACE=1 \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_cosmos3_policy.server.app:app &
python3 code/tt_cosmos3_policy/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 --expect-backend tt \
  --profile accurate
```

A process that has opened the p150 holds it until it exits, so start the server in its own process.

## 2. Package (Docker)

```bash
tt-model package --container tt-model.yaml --out <out>
```

The container image has not been built: `build_info.json` records `image: null`.

## 3. Endpoints

| method, path | body | answer |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` once the model is loaded, 503 before |
| `GET /info` | | backend, profile, trace, revision, inputs, chunk shape, fps, steps, guidance |
| `POST /predict` | one observation (see the card's usage) | the `[32, 8]` chunk and `timing_ms` |
| `POST /rollout` | the same | the chunk plus the imagined 33-frame video as base64 PNGs (host decode) |

Env read by the app: `COSMOS3_POLICY_BACKEND`, `COSMOS3_POLICY_PROFILE`, `COSMOS3_POLICY_TRACE`,
`COSMOS3_POLICY_WEIGHTS_DIR` (a local snapshot), `COSMOS3_POLICY_CACHE` (tilized weight cache), `TT_MESH_SHAPE`,
`TT_DISPATCH_CORE_TYPE`.

## 4. Caveats

- One request at a time: one lock serializes model calls; there is no admission bound, so queued requests wait.
- The VAE encode of the observation runs on the host CPU (about 1.0 s on an 8-core desktop CPU); `/rollout`
  decodes 33 frames on the host and takes tens of seconds.
- The cond prompt (the JSON caption around the task) must fit 256 tokens in traced mode; DROID tasks use about 160.
