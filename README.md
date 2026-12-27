**Research use only. Not a medical device. Not for diagnosis or treatment.**

# Cosmos3-Edge-Policy-DROID on Tenstorrent p150a

NVIDIA's Cosmos3-Edge-Policy-DROID world action model running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference and an HTTP server. A general robotics model, not a medical one.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/cosmos3-edge-policy-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/cosmos3-edge-policy-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Takes one observation of the DROID Franka arm: three camera images, 7 joint positions, the gripper and a task.
- Returns a 32-step chunk of joint positions and gripper commands at 15 Hz. The same seed gives the same chunk.
- On request it also returns the video the model imagines for that chunk (decoded on the host CPU, slow).
- Runs both transformer towers on the p150a in two precision profiles: `accurate` (HiFi4, the default) and `fast` (HiFi2 attention in the generation passes, bf16 rope). The VAE encode of the cameras runs on the host CPU.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Python call, cameras in to action chunk out, traced (p50, N=10; 2026-12-15, `fast` = old setting) | 2850.1 | 3539.7 | ms |
| of which: policy on the device with its host loop (p50, N=10; 2026-12-15, `fast` = old setting) | 1829.1 | 2504.7 | ms |
| of which: VAE encode on the host CPU (p50, N=10; 2026-12-15, `fast` = old setting) | 1007.4 | 1034.3 | ms |

Source: [`speed/bench.accurate.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench.accurate.json), [`speed/bench.fast.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/bench.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/cosmos3-edge-policy-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/cosmos3-edge-policy-p150
cd cosmos3-edge-policy-p150
pip install -e ".[server]"
```

**Run.**

```bash
python examples/quickstart.py --backend tt --trace     # on a p150a; --backend cpu runs the fp32 CPU model, slowly
```

**Serve.**

```bash
COSMOS3_POLICY_BACKEND=tt COSMOS3_POLICY_TRACE=1 python -m uvicorn --port 20000 --lifespan on \
  tt_cosmos3_policy.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**Accuracy check v2 on record (2026-12-15): FAIL.** `accurate`, the default, passed all 26 rows; the old `fast` passed 21 and
failed 5 (the understanding tower's keys and values at layers 13 and 27, and the gripper on one observation).

The check compares the p150a with the same model in fp32 on a CPU, on 16 DROID observations. A row passes when the
p150a is at most 1.5 times as far from fp32 as a bf16 CPU run is, plus a small floor. The rule was fixed before the
measurement ([docs/GATES_PREREG.md](docs/GATES_PREREG.md)); every row is in
[gates_v2.json](packaging/evidence/p150/wavefive-r7-9700x/gates_v2.json) and in the card in
[tt-model.yaml](tt-model.yaml).

### Fresh check of the `fast` change

`fast` changed on 2026-12-26: every matmul and the understanding prefill's attention now run at HiFi4 (the latter with
the exact exponential). The generation passes' attention stays at HiFi2 with the approximate exponential, and rope
stays in bf16.

A separate check, pre-registered before any download
([docs/PREREG_FAST_FRESH_2026-12-26.md](docs/PREREG_FAST_FRESH_2026-12-26.md)), ran on 16 new DROID samples under the
same kind of bound. **H PASS:** the new `fast` passes all 26 rows, the worst at 0.77 of its bound; `accurate` is bit for
bit unchanged; the old `fast` fails 5 rows on these samples. The record above does not change, and no task success is
measured. Evidence: [prereg-fast-fresh-2026-12-26](packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26/README.md).

Three departures are disclosed, one of them (D3) from a rule of the pre-registration. None changed a record. D1: the `fast_fix` step started at a 1-minute load of 7.40, above the lead's own limit of 7 (not a rule of the pre-registration); the check of the load ran in a separate call and raced the start. This is an accuracy check, not a speed run. D2: while `fast_fix` ran, the lead edited its wrapper script in place for a few seconds and then restored the exact bytes; the wrapper was blocked in its Python child the whole time, and the tool had committed its records before the wrapper went on. D3: the lead's hand-off checks ran `git status` in the registered checkout between steps, which section 4 of the pre-registration rules out; no index lock was left, and every later step's index-lock guard passed.

**Speed after the change**: 2026-12-27, quiet host, traced, median of 4 blocks (range of the block p50 values).
Python call: new `fast` 2632.6 ms (2619.7 to 2641.5), old `fast` 2510.3 ms (2501.6 to 2519.0), `accurate` 3175.7 ms
(3167.3 to 3202.9). Of which policy on the device with its host loop: new `fast` 1927.9 ms (1926.5 to 1928.6), old
`fast` 1796.1 ms (1793.3 to 1798.6), `accurate` 2471.5 ms (2470.2 to 2476.1). The new `fast` is slower than the old
one; `accurate` stays the default. Evidence:
[speed-fast-fix-2026-12-27](packaging/evidence/p150/wavefive-r7-9700x/speed-fast-fix-2026-12-27/README.md).

## Limitations

- Not for controlling a robot near people without the safeguards of a real robot stack.
- No robot or simulator rollout ran, so task success was not measured. The check says how close the p150a is to fp32, not how good the policy is.
- The sampler amplifies small differences. On the held-out observations the worst joint error against fp32 is 15.6 degrees in `accurate` and 21.2 in the old `fast`; the bf16 CPU run is off by up to 71.8.
- Too slow for a 15 Hz control loop: one chunk covers 2.13 s of motion, and in the 2026-12-15 runs of `accurate` and the old `fast` it took longer than that to compute.
- Batch 1, one observation per request, one p150a.

## Citation

Cite the upstream release: NVIDIA, [Cosmos3-Edge-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)
(model) and [cosmos-framework](https://github.com/NVIDIA/cosmos-framework) (code). The sample data is from
[DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](https://arxiv.org/abs/2403.12945).

## Model licence and weights

The code in this repository is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The weights are not included: they
are downloaded from [nvidia/Cosmos3-Edge-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID) at the
pinned commit, under the OpenMDW License 1.1. The sample frames are from DROID 1.0.1, CC BY 4.0.
