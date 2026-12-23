# code/scripts

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the DROID 1.0.1 files of the 16 evaluation observations (sha256-checked) and runs `prepare_droid.py` | no |
| `prepare_droid.py` | cuts the pre-registered gate and held-out observations (frame `length // 3` of each episode) | no |
| `make_refs.py` | the v2 fp32 and bf16 CPU references with every stage tap (diffusers 0.43.0 in the reference venv, canonical CPU environment), and `reference_manifest.v2.json` | no |
| `stage_device.py` | the towers on the device against the plain-torch twin, layer by layer, for one request | yes |
| `e2e_device.py` | the gate and held-out samples through the policy (eager or traced) with their stage taps, and the four negative controls | yes |
| `eval_gates.py` | the pre-registered v2 rows, the control checks and the trace check from the references and the device outputs | no |
| `finalize_v2.sh` | once every reference exists: manifest, gate rows, gate files, the shipped sample's reference, the served smoke test, the card tables | yes (served smoke) |
| `write_gates_files.py` | writes `tests/test_e2e_device.gates.json` and `tests/test_pcc_device.gates.json` from the v2 evaluation | no |
| `bench.py` | warm p50 / p90 of the traced Python call and its parts | yes |
| `profile_summary.py` | op tables from a device-profiler ops CSV | no |
| `make_demo.py` | the demo still in `media/`: observation, imagined frames, predicted chunk | `--backend tt`: yes |
| `container_smoke.sh` | serves one profile of the built package, runs `server/smoke_test.py` against it, always stops the container | yes |

`source.extra_code` ships `tt_cosmos3_policy`, `scripts` and `PYTHON.md`.
