# Fresh check of the `fast`-profile change (2026-12-27)

**The record comes first.** The v2 result on record (2026-12-15) stays **FAIL**: `accurate` passed 26 of 26 rows,
`fast` passed 21 of 26.

This folder holds a separate check, pre-registered in
[`docs/PREREG_FAST_FRESH_2026-12-26.md`](../../../../../docs/PREREG_FAST_FRESH_2026-12-26.md) and frozen at `05ac683`
before any download. 16 new DROID samples; each device output against the fp32 CPU reference under the v2 bound.
**H PASS:** `fast_fix` passes all 26 rows, worst at 0.77 of its bound; `accurate_fix` equals `accurate_base` bit for
bit; `fast_base` fails 5 rows (the und key and value rows at 4.6 to 5.7 times their bounds, and fresh_b
`velocity_video_pcc`). Every tag completed on its first attempt. No task success is measured.

`fix` is the changed `fast` or `accurate`; `base` is the code before the change.

## Files

| file | what it is |
|---|---|
| `results.json` | the result: every row, per-sample distances, attempts and the verdict |
| `selection.json` | the rule and the choice of the fresh samples |
| `sample_manifest.json` | the fetched and extracted samples with their hashes |
| `hub_sha256.json` | the expected hashes of the dataset files |
| `hub_paths_info.raw.json` | the raw Hub answer those hashes come from |
| `hub_method_check.raw.json` | the raw Hub answer of the check of that method |
| `gripper_risk_seen.json` | a gripper estimate on already-seen samples; not a result |
| `seen_record_outputs.json` | hashes of the record's seen-sample outputs, taken before the freeze |
| `reference_manifest.v2.json` | the fp32 and bf16 CPU reference files and their hashes |
| `prefreeze/` | the checks run before the freeze, with their logs |
| `step_runs/` | the fetch and extract run records |
| `reference_runs/` | the reference and manifest run records |
| `device_runs/` | the start and end records of the four device tags |

## Departures from the working rules

Three departures are disclosed, one of them (D3) from a rule of the pre-registration. None changed a record. D1: the `fast_fix` step started at a 1-minute load of 7.40, above the lead's own limit of 7 (not a rule of the pre-registration); the check of the load ran in a separate call and raced the start. This is an accuracy check, not a speed run. D2: while `fast_fix` ran, the lead edited its wrapper script in place for a few seconds and then restored the exact bytes; the wrapper was blocked in its Python child the whole time, and the tool had committed its records before the wrapper went on. D3: the lead's hand-off checks ran `git status` in the registered checkout between steps, which section 4 of the pre-registration rules out; no index lock was left, and every later step's index-lock guard passed.
