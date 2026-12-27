# Diagnosis of the `fast` profile's v2 FAIL rows, 2026-12-26 (not a gate)

DIAGNOSIS ON ALREADY-SEEN ROWS. Every run here uses the record's 16 samples (gate + heldout of
`docs/GATES_PREREG.md`) and the existing ref_fp32 / ref_bf16 files, read only. It selects a candidate and decides
nothing. The v2 verdict on record (`../gates_v2.json`, 2026-12-15) is unchanged; no gate, bound, prereg or reference
file was edited.

Code: `dev/fast_profile_diag.py` on branch `diag/fast-profile-2026-12-26` (base `4c469fc`), run from a separate
clone on the test PC (p150a, tt-metal `18b718f8`, worker dispatch), eager, seed 0, each card run under
`flock -n ~/.p150.lock timeout ... nice -n 10`. Each variant is the `fast` model with some precision fields set to
their `accurate` value, separately for the und tower and the gen tower (`fast_profile_diag.py list`).

| file | what |
|---|---|
| `accuracy.round0_smoke.json` | `fast` and `both:all` only: the harness reproduces the record bit for bit (16/16 each) |
| `accuracy.round1.json` | 20 variants: single fields per tower and both towers, leave-one-out in the und tower |
| `accuracy.round2.json` | 5 combinations picked from round 1, plus `fast` and `both:all` again (identical metrics) |
| `speed.jsonl` | traced timing blocks, alternating variants, one gate sample, 2 warm-up + 10 requests each |
| `logs/`, `scripts/` | run logs and the two runner scripts |

Script sha256: round 0 and 1 `4fb775363eb7cc627bd7f9c1486f5363ff234dd5490fb766ff901ebbcd51e923`; round 2 and
speed `34c48b5b350015d4bf4ccbe3bc7278a760a6ee9f43ff7c0360d0ab93c7774525` (adds 5 combination variants and the traced
speed mode).

Each accuracy file holds, per variant, the knobs of both towers, the per-sample metrics of `gates.sample_metrics`,
the v2 rows of `gates.rows` / `gates.evaluate` with `ratio = d_device / bound`, and whether the outputs equal the
record's `device/{fast,accurate}/eager` files bit for bit.
