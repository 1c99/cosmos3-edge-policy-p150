# Changelog

All notable changes to this port are listed here, per [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section
  4(d)).
- The `test` extra installs the server packages its host tests import, so CI runs them.
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.1.0] - 2026-12-23

First public release. The device results are of 2026-12-15, scored on 2026-12-17.

- Cosmos3-Edge-Policy-DROID on one p150: both towers in TTNN (und prefill, 8 gen passes per chunk), eager and traced,
  profiles `accurate` and `fast`; host request transform, one-frame VAE encode, UniPC loop.
- fp32 and bf16 CPU references with diffusers 0.43.0 on the test PC; pre-registered v2 gates on 16 DROID
  observations; four negative controls; trace equals eager.
- FastAPI server (`/predict`, `/rollout`), Python API, smoke test, demo still.
- Gate files: one key per row (`<split>.<metric>`) with `by_profile`; a failing row of the default profile sits under
  `known_failures` with its unchanged threshold, and rows without a bound are listed under `not_frozen`.
  `write_gates_files.py` refuses to overwrite frozen gate files, and the device e2e test xfails on recorded failures.
- `finalize_v2.sh` stops on any failing step, exits non-zero when a served smoke test fails, and refuses to run when
  the reference code differs from the reference commit unless that diff's sha256 is passed as reviewed.
- v2 verdicts (2026-12-17, `gates_v2.json`): `accurate` 26 of 26 rows pass, `fast` 21 of 26; four negative
  controls fail as required; trace equals eager in both profiles. The card states the five fast failures as
  limitations; its tables come from `code/scripts/card_tables.py`.
