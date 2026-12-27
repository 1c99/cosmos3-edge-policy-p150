# Speed of the fixed `fast` profile, 2026-12-27, on the test PC

Label: quiet host. The order, the statistic and the quiet label were fixed before any number: 4 rounds ABC CBA ABC CBA, one process per block,
`code/scripts/bench.py --n 10 --warmup 2`, on one gate sample. A = new `fast` (commit 4ed8674), B = old `fast` and
C = `accurate` (both commit 4c469fc). The published figure per setting is the median over its 4 blocks of the block
p50 of the Python call. Before each block the run waited until the 1-minute load was below 1.5, no other job held
the RAM lock and the long bf16 reference job was inactive. Every block: `r<round>.<A|B|C>.json`; load and jobs at each
block: `blocks.log`. The commit names are development commits; the released `code/` differs from 4ed8674 only in the
version string and the fresh-check tool and its tests (with their `conftest.py`).

A run of the same 12 blocks earlier on the same day was disturbed (1-minute load at block start 2.18 to 5.47), so it was
not quiet. No figure on any page uses its numbers; its blocks are in
[speed-2026-12-27-disturbed](../speed-2026-12-27-disturbed/README.md), because the speed rule publishes every block. The
wait before each block, and this second session, were added after that run.

Medians over 4 blocks of the block p50, with the range, in ms. `vae_encode_ms` is the camera encode, which runs on the
host CPU.

| setting | `python_call_total` | `policy_ms` | `denoise_total_ms` | `vae_encode_ms` |
|---|---:|---:|---:|---:|
| A: new `fast` | 2632.6 (2619.7 to 2641.5) | 1927.9 (1926.5 to 1928.6) | 1865.8 (1864.1 to 1866.0) | 700.5 (686.4 to 713.9) |
| B: old `fast` | 2510.3 (2501.6 to 2519.0) | 1796.1 (1793.3 to 1798.6) | 1735.7 (1732.3 to 1738.7) | 709.9 (701.2 to 717.2) |
| C: `accurate` | 3175.7 (3167.3 to 3202.9) | 2471.5 (2470.2 to 2476.1) | 2407.6 (2406.2 to 2411.4) | 701.9 (696.0 to 713.5) |

Ratios the rule asks for, between these three settings on the same card (medians above; over 1 means A takes longer):

| ratio | `python_call_total` | `policy_ms` | `denoise_total_ms` |
|---|---:|---:|---:|
| A / B: new `fast` against old `fast` | 1.049 | 1.073 | 1.075 |
| A / C: new `fast` against `accurate` | 0.829 | 0.780 | 0.775 |
