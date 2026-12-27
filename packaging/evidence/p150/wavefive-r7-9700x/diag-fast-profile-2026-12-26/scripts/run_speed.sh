#!/usr/bin/env bash
# alternating traced timing blocks; usage: run_speed.sh <out.jsonl> <rounds> <variant>...
set -u
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd ~/diag/cosmos3-fast
OUT="$1"; ROUNDS="$2"; shift 2
echo "$(date -Is) start commit $(git rev-parse HEAD)"; sha256sum dev/fast_profile_diag.py
for r in $(seq 1 "$ROUNDS"); do
  for v in "$@"; do
    for i in $(seq 1 60); do
      l=$(cut -d" " -f1 /proc/loadavg)
      awk -v l="$l" "BEGIN{exit !(l < 2.5)}" && break
      sleep 15
    done
    echo "$(date -Is) round $r $v load1=$(cut -d" " -f1 /proc/loadavg)"
    for j in $(seq 1 30); do flock -n ~/.p150.lock true && break; echo "lock busy; wait 60 s"; sleep 60; done
    flock -n ~/.p150.lock timeout 900 nice -n 10 python -W ignore dev/fast_profile_diag.py speed \
      --data ~/diag/cosmos3-fast/data --variant "$v" --out "$OUT" 2>&1 | grep -v AutoencoderKLWan
    rc=${PIPESTATUS[0]}
    echo "rc=$rc"
  done
done
echo "$(date -Is) SPEEDDONE"
