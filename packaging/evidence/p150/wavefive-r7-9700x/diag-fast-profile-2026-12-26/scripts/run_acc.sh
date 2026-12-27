#!/usr/bin/env bash
# diagnosis run on already-seen rows; usage: run_acc.sh <outdir> [variants...]
set -u
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd ~/diag/cosmos3-fast
OUT="$1"; shift
echo "$(date -Is) start commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum dev/fast_profile_diag.py
flock -n ~/.p150.lock timeout 3600 nice -n 10 python -W ignore dev/fast_profile_diag.py accuracy \
  --data ~/diag/cosmos3-fast/data --record ~/data/cosmos3-edge-policy-p150/device --out "$OUT" ${1:+--variants "$@"}
echo "$(date -Is) rc=$?"
