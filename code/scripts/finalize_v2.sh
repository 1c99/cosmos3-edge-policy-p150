#!/usr/bin/env bash
# The v2 evaluation once every reference exists, on the PC that holds the data (run from the repo root):
# manifest, gate rows, gate files, the shipped sample's reference, the served smoke test in both profiles, and the
# card tables. Card-lock and RAM-lock etiquette of the shared PC apply: the served smoke takes ~/.p150.lock per
# profile. D defaults to ~/data/cosmos3-edge-policy-p150 (samples/, refs/, device/, ttnn_cache/).
#
#   bash code/scripts/finalize_v2.sh <commit whose code made the references>
#
# The reference code files may differ between that commit and HEAD only by a diff someone has read: its sha256 must
# be passed as REVIEWED_REF_CODE_DIFF, and the diff is kept as evidence. Any failing step stops the script; a failed
# served smoke test makes it exit non-zero after the card tables.
set -euo pipefail
D="${COSMOS3_POLICY_DATA:-$HOME/data/cosmos3-edge-policy-p150}"
E=packaging/evidence/p150/wavefive-r7-9700x
REF_COMMIT="${1:?usage: finalize_v2.sh <reference commit>}"
REF_CODE=(code/tt_cosmos3_policy/reference/model.py code/tt_cosmos3_policy/host/request.py
          code/tt_cosmos3_policy/host/sampler.py code/tt_cosmos3_policy/host/samples.py
          code/tt_cosmos3_policy/arch.py code/scripts/make_refs.py)

diff=$(git diff --no-color --diff-algorithm=myers "$REF_COMMIT" HEAD -- "${REF_CODE[@]}")
if [ -n "$diff" ]; then
  sha=$(printf '%s\n' "$diff" | sha256sum | cut -c1-64)
  if [ "${REVIEWED_REF_CODE_DIFF:-}" != "$sha" ]; then
    printf '%s\n' "$diff" >&2
    echo "reference code changed since $REF_COMMIT (diff above, sha256 $sha); read it, then rerun with REVIEWED_REF_CODE_DIFF=$sha" >&2
    exit 1
  fi
  mkdir -p "$E"
  printf '%s\n' "$diff" > "$E/reference_code_diff.$REF_COMMIT.patch"
fi

n32=$(find "$D/refs/fp32" -maxdepth 1 -name '*.pt' | wc -l); n16=$(find "$D/refs/bf16" -maxdepth 1 -name '*.pt' | wc -l)
[ "$n32" -eq 16 ] && [ "$n16" -eq 16 ] || { echo "references: $n32 fp32, $n16 bf16 of 16 each" >&2; exit 1; }
"$D/refenv/bin/python" -W ignore code/scripts/make_refs.py --manifest --samples "$D/samples" --out "$D/refs" \
  --write "$E/reference_manifest.v2.json" --port-commit "$REF_COMMIT"
python -W ignore code/scripts/eval_gates.py --refs "$D/refs" --device "$D/device" --samples "$D/samples" \
  --manifest "$E/reference_manifest.v2.json" --out "$E/gates_v2.json"
python -W ignore code/scripts/write_gates_files.py "$E/gates_v2.json" --frozen-at "$(date +%F)"
python - "$D" "$E" <<'PY'
import json, sys, torch
d, e = sys.argv[1], sys.argv[2]
rows = {r["key"]: r for r in json.load(open(f"{e}/gates_v2.json"))["rows"]}
r = torch.load(f"{d}/refs/fp32/droid_000016_0058.pt", weights_only=False)
json.dump({"sample": "droid_000016_0058", "seed": 0, "split": "heldout",
           "actions": [[round(float(x), 7) for x in row] for row in r["actions"]],
           "bounds": {m: rows[f"accurate/heldout/{m}"]["bound"] for m in ("joint_err_deg_max", "gripper_abs_err")},
           "source": "fp32 CPU reference (code/scripts/make_refs.py); bounds: the accurate held-out v2 bounds"},
          open("code/tt_cosmos3_policy/samples/droid_000016_0058.reference.json", "w"), indent=1)
PY
mkdir -p "$E/served"
smoke_failed=()
for P in accurate fast; do
  flock ~/.p150.lock timeout 1500 bash -c "
    COSMOS3_POLICY_BACKEND=tt COSMOS3_POLICY_PROFILE=$P COSMOS3_POLICY_TRACE=1 COSMOS3_POLICY_CACHE=$D/ttnn_cache/$P \
      PYTHONPATH=code python -W ignore -m uvicorn --host 127.0.0.1 --port 20517 --lifespan on \
      tt_cosmos3_policy.server.app:app > /tmp/cosmos3_server_$P.log 2>&1 &
    S=\$!
    python3 code/tt_cosmos3_policy/server/smoke_test.py --url http://127.0.0.1:20517 --wait 900 --expect-backend tt \
      --profile $P --out $E/served/smoke.$P.json
    rc=\$?
    kill -TERM \$S; wait \$S || true
    exit \$rc" || smoke_failed+=("$P")
done
python code/scripts/card_tables.py "$E"
if [ ${#smoke_failed[@]} -gt 0 ]; then
  echo "served smoke test failed: ${smoke_failed[*]}" >&2
  exit 1
fi
