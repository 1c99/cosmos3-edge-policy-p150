"""The two pre-freeze card checks of docs/PREREG_FAST_FRESH_2026-12-26.md section 2, on the seen gate sample
droid_000001_0088. They decide nothing about H; they show that the code implements the setting:
  - `fast` gives the action chunk of the diagnosis variant cand:und3+gen_mm (tensor_sha256 CAND_SHA);
  - `accurate` gives the record's output (device/accurate/eager) bit for bit: actions, action latents, every tap.

    python dev/prefreeze_check.py --data $D --record $D/device --out <new dir> --write <file outside the repo>

Each profile runs code/scripts/e2e_device.py (unchanged, eager, seed 0) in its own process under
`flock -n -E 75 ~/.p150.lock timeout <s> nice -n 10`, with the output folder as working directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import fresh_v2 as fv  # noqa: E402
from tt_cosmos3_policy._vendor.tt_med_common.refmanifest import tensor_sha256  # noqa: E402

SAMPLE = "droid_000001_0088"
CAND_SHA = "e537d05f7d2a00b1a0f07e6f233dfaa68e494e33708d954171bb9f017ef12329"  # diag speed.jsonl, eager == traced
BUSY = 75


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="holds samples/ and ttnn_cache/<profile>")
    ap.add_argument("--record", type=Path, required=True, help="the record's device/ folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=1500)
    a = ap.parse_args()
    if a.out.exists() or a.write.exists():
        sys.exit("--out or --write exists")
    s = a.out / "samples"
    s.mkdir(parents=True)
    for f in sorted((a.data / "samples").glob(f"{SAMPLE}*")):
        os.link(f, s / f.name)
    (s / "index.json").write_text(json.dumps({SAMPLE: "check"}) + "\n")
    doc = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md section 2 (pre-freeze checks; decide nothing about H)",
           "sample": SAMPLE, "head": fv.git(ROOT, "rev-parse", "HEAD"), "code_tree": fv.code_tree(ROOT),
           "code_problems_vs_fix": fv.code_problems(ROOT, "fix"), "rc": {}}
    for prof in ("fast", "accurate"):
        cmd = ["flock", "-n", "-E", str(BUSY), str(Path.home() / ".p150.lock"), "timeout", str(a.timeout), "nice",
               "-n", "10", sys.executable, str(ROOT / "code/scripts/e2e_device.py"), "--samples", str(s), "--out",
               str(a.out / "device"), "--profile", prof, "--mode", "eager", "--splits", "check", "--cache",
               str(a.data / "ttnn_cache" / prof)]
        with open(a.out / f"{prof}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=a.out, stdout=log, stderr=subprocess.STDOUT).returncode
        doc["rc"][prof] = rc
        if rc:
            doc["verdict"] = "BLOCKED-ON-CARD" if rc == BUSY else f"NOT COMPLETE ({prof} rc {rc})"
            break
    else:
        fast = torch.load(a.out / "device/fast/eager" / f"{SAMPLE}.pt", weights_only=False)
        acc = torch.load(a.out / "device/accurate/eager" / f"{SAMPLE}.pt", weights_only=False)
        rec = torch.load(a.record / "accurate/eager" / f"{SAMPLE}.pt", weights_only=False)
        doc["fast"] = {"actions_tensor_sha256": tensor_sha256(fast["actions"]), "expected": CAND_SHA}
        doc["fast"]["equal"] = doc["fast"]["actions_tensor_sha256"] == CAND_SHA
        doc["accurate"] = {"actions_tensor_sha256": tensor_sha256(acc["actions"]),
                           "record_actions_tensor_sha256": tensor_sha256(rec["actions"]),
                           "record_file_sha256": fv.sha256_file(a.record / "accurate/eager" / f"{SAMPLE}.pt"),
                           "equal_record_actions_latents_taps": fv.device_output_equal(acc, rec)}
        doc["verdict"] = "PASS" if doc["fast"]["equal"] and doc["accurate"]["equal_record_actions_latents_taps"] \
            else "FAIL"
    fv.write_once(a.write, fv.dump(doc))
    print(json.dumps(doc))
    if doc["verdict"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
