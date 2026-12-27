"""The base-tag seen check before the freeze (docs/PREREG_FAST_FRESH_2026-12-26.md section 2). It decides nothing
about H. Each base attempt after the freeze first runs the seen sample droid_000001_0088 from BASE_CLONE and needs
the chunk pinned in fresh_v2.SEEN_ACTIONS; the pins come from the record's 12-15 files. This runs that seen step
today, on today's setup, from a scratch clone at BASE, for both profiles:
  - `fast_base` must give `SEEN_ACTIONS["fast_base"]`, and `accurate_base` `SEEN_ACTIONS["accurate_base"]`
    (refmanifest.tensor_sha256 of the action chunk);
  - each output must equal the record's (device/<profile>/eager) in the action chunk, the action latents and every
    tap (device_output_equal).

    python dev/base_seen_check.py --clone <scratch clone at BASE> --data $D --record $D/device --out <new dir> \
        --write <file outside the repo>

Each profile runs the clone's code/scripts/e2e_device.py (unchanged, eager) as the device step's seen step does:
`--splits seen`, the ttnn cache $D/ttnn_cache/<profile>, under `flock -n -E 75 ~/.p150.lock timeout <s> nice -n 10`,
with the output folder as working directory.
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

BUSY = 75


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", type=Path, required=True, help="a clean clone at BASE")
    ap.add_argument("--data", type=Path, required=True, help="holds samples/ and ttnn_cache/<profile>")
    ap.add_argument("--record", type=Path, required=True, help="the record's device/ folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=1500)
    a = ap.parse_args()
    if a.out.exists() or a.write.exists():
        sys.exit("--out or --write exists")
    problems = fv.code_problems(a.clone, "base")
    if fv.git(a.clone, "rev-parse", "HEAD") != fv.BASE or fv.git(a.clone, "status", "--porcelain"):
        problems.append("the clone is not a clean checkout of BASE")
    seen_in = a.out / "seen_samples"
    seen_in.mkdir(parents=True)
    for name, want in fv.SEEN_FILES.items():
        src = a.data / "samples" / name
        if not src.is_file() or fv.sha256_file(src) != want:
            problems.append(f"{name}: not the pinned seen file")
        else:
            os.link(src, seen_in / name)
    if problems:
        sys.exit("\n".join(problems))
    (seen_in / "index.json").write_text(json.dumps({fv.SEEN: "seen"}) + "\n")
    doc = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md section 2 (pre-freeze checks; decide nothing about H)",
           "sample": fv.SEEN, "tool_head": fv.git(ROOT, "rev-parse", "HEAD"), "tool_code_tree": fv.code_tree(ROOT),
           "clone_head": fv.git(a.clone, "rev-parse", "HEAD"), "clone_code_tree": fv.code_tree(a.clone),
           "base_code_tree": fv.code_tree(ROOT, fv.BASE), "tt_metal": fv.tt_metal_state(),
           "python": fv.python_state(), "env": {k: fv.tilde(os.environ[k]) for k in fv.ENV_KEYS if k in os.environ},
           "started": fv.now(), "rc": {}, "cache": {}}
    for prof in ("fast", "accurate"):
        cache = a.data / "ttnn_cache" / prof
        cmd = ["flock", "-n", "-E", str(BUSY), str(fv.LOCK), "timeout", str(a.timeout), "nice", "-n", "10",
               sys.executable, str(a.clone / "code/scripts/e2e_device.py"), "--samples", str(seen_in), "--out",
               str(a.out / "seen"), "--profile", prof, "--mode", "eager", "--cache", str(cache), "--splits", "seen"]
        doc.setdefault("cmds", {})[prof] = [fv.tilde(c) for c in cmd]
        doc["cache"][prof] = {"before": fv.cache_state(cache)}
        with open(a.out / f"base_{prof}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=a.out, stdout=log, stderr=subprocess.STDOUT).returncode
        doc["cache"][prof]["after"] = fv.cache_state(cache)
        doc["rc"][prof] = rc
        if rc:
            doc["verdict"] = "BLOCKED-ON-CARD" if rc == BUSY else f"NOT COMPLETE ({prof} rc {rc})"
            break
    else:
        doc["verdict"] = "PASS"
        for prof in ("fast", "accurate"):
            tag = f"{prof}_base"
            got = torch.load(a.out / "seen" / prof / "eager" / f"{fv.SEEN}.pt", weights_only=False)
            rec_p = a.record / prof / "eager" / f"{fv.SEEN}.pt"
            rec = torch.load(rec_p, weights_only=False)
            doc[tag] = {"actions_tensor_sha256": tensor_sha256(got["actions"]), "pinned": fv.SEEN_ACTIONS[tag],
                        "record_file_sha256": fv.sha256_file(rec_p),
                        "equal_record_actions_latents_taps": fv.device_output_equal(got, rec)}
            doc[tag]["equal_pin"] = doc[tag]["actions_tensor_sha256"] == fv.SEEN_ACTIONS[tag]
            if not (doc[tag]["equal_pin"] and doc[tag]["equal_record_actions_latents_taps"]):
                doc["verdict"] = "FAIL"
    doc["finished"] = fv.now()
    fv.write_once(a.write, fv.dump(doc))
    print(json.dumps({k: doc.get(k) for k in ("verdict", "rc", "fast_base", "accurate_base")}))
    if doc["verdict"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
