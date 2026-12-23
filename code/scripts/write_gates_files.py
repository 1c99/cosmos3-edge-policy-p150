"""Write the device gates files (tests/test_e2e_device.gates.json for the S4 action rows, tests/test_pcc_device.gates.json
for the S1 to S3 stage rows) from the v2 evaluation (eval_gates.py output).

Each threshold is the pre-registered v2 bound (docs/GATES_PREREG.md: K * e_ref + floor, with e_ref from the bf16 CPU
reference), written in the metric's own units: 1 - bound for a PCC (direction min), the bound itself for an error
(direction max). The bound depends only on the references, so one key `<split>.<metric>` holds both profiles:
`value_at_freeze` is the default profile's worst case on the split and `by_profile` every profile's. A row the default
profile failed is not under `gates`: it is under `known_failures[profile]` with its unchanged threshold, as is every
failing row of another profile. A row without a bound (NO-DATA, INCONCLUSIVE) is listed under `not_frozen`.

    python code/scripts/write_gates_files.py packaging/evidence/p150/wavefive-r7-9700x/gates_v2.json --frozen-at DATE
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cosmos3_policy import gates  # noqa: E402

TESTS = Path(__file__).resolve().parents[1] / "tt_cosmos3_policy" / "tests"
E2E, PCC = "test_e2e_device.gates.json", "test_pcc_device.gates.json"
DEFAULT_PROFILE = "accurate"
SIM = ("similarity", "agreement")
NOTE = ("v2 bounds of docs/GATES_PREREG.md (K = 1.5 times the bf16 CPU reference's distance to the fp32 CPU reference, "
        "plus the type floor), written in metric units and the same for every profile; value_at_freeze is the "
        f"default profile's ({DEFAULT_PROFILE}) worst case on the split, by_profile every profile's. A row the default "
        "profile failed sits under known_failures with its unchanged threshold, and its v2 verdict stays FAIL; "
        "known_failures also lists the failing rows of the other profiles. not_frozen lists the rows without a bound "
        "(NO-DATA, INCONCLUSIVE). Written by code/scripts/write_gates_files.py; never loosened.")


def build(rows: list[dict], frozen_at: str, source: str) -> dict[str, dict]:
    docs = {name: {"version": 1, "note": NOTE, "default_profile": DEFAULT_PROFILE, "gates": {},
                   "known_failures": {}, "not_frozen": {}} for name in (E2E, PCC)}
    by_key: dict[tuple[str, str], dict[str, dict]] = {}
    for row in rows:
        profile, split, metric = row["key"].split("/")
        by_key.setdefault((split, metric), {})[profile] = row
    for (split, metric), profs in by_key.items():
        key = f"{split}.{metric}"
        doc = docs[E2E if metric in gates.S4 else PCC]
        for prof, row in profs.items():
            if row["bound"] is None:
                doc["not_frozen"].setdefault(prof, {})[key] = {"verdict": row["verdict"], "reason": row["reason"]}
        frozen = {p: r for p, r in profs.items() if r["bound"] is not None}
        if not frozen:
            continue
        bounds = {r["bound"] for r in frozen.values()}
        assert len(bounds) == 1, f"{key}: profiles disagree on the bound {bounds}"
        sim = next(iter(frozen.values()))["type"] in SIM
        to_metric = (lambda d: 1.0 - d) if sim else (lambda d: d)
        threshold, direction = to_metric(bounds.pop()), "min" if sim else "max"
        values = {p: None if r["d_device"] is None else to_metric(r["d_device"]) for p, r in frozen.items()}
        for prof, r in frozen.items():
            if r["verdict"] != "PASS":
                doc["known_failures"].setdefault(prof, {})[key] = {
                    "value": values[prof], "threshold": threshold, "direction": direction, "verdict": r["verdict"]}
        default = frozen.get(DEFAULT_PROFILE)
        if default is not None and default["verdict"] == "PASS":
            doc["gates"][key] = {"threshold": threshold, "direction": direction, "metric": metric,
                                 "type": default["type"], "e_ref": default["e_ref"], "frozen_at": frozen_at,
                                 "value_at_freeze": values[DEFAULT_PROFILE], "by_profile": values, "source": source}
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence", type=Path)
    ap.add_argument("--frozen-at", required=True)
    a = ap.parse_args()
    existing = [n for n in (E2E, PCC) if (TESTS / n).exists()]
    if existing:
        sys.exit(f"refusing to overwrite frozen gates files {existing}; a new freeze needs a new prereg version")
    rel = a.evidence.as_posix()
    rel = rel[rel.index("packaging/"):] if "packaging/" in rel else rel
    for name, doc in build(json.loads(a.evidence.read_text())["rows"], a.frozen_at, rel).items():
        (TESTS / name).write_text(json.dumps(doc, indent=1) + "\n")
        print(name, len(doc["gates"]), "gates,", sum(map(len, doc["known_failures"].values())), "known failures,",
              sum(map(len, doc["not_frozen"].values())), "not frozen")


if __name__ == "__main__":
    main()
