"""Device end to end on one p150: each gate-split observation through the policy against its fp32 CPU reference,
checked with the v2 bounds of test_e2e_device.gates.json; and trace equals eager on the first one.

Needs ttnn, a p150 and the evaluation data: COSMOS3_POLICY_SAMPLES (prepare_droid.py output) and
COSMOS3_POLICY_REFS (make_refs.py output with fp32/<sample>.pt). Runs the `accurate` profile unless
COSMOS3_POLICY_PROFILE says otherwise.
"""

import json
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.device

GATES = Path(__file__).with_name("test_e2e_device.gates.json")


def env_dirs():
    s, r = os.environ.get("COSMOS3_POLICY_SAMPLES"), os.environ.get("COSMOS3_POLICY_REFS")
    if not (s and r):
        pytest.skip("COSMOS3_POLICY_SAMPLES and COSMOS3_POLICY_REFS not set")
    return Path(s), Path(r)


def thresholds(profile: str, split: str) -> tuple[dict, set]:
    """{metric: gate} of `split` for `profile`, and the metrics recorded as v2 failures of that profile. A failing
    row of the default profile is not under "gates"; its unchanged threshold sits under "known_failures"."""
    doc = json.loads(GATES.read_text())
    failures = doc.get("known_failures", {})
    rows = {**failures.get(doc["default_profile"], {}), **failures.get(profile, {}), **doc["gates"]}
    in_split = lambda keys: {k.split(".", 1)[1] for k in keys if k.startswith(f"{split}.")}  # noqa: E731
    return ({m: rows[f"{split}.{m}"] for m in in_split(rows)}, in_split(failures.get(profile, {})))


def passes(value: float, gate: dict) -> bool:
    return value >= gate["threshold"] if gate["direction"] == "min" else value <= gate["threshold"]


def test_gate_split_meets_its_bounds_and_trace_equals_eager():
    pytest.importorskip("ttnn")
    samples_dir, refs = env_dirs()
    from tt_cosmos3_policy import gates
    from tt_cosmos3_policy._vendor.tt_med_common.device import open_p150
    from tt_cosmos3_policy.api import Cosmos3Policy
    from tt_cosmos3_policy.host import samples
    from tt_cosmos3_policy.tt.pipeline import TRACE_REGION

    profile = os.environ.get("COSMOS3_POLICY_PROFILE", "accurate")
    gate, known = thresholds(profile, "gate")
    names = samples.names(samples_dir, "gate")
    outs = {}
    with open_p150(trace_region_size=TRACE_REGION) as dev:
        for traced in (False, True):
            policy = Cosmos3Policy.from_pretrained("tt", profile, traced=traced, device=dev)
            for name in (names if not traced else names[:1]):
                obs, _ = samples.load(samples_dir, name)
                outs[(name, traced)] = policy(obs, seed=0).actions
            policy.close()
            del policy
    assert torch.equal(outs[(names[0], False)], outs[(names[0], True)]), "trace != eager"
    per = [gates.action_metrics(outs[(n, False)], torch.load(refs / "fp32" / f"{n}.pt", weights_only=False)["actions"])
           for n in names]
    worst = gates.worst(per)
    missed = {m: (worst[m], g["threshold"]) for m, g in gate.items() if m in worst and not passes(worst[m], g)}
    bad = {m: v for m, v in missed.items() if m not in known}
    assert not bad, f"gate split misses {bad}"
    if known & set(worst):
        pytest.xfail(f"recorded v2 failures of {profile} on the gate split: {sorted(known & set(worst))}")
