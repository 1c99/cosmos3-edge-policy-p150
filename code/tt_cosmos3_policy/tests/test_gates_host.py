import json
import math

import torch

from tt_cosmos3_policy import gates
from tt_cosmos3_policy._vendor.tt_med_common import gates_v2 as g2


def fake(seed=0, scale=0.0):
    g = torch.Generator().manual_seed(seed)
    base = torch.Generator().manual_seed(100)
    taps = {"latent_frame0": torch.randn(1, 48, 1, 33, 40, generator=base),
            "velocity_cond_vision": torch.randn(1, 48, 9, 33, 40, generator=base),
            "velocity_cond_action": torch.randn(33, 64, generator=base)}
    for i in gates.TAP_LAYERS:
        taps[f"und_kv_l{i}"] = torch.randn(150, 16, 128, generator=base)
    actions = torch.randn(32, 8, generator=base)
    noisy = {k: v + scale * torch.randn(v.shape, generator=g) for k, v in taps.items()}
    return {"taps": noisy, "actions": actions + scale * torch.randn(32, 8, generator=g)}


def test_metric_names_have_prereg_types():
    ov = gates.overrides()
    kinds = {m: g2.metric_type(m, ov) for m in gates.METRICS}
    assert kinds["joint_err_deg_max"] == "abs_deg" and kinds["gripper_abs_err"] == "abs_unitless"
    assert kinds["action_nrmse"] == "relative_error" and kinds["und_kv_l13_pcc"] == "similarity"
    assert all(g2.metric_type(c, ov) == g2.OUT_OF_ENVELOPE for c in gates.CONTROLS)


def test_identical_outputs_are_perfect():
    m = gates.sample_metrics(fake(), fake())
    assert all(abs(m[k] - 1.0) < 1e-12 for k in m if k.endswith("_pcc"))
    assert m["joint_err_deg_max"] == 0.0 and m["gripper_abs_err"] == 0.0


def test_joint_error_is_in_degrees():
    ref = fake()
    out = {"taps": ref["taps"], "actions": ref["actions"].clone()}
    out["actions"][5, 3] += math.pi / 180.0
    out["actions"][7, 7] += 0.25
    m = gates.action_metrics(out["actions"], ref["actions"])
    assert abs(m["joint_err_deg_max"] - 1.0) < 1e-4 and abs(m["gripper_abs_err"] - 0.25) < 1e-6


def test_worst_case_aggregation():
    agg = gates.worst([{"action_pcc": 0.99, "action_nrmse": 0.1}, {"action_pcc": 0.95, "action_nrmse": 0.05}])
    assert agg == {"action_pcc": 0.95, "action_nrmse": 0.1}
    assert math.isnan(gates.worst([{"action_pcc": float("nan")}, {"action_pcc": 1.0}])["action_pcc"])


def test_noise_envelope_rule_end_to_end():
    ref = fake()
    bf16 = gates.worst([gates.sample_metrics(fake(1, 0.05), ref)])
    good = gates.worst([gates.sample_metrics(fake(2, 0.05), ref)])
    bad = gates.worst([gates.sample_metrics(fake(3, 0.5), ref)])
    ok = g2.Ref("ok", "a" * 64)
    other = g2.Ref("ok", "b" * 64)
    res_good = gates.evaluate(gates.rows("accurate", "gate", good, bf16, ok, other))
    res_bad = gates.evaluate(gates.rows("accurate", "gate", bad, bf16, ok, other))
    assert g2.port_verdict(res_good) == g2.PASS
    assert g2.port_verdict(res_bad) == g2.FAIL
    assert gates.control_fails([r for r in res_bad if r.key.split("/")[-1] in gates.S4])


def test_split_ref_combines_samples():
    a, b = g2.Ref("ok", "1" * 64), g2.Ref("ok", "2" * 64)
    assert gates.split_ref([a, b]).status == "ok"
    assert gates.split_ref([a, g2.Ref("missing")]).status == "missing"
    assert gates.split_ref([a, b]).tensor_sha256 != gates.split_ref([b, a]).tensor_sha256


def test_overrides_file_is_valid_json():
    doc = json.loads(gates.OVERRIDES_FILE.read_text())
    assert set(doc["metrics"]) == {"trace_eager_actions_equal", *gates.CONTROLS}


def test_gates_files_keep_failures_out_of_gates():
    import re
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import write_gates_files as w

    def row(prof, split, metric, verdict, d, bound, kind):
        return {"key": f"{prof}/{split}/{metric}", "verdict": verdict, "type": kind, "d_device": d, "e_ref": 0.1,
                "bound": bound, "reason": "r"}

    rows = [row(p, s, "joint_err_deg_max", "PASS", 1.0, 2.0, "abs_deg") for p in ("accurate", "fast")
            for s in ("gate", "heldout")]
    rows += [row("accurate", "gate", "action_pcc", "PASS", 0.01, 0.02, "similarity"),
             row("fast", "gate", "action_pcc", "FAIL", 0.05, 0.02, "similarity"),
             row("accurate", "heldout", "action_pcc", "FAIL", 0.03, 0.02, "similarity"),
             row("fast", "heldout", "action_pcc", "FAIL", None, 0.02, "similarity"),
             row("accurate", "gate", "latent_pcc", "NO-DATA", None, None, "similarity")]
    docs = w.build(rows, "2026-12-15", "packaging/x.json")
    e2e, pcc_doc = docs[w.E2E], docs[w.PCC]
    gates_ = e2e["gates"]
    assert set(gates_) == {"gate.joint_err_deg_max", "heldout.joint_err_deg_max", "gate.action_pcc"}
    assert all(g["value_at_freeze"] >= g["threshold"] if g["direction"] == "min" else
               g["value_at_freeze"] <= g["threshold"] for g in gates_.values())
    assert gates_["gate.action_pcc"]["by_profile"] == {"accurate": 0.99, "fast": 0.95}
    known = e2e["known_failures"]
    assert set(known["accurate"]) == {"heldout.action_pcc"} and set(known["fast"]) == {"gate.action_pcc",
                                                                                         "heldout.action_pcc"}
    assert known["accurate"]["heldout.action_pcc"]["threshold"] == 0.98 and known["fast"]["heldout.action_pcc"][
        "value"] is None
    assert pcc_doc["not_frozen"] == {"accurate": {"gate.latent_pcc": {"verdict": "NO-DATA", "reason": "r"}}}
    key = re.compile(r"(?:(\w+@[0-9a-f]{7,40}):)?(\w+:)?(sample|gate|heldout)\.\w+")
    assert all(key.fullmatch(k) for k in gates_)
