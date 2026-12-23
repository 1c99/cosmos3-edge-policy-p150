"""The port's v2 gate rows (docs/GATES_PREREG.md): per-sample stage metrics against ref_fp32, worst case over a
split, then tt_med_common.gates_v2 for the verdict.

An output is a dict with `actions` [32, 8] and `taps` holding `latent_frame0`, `und_kv_l{0,13,27}`,
`velocity_cond_vision` and `velocity_cond_action`, the same keys for the device, ref_fp32 and ref_bf16.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from tt_cosmos3_policy._vendor.tt_med_common import gates_v2 as g2
from tt_cosmos3_policy._vendor.tt_med_common.metrics import nrmse, pcc

TAP_LAYERS = (0, 13, 27)
S4 = ("action_pcc", "action_nrmse", "joint_err_deg_max", "gripper_abs_err")
METRICS = ("latent_pcc", "latent_nrmse", *(f"und_kv_l{i}_pcc" for i in TAP_LAYERS), "velocity_video_pcc",
           "velocity_action_pcc", "velocity_video_nrmse", "velocity_action_nrmse", *S4)
CONTROLS = ("control_domain_7", "control_state_zero", "control_prompt_swap", "control_head_permuted")
OVERRIDES_FILE = Path(__file__).resolve().parents[2] / "eval" / "gates_v2.metrics.json"


def overrides() -> dict:
    doc = json.loads(OVERRIDES_FILE.read_text())
    return {k: v["type"] for k, v in doc["metrics"].items()}


def action_metrics(actions: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    a, r = actions.double(), ref.double()
    return {"action_pcc": pcc(r, a), "action_nrmse": nrmse(r, a),
            "joint_err_deg_max": float((a[:, :7] - r[:, :7]).abs().max() * 180.0 / math.pi),
            "gripper_abs_err": float((a[:, 7] - r[:, 7]).abs().max())}


def sample_metrics(out: dict, ref: dict) -> dict[str, float]:
    t, rt = out["taps"], ref["taps"]
    m = {"latent_pcc": pcc(rt["latent_frame0"], t["latent_frame0"]),
         "latent_nrmse": nrmse(rt["latent_frame0"], t["latent_frame0"])}
    for i in TAP_LAYERS:
        m[f"und_kv_l{i}_pcc"] = pcc(rt[f"und_kv_l{i}"], t[f"und_kv_l{i}"])
    for name, key in (("video", "velocity_cond_vision"), ("action", "velocity_cond_action")):
        m[f"velocity_{name}_pcc"] = pcc(rt[key], t[key])
        m[f"velocity_{name}_nrmse"] = nrmse(rt[key], t[key])
    m.update(action_metrics(out["actions"], ref["actions"]))
    return m


def worst(per_sample: list[dict]) -> dict[str, float]:
    """Worst case over samples: min of similarities, max of errors; NaN anywhere stays NaN."""
    out = {}
    for k in per_sample[0]:
        vals = [s[k] for s in per_sample]
        if any(not math.isfinite(v) for v in vals):
            out[k] = float("nan")
        elif g2.metric_type(k) in ("similarity", "agreement"):
            out[k] = min(vals)
        else:
            out[k] = max(vals)
    return out


def split_ref(refs: list[g2.Ref]) -> g2.Ref:
    """One Ref for a split: the first non-ok status of its samples, else ok with a digest over the sample digests."""
    for r in refs:
        if r.status != "ok":
            return r
    h = hashlib.sha256("".join(r.tensor_sha256 for r in refs).encode()).hexdigest()
    return g2.Ref("ok", h)


def rows(profile: str, split: str, device: dict, bf16: dict, fp32_ref: g2.Ref, bf16_ref: g2.Ref,
         metrics=METRICS) -> list[g2.Row]:
    return [g2.Row(f"{profile}/{split}/{m}", m, device.get(m), bf16.get(m), fp32_ref, bf16_ref) for m in metrics]


def evaluate(rows_: list[g2.Row]) -> list[g2.Result]:
    ov = overrides()
    return [g2.evaluate(r, ov) for r in rows_]


def control_fails(results: list[g2.Result]) -> bool:
    """A negative control behaves as required when at least one of its S4 rows is FAIL."""
    return any(r.verdict == g2.FAIL for r in results)


def result_dict(r: g2.Result) -> dict:
    return {"key": r.key, "verdict": r.verdict, "type": r.type, "d_device": r.d_device, "e_ref": r.e_ref,
            "bound": r.bound, "reason": r.reason}
