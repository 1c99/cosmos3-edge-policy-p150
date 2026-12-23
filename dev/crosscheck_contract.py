"""Cross-check the port's DROID request transform against the upstream code it reproduces.

Runs in the reference venv with a checkout of NVIDIA cosmos-framework (OpenMDW-1.1) at the pinned commit on
sys.path. Pure-Python pieces are imported from upstream and compared with the port's host functions:

  1. canvas: find_closest_target_size + reflection_pad_to_target on the 33-frame uint8 clip, frame 0, x/127.5-1
  2. caption: ActionPromptJsonFormatter (concat_view + the server's view description), json.dumps
  3. sequence plan: build_sequence_plan_from_mode("wam", 33, 33) -> action row 0 clean, offset 0
  4. positions: diffusers 0.43.0 get_3d_mrope_ids_{text,vae}_tokens with that offset
  5. tokens: diffusers 0.43.0 Cosmos3OmniPipeline.tokenize_prompt for the empty uncond prompt

    python dev/crosscheck_contract.py --upstream <cosmos-framework checkout> --snapshot <HF snapshot> --sample <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.upstream))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from tt_cosmos3_policy.arch import CONCAT_VIEW_DESCRIPTION, DROID
    from tt_cosmos3_policy.host import request as rq
    from tt_cosmos3_policy.host import samples

    results = {}
    name = samples.names(a.samples, "gate")[0]
    obs, _ = samples.load(a.samples, name)
    img = rq.observation_image(obs.image)

    from cosmos_framework.datasets.generator.action.utils.json_formatter import ActionPromptJsonFormatter
    from cosmos_framework.datasets.generator.action.utils.transforms import (
        build_sequence_plan_from_mode, find_closest_target_size, reflection_pad_to_target)

    video = torch.zeros((3, DROID.rows, DROID.image_h, DROID.image_w), dtype=torch.uint8)
    video[:, 0] = torch.from_numpy(img.copy()).permute(2, 0, 1)
    tw, th = find_closest_target_size(DROID.image_h, DROID.image_w, "480")
    d = {"video": video[:, :2].clone()}
    reflection_pad_to_target(d, ["video"], keep_aspect_ratio=True, target_w=tw, target_h=th)
    up_px = d["video"][:, 0].float().div(127.5).sub(1.0)
    results["canvas_size"] = [th, tw]
    results["canvas_equal"] = bool(torch.equal(up_px, rq.canvas_pixels(obs.image)[0, :, 0]))
    results["image_size"] = d["image_size"].tolist()

    dd = {"ai_caption": obs.prompt, "video": video, "action": torch.zeros(DROID.rows, 8),
          "conditioning_fps": torch.tensor(DROID.fps, dtype=torch.long), "mode": "wam",
          "viewpoint": "concat_view", "additional_view_description": CONCAT_VIEW_DESCRIPTION,
          "image_size": d["image_size"]}
    up_caption = json.dumps(ActionPromptJsonFormatter()(dd)["ai_caption"])
    results["caption_equal"] = up_caption == rq.caption(obs.prompt)
    results["caption_upstream"] = up_caption

    plan = build_sequence_plan_from_mode(mode="wam", video_length=DROID.rows, action_length=DROID.rows)
    results["plan"] = {"condition_frame_indexes_vision": plan.condition_frame_indexes_vision,
                       "condition_frame_indexes_action": plan.condition_frame_indexes_action,
                       "action_start_frame_offset": plan.action_start_frame_offset}
    results["plan_equal"] = (plan.condition_frame_indexes_vision == [0] and plan.condition_frame_indexes_action == [0]
                             and plan.action_start_frame_offset == 0)

    from diffusers.pipelines.cosmos import pipeline_cosmos3_omni as P
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.snapshot / "text_tokenizer")
    ids = rq.token_ids(tok, rq.caption(obs.prompt))
    br = rq.branch(ids)
    n = len(ids)
    t_ids, nxt = P.get_3d_mrope_ids_text_tokens(n, 0, use_float_positions=True)
    off = nxt + 15000
    ph, pw = DROID.patch_hw
    v_ids, _ = P.get_3d_mrope_ids_vae_tokens(DROID.latent_frames, ph, pw, off, True, fps=DROID.fps, base_fps=24.0,
                                             temporal_compression_factor=4)
    a_ids, _ = P.get_3d_mrope_ids_vae_tokens(DROID.rows, 1, 1, off, True, fps=DROID.fps, base_fps=24.0,
                                             temporal_compression_factor=1, base_temporal_compression_factor=4,
                                             start_frame_offset=0)
    up_pos = torch.cat([t_ids, v_ids, a_ids], dim=1).float()
    results["positions_equal"] = bool(torch.equal(up_pos, br.positions))

    fake = SimpleNamespace(text_tokenizer=tok, config=SimpleNamespace(default_use_system_prompt=False),
                           llm_special_tokens={"start_of_generation": tok.convert_tokens_to_ids("<|vision_start|>"),
                                               "eos_token_id": tok.eos_token_id},
                           _build_action_json_prompt=P.Cosmos3OmniPipeline._build_action_json_prompt,
                           image_resolution_template="", video_resolution_template="",
                           inverse_image_resolution_template="", inverse_video_resolution_template="",
                           duration_template="", inverse_duration_template="")
    _, up_uncond = P.Cosmos3OmniPipeline.tokenize_prompt(fake, "x", None, num_frames=DROID.rows,
                                                         height=DROID.canvas_h, width=DROID.canvas_w, fps=DROID.fps,
                                                         action_mode="policy", action_view_point="concat_view")
    results["uncond_tokens_equal"] = list(up_uncond) == rq.token_ids(tok, "")
    results["cond_len"], results["uncond_len"] = n, len(up_uncond)
    results["ok"] = all(results[k] for k in ("canvas_equal", "caption_equal", "plan_equal", "positions_equal",
                                             "uncond_tokens_equal"))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
