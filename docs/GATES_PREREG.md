# Cosmos3-Edge-Policy-DROID on p150: accuracy gates, pre-registration

Status: registered 2026-12-15 under tt-med `GATES_V2_PREREG.md` (version 2, K = 1.5, the floors of its section 3),
before any v2 reference of this port existed and before any device output was compared with one. Nothing here is
changed after the first v2 number exists. A later change needs a new file with a new version, committed before its
own measurements.

Two device runs preceded this file, both bring-up checks of the eager towers against the port's plain-torch fp32
twin (`reference/twin.py`), not against a v2 reference: the first 2 layers, then all 28 (first-step velocities at
PCC 0.99999 against the twin). They are bring-up evidence only. The v2 constants are global and fixed, and no v2
reference existed, so those runs could not tune a bound or a choice below.

## 1. Samples, seeds and references

- **Data.** DROID 1.0.1 as `cadene/droid_1.0.1@56b622ac23335c2bb5909e1e3c72416033c65acf` (DROID is CC-BY-4.0
  upstream). Episodes in index order whose task string is non-empty and whose length is at least 99 frames: the
  first 8 are the **gate** split, the next 8 the **held-out** split. One observation per episode, frame
  `length // 3`: the wrist and both exterior left cameras composed as the DROID server does, the 7 joint positions
  and the gripper position, the episode's task as the prompt (`code/scripts/prepare_droid.py`). Only metrics are
  committed.
- **Seed.** 0 for every request. The vision noise, then the action noise, come from one seeded CPU generator on the
  host, and the reference and the device use the same tensors.
- **ref_fp32.** diffusers 0.43.0 `Cosmos3OmniTransformer` and `AutoencoderKLWan` in float32 (the bf16 checkpoint
  upcast exactly), driven by the port's host request transform and denoising loop (`host/request.py`,
  `host/sampler.py`), on the WAVEFIVE CPU in the canonical environment (AVX2 kernels, 8 threads, torch 2.11.0+cpu)
  in the port's reference venv. The request transform is checked against NVIDIA's cosmos-framework code
  (`dev/crosscheck_contract.py`: canvas, JSON caption, sequence plan, mRoPE positions and uncond tokens equal).
- **ref_bf16.** The same code with `model.to(torch.bfloat16)` for the transformer and the VAE; the sampler stays
  fp32 on the host, as in the upstream pipeline.
- **Manifest.** `packaging/evidence/p150/wavefive-r7-9700x/reference_manifest.v2.json`, one entry per (role,
  sample), `tensor_sha256` of the `[32, 8]` action chunk. Reference files stay on the PC (each is about 10 MB).

## 2. Gated metrics (v2 rows)

Each metric is computed per sample against `ref_fp32`, then aggregated over the split by its worst case: the
minimum for `pcc`, the maximum for errors. The same aggregation gives `e_ref` (ref_bf16) and `d_dev` (device). Each
row is (profile, split, metric) for profiles `accurate` and `fast` and splits `gate` and `heldout`.

| stage | tensor | metrics (v2 type by name) |
| --- | --- | --- |
| S1 conditioning latent | VAE latent of the observation frame, `[1, 48, 1, 33, 40]` | `latent_pcc` (similarity), `latent_nrmse` (relative_error) |
| S2 und tower | gen-facing und keys and values of the cond branch at layers 0, 13 and 27, `[L, 16, 128]` | `und_kv_l0_pcc`, `und_kv_l13_pcc`, `und_kv_l27_pcc` (similarity) |
| S3 first gen pass | cond-branch velocity at step 0: video `[1, 48, 9, 33, 40]` and action `[33, 64]` (masked) | `velocity_video_pcc`, `velocity_action_pcc` (similarity), `velocity_video_nrmse`, `velocity_action_nrmse` (relative_error) |
| S4 action chunk | `[32, 8]`: 7 joint positions in radians and the gripper | `action_pcc` (similarity), `action_nrmse` (relative_error), `joint_err_deg_max` (abs_deg: max absolute joint error in degrees), `gripper_abs_err` (abs_unitless: max absolute gripper error) |

`pcc` and `nrmse` are `tt_med_common.metrics.pcc` and `nrmse` (rmse over the reference's standard deviation) on the
flattened tensors. `joint_err_deg_max` is `max |a - ref| * 180 / pi` over the 32 rows and 7 joints;
`gripper_abs_err` is `max |a - ref|` over the 32 gripper values. S1 runs on the host in fp32 in this port (the VAE
encode is not on the device); its rows are still v2 rows and the card says where it ran.

## 3. Checks that are not v2 gates (`eval/gates_v2.metrics.json`)

- **Trace equals eager.** On the gate split, `accurate` profile, the traced request returns the same `[32, 8]` chunk
  bit for bit as the eager request (`trace_eager_actions_equal`).
- **Negative controls must fail.** On the gate split, `accurate` profile, each control runs on the device and its
  four S4 metrics are evaluated with the bounds of the `accurate` gate rows. A control behaves as required when at
  least one of its S4 rows is FAIL. Controls:
  1. `control_domain_7`: the action heads of domain 7 (`bridge_orig_lerobot`) instead of 8.
  2. `control_state_zero`: the state row zeroed (joints 0, gripper input 0).
  3. `control_prompt_swap`: each sample gets the prompt of the next sample of the split (the last takes the first).
  4. `control_head_permuted`: the 8 used output channels of `action_proj_out` cyclically shifted by one.

## 4. Verdicts

Per GATES_V2_PREREG.md section 4: NO-DATA, INCONCLUSIVE, FAIL, PASS in that order per row, and the port verdict is
FAIL if any row fails. A failed trace check or a control that passes its gates is reported as a failed check next to
the v2 verdict, never folded into it. The first complete run is the result; a rerun only after an infrastructure
fault, with both runs kept.

## 5. Speed (reported, not gated)

Warm p50 of 10 requests after 2 warm-up requests on one gate sample, traced, per profile: milliseconds per `[32, 8]`
action chunk end to end inside the process (host request transform, VAE encode, prefill, 8 gen passes, host loop),
and the device-only part.
