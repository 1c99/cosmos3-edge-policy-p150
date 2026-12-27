# Cosmos3-Edge-Policy-DROID on p150: fresh held-out check of the `fast` candidate (pre-registration)

> **FROZEN.** Written 2026-12-26 on branch `diag/fast-profile-2026-12-26` for review. It binds from the
> **freeze commit**: the first commit in which this line starts with `> **FROZEN.**`.
> - **The freeze commit** has one parent, the **reviewed commit**. Against it, the freeze commit changes this line
>   only: `> **DRAFT, NOT FROZEN.**` at its start becomes `> **FROZEN.**`, and nothing else changes in any file.
>   - `fresh_v2.py` checks this (`freeze_commit_problems`).
>   - The SHA of the reviewed commit is also written outside the repo at the freeze, in STATUS and REQUESTS.
> - **The freeze comes before the download.** It is anchored on the committed `hub_sha256.json` (section 3): the 64
>   files, their sha256 and their sizes are fixed before any of them is downloaded.
> - `code/scripts/fresh_v2.py` enforces this. `fetch`, `extract`, `refs`, `device`, `recover`, `close` and `score`
>   refuse to run unless:
>   - this line reads FROZEN, and the freeze commit is as above;
>   - no commit after the freeze commit changes `code/`, this file or the pinned evidence of section 9;
>   - none of those has an uncommitted change;
>   - they run from the registered checkout, with the ledger and the anchor of section 4.
> - Until the freeze, no data file, reference or device output exists for these episodes.
> - After the freeze, nothing in this file changes. Values that exist only after the download (SAMPLE_SHA, the
>   reference manifest, the run records, the result) are defined here by the committed file that holds them; they are
>   never written into this file.
> - A change needs a new file and new episodes.
>
> **Freeze conditions.** All must hold at the freeze commit:
> 1. Claude and Codex reviews PASS on the reviewed commit.
> 2. The three card checks of section 2 PASS (done, see there).
> 3. `hub_sha256.json` is committed and lists an LFS sha256 and a size for each of the 64 files (done).
>
> If a card check fails, there is no freeze: the code does not implement the setting. Fix it in a new FIX commit,
> update BASE/FIX here and in `fresh_v2.py`, re-run both checks and send it to review again. All of that happens
> before any fresh file exists.

## 1. Background; what stays on record

- The v2 result on record (2026-12-15, `packaging/evidence/p150/wavefive-r7-9700x/gates_v2.json`, port FAIL):
  `accurate` 26/26 PASS; `fast` 21/26, failing `und_kv_l13_pcc` and `und_kv_l27_pcc` on gate and heldout, and
  `gate/gripper_abs_err`. It stays FAIL and stays first on record, whatever this check shows. This is a check of a
  new setting, not a re-score.
- A diagnosis on the record's own 16 samples, which are already seen, chose the setting below
  (`dev/fast_profile_diag.py`, evidence `packaging/evidence/p150/wavefive-r7-9700x/diag-fast-profile-2026-12-26/`).
  - The und K/V rows: the und prefill's causal SDPA runs with the approximate exponential, the largest term; HiFi2
    und matmuls and HiFi2 und SDPA each hold the row near or above its bound. Rope precision does not matter.
  - Fixing only the und tower exposes `gate/velocity_video_pcc` (0.88 -> 1.21 of its bound). The HiFi2 gen matmuls
    dominate the gen-side error.
  - The setting passed 26/26 on those seen rows, largest row 0.44 of its bound. Those samples chose it, so they
    overstate its margin. They decide nothing.

**H.** On 16 fresh DROID samples, `fast` at FIX passes all 26 v2 rows. `accurate` at FIX is unchanged against
`accurate` at BASE. `fast` at BASE shows the defect on record on the fresh data (the power check).

## 2. The change under test

- **BASE** = `4c469fcbd8b5944d27c373f44039f008469d434b` (dev main; `code/` tree `5617128dd8ada4eea67bde51b4cce00ef0196bc5`).
- **FIX** = `4ed8674213d146905c54e9a066b77b3fb85ef380` (`code/` tree `2e5a6dd15bc08280f0805f8efb29e082896ee5bd`). It
  changes `code/tt_cosmos3_policy/tt/profiles.py`, `tt/model.py` and adds `tests/test_profiles_host.py`:
  - `Profile` gains `und_sdpa_fidelity` and `und_sdpa_exp_approx`. `und_stack` reads them; the gen passes keep
    `sdpa_fidelity` and `sdpa_exp_approx`.
  - `fast`: `matmul_fidelity` HiFi2 -> HiFi4 (both towers); und SDPA HiFi4 with the exact exponential.
  - `fast` keeps: bf16 weights, fp32 residual stream, HiFi4 norms, the gen SDPA at HiFi2 with the approximate
    exponential, bf16 rope.
  - `accurate`: every field as at BASE; its und SDPA config equals its gen SDPA config, as at BASE. So `accurate` at
    FIX runs the same ops with the same configs, and is expected to be bit-identical to BASE.
- **Not taken: HiFi4 for the gen SDPA as well** (`cand:und3+gen_mm_sdpa`, +16 ms per chunk). On the seen rows it
  does help:
  - alone, `velocity_action_pcc` goes 0.94 -> 0.65 and `gate/gripper_abs_err` 1.75 -> 0.81 of the bound;
  - on top of HiFi4 gen matmuls it halves the remaining S3 error (velocity_video 0.26 -> 0.14, velocity_action
    0.29 -> 0.15 of the bound).

  It is left out because the cause analysis does not require it: alone it does not move `velocity_video_pcc`
  (0.88 -> 0.92), the row the gen matmuls fix. Taking it for its extra margin on seen rows would be choosing by passing.
- **Checks before the freeze (freeze condition 2).** Both run on the card on the seen sample `droid_000001_0088`.
  They decide nothing about H.
  - `fast` at FIX must give the `[32, 8]` action chunk of the diagnosis variant `cand:und3+gen_mm`:
    `refmanifest.tensor_sha256` `e537d05f7d2a00b1a0f07e6f233dfaa68e494e33708d954171bb9f017ef12329` (`speed.jsonl`
    of the diagnosis evidence; traced and eager gave the same chunk).
  - `accurate` at FIX must give the record's `accurate` output for that sample (`device/accurate/eager`) bit for
    bit: the action chunk, the action latents and every tap.
  - **Result: PASS, both** (`prefreeze/prefreeze_check.json` in the evidence folder; logs beside it).
    - Run by `dev/prefreeze_check.py` at `742a339` on the test PC, 2026-12-26 06:59 KST.
    - The `code/` tree was `cd78927`, which differs from FIX only in the two tooling files.
    - Each profile ran `code/scripts/e2e_device.py`, unchanged, eager, seed 0, under `flock -n`, `timeout` and
      `nice`.
    - `fast`: tensor_sha256 `e537d05f…` as required. `accurate`: equal to the record (actions tensor_sha256
      `9348a3f2…`).
  - The result carries to the freeze commit: `fresh_v2.py` refuses any `code/` that differs from FIX outside the
    tooling files.
- **Base seen check before the freeze (freeze condition 2).** Every base attempt after the freeze first runs the
  seen sample from the BASE clone and needs the chunk pinned in `fresh_v2.SEEN_ACTIONS`, which so far comes only from
  the record's 12-15 files (`seen_record_outputs.json`). This check runs that seen step today, from a scratch clone
  at BASE, for both profiles, as the device step does (`--splits seen`, the caches `$D/ttnn_cache/<profile>`):
  - `fast_base` must give `08976e81…` and `accurate_base` `9348a3f2…`;
  - each output must equal the record's for that sample (`device/<profile>/eager`): the action chunk, the action
    latents and every tap.
  - It decides nothing about H. If it fails, there is no freeze, as for the two checks above.
  - **Result: PASS, both** (`prefreeze/base_seen_check.json`; logs `base_fast.log`, `base_accurate.log`).
    - Run by `dev/base_seen_check.py` at `fbf731d` on the test PC, 2026-12-26 08:52 KST, from a scratch clone at
      BASE (`code/` tree `5617128`, BASE's); tt-metal `18b718f8`, clean, worker dispatch.
    - `fast_base`: tensor_sha256 `08976e81…` as pinned; `accurate_base`: `9348a3f2…` as pinned. Both equal the
      record's output for that sample in the action chunk, the action latents and every tap.
    - Both caches had the same listing before and after (421 files each).
- The diagnosis script refuses to run on FIX (commit `e229d8d`). It plays no part here.

## 3. The fresh sample

- **Source:** DROID 1.0.1 as `cadene/droid_1.0.1@56b622ac23335c2bb5909e1e3c72416033c65acf`, `meta/episodes.jsonl`
  sha256 `410a90ae3dae52d3a1b88e4054a4e81764b67cfa27453a991834c89dd3a245a9` (the record's file, first 400 lines).
- **Rule:** the record's rule (GATES_PREREG.md section 1), continued:
  - episodes in index order, non-empty task, length >= 99; one observation per episode, at frame `length // 3`;
  - the first 16 such episodes are the record's (gate, heldout) and are skipped;
  - also skipped: any episode whose **caption** equals that of a record episode or of an earlier fresh episode. The
    caption is `host/request.caption(task)`: the task stripped, a "." added unless it ends in ".", "!" or "?", in the JSON prompt.
    It is what the und tower sees; the raw task string is not;
  - the next 8 are split `fresh_a`, the 8 after them `fresh_b`.
  - In addition, the selection step checked that the cond token ids of the 16 fresh and 16 record episodes are 32
    distinct sequences.
- **Why new prompts matter:** the und tower sees only the prompt. A new frame of a used episode gives the same und
  K/V as the record's sample, so it is not fresh for the und rows.
- **Result** (`code/scripts/fresh_v2.py select` on the pinned metadata, `selection.json` in the evidence folder of
  section 9; the host test `test_stored_selection_follows_the_rule_on_its_stored_rows` re-applies the rule to the
  rows stored in `selection.json`):

| split | episodes | samples (frame = length // 3) | cond tokens |
|---|---|---|---|
| `fresh_a` | 20, 21, 22, 23, 25, 26, 27, 28 | `droid_000020_0091`, `_000021_0078`, `_000022_0278`, `_000023_0056`, `_000025_0074`, `_000026_0091`, `_000027_0098`, `_000028_0069` | 155-161 |
| `fresh_b` | 30, 31, 32, 35, 36, 37, 38, 39 | `droid_000030_0033`, `_000031_0237`, `_000032_0037`, `_000035_0154`, `_000036_0034`, `_000037_0053`, `_000038_0121`, `_000039_0146` | 155-175 |

- **Skipped in 20-39:** episodes 24, 29, 33 and 34, all for an empty task string (lengths 1254, 229, 1137, 516).
  No episode was skipped for an equal caption.
- **Prior use:** none of episodes 20-39 was in any reference, device run, diagnosis or choice of this port. They
  count as used from the download on. A stop at the first `fetch`'s guards, before any file is downloaded, uses
  none (section 8).
- **Files:** per episode `data/chunk-000/episode_XXXXXX.parquet` and
  `videos/chunk-000/observation.images.{wrist_left,exterior_1_left,exterior_2_left}/episode_XXXXXX.mp4`: 64 files,
  **70,247,959 bytes** (70.2 MB). That is the sum of the 64 sizes the Hub lists at the pinned revision.
- **Digests, fixed before the download** (`hub_sha256.json`, sha256
  `6fc4b94c4c43a71447288fa7444a67adbaa19d21ad35d7f043005b8d162279bc`, pinned in `fresh_v2.py`):
  - The source is the Hub's paths-info API, metadata only (path, size, LFS sha256), no file data:
    `POST https://huggingface.co/api/datasets/cadene/droid_1.0.1/paths-info/56b622ac23335c2bb5909e1e3c72416033c65acf`
    with the 64 paths in selection order and `expand=false`.
  - The exact curl command is stored in `hub_sha256.json`; `fresh_v2.py hub --query` runs it.
  - It ran once, 2026-12-26 06:59 KST. The response is committed unchanged as `hub_paths_info.raw.json` (sha256
    `48566347e685e1b4d5d593ca655a6ea7276a53cc0be47e5f3fa72b7553687e4f`). `fresh_v2.py hub` builds
    `hub_sha256.json` from it, and a host test rebuilds and compares it.
  - All 64 paths came back as LFS files with a sha256 and a size. Had any lacked one, there would be no freeze.
  - Method check: the same query on two of the record's files (episode 1's parquet and wrist video) returns the
    sha256 that the record's `code/scripts/fetch_samples.sh` pins for them. Its response is committed as
    `hub_method_check.raw.json` (sha256 `418b314ddb40f6c7a53e4b8e6e9ee161079b35a67fd4df135723fe0b4625cd24`,
    2026-12-26 06:59:55 KST), and a host test compares it with those pins.
    - The command was the one above, with `paths=data/chunk-000/episode_000001.parquet` and
      `paths=videos/chunk-000/observation.images.wrist_left/episode_000001.mp4`.
- **Download** (after the freeze, with its own go): `fresh_v2.py fetch --anchor <sha>` (section 4).
  - It works in `$F/droid.partial`. Each file is fetched with `curl -fL --retry 3` from
    `https://huggingface.co/datasets/cadene/droid_1.0.1/resolve/<revision>/<path>` to `<path>.part`.
  - Its sha256 and size are checked against `hub_sha256.json`; then it is renamed to `<path>`.
  - When all 64 files are in, `$F/droid.partial` becomes `$F/droid`. The first mismatch or curl error ends the try
    instead. A failed or killed try is retried as section 8 says (at most two tries, each on record).
  - `extract` checks every file against `hub_sha256.json` again and refuses any mismatch. It takes no other digest
    source.
- **Samples.** `extract` cuts the samples from `$F/droid` into `$F/samples` (by way of `$F/samples.partial`, tried as
  fetch is) with `prepare_droid.frame_at` and the record's sidecar format. When the cut is complete it writes
  `sample_manifest.json` in the evidence folder (fixed path, write-once), which holds:
  - the freeze commit, the tool's HEAD and its `code/` tree;
  - the sha256 of `selection.json` and of `hub_sha256.json`;
  - the 64 source digests and the digests of the 65 sample files.
- **SAMPLE_SHA** is defined by reference: the sha256 of `sample_manifest.json` as committed in the evidence folder,
  and the commit that adds it. That commit comes after the freeze commit and before the first reference run.
  - It is never written into this file.
  - `fresh_v2.py` writes the manifest once, commits it itself, and refuses a second one.
  - `device` and `score` check the samples against the committed manifest; each run record and `results.json`
    record its sha256.
  - The episodes, the revision and the 64 digests are fixed before the download, so the download cannot choose
    them.

## 4. Measurement

All on the test PC. Every place is fixed in `fresh_v2.py`; no step takes a path:

| what | where (`~` is the home folder on the test PC) |
|---|---|
| `$D`, the port's data | `~/data/cosmos3-edge-policy-p150` |
| `$F`, this check's data | `$D/fresh-2026-12-26`: `ledger.jsonl`, `droid/`, `samples/`, `refs/`, `device/` |
| the registered tool checkout | `~/diag/cosmos3-fast`, a clone of this branch; before the first step its HEAD is at the freeze commit (cloned at it, or moved forward to it), and its reflog holds that move |
| the BASE clone | `~/diag/cosmos3-fresh-base`, a clean clone at BASE |
| the ttnn caches | `$D/ttnn_cache/fast`, `$D/ttnn_cache/accurate` (listing recorded per attempt) |
| the seen sample | `$D/samples/droid_000001_0088*` (sha256 pinned in `fresh_v2.py`) |

- `fetch`, `extract`, `refs`, `device`, `recover`, `close` and `score` run only from the registered checkout;
  anywhere else they refuse.
- **Records.** They commit their own records there, as 1c99 and one step per commit.
- **Append-only.** After the freeze the evidence folder only grows. Every step refuses if a commit after the freeze
  commit deletes, changes or renames a file in it (`git log --diff-filter=DMT`), or if a run record existed at the
  freeze commit.
- **Ledger first.** `$F/ledger.jsonl` gets two lines per record the tool commits, each with the step, the path and
  the record's sha256. Every record of this check after the freeze is written by one helper (`put_records`): the
  step records, the sample manifest, the reference records and the reference manifest, the start and end records,
  and `results.json` or `stopped_rows.json`. Under one hold of `$F/ledger.lock` it does, in this order:
  1. a line marked `pending`, with the sha256 of the text about to be written, appended and synced;
  2. the record, written once and synced;
  3. one commit of exactly those records;
  4. a line with the commit SHA.
  - The lock is taken before anything is written, so waiting for it leaves nothing behind.
  - **Signals wait.** SIGTERM, SIGHUP and SIGINT are held from step 1 to step 4: blocked, and so also in the git
    processes of step 3, which inherit the block; one that another thread of the tool takes is noted. After step
    4 the old handlers come back while the signals are still blocked, then the block is lifted, then each noted
    signal is raised again. So, exactly:
    - a held signal is delivered after the commit line, at most once, and then does what it would have done (for
      a device attempt, section 4.2). The tool's handlers end the step, so the first one delivered ends it;
    - repeats of one signal coalesce into one;
    - a second, different signal, or one that comes while the handlers are being put in or back, may be lost, but
      only while another stop signal is already ending the process;
    - a signal during the hold of a device attempt's end record keeps the attempt's class (section 4.2).
  - **Only a SIGKILL or a power loss can stop steps 1 to 4 midway.** A git process there inherits the blocked
    signals, so a stuck one could only be ended by a SIGKILL, which is a stop (section 8). Every git process the
    tool starts therefore has a 300 s timeout, the record commit's and the read-only ones under a hold (extract's
    manifest) included: at the limit the tool kills it and raises, in a commit an error in step 3 (below). A killed
    git that leaves `.git/index.lock` is the stop of the index lock (below).
  - **An error is taken back.** If anything raises before step 3 (a full disk, an I/O error, too many open files),
    `put_records` cuts the ledger back to its size before step 1, removes the folders and files this call created
    (it replaces none), and raises the error. Nothing of that call is left. What the lost record costs is the
    step's, and the same step does not always get another chance:
    - a start record: no attempt is on record, and `device` can run again (section 4.2);
    - an end record: the attempt stays **open**, and `close` ends it `interrupted` (or complete, if its outputs
      are), which admits no retry. For `fast_fix` that means FAIL rows for a missing device value (sections 4.2,
      4.4, 8);
    - a fetch or extract record (with the sample manifest): its `.partial` stays, and the next call closes it as an
      `interrupted` try, so the error uses up that try (section 8);
    - a reference record, `results.json` or an end record written by `close`: that step can run again.
    An error in step 4 cuts the ledger back to the pending lines, which is the state of a kill between steps 3 and
    4 (below). An error in step 3 (a failed commit, a git timeout) leaves the written records with their pending
    lines for `recover`, as a kill there does. If taking back fails too, the guards below find what is left, and
    that is a stop (section 8).
  - **Room first.** `fetch`, `extract`, `refs`, `device`, `close` and `score` refuse unless the data disk and the
    repo's disk each have 10 GiB free.
  - Commits of records run no git hook and read no attributes file from the configuration
    (`core.attributesFile`). They refuse, before anything is written, while `.git/info/attributes` holds anything
    (that setting does not switch it off), or while git gives a record's path any attribute (`git check-attr -a`
    prints something: a `.gitattributes` in the working tree, tracked or not), since a filter could change a
    record's bytes. Every step refuses on the same, with the record paths probed. They start no git maintenance,
    gc or fsmonitor process, and HEAD's move is logged. So no hook and no filter can stop a record's commit or
    change its bytes.
  - `$F` and its empty ledger are made together, by one rename, at the first `fetch`. Lines are only appended.
  - Every step refuses if `$F` exists without the ledger, if any line's record is not at HEAD with its sha256
    (pending or not), or if HEAD lacks any line's commit in its history.
  - Both ways round: every step also refuses if HEAD holds a record of this check (under `step_runs/`,
    `reference_runs/`, `device_runs/`, the two manifests, `results.json`, `stopped_rows.json`) with no ledger line
    for its sha256, which
    is a record committed by hand. It also refuses if `$F` is missing while HEAD holds such a record.
  - So a reset to an older commit is refused even after a crash between the ledger line and the commit.
- **No uncommitted record.** Every step refuses while a file in the evidence folder is uncommitted or changed. After
  a kill, a crash or a failed commit, the lead runs `recover`, then `close`, and nothing else:
  - `fresh_v2.py recover --anchor <sha>` commits exactly the pending records that are not at HEAD, each unchanged
    from the working tree with its ledger sha256, as 1c99 with its step's own message, and appends their commit
    lines. It refuses if a pending record is missing or changed, or if HEAD holds that path with other content.
    It writes, deletes and renames nothing. This is also the rule after a failed commit of a start or end record.
  - `close` (section 4.2) gives a `<tag>.partial` whose end record is committed its recorded name, and closes open
    attempts. It commits no file that already exists.
  - Where a kill inside `put_records` lands decides what it leaves:

    | the kill comes | it leaves | then |
    |---|---|---|
    | before step 1, also while waiting for the lock | nothing | the step can run again |
    | between steps 1 and 2 | a pending line whose record was never written | `recover` refuses; the check stops at that step |
    | between steps 2 and 3, or during 3 | a written, uncommitted record with its pending line | `recover` commits it unchanged (unless `recover` refuses: a `.git/index.lock` left, or another guard, below) |
    | between steps 3 and 4 | the record at HEAD with its sha256, no commit line | nothing to do |
    | during step 2 | a pending line and a cut record | `recover` refuses (its sha256 differs); the check stops |
    | during step 1 or 4 | possibly a torn last ledger line | every step refuses (the ledger does not parse); the check stops |

    - The stops (the second row and the last two) need a SIGKILL or a power loss exactly between, or during, local
      writes. No other process can widen that window: `ledger.lock` is held from before step 1. An error there (a
      full disk) is no stop: it is taken back (above), unless the take-back itself fails, which is a stop.
    - **These stops withhold H and can never change it**, except that a complete `results.json` which `recover`
      has committed gives H (below). No record is written again, replaced or removed, so the records committed
      before the stop stay as they are, and the check is reported as **stopped, incomplete** at that step, with
      them (section 8). Its rows, FAIL rows of `fast_fix` or another tag among them, are made only by `score
      --stopped`, with no H (section 8). With no H there is no PASS, so the candidate is not merged on this check
      and its 16 episodes are used (sections 3, 6, 8).
    - **`results.json`** follows the same table:
      - it is **complete** once `put_records` has written all its bytes (a kill between steps 2 and 3, during 3, or
        later). `recover` commits a complete `results.json` unchanged, and H is read from it, unless `recover`
        refuses (a `.git/index.lock`, which a SIGKILL or a power loss of the tool and its git during that commit
        leaves, or another guard of this section): it then commits nothing, so this too is a stop at `score`, with
        no H;
      - it is **cut** by a SIGKILL or a power loss during its write (step 2): `recover` refuses it, as its
        sha256 is not its pending line's. That is a stop at `score`, reported as stopped, with no H. A cut
        `results.json` is never read for H;
      - a pending `results.json` that was never written (the second row) is the same stop, with no H;
      - a full disk or an I/O error during its write is taken back: no `results.json`, and `score` can run again;
      - a kill of `score` before step 1 leaves nothing, and `score` can run again.
  - **An index lock.** `.git/index.lock` is never removed by hand. Any git process that writes the index can leave
    it when a SIGKILL or a power loss ends it: a commit, and also a `git status` (the guards run one); so can a git
    process its timeout killed. A lock that another git process holds at that moment looks the same: by design the
    check treats any `index.lock` as a stop, and no git command is run in the registered checkout while the check
    runs except the tool's own (the hand-off to the Mac only reads from it). Every step, `recover` included,
    refuses while the lock exists, and the check is reported as stopped at that step; behind a complete
    `results.json` too, which then gives no H.
  - **Reflog.** Every step also refuses if HEAD's reflog holds a commit after the freeze commit that is no longer in
    HEAD's history: a reset that dropped commits of this check, also when `$F` was replaced by a new, empty one,
    which the ledger cannot show. It fails closed: every step also refuses if the reflog cannot be read, if
    `core.logAllRefUpdates` is false (not git's default), or if HEAD's reflog does not hold the freeze commit
    itself (an expired reflog, or a checkout cloned at a later commit). Every commit HEAD was at that descends from
    the freeze commit must stay in HEAD's history, so a commit on another branch made from the freeze commit or
    later is refused too.
  - `fetch` runs all these guards, the index lock, attributes and reflog ones included, before `$F` exists and
    before anything is downloaded.
- **Trust boundary.** The ledger and the folders in `$F` are plain files, and so is `.git` (its reflog, config and
  lock files). The tool cannot see them edited by hand: a hand `git reflog expire` or `git reflog delete`, like a
  hand edit of the ledger, is tampering, which the guards may not show. The records committed to git, the ff-only
  hand-off to the Mac and the guards above are what it checks.
- **Anchor and the hand-off to the Mac.**
  - Right after each step, the lead fast-forwards the Mac branch from the registered checkout and writes the new
    Mac HEAD into STATUS and REQUESTS.
  - The next step gets that SHA as `--anchor <sha>`, which every step after the freeze requires; the first anchor is
    the freeze commit itself. A step refuses unless the anchor is a full SHA, descends from the freeze commit (or is
    it), and is an ancestor of HEAD.
  - Every record holds the anchor its step ran with: the step and reference records, the device start records,
    the end records written by `close` (`close_anchor`), and `results.json` or `stopped_rows.json`.
  - The Mac branch gets no other commit after the freeze. Records that reached the Mac can then not be dropped on
    the test PC unseen; the ledger covers those that did not yet, and HEAD's reflog a reset with a new `$F`.

1. **References.** CPU, the canonical environment of GATES_V2_PREREG section 5 (AVX2, 8 threads, torch 2.11.0+cpu,
   the port's reference venv), under `~/.ram.lock`:
   - `flock ~/.ram.lock <reference venv>/bin/python code/scripts/fresh_v2.py refs --role fp32 --anchor <sha>`, then
     `--role bf16`, then `--role manifest`;
   - each runs `code/scripts/make_refs.py` of the registered checkout, unchanged, as `--samples $F/samples --out
     $F/refs` (and `--manifest --write $F/reference_manifest.v2-<time>.json`, outside the repo; its bytes,
     unchanged, become `<evidence>/reference_manifest.v2.json`); **no** `--allow-off-canonical`, **no** `--force`;
   - each run writes and commits a record in `reference_runs/` with the anchor and the sha256 of
     `sample_manifest.json`; the manifest step commits the reference manifest with its record (`put_records`,
     above); a run ended by an infrastructure fault may be run again (make_refs skips the files it has), and its
     record stays;
   - preconditions of every device run and of scoring, checked by `fresh_v2.py`:
     - `rm.verify` gives 0 problems, `host.deviations == []`, and the manifest holds exactly the 32 (role, sample)
       entries;
     - its `port_commit` has the frozen `code/` tree;
     - complete fp32, bf16 and manifest records exist, on this sample manifest, and the manifest record holds this
       reference manifest's sha256;
   - expected cost from the record's timings (fp32 140 s, bf16 1,335 s per sample): about 6.6 h; disk about 0.3 GB.
2. **Device.** p150a, tt-metal `18b718f8`, worker dispatch: `python code/scripts/fresh_v2.py device --tag <tag>
   --anchor <sha>` (optional `--note "<text>"`, which goes into the start record and admits nothing). One call is
   one **attempt**:
   - **Lock.** It takes `~/.p150.lock` itself, without waiting, and holds it to the end; the e2e processes hold it
     too. If the lock is busy it refuses and no attempt is recorded: try again later. It runs at nice 10.
   - **Checks.** It refuses, with no attempt recorded, unless:
     - tt-metal at `TT_METAL_HOME` is at `18b718f8` with no tracked change, and `TT_DISPATCH_CORE_TYPE=worker`;
     - the seen sample files have their pinned sha256;
     - the data disk and the repo's disk have 10 GiB free each;
     - the tag may start an attempt (section 8).
   - **Start record.** `device_runs/<tag>.started-<time>.json` is written and committed **before** `e2e_device.py`
     starts.
     - If its commit fails (an exception), the attempt ends as any exception before the fresh step does: with its
       end record, class `exception_before_fresh`. `recover` then commits what is still pending.
     - If the tool stops before the start record's pending line (a refusal, a signal while it waits for
       `ledger.lock`), or an error such as a full disk cuts the start record's write, which `put_records` then
       takes back, no attempt is on record, as for a refusal.
     - A SIGKILL or a power loss between its pending line and its write, or during its write, is a stop of section
       4: no attempt, and no H.
     - A SIGKILL or a power loss during its commit (after its write): `recover` commits the start record, and
       `close` closes the attempt as `interrupted`, which admits no retry, although no fresh process began
       (section 8).
     - A SIGTERM, SIGHUP or SIGINT that comes while the start record is written waits until it is committed, then
       ends the attempt as `signal` (section 8), with its end record, before any `e2e_device.py` process starts.
     - It holds:
       - the tag, the attempt number and the note;
       - the freeze commit, the reviewed commit, the anchor, the tool's HEAD and `code/` tree, the clone's HEAD and
         `code/` tree;
       - the sha256 of both manifests;
       - tt-metal's path, HEAD and dirty state; the Python executable, version and venv; the environment variables
         that steer the run;
       - the ttnn cache path and listing (file count, bytes, sha256 of the names and sizes), before and after the
         attempt;
       - the two commands.
   - **Seen sample first.** It runs `e2e_device.py` on the seen sample `droid_000001_0088` and needs that sample's
     pre-freeze chunk: `e537d05f…` for `fast_fix`, `9348a3f2…` for both `accurate` tags, `08976e81…` for
     `fast_base`.
     - Those are the full tensor_sha256 values in `fresh_v2.SEEN_ACTIONS`: the pre-freeze checks, the diagnosis
       `speed.jsonl` and the record's eager outputs (`seen_record_outputs.json`, hashed from the record's files
       before the freeze).
     - A different chunk means another setup. The attempt then ends with class `seen_check`, before any fresh
       sample runs.
     - A seen process that does not exit 0 (a timeout, a kill, a hang, a non-zero exit) also ends the attempt
       there, even after a matching chunk: no fresh step runs on a card in doubt. Its class comes from that
       process (`timeout`, `card_hang`, `killed`, else `seen_check`).
   - **Fresh samples.** Then it records `fresh_started` and runs `code/scripts/e2e_device.py` of the tag's clone:
     eager, seed 0, splits
     `fresh_a fresh_b`, unchanged, in `$F/device/<tag>.partial`, with working directory `$F/device`, which is
     outside any tt-metal checkout.
     - `fast_base` and `accurate_base` use the BASE clone, whose `code/` tree must be BASE's.
     - `fast_fix` and `accurate_fix` use the registered checkout, whose `code/` tree is the frozen one. It differs
       from FIX's only in `code/scripts/fresh_v2.py` and `code/tt_cosmos3_policy/tests/test_fresh_v2_host.py`.
   - **Watchdog and logs.** Each `e2e_device.py` process runs in its own process group under a 3,600 s watchdog
     inside `fresh_v2.py`; at the limit the group is killed. The group is killed at the end in every case. Its
     output goes to `seen.log` and `fresh.log` in the attempt's folder.
   - **Complete** is decided from the outputs, not from an exit status. An attempt is complete when:
     - the seen chunk matched;
     - the 16 fresh outputs `<sample>.pt` are all there, and no other;
     - each loads and holds its sample's action chunk, action latents and the six stage taps, for this profile,
       eager, with no control.
     - Their values are not judged here: a non-finite value is a FAIL row (section 5), never an incomplete run.
     - So 16 outputs followed by a hang at `Device::close()` and the watchdog is a complete run. It is scored, and
       no retry is allowed.
   - **End record.** Every attempt ends with a committed end record, which holds the end class of section 8,
     unless the tool dies first or the end record's write fails and is taken back (a full disk; section 4): the
     attempt is then open (below). Otherwise:
     - `device_runs/<tag>.json` plus the folder `$F/device/<tag>` if it is complete;
     - otherwise `device_runs/<tag>.failed-<time>.json` plus `$F/device/<tag>.failed-<time>`;
     - also after SIGTERM, SIGHUP or SIGINT (class `signal`) and after any exception in the tool once the start
       record is written, a failed commit of the start record included (class `exception`, or
       `exception_before_fresh` if the record shows that no fresh process began: no `fresh_started`, no
       `fresh.log`, no fresh output; the end record is committed, then the exception is raised again).
     - Order: the record's copy `run.json` in `<tag>.partial`, the end record, its commit (ledger first), and only
       then the rename of `<tag>.partial` to its recorded name.
     - A signal that comes while the end record is written waits until it is committed and the folder renamed.
       The attempt has ended by then and keeps its class; the tool then stops. If that write failed and was taken
       back, the tool says so: there is no end record, and the attempt is open (below). A signal in the moment
       before the end record is begun counts as one during the attempt (section 8).
   - **No end record.** If the process dies before its end record is written (SIGKILL, power loss), or the end
     record's write fails and is taken back (section 4), the attempt is **open**.
     `device` refuses while an attempt of the tag is open. After `recover`, `fresh_v2.py close --anchor <sha>`
     closes it, under the card lock, from what is left in `<tag>.partial`:
     - complete if its outputs say so (as above), else **interrupted**: the folder becomes
       `$F/device/<tag>.interrupted-<time>`, with `device_runs/<tag>.interrupted-<time>.json`;
     - an attempt closed this way counts as an attempt; `interrupted` admits no retry (section 8).
     - Before that, `close` renames a `<tag>.partial` whose end record is committed (a kill before that rename).
       Until it has, `device` and `score` (with or without `--stopped`) refuse and point to `close`: an owed
       rename is no stop.
   - The device folder must hold nothing for the tag that is not on record. A complete run of a tag ends all its
     attempts.
   - Order: `fast_fix`, `accurate_fix`, `fast_base`, `accurate_base`.
3. **Score.** `fresh_v2.py score --anchor <sha>` writes `results.json` in the evidence folder. The path is fixed; the
   file is written once and committed.
   - It takes `~/.p150.lock` without waiting, and refuses if it is busy: no device process can be running. Under
     the lock it refuses while any attempt of any tag is open.
   - It uses the port's `gates.py` and `eval_gates.split_rows` / `device_metrics`, unchanged: each sample against its
     `ref_fp32`, with `e_ref` from its `ref_bf16`.
   - Each tag must give exactly the 26 row keys of section 5.
   - It lists every attempt of every tag with its end class. For each attempt that did not complete, it also gives
     how many of its outputs equal the complete run's in the action chunk, the action latents and every tap
     (`device_output_equal`; the files also hold timings, so their sha256 is not compared).
     - It compares only outputs that load and hold what section 4.2 needs (`output_ok`).
     - An unreadable one (for example cut short by a SIGKILL while `e2e_device.py` saved it, which saves straight
       to `<sample>.pt`) counts as not equal and is counted in `unreadable`. It never stops `score`.
   - **Kept outputs of `fast_fix`.** It also scores the kept outputs of every `fast_fix` attempt that did not
     complete and whose seen chunk matched:
     - each kept file must be the one its end record names, with its sha256, or `score` refuses;
     - the readable ones of each split give that split's 13 rows, with `gates.evaluate` as for any row: the worst
       case over the kept samples, against bounds from the references only;
     - so a FAIL on kept outputs is a FAIL of the complete split too, and makes C1 FAIL (section 6). A PASS on a
       subset proves nothing and is not used. Kept outputs are not used for C3 or the power check.
     - They are recorded in `results.json` (`kept`, `kept_fail_rows`).
   - **`score --stopped`** is for a stopped check only (section 8). It writes `stopped_rows.json`, never
     `results.json`, with the rows this step's own code gives for what is on record, and no H.
4. **Guards in the script** (as in the MedSAM PREREG_FRESH2 section 4.4, plus the freeze and the ledger):
   - the freeze, the registered checkout, the append-only evidence folder, the ledger and the anchor (above);
   - the tool's own checkout must be committed and clean under `code/`, and its `code/` may differ from FIX's only in
     the two tooling files;
   - each clone's `code/` is checked as in step 2; each run records its clone HEAD and `code/` tree;
   - the selection, `hub_sha256.json`, the sample manifest, the reference manifest and every run record must be
     committed before the step that uses them (every step refuses while the evidence folder has an uncommitted
     change, section 4);
   - each device run records the sha256 of both manifests and of each output. Scoring re-checks them, and scores
     only runs that:
     - were made with its own `code/` tree under the same freeze commit;
     - gave the pre-freeze seen chunk;
     - have a `run.json` equal to the committed `device_runs/<tag>.json`;
   - `eval/gates_v2.metrics.json` must equal BASE's blob: no metric-table override;
   - nothing is overwritten: the sample manifest, each device folder, each run record, `results.json` and
     `stopped_rows.json` are written once, at fixed places;
   - **A missing device value is FAIL** (GATES_V2_PREREG.md section 4, rule 3: a row is FAIL "when the device
     value is missing or not finite"). A tag with no complete run on record (no `device_runs/<tag>.json`) is
     scored once it has **no attempt left**, as its records alone decide (a `$F/device/<tag>` folder without that
     record is not on record: `score` refuses on it, and it never makes the tag complete):
     - both attempts are closed without a complete run; or
     - attempt 1 is closed with an end class that admits no retry (section 8).
     - Its 26 rows have no device value, so each is FAIL with the reason `device value missing`, unless a
       reference makes the row NO-DATA or INCONCLUSIVE first (rules 1 and 2). Its tag verdict follows (section 5).
       It is never dropped and never INCONCLUSIVE for want of a device value.
     - While any tag has an attempt left (never run, or an admitted retry not run) or an open attempt, `score`
       refuses. No flag changes this: `score --stopped` (section 8) gives no `results.json` and no H.
     - While an ended attempt's `<tag>.partial` awaits its rename (section 4.2), `score` refuses in both modes
       until `close` has done it.
     - A complete run is always scored from its outputs.

## 5. Rows and rule

- **Rule:** `gates_v2.evaluate` as frozen: K = 1.5, the v2 floors and type table, `eval/gates_v2.metrics.json` as at
  BASE (it only marks the out-of-envelope checks). No bound, metric or floor is changed.
- **Rows per tag:** the 13 metrics of GATES_PREREG.md section 2 on `fresh_a` and on `fresh_b`, each the worst case
  over the split's 8 samples: 26 rows. The metrics are `latent_pcc`, `latent_nrmse`, `und_kv_l{0,13,27}_pcc`,
  `velocity_{video,action}_{pcc,nrmse}`, `action_pcc`, `action_nrmse`, `joint_err_deg_max` and
  `gripper_abs_err`. The tags are `fast_base`, `accurate_base`, `fast_fix` and `accurate_fix`.
- **Row key:** (split, metric). The tag prefix is dropped when two tags are compared.
- **Per-row verdict, frozen:**
  - NO-DATA if a reference is not computable, or ref_bf16 and ref_fp32 are the same computation;
  - INCONCLUSIVE if a reference is missing, changed or off canonical, or `e_ref` is not finite;
  - FAIL if the device value is missing (a tag with no complete run, section 4.4) or not finite, or exceeds its
    bound;
  - PASS otherwise.
- **Tag verdict, frozen** (`gates_v2.port_verdict`, GATES_V2_PREREG.md section 4, recorded): FAIL if any row
  fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA (every row
  NO-DATA).

## 6. Verdict of H (fixed here, before any data exists)

- **C1, candidate.** All 26 rows of `fast_fix` are PASS.
  - It FAILS if any row of `fast_fix` is FAIL: a measured FAIL, a FAIL for a missing device value (no complete run
    and no attempt left, section 4.4), or a FAIL on the kept outputs of an attempt that did not complete (section
    4.3).
  - It is UNDECIDED if no row fails but some row is INCONCLUSIVE or NO-DATA.
- **C3, `accurate` unchanged.**
  - It HOLDS if `accurate_fix` equals `accurate_base` bit for bit on all 16 samples: the action chunk, the action
    latents and every stage tap (dtype, shape, values). This is the expected case, by construction.
  - Otherwise, no row key that is PASS for `accurate_base` may be FAIL for `accurate_fix`. C3 FAILS if one is,
    also when `accurate_fix` has no complete run (its rows are FAIL, section 4.4). It is UNDECIDED if some row of
    either tag is INCONCLUSIVE or NO-DATA, or if `accurate_base` has no complete run: it is the control, and its
    FAIL rows for a missing value are no measurement.
  - A difference is reported as a finding either way, since by construction there should be none.
- **Power.** It HOLDS if `fast_base` fails at least one of its 4 und K/V rows (`und_kv_l13_pcc`,
  `und_kv_l27_pcc` on `fresh_a` and `fresh_b`).
  - It is BROKEN if all 4 PASS: then this sample cannot show the defect on record.
  - It is UNDECIDED if none fails but some is open, or if `fast_base` has no complete run: its FAIL rows for a
    missing value are no measurement of the defect.
- **H**, in this order:
  1. **FAIL** if C1 or C3 FAILS. A measured FAIL of the candidate is never masked by missing or open data of
     another tag, or by the power check, once `score` or `score --stopped` runs: `score` then gives H FAIL, and
     `score --stopped` (a stop, section 8) publishes the FAIL rows, with no H and no PASS.
  2. Otherwise **INCONCLUSIVE** if C1, C3 or the power check is UNDECIDED, or the power check is BROKEN.
  3. Otherwise **PASS**.
- **C2 of the earlier draft is dropped.** It said no PASS -> FAIL for `fast_fix` against either base, which C1
  already implies, so it could never decide anything. The `fast_base` -> `fast_fix` PASS -> FAIL keys are recorded.
- **Recorded, not part of H:** each tag's verdict; every row with `d_device`, `e_ref`, bound and ratio; per-sample
  metrics of every tag and of `ref_bf16`.
- **What follows from H.**
  - PASS: the candidate may go to a merge and release decision, with the speed measure of section 8 and the docs of
    section 8. The record's FAIL stays first.
  - FAIL or INCONCLUSIVE: the candidate is not merged on this evidence, and these 16 episodes are used.

## 7. Risk stated in advance

**Seen margins of the candidate** (record samples; they chose it, so the margins are overstated):
- und K/V 0.41-0.43 of the bound;
- velocity rows up to 0.44 (`gate/velocity_action_nrmse`);
- `gripper_abs_err` 0.25 / 0.26;
- every other row at or below 0.22.

**The gripper row is the likely way to FAIL.** It stays a binding row. Its mechanism is **unresolved**: the
diagnosis shows sensitivity and two-outcome behaviour, not a cause. A fresh FAIL on it is a FAIL of H and is not
called unrelated to precision. The seen facts (`gripper_risk_seen.json`, from `dev/gripper_risk_seen.py`):
- Three of the 16 seen samples have device outputs above the gate bound of 0.186 in some of the 25 diagnosis
  variants:
  - `droid_000008_0054`: 3 of 25 variants, 0.317-0.324 (bf16 reference 0.122);
  - `droid_000003_0079`: 3 of 25, 0.200-0.241 (bf16 0.063);
  - heldout `droid_000018_0050`: 4 of 25, 0.190-0.227, including `gen:all` (bf16 0.077).
- The bf16 reference itself lands at 0.225 on heldout `droid_000015_0043`. That sets the heldout bound at 0.339 and
  hides the heldout excursions. A fresh split passes or fails this row mostly on whether its bf16 reference also
  lands on a bad outcome somewhere and widens the bound.
- **Seen-data estimate** that the row fails on at least one fresh split (the 16 seen samples as the population: all
  6,435 partitions into two splits of 8, and a 200,000-draw bootstrap with replacement):

| model | `fast_fix` | `accurate` | `fast_base` | any of the three |
|---|---:|---:|---:|---:|
| each profile's own seen errors (partitions / bootstrap) | 0 % / 0 % | 0.6 % / 2.6 % | 58 % / 51 % | 58 % / 51 % |
| bootstrap, each drawn sample's error taken from a random one of the 8 variants with HiFi4 gen matmuls (the candidate's error class) | **19 %** | | | |
| the same, from all 25 variants | 31 % | | | |

  The candidate's own 0 % is optimistic: these samples chose it. The second line treats which outcome a sample
  lands on as luck at the candidate's error level.
  So a rough **one-in-five chance (0-31 %) that H fails on the gripper row** even if the candidate fixes what the
  diagnosis found. For `fast_base` and `accurate` the row does not enter H. It enters for `accurate` only through C3
  when `accurate_fix` is not bit-identical. These numbers are for the download decision, not a result.

**Other risks:**
- **Power:** every one of the 16 seen samples alone puts `fast_base`'s und K/V rows at 4.2-5.7x their bounds, so the
  power check is very unlikely to fail.
- **Cost of a negative result:** 70.2 MB of download, about 6.6 h of CPU references, and about 10-20 min of card
  time (4 tags x 16 eager samples, about 4 s each, plus one seen sample, load and kernel builds per attempt).
  These 16 episodes are then used.

## 8. Rules of the run

- **The first complete run of a tag is the result** (complete as section 4.2 defines it, from the outputs).
  `fresh_v2.py` refuses any attempt once a complete one exists.
- **At most two attempts per tag.** The second is the one retry. `fresh_v2.py` decides whether it is allowed, from
  the committed end record of attempt 1. Nothing typed by hand admits it: `--note` is only a note.
- **End classes**, set by `fresh_v2.py` (`end_class` in every end record):

  | class | when (the first that applies) | admits the retry |
  |---|---|---|
  | `complete` | the outputs are complete (section 4.2), whatever the exit status | no: it is the result |
  | `exception_before_fresh` | an exception in the tool, and the record shows no fresh process began (no `fresh_started`, no `fresh.log`, no fresh output) | yes |
  | `signal` | the tool got SIGTERM, SIGHUP or SIGINT during the attempt (one that comes while the start record is written is delivered after its commit, and counts; one that comes while the end record is written comes after the attempt, section 4.2) | no |
  | `exception` | any other exception in the tool itself during the attempt | no |
  | `interrupted` | no end record (the process died, or the end record's write failed and was taken back); closed by `close` | no |
  | `timeout` | the tool's own watchdog stopped the last e2e process | yes |
  | `card_hang` | the last e2e log reports a hung card (a line matching `is hung`, e.g. "NOC0 is hung") | yes |
  | `killed` | the last e2e process was killed by SIGKILL (rc -9, or 137), as the OOM killer does | yes |
  | `seen_check` | the seen step ended otherwise without its pre-freeze chunk and a clean exit: no fresh sample ran | yes |
  | `exit` | the fresh e2e process exited non-zero or died by another signal, outputs incomplete | no |
  | `incomplete` | the fresh e2e process exited 0, outputs incomplete | no |

  - The retry follows only a fault with its own evidence (the tool's watchdog, a SIGKILL, the card's hang report),
    or an attempt whose record shows that no fresh sample ran (`seen_check`, `exception_before_fresh`).
  - `exit`, `incomplete` and `exception` are failures of the code, which a retry would repeat.
  - `signal` and `interrupted` are stops from outside the tool, of unknown cause, which can come at any moment,
    also after some fresh outputs were seen. They admit no retry: being strict here can cost a FAIL (section 4.4),
    never a mask.
  - After an end class that admits no retry, the tag has no attempt left.
  - **A strict asymmetry** (stated, not changed): a SIGKILL or a power loss during the start record's commit leaves
    a written start record and no fresh process. `recover` commits the record and `close` closes the attempt as
    `interrupted`, with no retry, while the same state reached by an exception (a failed commit) is
    `exception_before_fresh`, which admits it (section 4.2). For `fast_fix` that costs a FAIL for a missing device
    value with nothing measured; it can never mask a FAIL.
  - **The same cost of a take-back** (stated, not changed): a full disk or an I/O error during an end record's
    write is taken back (section 4), so the attempt stays open and `close` ends it `interrupted` (unless its
    outputs are complete), with no retry; for `fast_fix` that means FAIL rows for a missing device value. The same
    error during a fetch or extract record uses up that try. The 10 GiB room check before each step makes both
    unlikely; neither can mask a FAIL.
  - A busy card lock and every refusal before the start record are not attempts: nothing is recorded.
- **No attempt is stopped by hand.** The watchdog ends hangs. A stop by hand ends the attempt as `signal` (or, by
  SIGKILL of the tool, `interrupted`), which admits no retry; its kept outputs are still scored (section 4.3).
  - A hand stop of an `e2e_device.py` process itself (a `kill -9`, or a SIGSTOP that the watchdog then ends) looks
    to the tool like an OOM kill or a hang: `killed` or `timeout`, which admit the retry. The tool cannot tell
    them apart, so this rule forbids it.
  - Such a retry cannot hide a measured FAIL. The device is deterministic, and the kept outputs of `fast_fix` are
    scored.
- **No step is stopped by hand either**, and no other process takes `$F/ledger.lock`. Not running a step, a tag or
  a retry on purpose is a stop by hand too, so it is forbidden: the tags are run in the order of section 4.2,
  without delay. A stall of that kind would read as **stopped, incomplete**, never as H FAIL, so a stall can never
  stand in for a FAIL; and as below, a stop is no PASS either.
- **Failed and interrupted attempts** are kept with their records. They are not the tag's run; the kept outputs of
  `fast_fix` are scored as section 4.3 says, and can only add FAIL rows. `results.json` lists every attempt.
- **If the card hangs** ("NOC0 is hung"), the watchdog or the hang report ends the attempt (`timeout` or
  `card_hang`).
  1. Reset the card with `flock ~/.p150.lock tt-smi -r 0`.
  2. Run `fresh_v2.py device --tag <tag> --anchor <sha>` once more.
  3. If that also fails, the tag has no attempt left and no complete run: its rows are FAIL for a missing device
     value (section 4.4), and section 6 says what that does to H.
- **fetch and extract** each get at most two tries, on record in `step_runs/<step>-<time>.json`, with the anchor:
  - each try ends with its committed record (and, for extract, the sample manifest, made from `.partial`); only
    then is `.partial` renamed: to `$F/droid` (or `$F/samples`) if the try succeeded, else to
    `$F/droid.failed-<time>` (or `$F/samples.failed-<time>`);
  - a rename that a kill stopped after the commit is finished by the next call of the step, from the record;
  - a try that fails (a curl error, a digest mismatch, any exception) has a `failed` record;
  - a try killed before its record, or whose record's write failed and was taken back (section 4), leaves a
    `.partial`, which the next try closes with an `interrupted` record and moves to `.failed-<time>`; it counts as
    a try;
  - after a complete try the step is never run again. After two tries without one, the check stops there, with no
    result.
  - No result can follow from these tries: the digests are fixed before the freeze, and the cut is a fixed decode.
- **When the check cannot finish**, it stops there, and the check is reported as **stopped, incomplete** at that
  step, with its records:
  - its rows are made by `fresh_v2.py score --stopped --anchor <sha>`, the only way rows of a stopped check are
    made, and each is published as it is, with its values; a FAIL row stays FAIL;
  - no PASS and no H is claimed: the candidate is not merged on this check, and its 16 episodes count as used, as
    for FAIL or INCONCLUSIVE (section 6), once the download has begun. A stop at the first `fetch`'s guards (all of
    section 4 run there), before any file is downloaded, uses none;
  - this is consistent with GATES_V2_PREREG section 4 ("every row is published"; "a FAIL stays a FAIL"): no row is
    dropped, changed or relabelled, and the check is not called complete.
  `score --stopped`:
  - runs only where `score` refuses for a stop: a tag never run, or a retry not run, which can never start
    (below), outputs that differ from their records, or a device folder not on record. The tool cannot tell a run that can never start from one
    not yet made: running `--stopped` while a tag could still run is the stall by hand forbidden above. Every other
    guard of `score` must pass, the card lock included. Where `score` would run, it refuses and points to `score`;
    while an attempt is open, or an ended attempt's `<tag>.partial` awaits its rename, it refuses as `score` does
    (`close` first);
  - computes with `score`'s own code (the same functions, nothing added): each complete tag from its run, each tag
    with no attempt left with its 26 rows for a missing device value, and the kept outputs of `fast_fix`
    (section 4.3). A missing reference keeps its rows INCONCLUSIVE, as in `score`;
  - lists a tag that never ran as `not run`, one with a retry left as `not scored: retry left`, and a complete
    run whose outputs differ from its record as `not scored`, each with no rows; kept outputs that differ from
    their end record are not scored either, and then no kept output of `fast_fix` is, an intact attempt's
    included (as in `score`). Each such difference is among the reasons it records;
  - writes `stopped_rows.json` through `put_records`, never `results.json`: status "stopped, incomplete", H
    none, the reasons `score` refused on, every attempt on record, and the rows. It claims no tag verdict, no PASS
    and no H, and prints no PASS;
  - runs once: after it no step runs but `recover`, so neither it nor `score` runs again.
  In a stop that every step refuses (a record `recover` refuses, an index lock, a torn ledger, a failed
  take-back, an attributes file or reflog problem, a record committed by hand, `$F` lost, a reset; section 4),
  `score --stopped` refuses too, as nothing can be committed: no row is made, and the report lists the records
  as committed and says that no row was scored, even if the outputs of every tag are complete on disk, which then
  stay unscored for good (the cost of this design). Before any device attempt has ended, no row exists to be made.
  A stop withholds H and can never change it, except that a complete `results.json` which `recover` has committed
  gives H (below): no record is written again, replaced or removed. It cannot finish in these cases:
  - two fetch or extract tries without a complete one;
  - a record that `recover` refuses (section 4): a pending record that was never written (a SIGKILL or a power
    loss between its pending line and its write), or one cut short by a SIGKILL or a power loss during its write.
    A cut end record also stops every step that reads the records: each refuses, on the ledger check or because
    the record does not parse;
  - a `.git/index.lock`, which a SIGKILL or a power loss of any git that writes the index (a commit, a `git
    status`), or a git process killed by its timeout, can leave, or another git process can hold (section 4). It
    holds no record, but this rule does not remove it, so the check stops, also behind a complete `results.json`;
  - a take-back that fails (section 4): what it leaves is refused by the guards;
  - an attributes file in the git folder, an attribute git gives a record's path, or a reflog that cannot be read,
    is not kept, or lacks the freeze commit (section 4);
  - a torn last line of `$F/ledger.jsonl`, which a SIGKILL or a power loss during a ledger append can leave (an
    error is cut back, section 4): the ledger does not parse, and every step refuses;
  - a reference file cut short by an OOM kill or a full disk while `make_refs.py` saves it: a re-run keeps the
    files it has and `--force` is forbidden, so the manifest step fails, and the check stops at `refs`;
  - a tag whose first attempt is never run, or can never start because a check of section 4.2 keeps refusing (for
    example the BASE clone's), and a retry that the end record admits but that is never run or can never start.
    `score` refuses while either holds (section 4.4), so no H is given; `score --stopped` (above) then makes the
    rows on record, the FAIL rows of `fast_fix` among them;
  - a record committed by hand, `$F` lost, or a reset that the reflog shows (section 4);
  - outputs of a complete run or of a kept attempt that differ from their record, or a `$F/device/<tag>` folder
    not on record (a disk fault or a hand edit): `score` refuses, and `score --stopped` (above) makes the rows
    it can.
  - If a complete `results.json` was written before the stop, `recover` commits it unchanged and H is read from it
    (section 4), unless `recover` refuses (an index lock, or another guard of section 4), which is a stop at
    `score`: no H. A cut
    `results.json`, or a pending one never written, is that stop too: no H. If none was begun, there is no
    `results.json` and no H.
  - A `run.json.tmp` that a kill leaves in an attempt's folder is ignored.
- After the freeze, no change under `code/` and no change to the rule. A code change needs a new pre-registration on
  episodes not used here.
- **Speed** (with the result, not part of H): `fast` at FIX against `fast` and `accurate` at BASE.
  - Traced, on the first gate sample `droid_000001_0088` (the sample `code/scripts/bench.py` times, as the diagnosis
    did; the shipped sample is `droid_000016_0058`; speed is not an accuracy row), 2 warm-up + 10 requests per
    block, load1 recorded;
  - the order within each round alternates (ABC, CBA, ...), counterbalanced. The diagnosis order was fixed, not
    counterbalanced.
  - Published figures stay marked as measured with the old settings until then.
- **Docs to change only after a PASS** (phase 2):
  - the profile text in `README.md:17`, `tt-model.yaml:64` and `tt-model.yaml:136-138` ("`fast` runs the matmuls at
    HiFi2");
  - `tt-model.yaml:195`;
  - `packaging/README.rendered.md:72-73`, `:103-105` and `:162`;
  - the speed figures of `fast`.

## 9. Files

- Evidence folder: `packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26/`.
  - **Pinned at the freeze** (`fresh_v2.PINNED`; no later commit may change them):
    - `selection.json`, `gripper_risk_seen.json`;
    - `hub_sha256.json`, `hub_paths_info.raw.json`, `hub_method_check.raw.json`;
    - `seen_record_outputs.json` (the record's seen-sample outputs, hashed before the freeze);
    - `prefreeze/` (`prefreeze_check.json` and its two logs; `base_seen_check.json` and its two logs).
  - **Later**, written and committed by `fresh_v2.py`, append-only:
    - `step_runs/` (fetch and extract);
    - `sample_manifest.json` (SAMPLE_SHA);
    - `reference_runs/` and `reference_manifest.v2.json`;
    - `device_runs/`;
    - `results.json`, or in a stop `stopped_rows.json` (section 8).
  - On the test PC, outside the repo: `$F/ledger.jsonl` and `$F/ledger.lock` (section 4), and the reference
    manifest as `make_refs.py` wrote it, `$F/reference_manifest.v2-<time>.json` (section 4.1).
- Tooling: `code/scripts/fresh_v2.py`, `code/tt_cosmos3_policy/tests/test_fresh_v2_host.py`,
  `dev/gripper_risk_seen.py`, `dev/prefreeze_check.py`, `dev/base_seen_check.py`.
  - The two files under `code/` are pinned by the freeze commit: `fresh_v2.py` refuses to run if `code/` has changed
    since then.
  - The `dev/` scripts take no part in H.
- Diagnosis: `ports/.audit/autonomous-2026-12-26/cosmos3-fastdiag/DIAGNOSIS.md` (outside this repo) and the
  `diag-fast-profile-2026-12-26/` evidence.
