"""The fresh held-out check of the `fast` candidate (docs/PREREG_FAST_FRESH_2026-12-26.md): select, hub, fetch,
extract, refs, device, score (and recover, close). Every output is written once, at a fixed place. Every step on fresh data runs only from
the registered checkout on the test PC (CHECKOUT), and commits its own records there.

    python code/scripts/fresh_v2.py select --meta $DROID/meta/episodes.jsonl --tokenizer $SNAP/text_tokenizer
    python code/scripts/fresh_v2.py hub            # hub_sha256.json from the committed paths-info response
    # ---- the freeze: one commit that turns the prereg's status line from DRAFT to FROZEN and changes nothing else
    # Every later step needs --anchor <the latest SHA recorded on the Mac>; after each step the Mac fast-forwards.
    python code/scripts/fresh_v2.py fetch --anchor $A
    python code/scripts/fresh_v2.py extract --meta $DROID/meta/episodes.jsonl --anchor $A
    flock ~/.ram.lock <reference venv>/bin/python code/scripts/fresh_v2.py refs --role fp32 --anchor $A  # bf16, manifest
    python code/scripts/fresh_v2.py device --tag fast_fix --anchor $A   # takes ~/.p150.lock itself
    python code/scripts/fresh_v2.py score --anchor $A                   # a tag with no complete run: FAIL rows
    # after a kill, a crash or a failed commit (prereg section 4): first `recover`, then `close`
    python code/scripts/fresh_v2.py recover --anchor $A   # commits the records the ledger lists as pending
    python code/scripts/fresh_v2.py close --anchor $A     # finishes half-done ends, closes attempts whose process died

Tags: `fast_base` and `accurate_base` run `e2e_device.py` of BASE_CLONE, whose `code/` tree is BASE's; `fast_fix`
and `accurate_fix` run that of the registered checkout itself, whose `code/` tree is the frozen one.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from tt_cosmos3_policy.host import request as rq  # noqa: E402

BASE = "4c469fcbd8b5944d27c373f44039f008469d434b"  # dev main, the code of the v2 result on record
FIX = "4ed8674213d146905c54e9a066b77b3fb85ef380"  # the candidate profile change
TOOLING = ("code/scripts/fresh_v2.py", "code/tt_cosmos3_policy/tests/test_fresh_v2_host.py")
PREREG = "docs/PREREG_FAST_FRESH_2026-12-26.md"
DRAFT_LINE, FROZEN_LINE = "> **DRAFT, NOT FROZEN.**", "> **FROZEN.**"  # how the prereg's status line starts
EVIDENCE_REL = "packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26"
EVIDENCE = ROOT / EVIDENCE_REL
SELECTION = EVIDENCE / "selection.json"
HUB = EVIDENCE / "hub_sha256.json"
HUB_RAW = EVIDENCE / "hub_paths_info.raw.json"
HUB_SHA256 = "6fc4b94c4c43a71447288fa7444a67adbaa19d21ad35d7f043005b8d162279bc"  # of hub_sha256.json, fixed before the freeze
HUB_CHECK_RAW = EVIDENCE / "hub_method_check.raw.json"  # the same query on two of the record's files
SAMPLE_MANIFEST = EVIDENCE / "sample_manifest.json"
REF_MANIFEST = EVIDENCE / "reference_manifest.v2.json"
RUNS_REL, REF_RUNS_REL = f"{EVIDENCE_REL}/device_runs", f"{EVIDENCE_REL}/reference_runs"
RUNS, REF_RUNS = ROOT / RUNS_REL, ROOT / REF_RUNS_REL
RESULTS = EVIDENCE / "results.json"
STOPPED_REL = f"{EVIDENCE_REL}/stopped_rows.json"  # the rows of a stopped check, by `score --stopped` (section 8)
STOPPED = ROOT / STOPPED_REL
STEP_RUNS_REL = f"{EVIDENCE_REL}/step_runs"  # the tries of fetch and extract
STEP_RUNS = ROOT / STEP_RUNS_REL
SEEN_RECORD = EVIDENCE / "seen_record_outputs.json"  # the record's seen-sample outputs, hashed before the freeze
# The records the tool writes after the freeze, each through put_records with its ledger lines.
LATER = (STEP_RUNS_REL, f"{EVIDENCE_REL}/sample_manifest.json", REF_RUNS_REL,
         f"{EVIDENCE_REL}/reference_manifest.v2.json", RUNS_REL, f"{EVIDENCE_REL}/results.json", STOPPED_REL)
OVERRIDES = "eval/gates_v2.metrics.json"
# No commit after the freeze commit may change these, and they must be clean in the working tree.
PINNED = ("code", PREREG, *(f"{EVIDENCE_REL}/{n}" for n in ("selection.json", "gripper_risk_seen.json",
                                                             "hub_sha256.json", "hub_paths_info.raw.json",
                                                             "hub_method_check.raw.json",
                                                             "seen_record_outputs.json", "prefreeze")))
AUTHOR = ("1c99", "1c99@users.noreply.github.com")  # the identity of the records the tool commits

# Fixed places on the test PC (prereg section 4); "~" is the home folder there.
CHECKOUT = Path("~/diag/cosmos3-fast").expanduser()  # the one registered tool checkout
BASE_CLONE = Path("~/diag/cosmos3-fresh-base").expanduser()  # a clean clone at BASE
DATA = Path("~/data/cosmos3-edge-policy-p150").expanduser()  # $D
FRESH = DATA / "fresh-2026-12-26"  # $F
DROID_DIR, SAMPLES, REFS, DEVICE_ROOT = FRESH / "droid", FRESH / "samples", FRESH / "refs", FRESH / "device"
SEEN_SRC = DATA / "samples"  # the record's samples
LEDGER = FRESH / "ledger.jsonl"  # one line per record the tool committed
LOCK = Path("~/.p150.lock").expanduser()
TT_METAL_PIN = "18b718f8"
TIMEOUT_S = 3600  # the watchdog, per e2e_device.py process
MAX_ATTEMPTS = 2  # per tag: the first, and one retry after an infrastructure fault
# The end classes that admit the one retry (prereg section 8): faults with their own evidence, or no fresh sample run.
# Not: signal, interrupted, exit, incomplete, exception.
RETRY_CLASSES = ("timeout", "killed", "card_hang", "seen_check", "exception_before_fresh")
KILL_RCS = (-9, 137)  # SIGKILL, as the OOM killer sends it
MISSING = "device value missing: {tag} has no complete run (GATES_V2_PREREG.md section 4, rule 3)"
HANG_RE = re.compile(r"\bis hung\b")  # tt-metal's report of a hung card, e.g. "NOC0 is hung"
STEP_TRIES = 2  # fetch and extract: the first try and one more
MIN_FREE = 10 * 2**30  # bytes free on the data disk before a download or a device attempt
ENV_KEYS = ("TT_METAL_HOME", "TT_DISPATCH_CORE_TYPE", "TT_METAL_KERNEL_PATH", "TT_LOGGER_LEVEL", "HF_HUB_OFFLINE")
# Each device attempt first runs this seen sample and needs the chunk it gave before the freeze (prefreeze/ and the
# diagnosis speed.jsonl; the record's device/fast/eager and device/accurate/eager outputs).
SEEN = "droid_000001_0088"
SEEN_FILES = {"droid_000001_0088.json": "45825c9c72c7a8f02457968fea7602adf21d0aa3fc238b45072003b302c69323",
              "droid_000001_0088_exterior_1.png": "4e052b97751170783873fd8945a1d2e93b664776be1d92c2100cd65899952411",
              "droid_000001_0088_exterior_2.png": "bcc7d860f57ddf7c302cf9ecad8fab0d2fa502c1d107e1c4e0a412d56b97d385",
              "droid_000001_0088_wrist.png": "b53a5fc977207bea5c67906e501bc1b33e1963791dd2dd53f1d4fdc07b852549"}
SEEN_ACTIONS = {"fast_fix": "e537d05f7d2a00b1a0f07e6f233dfaa68e494e33708d954171bb9f017ef12329",
                "accurate_fix": "9348a3f2696dffee1532449493b88979bf20c408c7071c4e65bc9307a3de7576",
                "accurate_base": "9348a3f2696dffee1532449493b88979bf20c408c7071c4e65bc9307a3de7576",
                "fast_base": "08976e8116cd0b3dc4297bac7db3bfcff304c7b000328feecf4cb2a62c135c4e"}

# The record's rule (code/scripts/prepare_droid.py, which imports av at the top; the host test checks these against
# its source): episodes in index order among the first 400 lines, non-empty task, length >= 99, frame length // 3.
META_SHA256 = "410a90ae3dae52d3a1b88e4054a4e81764b67cfa27453a991834c89dd3a245a9"
META_LINES = 400
MIN_LEN = 99
PER_SPLIT = 8
REVISION = "56b622ac23335c2bb5909e1e3c72416033c65acf"
HUB_API = f"https://huggingface.co/api/datasets/cadene/droid_1.0.1/paths-info/{REVISION}"
RESOLVE = f"https://huggingface.co/datasets/cadene/droid_1.0.1/resolve/{REVISION}"
VIDEO_KEYS = ("observation.images.wrist_left", "observation.images.exterior_1_left",
              "observation.images.exterior_2_left")
RECORD = ("droid_000001_0088", "droid_000002_0137", "droid_000003_0079", "droid_000007_0105", "droid_000008_0054",
          "droid_000009_0074", "droid_000010_0049", "droid_000011_0184", "droid_000012_0037", "droid_000013_0143",
          "droid_000014_0072", "droid_000015_0043", "droid_000016_0058", "droid_000017_0052", "droid_000018_0050",
          "droid_000019_0045")
SPLITS = ("fresh_a", "fresh_b")
TAGS = {"fast_base": ("fast", "base"), "accurate_base": ("accurate", "base"), "fast_fix": ("fast", "fix"),
        "accurate_fix": ("accurate", "fix")}
POWER_ROWS = tuple(f"{s}/und_kv_l{i}_pcc" for s in SPLITS for i in (13, 27))
PASS, FAIL, INCONCLUSIVE, NO_DATA = "PASS", "FAIL", "INCONCLUSIVE", "NO-DATA"
HELD, FAILS, BROKEN, UNDECIDED = "HOLDS", "FAILS", "BROKEN", "UNDECIDED"  # BROKEN: the power check only


# ---------------------------------------------------------------------------------------------------- small helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_once(p: Path, text: str | bytes) -> None:
    """Every output of this check is written once: the first complete result is the one on record."""
    p = Path(p)
    if p.exists():
        sys.exit(f"{p} exists: outputs of this check are never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        f.write(text.encode() if isinstance(text, str) else text)
        f.flush()
        os.fsync(f.fileno())


def replace_text(p: Path, text: str) -> None:
    """For the copy of an end record in its own folder, which a later close may write again; atomic."""
    tmp = Path(p).with_name(Path(p).name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def dump(doc) -> str:
    return json.dumps(doc, indent=1, default=float) + "\n"


def git(repo: Path, *args: str) -> str:
    """A read-only git command; also under a hold of the stop signals (extract's manifest), so it has a timeout."""
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=GIT_TIMEOUT).strip()


def code_tree(repo: Path, rev: str = "HEAD") -> str:
    return git(repo, "rev-parse", f"{rev}:code")


def code_problems(repo: Path, side: str, base: str = BASE, fix: str = FIX, tooling=TOOLING) -> list[str]:
    """Why `repo` may not run the `side` ("base" or "fix") tags: code/ must be committed and clean; for base its
    tree must be BASE's, for fix it may differ from FIX's only in the tooling files."""
    out = []
    if git(repo, "status", "--porcelain", "--untracked-files=all", "--", "code"):
        out.append("code/ has uncommitted or untracked files")
    if side == "base":
        if code_tree(repo) != code_tree(repo, base):
            out.append(f"code/ tree {code_tree(repo)} is not {base[:7]}'s {code_tree(repo, base)}")
    else:
        changed = set(git(repo, "diff", "--name-only", fix, "HEAD", "--", "code").split())
        if changed - set(tooling):
            out.append(f"code/ differs from {fix[:7]} outside the tooling: {sorted(changed - set(tooling))}")
    return out


def committed(repo: Path, path: Path) -> bool:
    """`path` is tracked and equal to HEAD's copy."""
    rel = Path(path).resolve().relative_to(Path(repo).resolve()).as_posix()
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
                             capture_output=True, timeout=GIT_TIMEOUT).returncode == 0
    return tracked and subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel],
                                      timeout=GIT_TIMEOUT).returncode == 0


def tilde(x) -> str:
    return str(x).replace(str(Path.home()), "~")


def show(repo: Path, rev: str, path: str) -> str | None:
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True, text=True,
                       timeout=GIT_TIMEOUT)
    return r.stdout if r.returncode == 0 else None


def status_index(lines: list[str]) -> int | None:
    """The prereg's status line: its first line that starts with "> **"."""
    return next((i for i, line in enumerate(lines) if line.startswith("> **")), None)


def prereg_status(text: str) -> str | None:
    lines = text.splitlines()
    i = status_index(lines)
    if i is None:
        return None
    return "FROZEN" if lines[i].startswith(FROZEN_LINE) else "DRAFT"


def freeze_commit(repo: Path, prereg: str = PREREG) -> str | None:
    """The first commit at which the prereg reads FROZEN."""
    for c in git(repo, "log", "--reverse", "--format=%H", "--", prereg).split():
        text = show(repo, c, prereg)
        if text is not None and prereg_status(text) == "FROZEN":
            return c
    return None


def freeze_parent(repo: Path, c: str) -> str | None:
    """The reviewed commit: the freeze commit's only parent."""
    parents = git(repo, "rev-list", "--parents", "-n", "1", c).split()[1:]
    return parents[0] if len(parents) == 1 else None


def freeze_commit_problems(repo: Path, c: str, prereg: str = PREREG) -> list[str]:
    """The freeze commit differs from its one parent in one line only: the prereg's status line, whose start turns
    from DRAFT_LINE into FROZEN_LINE."""
    p = freeze_parent(repo, c)
    if p is None:
        return [f"the freeze commit {c[:7]} must have exactly one parent"]
    files = git(repo, "diff", "--no-renames", "--name-only", p, c).splitlines()
    if files != [prereg]:
        return [f"the freeze commit {c[:7]} changes {files}, not only {prereg}"]
    old, new = (show(repo, p, prereg) or "").split("\n"), (show(repo, c, prereg) or "").split("\n")
    i = status_index(old)
    if i is None or not old[i].startswith(DRAFT_LINE) or \
            new != old[:i] + [FROZEN_LINE + old[i][len(DRAFT_LINE):]] + old[i + 1:]:
        return [f"the freeze commit {c[:7]} must change only the status line, from DRAFT to FROZEN"]
    return []


def freeze_problems(repo: Path, prereg: str = PREREG, pinned=PINNED, base: str = BASE, fix: str = FIX) -> list[str]:
    """Why nothing may run on fresh data in `repo`: the prereg must read FROZEN at HEAD; the freeze commit must change
    the status line only; no commit after it (and no uncommitted change) may touch `code/`, the prereg or the pinned
    evidence. This also pins the tooling files, which code_problems lets differ from FIX."""
    p = Path(repo) / prereg
    text = p.read_text() if p.is_file() else ""
    if prereg_status(text) != "FROZEN":
        return [f"{prereg} is not FROZEN: nothing runs on fresh data before the freeze"]
    c = freeze_commit(repo, prereg)
    if c is None:
        return [f"{prereg} reads FROZEN, but no commit froze it"]
    out = freeze_commit_problems(repo, c, prereg)
    if base not in text or fix not in text:
        out.append(f"{prereg} does not name this tool's BASE {base[:7]} and FIX {fix[:7]}")
    if git(repo, "status", "--porcelain", "--untracked-files=all", "--", *pinned):
        out.append("uncommitted or untracked changes under the frozen paths")
    later = git(repo, "log", "--format=%h", f"{c}..HEAD", "--", *pinned).split()
    if later:
        out.append(f"commits after the freeze commit {c[:7]} change frozen paths: {later}")
    return out


def checkout_problems(root: Path, checkout: Path) -> list[str]:
    if Path(root).resolve() != Path(checkout).resolve():
        return [f"steps on fresh data run only from the registered checkout {tilde(checkout)}, not {tilde(root)}"]
    return []


def evidence_problems(repo: Path = ROOT, rel: str = EVIDENCE_REL) -> list[str]:
    if git(repo, "status", "--porcelain", "--untracked-files=all", "--", rel):
        return [f"{rel} has uncommitted changes: every record is committed first"]
    return []


def append_only_problems(repo: Path, c: str, rel: str = EVIDENCE_REL,
                         ledgers=(RUNS_REL, REF_RUNS_REL, STEP_RUNS_REL)) -> list[str]:
    """After the freeze the evidence folder only grows: no commit after the freeze commit deletes, changes or renames
    a file in it, and no run record exists at the freeze commit."""
    out = []
    changed = git(repo, "log", "--no-renames", "--diff-filter=DMT", "--format=%h", f"{c}..HEAD", "--", rel).split()
    if changed:
        out.append(f"commits {changed} delete or change evidence after the freeze: {rel} is append-only")
    if git(repo, "ls-tree", "-r", "--name-only", c, "--", *ledgers):
        out.append("run records exist at the freeze commit")
    return out


def is_ancestor(repo: Path, a: str, b: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", a, b],
                          capture_output=True, timeout=GIT_TIMEOUT).returncode == 0


def anchor_problems(repo: Path, anchor: str | None, c: str) -> list[str]:
    """`--anchor`: the latest commit recorded on the Mac (STATUS and REQUESTS). A full SHA, at or after the freeze
    commit `c`, and an ancestor of HEAD: records that reached the Mac cannot be dropped on the test PC unseen."""
    if not anchor or not re.fullmatch(r"[0-9a-f]{40}", anchor):
        return ["--anchor must be the full SHA of the latest commit recorded on the Mac (prereg section 4)"]
    if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{anchor}^{{commit}}"],
                      capture_output=True, timeout=GIT_TIMEOUT).returncode:
        return [f"--anchor {anchor[:7]} is not a commit in this checkout"]
    out = []
    if not is_ancestor(repo, c, anchor):
        out.append(f"--anchor {anchor[:7]} does not descend from the freeze commit {c[:7]}")
    if not is_ancestor(repo, anchor, "HEAD"):
        out.append(f"HEAD does not descend from --anchor {anchor[:7]}: records that reached the Mac are missing here")
    return out


def ledger_entries(ledger: Path) -> tuple[list[tuple[int, dict]], list[str]]:
    entries, bad = [], []
    for n, line in enumerate(Path(ledger).read_text().splitlines(), 1):
        try:
            e = json.loads(line)
            if not all(isinstance(e[k], str) for k in ("path", "sha256", "commit")):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            bad.append(f"{Path(ledger).name} line {n} is not a ledger entry")
            continue
        entries.append((n, e))
    return entries, bad


def at_head(repo: Path, path: str, want: str) -> bool:
    blob = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{path}"], capture_output=True, timeout=GIT_TIMEOUT)
    return blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == want


def head_records(repo: Path, later=LATER) -> list[str]:
    """The records of this check at HEAD: the files under the paths only put_records writes."""
    out = git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", *later)
    return out.split("\n") if out else []


def ledger_problems(repo: Path, ledger: Path | None = None, fresh: Path | None = None,
                    allow_pending: bool = False, later=LATER) -> list[str]:
    """$F/ledger.jsonl: for each record the tool commits, a `pending` line (step, path, sha256) written before the
    record, then a line with the commit SHA. While $F exists the ledger must exist, every line's record must be at
    HEAD with its sha256, and every commit named must be in HEAD's history. A pending record not at HEAD (a kill or
    a failed commit inside put_records) is refused until `recover` commits it; `allow_pending` is for recover itself.
    Both ways round: every record of this check at HEAD must have a ledger line with its sha256 (none is committed
    by hand), and $F may not be missing while HEAD holds one (review 6, notes N3 and N4)."""
    ledger, fresh = Path(ledger or LEDGER), Path(fresh or FRESH)
    held = head_records(repo, later)
    if not fresh.exists():
        return [f"{tilde(fresh)} is missing, but HEAD holds {len(held)} records of this check: its data and ledger "
                f"are gone"] if held else []
    if not ledger.is_file():
        return [f"{tilde(fresh)} exists without {ledger.name}: the ledger of committed records is gone"]
    entries, out = ledger_entries(ledger)
    for n, e in entries:
        pending = e["commit"] == "pending"
        if not pending and not is_ancestor(repo, e["commit"], "HEAD"):
            out.append(f"{ledger.name} line {n}: commit {e['commit'][:7]} is not in HEAD's history")
        elif not at_head(repo, e["path"], e["sha256"]):
            if pending and allow_pending:
                continue
            out.append(f"{ledger.name} line {n}: {e['path']} is not at HEAD with its sha256 {e['sha256'][:12]}" +
                       (" (pending: run `fresh_v2.py recover`)" if pending else ""))
    lined = {(e["path"], e["sha256"]) for _, e in entries}
    for path in held:
        blob = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{path}"], capture_output=True, check=True,
                              timeout=GIT_TIMEOUT).stdout
        if (path, hashlib.sha256(blob).hexdigest()) not in lined:
            out.append(f"{path} is at HEAD with no ledger line for its sha256: not committed by this tool")
    return out


def status_entries(root: Path, rel: str) -> list[tuple[str, str]]:
    """(git status code, path) of every untracked or changed file under `rel`."""
    out = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "-z", "--untracked-files=all",
                          "--no-renames", "--", rel], check=True, capture_output=True, text=True,
                         timeout=GIT_TIMEOUT).stdout
    return [(e[:2], e[3:]) for e in out.split("\0") if e]


def uncommitted_problems(root: Path, ledger: Path | None = None, rel: str = EVIDENCE_REL) -> list[str]:
    """No step runs while a file in the evidence folder is uncommitted: a record the tool wrote and has not yet
    committed (a kill or a failed commit inside put_records) is committed first, never lost or replaced. Such a
    record has a pending line, and is for `recover` (ledger_problems names it). Any other uncommitted file was not
    written by the tool, which writes records only after their pending line: no step commits it."""
    ledger = Path(ledger or LEDGER)
    pending = {(e["path"], e["sha256"]) for _, e in ledger_entries(ledger)[0] if e["commit"] == "pending"} \
        if ledger.is_file() else set()
    out = []
    for code, path in status_entries(root, rel):
        p = Path(root) / path
        new = code == "??" or code[0] == "A"  # not at HEAD: untracked, or added by a commit that did not happen
        have = sha256_file(p) if new and p.is_file() else None
        if new and (path, have) in pending:
            continue  # a record the tool wrote: for `recover` (review 7, note N4)
        if new and any(q == path for q, _ in pending):
            why = ("a pending record whose bytes are not the ones its ledger line names (cut short by a kill during "
                   "its write?): `recover` refuses it and the check stops")
        elif new:
            why = "uncommitted, and no pending ledger line names it: the tool did not write it"
        else:
            why = "changed after its commit"
        out.append(f"{path}: {why}: no step runs until it is resolved (prereg section 4)")
    return out


def reflog_problems(repo: Path, c: str) -> list[str]:
    """Every commit HEAD has been at since the freeze commit `c` is still in HEAD's history (HEAD's reflog). A reset
    on the test PC leaves the record commits it dropped there, so it is refused also with a new, empty $F, which the
    ledger cannot see (review 7, note N7). Commits from before the freeze are not checked. It fails closed (review
    8, item 5): the reflog must be readable, kept (`core.logAllRefUpdates` not false), and must hold `c` itself,
    since the registered checkout was at the freeze commit before the first step; an expired reflog or a checkout
    cloned at a later commit than `c` is refused. A reflog edited by hand (`git reflog expire` or `delete`) is
    tampering, outside what it can see (prereg section 4, trust boundary)."""
    kept = subprocess.run(["git", "-C", str(repo), "config", "--get", "core.logAllRefUpdates"], capture_output=True,
                          text=True, timeout=GIT_TIMEOUT).stdout.strip().lower()
    if kept in ("false", "no", "off", "0"):
        return ["core.logAllRefUpdates is false, not the default: the reflog cannot be relied on to show a reset"]
    got = subprocess.run(["git", "-C", str(repo), "log", "-g", "--format=%H", "HEAD"], capture_output=True, text=True,
                         timeout=GIT_TIMEOUT)
    if got.returncode:
        return [f"HEAD's reflog cannot be read (git log -g: rc {got.returncode}): a reset could not be seen"]
    log = list(dict.fromkeys(got.stdout.split()))
    if c not in log:
        return [f"the freeze commit {c[:7]} is not in HEAD's reflog (expired, or this checkout was cloned at a later "
                f"commit): a reset could not be seen"]
    dropped = [h for h in log if not is_ancestor(repo, h, "HEAD") and is_ancestor(repo, c, h)]
    return [f"HEAD was at {[h[:7] for h in dropped]} after the freeze, which are not in its history now: a reset "
            f"dropped commits of this check"] if dropped else []


def git_path(repo: Path, name: str) -> Path:
    """A file in the repo's git folder (also for a worktree)."""
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--git-path", name], capture_output=True, text=True,
                         check=True, timeout=GIT_TIMEOUT).stdout.strip()
    return Path(repo) / out if not Path(out).is_absolute() else Path(out)


def attributes_problems(repo: Path, rel=None) -> list[str]:
    """`$GIT_DIR/info/attributes` is not switched off by `core.attributesFile=/dev/null`: while it holds anything, no
    record is committed, since a filter it names could change a record's bytes (review 8, note N5). Nor while git
    gives any attribute to a record's path `rel` (a `.gitattributes` in the working tree, review 9, note N1): `git
    check-attr -a` must print nothing for each of them."""
    p = git_path(repo, "info/attributes")
    out = [f"{p.name} in the git folder is not empty: no record is committed while an attributes file can change "
           f"its bytes; nothing written"] if p.is_file() and p.stat().st_size else []
    if rel:
        got = subprocess.run(["git", "-C", str(repo), "-c", "core.attributesFile=/dev/null", "check-attr", "-a", "--",
                              *rel], capture_output=True, text=True, timeout=GIT_TIMEOUT)
        if got.returncode or got.stdout.strip():
            out.append(f"git gives a record's path attributes ({tilde(got.stdout.strip() or got.stderr.strip())[:200]}"
                       f"): no record is committed while a filter can change its bytes; nothing written")
    return out


def record_probes() -> list[str]:
    """Paths that stand for the records of this check: a record file, or a name in a record folder."""
    return [x if x.endswith(".json") else f"{x}/probe.json" for x in LATER]


def git_state_problems(repo: Path) -> list[str]:
    """A `.git/index.lock` (a git process that writes the index, killed during it; or one still running, which no
    operator starts during the check) is never removed by hand: every commit would fail, so every step, `recover`
    included, refuses and the check stops, also behind a complete results.json (prereg section 4; review 8, D1).
    And the attributes above, for the record paths. `fetch` runs these before any download (review 9, note N4)."""
    lock = git_path(repo, "index.lock")
    out = [f"{tilde(lock)} exists: an index lock (a git process that writes the index, killed, or still running) is "
           f"never removed by hand; the check stops (prereg section 4)"] if lock.exists() else []
    return out + attributes_problems(repo, record_probes())


def fresh_problems(root: Path = ROOT, anchor: str | None = None, recovering: bool = False) -> list[str]:
    """The guards of every step on fresh data. `recovering`: for `recover`, which commits the pending records."""
    out = checkout_problems(root, CHECKOUT) + freeze_problems(root) + code_problems(root, "fix")
    c = freeze_commit(root)
    if c is not None:
        out += append_only_problems(root, c) + anchor_problems(root, anchor, c) + reflog_problems(root, c)
    out += git_state_problems(root) + ledger_problems(root, allow_pending=recovering)
    return out if recovering else out + stopped_problems(root) + uncommitted_problems(root)


def stopped_problems(root: Path = ROOT) -> list[str]:
    """Once `score --stopped` has written stopped_rows.json the check has ended, stopped: no step runs after it
    but `recover` (which may still have to commit it), so it runs once and `score` never follows it."""
    p = Path(root) / STOPPED_REL
    return [f"{p.name} exists: the check is stopped, incomplete (prereg section 8); no step runs after `score "
            f"--stopped` but `recover`"] if p.exists() else []


def open_fresh(fresh: Path | None = None, ledger: Path | None = None) -> None:
    """$F and its empty ledger come into being together, by one rename: $F never exists without its ledger."""
    fresh, ledger = Path(fresh or FRESH), Path(ledger or LEDGER)
    if fresh.exists():
        return
    tmp = fresh.with_name(fresh.name + ".new")
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / ledger.name).touch()
    tmp.rename(fresh)


def take_back(err: BaseException, *undo) -> None:
    """Run each undo step after `err`; a step that fails too is noted on `err`, which the caller raises."""
    for step in undo:
        try:
            step()
        except Exception as e:  # noqa: BLE001 - the first error is the one raised; what is left, the guards find
            err.add_note(f"not taken back: {type(e).__name__}: {e}")


def cut_ledger(ledger: Path, size: int) -> None:
    """The ledger back to its first `size` bytes, synced."""
    with open(ledger, "r+b") as f:
        f.truncate(size)
        f.flush()
        os.fsync(f.fileno())


def ledger_append(ledger: Path, entries: list[dict]) -> None:
    """Lines are only appended, whole, then synced. An append that fails part way (a full disk, an I/O error) is cut
    back to the ledger's size before it, so it leaves no torn line (review 7, item 2)."""
    ledger = Path(ledger)
    size = ledger.stat().st_size if ledger.is_file() else None
    try:
        with open(ledger, "a") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")
            f.flush()
            os.fsync(f.fileno())
    except BaseException as e:
        if size is not None:
            take_back(e, lambda: cut_ledger(ledger, size))
        raise


def create_record(p: Path, data: bytes, made: list[Path]) -> None:
    """A new record, written once and synced. `made` gets each folder and the file this call created, in order:
    what put_records removes again if it cannot go on."""
    for d in [d for d in reversed(p.parents) if not d.exists()]:
        d.mkdir()
        made.append(d)
    with open(p, "xb") as f:
        made.append(p)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def remove_made(p: Path) -> None:
    p.rmdir() if p.is_dir() and not p.is_symlink() else p.unlink()


GIT_TIMEOUT = 300  # seconds, for each git process the tool starts: some run with the stop signals blocked


def git_commit(repo: Path, rel: list[str], message: str) -> str:
    """Commit exactly `rel`, in the repo's identity. No hook runs and no attributes file from the configuration is
    read; it refuses while `$GIT_DIR/info/attributes` holds anything or git gives `rel` any attribute (review 7 note
    N5, review 8 note N5, review 9 note N1). No
    maintenance, gc or fsmonitor daemon is started (they would inherit the blocked signals), and HEAD's move is
    logged. Each git process gets GIT_TIMEOUT seconds; at the limit it is killed and TimeoutExpired is raised: an
    error of step 3 for put_records, and a killed git may leave a stale index lock, which stops the check (review 8,
    item 2). Returns the new HEAD."""
    bad = attributes_problems(repo, rel)
    if bad:
        sys.exit("\n".join(bad))
    plain = ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "core.attributesFile=/dev/null", "-c",
             "maintenance.auto=false", "-c", "gc.auto=0", "-c", "core.fsmonitor=false", "-c",
             "core.logAllRefUpdates=true"]
    subprocess.run([*plain, "add", "--", *rel], check=True, stdin=subprocess.DEVNULL, timeout=GIT_TIMEOUT)
    subprocess.run([*plain, "-c", f"user.name={AUTHOR[0]}", "-c", f"user.email={AUTHOR[1]}", "-c",
                    "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", message, "--", *rel],
                   check=True, stdin=subprocess.DEVNULL, timeout=GIT_TIMEOUT)
    return subprocess.run([*plain, "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          timeout=GIT_TIMEOUT).stdout.strip()


def ledger_lock(ledger: Path, wait: bool = True) -> int:
    """$F/ledger.lock, held by put_records from before a record's pending line to after its commit line: `recover`
    never sees a record or a commit that is still on its way. A crashed holder's lock ends with its process."""
    import fcntl

    fd = os.open(Path(ledger).with_name("ledger.lock"), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        os.close(fd)
        sys.exit("ledger.lock is busy: a step is committing its records; nothing recovered")
    return fd


def put_records(records: dict, message: str, repo: Path = ROOT, ledger: Path | None = None) -> str:
    """Write and commit the tool's own records (`records`: path -> text), and nothing else. This is the one way a
    record comes into being (prereg section 4), all under one hold of $F/ledger.lock:
    1. a `pending` line per record, with the sha256 of the text about to be written, synced;
    2. each record, written once and synced;
    3. one commit of exactly those records;
    4. a line per record with the commit SHA.
    The lock is taken before anything is written, so a wait for it leaves nothing. SIGTERM, SIGHUP and SIGINT are
    held from step 1 to step 4, not ignored: one that comes then is delivered after the hold (held_signals).
    An error before step 3 (a full disk, an I/O error, too many open files) is taken back: the ledger is cut back to
    its size before step 1 and the folders and files this call created are removed (it replaces none), so nothing
    of this call is left. What that costs is the caller's (prereg section 4): no attempt for a start record, an
    attempt left open (closed `interrupted` by `close`) for an end record, a `.partial` that counts as an
    interrupted try for a fetch or extract record; `refs` and `score` can run again (review 8, item 1). An error in
    step 4 is cut back to the pending lines: the state of a kill between steps 3 and 4, which needs nothing. An
    error in step 3 (also a git timeout) leaves the written records for `recover`, as a kill does. A kill after
    step 1 leaves a pending line: `recover` commits a record written in step 2 unchanged; a pending line whose
    record was never written, or was cut short by a kill during its write, stops the check. Returns the commit
    SHA."""
    ledger = Path(ledger or LEDGER)
    repo_r = Path(repo).resolve()
    items = [(Path(p), Path(p).resolve().relative_to(repo_r).as_posix(),
              t.encode() if isinstance(t, str) else bytes(t)) for p, t in records.items()]
    for p, _, _ in items:
        if p.exists():
            sys.exit(f"{p} exists: outputs of this check are never overwritten")
    bad = attributes_problems(repo, [r for _, r, _ in items])
    if bad:  # before anything is written
        sys.exit("\n".join(bad))
    fd = ledger_lock(ledger)
    try:
        with held_signals():
            if not ledger.is_file():
                sys.exit(f"{tilde(ledger)} is missing: nothing written")
            size, made = ledger.stat().st_size, []
            shas = {r: hashlib.sha256(data).hexdigest() for _, r, data in items}
            try:
                ledger_append(ledger, [{"step": message, "path": r, "sha256": shas[r], "commit": "pending",
                                        "time": now()} for _, r, _ in items])
                for p, _, data in items:
                    create_record(p, data, made)
            except BaseException as e:
                take_back(e, lambda: cut_ledger(ledger, size), *(lambda q=q: remove_made(q) for q in reversed(made)))
                raise
            sha = git_commit(repo, [r for _, r, _ in items], message)
            ledger_append(ledger, [{"step": message, "path": r, "sha256": shas[r], "commit": sha, "time": now()}
                                   for _, r, _ in items])
    finally:
        os.close(fd)
    return sha


def recover_pending(repo: Path = ROOT, ledger: Path | None = None) -> list[str]:
    """After a kill, a crash or a failed commit inside put_records: commit exactly the pending records that are not
    at HEAD, each from the working tree with its ledger sha256, and nothing else. Any other state is refused, also
    a pending record that is not in the working tree (never written, or removed): it writes and deletes nothing."""
    ledger = Path(ledger or LEDGER)
    fd = ledger_lock(ledger, wait=False)
    try:
        return _recover(repo, ledger)
    finally:
        os.close(fd)


def _recover(repo: Path, ledger: Path) -> list[str]:
    entries, bad = ledger_entries(ledger)
    todo, steps = {}, []
    for n, e in entries:
        if e["commit"] != "pending" or at_head(repo, e["path"], e["sha256"]):
            continue
        p = Path(repo) / e["path"]
        if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"HEAD:{e['path']}"],
                          capture_output=True, timeout=GIT_TIMEOUT).returncode == 0:
            bad.append(f"{ledger.name} line {n}: pending {e['path']} is in HEAD with other content: records are new")
        elif not p.is_file():
            bad.append(f"{ledger.name} line {n}: pending {e['path']} is not in the working tree (never written: a "
                       f"kill between its ledger line and its write; or removed): the check stops (prereg section 4)")
        elif sha256_file(p) != e["sha256"]:
            bad.append(f"{ledger.name} line {n}: pending {e['path']} is in the working tree with another sha256")
        todo[e["path"]] = e["sha256"]
        steps += [e.get("step", "?")] if e.get("step") not in steps else []
    if bad:
        sys.exit("\n".join(bad + ["nothing recovered"]))
    if not todo:
        return []
    bad = git_state_problems(repo)
    if bad:  # a stale index lock: no commit can succeed, and it is never removed by hand (review 8, D1)
        sys.exit("\n".join(bad + ["nothing recovered"]))
    rel = sorted(todo)
    message = f"{'; '.join(steps)} (committed by recover)"
    with held_signals():  # as steps 3 and 4 of put_records
        sha = git_commit(repo, rel, message)
        ledger_append(ledger, [{"step": message, "path": r, "sha256": todo[r], "commit": sha, "time": now()}
                               for r in rel])
    return rel


def cmd_recover(a) -> None:
    problems = fresh_problems(anchor=a.anchor, recovering=True)
    if problems:
        sys.exit("\n".join(problems))
    take_lock(LOCK, "recover refuses while a device process may run")
    print("\n".join(recover_pending()) or "nothing pending")


def load_record(p: Path) -> dict:
    """A record of this check. One that does not parse (cut short by a kill during its write, which `recover`
    refuses) stops every step that reads the records, with a refusal (prereg section 8; review 7, note N3)."""
    try:
        return json.loads(Path(p).read_text())
    except ValueError as e:  # also a UnicodeDecodeError
        sys.exit(f"{tilde(p)} does not parse ({type(e).__name__}): a record cut short; no step that reads the "
                 f"records runs (prereg section 8)")


def step_records(runs: Path, step: str) -> list[dict]:
    return [load_record(p) for p in sorted(Path(runs).glob(f"{step}-*.json"))] if Path(runs).is_dir() else []


def step_attempt(step: str, final: Path, work, *, runs: Path, put, on_complete=None, tries: int = STEP_TRIES,
                 anchor: str | None = None) -> dict:
    """fetch and extract (prereg section 8). The work is done in `<final>.partial`. Each try ends with a committed
    record `<runs>/<step>-<stamp>.json` (and, for extract, the sample manifest, made from `.partial`; `on_complete`
    gives path -> text), written and committed by `put` (put_records); only then is `.partial` renamed, to `final`
    if the work succeeded, else `<final>.failed-<stamp>`. A rename that a kill stopped after the commit is finished
    first. A `.partial` with no record (a killed try) is closed with an "interrupted" record and moved to
    `.failed-<stamp>`: it counts as a try. At most `tries` tries, none after a complete one."""
    final, recs = Path(final), step_records(runs, step)
    partial = final.with_name(final.name + ".partial")
    if recs and partial.exists() and not final.with_name(recs[-1]["folder"]).exists():
        partial.rename(final.with_name(recs[-1]["folder"]))  # its record is committed; the rename was not done
        print(f"{step}: {partial.name} renamed to {recs[-1]['folder']}, as its committed record says", flush=True)
    if final.exists() or any(r["status"] == "complete" for r in recs):
        sys.exit(f"{step}: done already ({tilde(final)}); it is never redone")

    def stamp_now() -> tuple[str, str]:
        t = now()
        while recs and stamp_of(t) == recs[-1].get("stamp"):  # one stamp per record
            t = now()
        return t, stamp_of(t)

    if partial.exists():
        _, stamp = stamp_now()
        rec = {"step": step, "stamp": stamp, "try": len(recs) + 1, "status": "interrupted", "anchor": anchor,
               "reason": "a .partial with no record: the process died, or its record's write failed and was taken "
                         "back",
               "folder": f"{final.name}.failed-{stamp}"}
        p = Path(runs) / f"{step}-{stamp}.json"
        with held_signals():
            put({p: dump(rec)}, f"fresh check: {step} try {rec['try']} interrupted")
            partial.rename(final.with_name(rec["folder"]))
        recs.append(rec)
    if len(recs) >= tries:
        sys.exit(f"{step}: all {tries} tries are used (prereg section 8)")
    started, stamp = stamp_now()
    rec = {"step": step, "stamp": stamp, "try": len(recs) + 1, "anchor": anchor, "started": started}
    exc = None
    try:
        partial.mkdir(parents=True)
        rec.update(work(partial) or {})
        rec.update(status="complete", reason=None)
    except BaseException as e:  # noqa: BLE001 - every try gets its record; the exception is raised again
        rec.update(status="failed", reason=tilde(f"{type(e).__name__}: {e}")[:500])
        exc = e
    with held_signals():  # a signal now waits until the record is committed and the folder renamed
        partial.mkdir(parents=True, exist_ok=True)
        dest = final if rec["status"] == "complete" else final.with_name(f"{final.name}.failed-{stamp}")
        rec.update(finished=now(), folder=dest.name)
        p = Path(runs) / f"{step}-{stamp}.json"
        extra = dict(on_complete(partial)) if on_complete and rec["status"] == "complete" else {}
        put({p: dump(rec), **extra}, f"fresh check: {step} try {rec['try']} {rec['status']}")
        partial.rename(dest)
    if exc is not None:
        raise exc
    return rec


# ---------------------------------------------------------------------------------------------------- selection
def caption_sha256(task: str) -> str:
    """What the und tower sees is the caption, not the raw task ("X" and "X." give the same caption)."""
    return hashlib.sha256(rq.caption(task).encode()).hexdigest()


def task_of(e: dict) -> str:
    return e["tasks"][0].strip() if e["tasks"] else ""


def derive(episodes: list[dict]) -> list[dict]:
    """The per-episode facts the rule needs; no task text (only metrics and digests are committed)."""
    return [{"episode": e["episode_index"], "length": e["length"], "has_task": bool(task_of(e)),
             "caption_sha256": caption_sha256(task_of(e)) if task_of(e) else None}
            for e in sorted(episodes, key=lambda e: e["episode_index"])]


def sample_name(episode: int, length: int) -> str:
    return f"droid_{episode:06d}_{length // 3:04d}"


def choose(rows: list[dict]) -> dict:
    """The record's rule continued: the eligible episodes after the record's 16, skipping any whose caption equals
    the caption of a record episode or of an earlier fresh episode; the first 8 are fresh_a, the next 8 fresh_b."""
    good, why = [], {}
    for r in rows:
        if not r["has_task"]:
            why[r["episode"]] = "empty task"
        elif r["length"] < MIN_LEN:
            why[r["episode"]] = f"length {r['length']} < {MIN_LEN}"
        else:
            good.append(r)
    record = good[:2 * PER_SPLIT]
    seen = {r["caption_sha256"] for r in record}
    picks = []
    for r in good[2 * PER_SPLIT:]:
        if len(picks) == 2 * PER_SPLIT:
            break
        if r["caption_sha256"] in seen:
            why[r["episode"]] = "caption equals that of a record or an earlier fresh episode"
            continue
        seen.add(r["caption_sha256"])
        picks.append(r)
    if len(picks) < 2 * PER_SPLIT:
        raise ValueError(f"only {len(picks)} fresh episodes")
    lo, hi = record[-1]["episode"], picks[-1]["episode"]

    def item(r):
        return {"episode": r["episode"], "length": r["length"], "frame": r["length"] // 3,
                "name": sample_name(r["episode"], r["length"]), "caption_sha256": r["caption_sha256"]}

    return {"record": [sample_name(r["episode"], r["length"]) for r in record],
            "fresh_a": [item(r) for r in picks[:PER_SPLIT]], "fresh_b": [item(r) for r in picks[PER_SPLIT:]],
            "skipped": [{"episode": e, "reason": why[e]} for e in sorted(why) if lo < e < hi]}


def read_meta(path: Path) -> list[dict]:
    if sha256_file(path) != META_SHA256:
        sys.exit(f"{path}: sha256 is not the pinned {META_SHA256}")
    return [json.loads(line) for line in Path(path).read_text().splitlines()[:META_LINES]]


def cmd_select(a) -> None:
    episodes = read_meta(a.meta)
    rows = derive(episodes)
    sel = choose(rows)
    if tuple(sel["record"]) != RECORD:
        sys.exit(f"the rule does not give the record's 16 samples: {sel['record']}")
    tokens = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        by_ep = {e["episode_index"]: e for e in episodes}
        rec_eps = [int(n.split("_")[1]) for n in RECORD]
        fresh = sel["fresh_a"] + sel["fresh_b"]
        ids = {ep: tuple(rq.token_ids(tok, rq.caption(task_of(by_ep[ep])))) for ep in
               rec_eps + [i["episode"] for i in fresh]}
        if len(set(ids.values())) != len(ids):
            sys.exit("two selected or record episodes have the same cond token ids")
        tokens = {i["name"]: len(ids[i["episode"]]) for i in fresh}
    doc = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md section 3",
           "source": {"dataset": f"cadene/droid_1.0.1@{REVISION}", "meta": "meta/episodes.jsonl",
                      "meta_sha256": META_SHA256, "lines": META_LINES},
           "rule": "index order, non-empty task, length >= 99, frame length // 3; skip the record's 16 and any "
                   "episode whose caption equals that of a record or an earlier fresh episode; 8 fresh_a, 8 fresh_b",
           **sel, "cond_tokens": tokens,
           "token_ids_distinct": "checked" if tokens else "not checked (no tokenizer given)",
           "episodes": rows}
    write_once(a.write, dump(doc))
    print(json.dumps({k: [i["name"] for i in sel[k]] for k in SPLITS}), sel["skipped"])


# ---------------------------------------------------------------------------------------------------- samples
def source_paths(episode: int) -> list[str]:
    return [f"data/chunk-000/episode_{episode:06d}.parquet",
            *(f"videos/chunk-000/{k}/episode_{episode:06d}.mp4" for k in VIDEO_KEYS)]


def fresh_items(sel: dict) -> list[tuple[str, dict]]:
    return [(s, i) for s in SPLITS for i in sel[s]]


def all_source_paths(sel: dict) -> list[str]:
    return [r for _, i in fresh_items(sel) for r in source_paths(i["episode"])]


def hub_query_cmd(paths: list[str], out: Path) -> list[str]:
    """The Hub's paths-info query for `paths` at REVISION: metadata only (path, size, LFS sha256), no file data."""
    return ["curl", "-sS", "-f", "-X", "POST", HUB_API, *(a for p in paths for a in ("--data-urlencode", f"paths={p}")),
            "--data-urlencode", "expand=false", "-o", str(out)]


def hub_doc(raw: bytes, paths: list[str], queried_at: str) -> dict:
    """hub_sha256.json from the paths-info response. Every path must be an LFS file with a sha256 and a size."""
    entries = {e["path"]: e for e in json.loads(raw)}
    files, bad = {}, []
    for p in paths:
        e = entries.get(p) or {}
        lfs = e.get("lfs") or {}
        oid, size = lfs.get("oid", ""), lfs.get("size")
        if re.fullmatch(r"[0-9a-f]{64}", oid) and isinstance(size, int) and size > 0 and e.get("size") == size:
            files[p] = {"sha256": oid, "size": size}
        else:
            bad.append(p)
    if bad:
        raise ValueError(f"no LFS sha256 and size for {bad}: stop, no freeze")
    if set(entries) != set(paths):
        raise ValueError(f"the response holds other paths: {sorted(set(entries) - set(paths))}")
    return {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md section 3", "dataset": f"cadene/droid_1.0.1@{REVISION}",
            "query": {"api": "paths-info", "url": HUB_API, "command": hub_query_cmd(paths, Path(HUB_RAW.name)),
                      "note": "metadata only; `fresh_v2.py hub --query` runs this command", "queried_at": queried_at,
                      "response": HUB_RAW.name, "response_sha256": hashlib.sha256(raw).hexdigest()},
            "count": len(files), "total_bytes": sum(f["size"] for f in files.values()), "files": files}


def hub_problems(repo: Path = ROOT, hub: Path = HUB, raw: Path = HUB_RAW, sel: dict | None = None,
                 want: str = HUB_SHA256) -> list[str]:
    """hub_sha256.json must be committed, be the pinned file and follow from the committed response."""
    if not (committed(repo, hub) and committed(repo, raw)):
        return [f"{hub.name} and {raw.name} must be committed"]
    if sha256_file(hub) != want:
        return [f"{hub.name}: sha256 is not the pinned {want}"]
    doc = json.loads(hub.read_text())
    sel = sel if sel is not None else json.loads(SELECTION.read_text())
    try:
        if hub_doc(raw.read_bytes(), all_source_paths(sel), doc["query"]["queried_at"]) != doc:
            return [f"{hub.name} does not follow from {raw.name} and the selection"]
    except (ValueError, KeyError) as e:
        return [f"{hub.name}: {e}"]
    return []


def cmd_hub(a) -> None:
    if not committed(ROOT, SELECTION):
        sys.exit(f"{SELECTION} must be committed first")
    paths = all_source_paths(json.loads(SELECTION.read_text()))
    if a.query:
        if HUB_RAW.exists():
            sys.exit(f"{HUB_RAW} exists: the response on record stays")
        subprocess.run(hub_query_cmd(paths, HUB_RAW), check=True)
    stamp = datetime.datetime.fromtimestamp(HUB_RAW.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    try:
        doc = hub_doc(HUB_RAW.read_bytes(), paths, a.queried_at or stamp)
    except ValueError as e:
        sys.exit(str(e))
    write_once(HUB, dump(doc))
    print(HUB, doc["count"], "files", doc["total_bytes"], "bytes")


def curl_get(url: str, part: Path) -> None:
    subprocess.run(["curl", "-fL", "-sS", "--retry", "3", "-o", str(part), url], check=True)


def fetch_all(dest: Path, files: dict, get=curl_get) -> None:
    """Each file to `<path>.part`, checked against its committed sha256 and size, then renamed. The first
    mismatch or download error stops the run; the `.part` stays for inspection."""
    for rel, want in files.items():
        p = Path(dest) / rel
        part = p.with_name(p.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        get(f"{RESOLVE}/{rel}", part)
        if (sha256_file(part), part.stat().st_size) != (want["sha256"], want["size"]):
            sys.exit(f"{rel}: sha256 or size differs from {HUB.name}; kept as {part}; stopped")
        part.rename(p)
        print("ok", rel, flush=True)


def cmd_fetch(a) -> None:
    problems = fresh_problems(anchor=a.anchor) + evidence_problems() + hub_problems() + disk_problems()
    if problems:
        sys.exit("\n".join(problems))
    open_fresh()
    files = json.loads(HUB.read_text())["files"]

    def work(dest: Path) -> dict:
        fetch_all(dest, files)
        return {"files": len(files), "bytes": sum(f["size"] for f in files.values())}

    step_attempt("fetch", DROID_DIR, work, runs=STEP_RUNS, put=put_records, anchor=a.anchor)
    print("all files equal", HUB.name)


def source_problems(root: Path, expected: dict, sel: dict) -> list[str]:
    """Each downloaded file against the sha256 the Hub lists for it at REVISION (LFS oid)."""
    out = []
    for _, i in fresh_items(sel):
        for rel in source_paths(i["episode"]):
            p = Path(root) / rel
            if rel not in expected:
                out.append(f"{rel}: no expected sha256")
            elif not p.is_file():
                out.append(f"{rel}: missing")
            elif sha256_file(p) != expected[rel]:
                out.append(f"{rel}: sha256 differs from the Hub's")
    return out


def cmd_extract(a) -> None:
    problems = fresh_problems(anchor=a.anchor) + evidence_problems() + hub_problems()
    if problems:
        sys.exit("\n".join(problems))
    sel = json.loads(SELECTION.read_text())
    expected = {rel: f["sha256"] for rel, f in json.loads(HUB.read_text())["files"].items()}
    problems = source_problems(DROID_DIR, expected, sel) + disk_problems()
    if problems:  # an existing sample manifest: step_attempt finishes a stopped rename first (review 7, item 1)
        sys.exit("\n".join(problems))
    from prepare_droid import CAMERAS, frame_at  # needs av; same decode as the record's samples
    import pandas as pd
    from PIL import Image

    by_ep = {e["episode_index"]: e for e in read_meta(a.meta)}

    def work(out: Path) -> dict:
        index = {}
        for split, i in fresh_items(sel):
            ep, frame, name = i["episode"], i["frame"], i["name"]
            if caption_sha256(task_of(by_ep[ep])) != i["caption_sha256"]:
                sys.exit(f"episode {ep}: caption differs from the selection")
            df = pd.read_parquet(DROID_DIR / f"data/chunk-000/episode_{ep:06d}.parquet")
            row = df[df["frame_index"] == frame].iloc[0]
            for cam, key in CAMERAS.items():
                img = frame_at(DROID_DIR / f"videos/chunk-000/{key}/episode_{ep:06d}.mp4", frame)
                Image.fromarray(img).save(out / f"{name}_{cam}.png")
            meta = {"episode": ep, "frame": frame, "split": split, "prompt": task_of(by_ep[ep]),
                    "joint_position": [float(v) for v in row["observation.state.joint_position"]],
                    "gripper_position": float(row["observation.state.gripper_position"]),
                    "source": f"cadene/droid_1.0.1@{REVISION}"}
            (out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
            index[name] = split
            print(name, split, flush=True)
        (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
        return {"samples": len(index)}

    def manifest(samples: Path) -> dict:
        doc = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md section 3", "freeze_commit": freeze_commit(ROOT),
               "tool_head": git(ROOT, "rev-parse", "HEAD"), "tool_code_tree": code_tree(ROOT),
               "selection_sha256": sha256_file(SELECTION), "hub_sha256_json_sha256": sha256_file(HUB),
               "meta_sha256": META_SHA256, "sources": {r: expected[r] for r in all_source_paths(sel)},
               "samples": {p.name: sha256_file(p) for p in sorted(samples.iterdir())}}
        return {SAMPLE_MANIFEST: dump(doc)}

    step_attempt("extract", SAMPLES, work, runs=STEP_RUNS, put=put_records, on_complete=manifest, anchor=a.anchor)


def sample_problems(samples_dir: Path | None = None) -> list[str]:
    samples_dir = Path(samples_dir or SAMPLES)
    if not committed(ROOT, SAMPLE_MANIFEST):
        return [f"{SAMPLE_MANIFEST.name} is not committed"]
    if not samples_dir.is_dir():
        return [f"{tilde(samples_dir)}: no samples"]
    want = json.loads(SAMPLE_MANIFEST.read_text())["samples"]
    have = {p.name: sha256_file(p) for p in sorted(samples_dir.iterdir())}
    return [] if have == want else ["the sample files differ from sample_manifest.json"]


def ref_records(ref_runs: Path) -> list[dict]:
    return [load_record(p) for p in sorted(Path(ref_runs).glob("*.json"))] if Path(ref_runs).is_dir() else []


def ref_run_problems(ref_runs: Path, sample_sha: str, ref_manifest_sha: str) -> list[str]:
    """The references come from `refs` runs on the committed samples: for fp32, bf16 and the manifest step, a run
    record with rc 0 and this sample manifest's sha256; the manifest step's record holds the reference manifest's."""
    recs, out = ref_records(ref_runs), []
    for role in ("fp32", "bf16", "manifest"):
        ok = [r for r in recs if r.get("role") == role and r.get("rc") == 0 and
              r.get("sample_manifest_sha256") == sample_sha]
        if not ok:
            out.append(f"no complete `refs --role {role}` run on this sample manifest")
        elif role == "manifest" and ok[-1].get("ref_manifest_sha256") != ref_manifest_sha:
            out.append("the reference manifest is not the one the manifest step wrote")
    if any(r.get("sample_manifest_sha256") != sample_sha for r in recs):
        out.append("a reference run on another sample manifest is on record")
    return out


def reference_problems(refs: Path | None = None) -> list[str]:
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm

    refs = Path(refs or REFS)
    if not committed(ROOT, REF_MANIFEST):
        return [f"{REF_MANIFEST.name} is not committed"]
    doc = json.loads(REF_MANIFEST.read_text())
    sel = json.loads(SELECTION.read_text())
    want = {(role, i["name"], s) for role in ("fp32", "bf16") for s, i in fresh_items(sel)}
    have = {(e["role"], e["sample"], e["split"]) for e in doc["entries"]}
    out = rm.verify(doc, refs)
    if doc["host"].get("deviations"):
        out.append(f"host deviations {doc['host']['deviations']}")
    if have != want:
        out.append("the reference manifest does not hold exactly the 32 fresh (role, sample) entries")
    try:
        if code_tree(ROOT, doc["port_commit"]) != code_tree(ROOT):
            out.append(f"the references were built at {doc['port_commit'][:7]}, whose code/ is not the frozen one")
    except subprocess.CalledProcessError:
        out.append(f"the references' port_commit {doc['port_commit']} is not in this repo")
    return out + ref_run_problems(REF_RUNS, sha256_file(SAMPLE_MANIFEST), sha256_file(REF_MANIFEST))


def cmd_refs(a) -> None:
    """code/scripts/make_refs.py, unchanged, on the fixed samples and refs folders, with a committed run record that
    ties the references to the sample manifest. Run it with the reference venv's python, in the canonical
    environment; make_refs refuses any other. The manifest step writes its manifest in $F, outside the repo; its
    bytes, unchanged, become reference_manifest.v2.json through put_records, with the run record."""
    problems = fresh_problems(anchor=a.anchor) + evidence_problems() + sample_problems() + disk_problems()
    sample_sha = sha256_file(SAMPLE_MANIFEST) if SAMPLE_MANIFEST.is_file() else None
    done = {r["role"] for r in ref_records(REF_RUNS) if r.get("rc") == 0 and r.get("sample_manifest_sha256") == sample_sha}
    if a.role in done:
        problems.append(f"`refs --role {a.role}` already completed")
    if a.role == "manifest" and not {"fp32", "bf16"} <= done:
        problems.append("the manifest step needs complete fp32 and bf16 runs first")
    if a.role == "manifest" and REF_MANIFEST.exists():
        problems.append(f"{REF_MANIFEST.name} exists: it is written once")
    if problems:
        sys.exit("\n".join(problems))
    started = now()
    made = FRESH / f"reference_manifest.v2-{stamp_of(started)}.json"  # outside the repo; never written again
    step = ["--manifest", "--write", str(made)] if a.role == "manifest" else ["--role", a.role]
    cmd = [sys.executable, str(ROOT / "code/scripts/make_refs.py"), "--samples", str(SAMPLES), "--out", str(REFS), *step]
    rec = {"role": a.role, "anchor": a.anchor, "sample_manifest_sha256": sample_sha, "freeze_commit": freeze_commit(ROOT),
           "tool_head": git(ROOT, "rev-parse", "HEAD"), "tool_code_tree": code_tree(ROOT), "python": python_state(),
           "cmd": [tilde(c) for c in cmd[1:]], "started": started}
    rc = subprocess.run(cmd, cwd=FRESH).returncode
    rec.update(rc=rc, finished=now())
    records = {}
    if a.role == "manifest":
        data = made.read_bytes() if rc == 0 and made.is_file() else None
        rec["ref_manifest_sha256"] = hashlib.sha256(data).hexdigest() if data is not None else None
        records = {REF_MANIFEST: data} if data is not None else {}
    else:
        rec["outputs"] = {p.name: sha256_file(p) for p in sorted((REFS / a.role).glob("*.pt"))}
    records = {REF_RUNS / f"{a.role}-{stamp_of(started)}.json": dump(rec), **records}
    put_records(records, f"fresh check: refs {a.role} {'done' if rc == 0 else f'rc {rc}'}")
    if rc:
        sys.exit(rc)


# ---------------------------------------------------------------------------------------------------- device
class Stopped(Exception):
    """SIGTERM or SIGHUP during an attempt; the attempt still ends with a committed end record."""


def _stop(signum, frame):
    raise Stopped(signal.Signals(signum).name)


STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


@contextlib.contextmanager
def held_signals():
    """SIGTERM, SIGHUP and SIGINT wait while records are written and committed: deferred, not ignored (review 7,
    item 3). They are blocked in this thread, and so in the git processes started meanwhile, which inherit the
    mask; one that another thread takes (torch may start threads) is caught by a handler that only notes it, since
    Python runs its handlers in the main thread whatever its mask. At the end the old handlers come back while the
    mask still blocks, then the mask is lifted (a blocked one goes to its old handler then), then each noted one is
    raised again, once (repeats of one signal coalesce). So a held signal does what it would have done, after the
    hold, at most once. The first one that ends the process ends it: a second, different one, or one that
    comes while the handlers are put in or back, may then not be delivered, only while a stop signal is already
    ending the process (review 8, item 2). Nested, only the outermost delivers: an inner one raises into the outer's
    mask."""
    noted, old, mask = [], {}, None
    try:
        for s in STOP_SIGNALS:
            old[s] = signal.signal(s, lambda n, f: noted.append(n))
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
        yield
    finally:
        try:
            restore_handlers(list(old.items()))
        finally:
            if mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        for s in dict.fromkeys(noted):
            signal.raise_signal(s)


def restore_handlers(items: list) -> None:
    """Every old handler back, also when one of them runs meanwhile and raises: each is set in the `finally` of the
    one before (review 8, note N1)."""
    if items:
        try:
            signal.signal(*items[0])
        finally:
            restore_handlers(items[1:])


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def stamp_of(t: str) -> str:
    return t.replace(":", "")


def _die_with_parent() -> None:
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: no orphan left on the card
    except (OSError, AttributeError):
        pass


def run_child(cmd: list[str], cwd: Path, timeout: float, pass_fds=(), log: Path | None = None) -> int | str:
    """One e2e_device.py process, in its own process group, its output in `log`. The watchdog kills the group after
    `timeout` seconds and returns "timeout"; an exception (a signal) also kills the group before it propagates. The
    group is killed at the end in every case, so nothing it started stays on the card."""
    with open(log, "ab") if log else contextlib.nullcontext() as f:
        p = subprocess.Popen(cmd, cwd=cwd, start_new_session=True, pass_fds=tuple(pass_fds),
                             preexec_fn=_die_with_parent, stdout=f, stderr=subprocess.STDOUT if f else None)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout"
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def take_lock(path: Path, busy: str = "no attempt started; run again when it is free") -> int:
    """The card lock (the same flock(2) lock as `flock ~/.p150.lock`), without waiting; held until the process ends."""
    import fcntl

    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        sys.exit(f"{tilde(path)} is busy: {busy}")
    return fd


def cache_state(path: Path | None) -> dict | None:
    """The ttnn cache's listing (names and sizes), not its contents."""
    if path is None:
        return None
    p = Path(path)
    files = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else []
    listing = "".join(f"{q.relative_to(p).as_posix()}\t{q.stat().st_size}\n" for q in files)
    return {"files": len(files), "bytes": sum(q.stat().st_size for q in files),
            "listing_sha256": hashlib.sha256(listing.encode()).hexdigest()}


def tt_metal_state() -> dict:
    home = os.environ.get("TT_METAL_HOME")
    if not home or not Path(home).is_dir():
        return {"home": tilde(home) if home else None, "head": None, "dirty": None}
    run = lambda *a: subprocess.run(["git", "-C", home, *a], capture_output=True, text=True,  # noqa: E731
                                    timeout=GIT_TIMEOUT).stdout.strip()
    return {"home": tilde(home), "head": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def python_state() -> dict:
    return {"executable": tilde(sys.executable), "version": sys.version.split()[0],
            "venv": tilde(os.environ.get("VIRTUAL_ENV", ""))}


def env_problems(tt: dict) -> list[str]:
    out = []
    if not (tt["head"] or "").startswith(TT_METAL_PIN) or tt["dirty"] is not False:
        out.append(f"TT_METAL_HOME must be tt-metal {TT_METAL_PIN} with no tracked change: {tt}")
    if os.environ.get("TT_DISPATCH_CORE_TYPE") != "worker":
        out.append("TT_DISPATCH_CORE_TYPE must be worker")
    return out


def disk_problems(paths=None, need: int = MIN_FREE) -> list[str]:
    """Room on the data disk and on the repo's disk before every step that writes (fetch, extract, refs, device,
    close, score), so that a full disk does not end an attempt or cut a record (review 7, item 2)."""
    out, disks = [], set()
    for p in map(Path, paths or (DATA, ROOT)):
        while not p.exists():
            p = p.parent
        if p.stat().st_dev in disks:
            continue
        disks.add(p.stat().st_dev)
        free = shutil.disk_usage(p).free
        if free < need:
            out.append(f"{tilde(p)}: {free / 2**30:.1f} GiB free, {need / 2**30:.0f} GiB needed")
    return out


def seen_file_problems(seen_src: Path | None = None, seen_files: dict = SEEN_FILES) -> list[str]:
    seen_src = Path(seen_src or SEEN_SRC)
    bad = [n for n, want in seen_files.items() if not (seen_src / n).is_file() or sha256_file(seen_src / n) != want]
    return [f"seen sample files {bad} are missing or differ from SEEN_FILES"] if bad else []


def seen_actions_sha(p: Path) -> str | None:
    """tensor_sha256 of the action chunk in a device output; None if it is missing or does not load."""
    if not Path(p).is_file():
        return None
    import torch

    from tt_cosmos3_policy._vendor.tt_med_common.refmanifest import tensor_sha256

    try:
        return tensor_sha256(torch.load(p, weights_only=False, map_location="cpu")["actions"])
    except Exception:
        return None


def output_ok(p: Path, name: str, profile: str) -> bool:
    """A fresh output the score can read: it loads and holds this sample's action chunk, action latents and stage
    taps, for this profile, eager, no control. Its values are not judged here: a non-finite value is a FAIL row,
    never an incomplete run."""
    import torch

    from tt_cosmos3_policy import gates

    try:
        o = torch.load(p, weights_only=False, map_location="cpu")
    except Exception:
        return False
    if not isinstance(o, dict) or \
            (o.get("sample"), o.get("profile"), o.get("mode"), o.get("control")) != (name, profile, "eager", None):
        return False
    taps = o.get("taps") if isinstance(o.get("taps"), dict) else {}
    need = ("latent_frame0", *(f"und_kv_l{i}" for i in gates.TAP_LAYERS), "velocity_cond_vision",
            "velocity_cond_action")
    return all(isinstance(o.get(k), torch.Tensor) for k in ("actions", "action_latents")) and \
        all(isinstance(taps.get(k), torch.Tensor) for k in need)


def fresh_complete(eager: Path, names, profile: str, check=output_ok) -> bool:
    """All fresh outputs present, none extra, each readable: decided from the outputs, never from an exit status."""
    have = {p.name for p in Path(eager).glob("*.pt")} if Path(eager).is_dir() else set()
    return have == {f"{n}.pt" for n in names} and all(check(Path(eager) / f"{n}.pt", n, profile) for n in names)


def hang_line(log: Path) -> str | None:
    """The tool's card-hang detection: the first line of an e2e log that reports a hung card ("NOC0 is hung")."""
    if not Path(log).is_file():
        return None
    for line in Path(log).read_text(errors="replace").splitlines():
        if HANG_RE.search(line):
            return tilde(line.strip())[:200]
    return None


def end_class(state: dict, complete: bool, hang: str | None, began: bool = True) -> str:
    """How an attempt ended (prereg section 8), from its outputs and its processes; never from a reason typed by
    hand. `state` says how far the attempt got: rc_seen, seen_ok, fresh_started (set just before the fresh process
    starts), rc (set once it returned), stopped. `began`: a fresh process may have started (fresh_started, a
    fresh.log or a fresh output exists)."""
    if complete:
        return "complete"
    if state.get("stopped") == "exception" and not began:
        return "exception_before_fresh"  # the tool failed before any fresh sample could start
    if state.get("stopped"):
        return state["stopped"]  # signal, exception or interrupted
    fresh = "rc" in state
    last = state["rc"] if fresh else state.get("rc_seen")
    if last == "timeout":
        return "timeout"
    if hang:
        return "card_hang"
    if last in KILL_RCS:
        return "killed"
    if not fresh:
        return "seen_check"  # the seen sample did not give its pre-freeze chunk: no fresh sample ran
    return "exit" if last != 0 else "incomplete"  # "exit": a non-zero exit, or a death by another signal


def tag_records(runs: Path, tag: str) -> dict:
    """The run records of `tag`: start records and complete, failed and interrupted end records, by stamp."""
    out = {"starts": {}, "complete": None, "failed": {}, "interrupted": {}, "other": []}
    for p in sorted(Path(runs).glob(f"{tag}.*json")):
        r = load_record(p)
        if p.name == f"{tag}.json":
            out["complete"] = r
        else:
            kind = p.name[len(tag) + 1:].split("-", 1)[0]
            if kind in ("started", "failed", "interrupted"):
                out["starts" if kind == "started" else kind][r["stamp"]] = r
            else:
                out["other"].append(p.name)
    return out


def tag_state(runs: Path, tag: str) -> dict:
    """The attempts of `tag` in order, each a start record and its end record (None while open)."""
    st = tag_records(runs, tag)
    ends = {**st["failed"], **st["interrupted"]}
    if st["complete"]:
        ends[st["complete"]["stamp"]] = st["complete"]
    order = sorted(st["starts"].items(), key=lambda kv: (kv[1].get("attempt") or 0, kv[0]))
    attempts = [{"stamp": s, "start": r, "end": ends.get(s)} for s, r in order]
    return {**st, "ends": ends, "attempts": attempts, "open": [x["stamp"] for x in attempts if x["end"] is None]}


def attempts_left(st: dict) -> tuple[int, str]:
    """How many attempts the tag may still start, and why no more: a complete run ends them; at most MAX_ATTEMPTS;
    a retry only after an attempt whose end class is in RETRY_CLASSES. An open attempt must be closed first
    (`close`); it then counts, as complete or interrupted (which admits no retry)."""
    if st["complete"]:
        return 0, "a complete run exists"
    if st["open"]:
        return 0, f"attempt {st['open'][0]} has no end record: run `fresh_v2.py close` first"
    if len(st["attempts"]) >= MAX_ATTEMPTS:
        return 0, f"all {MAX_ATTEMPTS} attempts are used"
    for x in st["attempts"]:
        cls = x["end"].get("end_class")
        if cls not in RETRY_CLASSES:
            return 0, f"attempt {x['start'].get('attempt')} ended {cls}, which admits no retry"
    return MAX_ATTEMPTS - len(st["attempts"]), ""


def rename_owed(tag: str, runs: Path, device_root: Path) -> list[str]:
    """A `<tag>.partial` of a tag with no open attempt: a kill came between an end record's commit and the folder's
    rename (finish_attempt). `close` finishes the rename; until then `device` and `score`, with or without
    `--stopped`, refuse (review 10, item 1)."""
    if (Path(device_root) / f"{tag}.partial").exists() and not tag_state(runs, tag)["open"]:
        return [f"{tag}.partial belongs to an ended attempt whose rename was not done: run `fresh_v2.py close` first "
                f"(prereg section 4.2)"]
    return []


def attempt_problems(tag: str, runs: Path, device_root: Path) -> list[str]:
    """May `tag` start an attempt now? Not while an attempt of it is open (a start record with no end record: its
    process died); `close` closes that first."""
    st = tag_state(runs, tag)
    entries = sorted(p.name for p in Path(device_root).glob(f"{tag}*")) if Path(device_root).is_dir() else []
    known = {f"{tag}.failed-{s}" for s in st["failed"]} | {f"{tag}.interrupted-{s}" for s in st["interrupted"]}
    known |= {f"{tag}.partial"} if st["open"] else set()
    out = []
    if st["complete"] or tag in entries:
        out.append(f"{tag}: a complete run exists; the first one stays")
    if st["other"] or set(st["ends"]) - set(st["starts"]):
        out.append(f"{tag}: run records that match no start record")
    owed = rename_owed(tag, runs, device_root)
    if owed:
        out += owed
        known.add(f"{tag}.partial")
    unknown = [e for e in entries if e != tag and e not in known]
    if unknown:
        out.append(f"{tag}: {unknown} in {tilde(device_root)} are not on record")
    if len(st["open"]) > 1:
        out.append(f"{tag}: more than one open attempt")
    if not (st["complete"] or tag in entries):
        left, why = attempts_left(st)
        if not left:
            out.append(f"{tag}: {why} (prereg section 8)")
    return out


def finish_attempt(tag: str, rec: dict, state: dict, *, partial: Path, runs: Path, device_root: Path, names,
                   seen_expected: str, check, actions_sha, cache: Path | None, put) -> dict:
    """The end of an attempt. It is complete if the seen chunk matched and all fresh outputs are present and
    readable, whatever the exit status; its folder becomes `<tag>`. Otherwise `<tag>.failed-<stamp>` (or
    `.interrupted-<stamp>` for one closed later). The end record is written there and in `runs` (by `put`, which
    commits it)."""
    profile, stamp = TAGS[tag][0], rec["stamp"]
    eager = partial / profile / "eager"
    outs = {p.name: sha256_file(p) for p in sorted(eager.glob("*.pt"))} if eager.is_dir() else {}
    complete = bool(state.get("seen_ok")) and fresh_complete(eager, names, profile, check)
    hang = hang_line(partial / ("fresh.log" if state.get("seen_ok") else "seen.log"))
    began = "fresh_started" in state or (partial / "fresh.log").exists() or bool(outs)
    cls = end_class(state, complete, hang, began)
    status = "complete" if complete else ("interrupted" if cls == "interrupted" else "failed")
    rec.update({k: state[k] for k in ("rc_seen", "seen_actions_tensor_sha256", "fresh_started", "rc") if k in state})
    rec.update(seen_expected=seen_expected, status=status, end_class=cls, retry_eligible=cls in RETRY_CLASSES,
               reason=state.get("stop_reason") or f"rc_seen {state.get('rc_seen')}, rc {state.get('rc', 'not run')}, "
                                                  f"{len(outs)} of {len(names)} fresh outputs",
               hang_line=hang, outputs=outs, finished=now(), cache_after=cache_state(cache))
    name = tag if complete else f"{tag}.{status}-{stamp}"
    rec["folder"] = name
    text = dump(rec)
    partial.mkdir(parents=True, exist_ok=True)
    replace_text(partial / "run.json", text)  # the folder's copy first: `close` checks it before it renames
    put({Path(runs) / f"{name}.json": text}, f"fresh check: {tag} attempt {rec.get('attempt')} {status} ({cls})")
    partial.rename(Path(device_root) / name)  # last: a kill before it is finished by `close`
    return rec


def close_interrupted(tag: str, stamp: str, *, runs: Path, device_root: Path, names, seen_expected: str, check,
                      actions_sha, cache: Path | None, put, anchor: str | None = None) -> dict:
    """An open attempt (its process died before its end record): closed from what it left in `<tag>.partial`. It
    counts as an attempt; it is complete only if its outputs say so, as for any attempt."""
    profile = TAGS[tag][0]
    rec = load_record(Path(runs) / f"{tag}.started-{stamp}.json")
    partial = Path(device_root) / f"{tag}.partial"
    got = actions_sha(partial / "seen" / profile / "eager" / f"{SEEN}.pt")
    state = {"stopped": "interrupted", "stop_reason": "no end record: the process died, or its end record's write "
             "failed and was taken back; closed by a later step",
             "seen_actions_tensor_sha256": got, "seen_ok": got == seen_expected}
    rec.update(closed=now(), close_anchor=anchor)
    with held_signals():
        return finish_attempt(tag, rec, state, partial=partial, runs=runs, device_root=device_root, names=names,
                              seen_expected=seen_expected, check=check, actions_sha=actions_sha, cache=cache, put=put)


def run_attempt(profile: str, cmds: dict, *, partial: Path, seen_in: Path, seen_out: Path, seen_src: Path,
                seen_files: dict, seen_expected: str, cwd: Path, timeout: float, runner, actions_sha, pass_fds,
                state: dict) -> None:
    """The seen sample first, which must give its pre-freeze chunk (same setup); only then the fresh samples.
    `state` records how far it got, for the end record."""
    seen_in.mkdir(parents=True)
    for name, want in seen_files.items():
        src = Path(seen_src) / name
        if not src.is_file() or sha256_file(src) != want:
            state["seen_files_ok"] = False
            return
        try:
            os.link(src, seen_in / name)
        except OSError:
            shutil.copy2(src, seen_in / name)
    (seen_in / "index.json").write_text(json.dumps({SEEN: "seen"}) + "\n")
    state["rc_seen"] = runner(cmds["seen"], cwd, timeout, pass_fds, partial / "seen.log")
    state["seen_actions_tensor_sha256"] = got = actions_sha(seen_out / profile / "eager" / f"{SEEN}.pt")
    if got != seen_expected or state["rc_seen"] != 0:
        return  # a seen step that ended in any other way (timeout, kill, hang, exit) stops the attempt here
    state["seen_ok"] = True
    state["fresh_started"] = now()
    state["rc"] = runner(cmds["fresh"], cwd, timeout, pass_fds, partial / "fresh.log")


def device_attempt(tag: str, note: str | None, base: dict, *, clone: Path, runs: Path, device_root: Path,
                   samples: Path, names, seen_src: Path, seen_files: dict, seen_expected: str, cache: Path | None,
                   timeout: float, put, runner=run_child, actions_sha=seen_actions_sha, check=output_ok,
                   pass_fds=()) -> dict:
    """One attempt of `tag`. Its start record is written and committed (`put`, put_records) before e2e_device.py
    starts. Once the start record is written, the attempt always ends with a committed end record (finish_attempt),
    also after a signal or an exception, which is then raised again. That includes an exception in the start
    record's own commit: no fresh process began, so its class is `exception_before_fresh` (review 6, item 2), and
    `recover` commits the start record. If the tool stops before the start record's pending line, or put_records
    takes back an error in its write, no attempt exists. A signal that comes while the start record is written
    waits until it is committed, then ends the attempt as `signal` before any e2e process starts; one that comes
    while the end record is written waits until that is committed and renamed, and the attempt keeps its class
    (review 7, item 3)."""
    profile, side = TAGS[tag]
    ends = dict(runs=runs, device_root=device_root, names=names, seen_expected=seen_expected, check=check,
                actions_sha=actions_sha, cache=cache, put=put)
    problems = attempt_problems(tag, runs, device_root)
    if problems:
        sys.exit("\n".join(problems))
    started = now()
    stamp = stamp_of(started)
    partial = Path(device_root) / f"{tag}.partial"
    seen_in, seen_out = partial / "seen_samples", partial / "seen"
    e2e = [sys.executable, str(Path(clone) / "code/scripts/e2e_device.py")]
    opts = ["--profile", profile, "--mode", "eager", *(["--cache", str(cache)] if cache else [])]
    cmds = {"seen": [*e2e, "--samples", str(seen_in), "--out", str(seen_out), *opts, "--splits", "seen"],
            "fresh": [*e2e, "--samples", str(samples), "--out", str(partial), *opts, "--splits", *SPLITS]}
    rec = {**base, "tag": tag, "profile": profile, "side": side, "stamp": stamp,
           "attempt": len(tag_records(runs, tag)["starts"]) + 1, "note": note, "timeout_s": timeout,
           "cmds": {k: [tilde(c) for c in v[1:]] for k, v in cmds.items()}, "cache": tilde(cache) if cache else None,
           "cache_before": cache_state(cache), "started": started}
    start = Path(runs) / f"{tag}.started-{stamp}.json"
    state, exc = {}, None
    try:
        put({start: dump(rec)}, f"fresh check: {tag} attempt {rec['attempt']} started")
        partial.mkdir(parents=True)
        run_attempt(profile, cmds, partial=partial, seen_in=seen_in, seen_out=seen_out, seen_src=seen_src,
                    seen_files=seen_files, seen_expected=seen_expected, cwd=Path(device_root), timeout=timeout,
                    runner=runner, actions_sha=actions_sha, pass_fds=pass_fds, state=state)
    except (Stopped, KeyboardInterrupt) as e:
        state.update(stopped="signal", stop_reason=f"stopped by {e!r}")
    except BaseException as e:  # noqa: BLE001 - every attempt gets its end record; the exception is raised again
        state.update(stopped="exception", stop_reason=tilde(f"{type(e).__name__}: {e}")[:500])
        exc = e
    while True:
        try:
            if not start.is_file():  # stopped before its start record was written: there is no attempt to end
                if exc is not None:
                    raise exc
                sys.exit(f"{tag}: {state.get('stop_reason')} before the start record was written: no attempt is "
                         f"on record")
            with held_signals():
                finish_attempt(tag, rec, state, partial=partial, **ends)
            break
        except (Stopped, KeyboardInterrupt) as e:
            if "end_class" in rec:  # it came while the end record was written, and waited until that was done
                if not (Path(runs) / f"{rec['folder']}.json").is_file():  # its write failed and was taken back
                    sys.exit(f"{tag}: stopped by {e!r}; its end record was not written (its write failed and was "
                             f"taken back): the attempt is open, for `fresh_v2.py close`")
                sys.exit(f"{tag}: stopped by {e!r} after its end record was written: the attempt ended "
                         f"{rec['status']} ({rec['end_class']})")
            state.update(stopped="signal", stop_reason=f"stopped by {e!r}")  # it came just before the end record
    if exc is not None:
        raise exc
    return rec


def fresh_names() -> list[str]:
    return [i["name"] for _, i in fresh_items(json.loads(SELECTION.read_text()))]


def end_record_folder(device_root: Path, runs: Path, rel_path: str) -> Path | None:
    """The folder holding the copy of the end record at `rel_path` (`<runs>/<name>.json`): `<name>`, or
    `<tag>.partial` while its rename is not done; None if neither holds an equal `run.json`."""
    end = Path(runs) / Path(rel_path).name
    name = end.name[:-len(".json")]
    tag = name.split(".", 1)[0]
    if tag not in TAGS or not end.is_file() or ".started-" in end.name:
        return None
    for folder in (Path(device_root) / name, Path(device_root) / f"{tag}.partial"):
        copy = folder / "run.json"
        if copy.is_file() and copy.read_bytes() == end.read_bytes():
            return folder
    return None


def close_open(runs: Path, device_root: Path, put, names, actions_sha=seen_actions_sha, check=output_ok,
               seen: dict | None = None, anchor: str | None = None) -> list[str]:
    """Only under the card lock: then no attempt runs; and after `recover`, which commits every record a kill left
    uncommitted (each has its pending line; close commits no file that exists already). First a `<tag>.partial`
    whose end record is committed gets the name the record gives it (a kill before that rename). Then every open
    attempt (no end record) is closed: complete if its outputs say so, else interrupted. `seen`: SEEN_ACTIONS."""
    seen, closed = seen or SEEN_ACTIONS, []
    for tag in TAGS:
        partial = Path(device_root) / f"{tag}.partial"
        for r in tag_state(runs, tag)["ends"].values():
            folder = Path(device_root) / r["folder"]
            if partial.is_dir() and not folder.exists():
                if end_record_folder(device_root, runs, f"{r['folder']}.json") != partial:
                    sys.exit(f"{tag}.partial: its run.json is not the end record {r['folder']}.json; nothing closed")
                partial.rename(folder)
                closed.append(f"{tag}.partial: renamed to {r['folder']}")
        for s in tag_state(runs, tag)["open"]:
            r = close_interrupted(tag, s, runs=runs, device_root=device_root, names=names,
                                  seen_expected=seen[tag], check=check, actions_sha=actions_sha,
                                  cache=DATA / "ttnn_cache" / TAGS[tag][0], put=put, anchor=anchor)
            closed.append(f"{tag} attempt {r.get('attempt')}: {r['status']} ({r['end_class']})")
    return closed


def cmd_close(a) -> None:
    problems = fresh_problems(anchor=a.anchor) + evidence_problems() + disk_problems()
    if problems:
        sys.exit("\n".join(problems))
    take_lock(LOCK, "close refuses while a device process may run")
    print("\n".join(close_open(RUNS, DEVICE_ROOT, put_records, fresh_names(), anchor=a.anchor)) or "nothing to close")


def cmd_device(a) -> None:
    profile, side = TAGS[a.tag]
    clone = ROOT if side == "fix" else BASE_CLONE
    tt = tt_metal_state()
    problems = fresh_problems(anchor=a.anchor) + evidence_problems()
    if problems:  # first: a record cut short is refused here, before any record is read (review 7, note N3)
        sys.exit("\n".join(problems) + "\nno attempt started")
    if not (Path(clone) / ".git").exists():
        problems.append(f"{tilde(clone)}: no clone")
    elif side == "base":
        problems += code_problems(clone, "base")
    problems += sample_problems() + reference_problems() + env_problems(tt) + seen_file_problems() + disk_problems()
    problems += attempt_problems(a.tag, RUNS, DEVICE_ROOT)
    if problems:
        sys.exit("\n".join(problems) + "\nno attempt started")
    fd = take_lock(LOCK)
    os.nice(10)
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _stop)
    c = freeze_commit(ROOT)
    base = {"prereg": PREREG, "freeze_commit": c, "reviewed_commit": freeze_parent(ROOT, c), "anchor": a.anchor,
            "tool_head": git(ROOT, "rev-parse", "HEAD"), "tool_code_tree": code_tree(ROOT), "clone": tilde(clone),
            "clone_head": git(clone, "rev-parse", "HEAD"), "clone_code_tree": code_tree(clone),
            "sample_manifest_sha256": sha256_file(SAMPLE_MANIFEST), "ref_manifest_sha256": sha256_file(REF_MANIFEST),
            "tt_metal": tt, "python": python_state(), "env": {k: tilde(os.environ[k]) for k in ENV_KEYS if k in os.environ},
            "nice": 10, "card_lock": tilde(LOCK)}
    rec = device_attempt(a.tag, a.note, base, clone=clone, runs=RUNS, device_root=DEVICE_ROOT, samples=SAMPLES,
                         names=fresh_names(), seen_src=SEEN_SRC, seen_files=SEEN_FILES,
                         seen_expected=SEEN_ACTIONS[a.tag], cache=DATA / "ttnn_cache" / profile, timeout=TIMEOUT_S,
                         put=put_records, pass_fds=(fd,))
    print(a.tag, rec["status"], rec["end_class"], rec.get("reason") or "")
    if rec["status"] != "complete":
        sys.exit(1)


# ---------------------------------------------------------------------------------------------------- verdict
def row_key(key: str) -> str:
    """(split, metric) of a row, without the tag that prefixes its key."""
    return key.split("/", 1)[1]


def row_keys() -> set[str]:
    from tt_cosmos3_policy import gates

    return {f"{s}/{m}" for s in SPLITS for m in gates.METRICS}


def condition(values: list[tuple[str, str]], fails, undecided) -> str:
    if any(fails(b, f) for b, f in values):
        return FAILS
    if any(undecided(b, f) for b, f in values):
        return UNDECIDED
    return HELD


def verdict_h(v: dict[str, dict[str, str]], identical: bool | None, missing=frozenset(), kept_fails=frozenset()) -> dict:
    """H of docs/PREREG_FAST_FRESH_2026-12-26.md section 6. `v`: tag -> (split/metric -> frozen row verdict) for all
    four tags; a tag in `missing` has no complete run, so its rows are FAIL ("device value missing") unless its
    references make them NO-DATA or INCONCLUSIVE. `identical`: accurate_fix equals accurate_base bit for bit on
    all 16 samples (None if either is missing). Each tag must hold exactly the 26 row keys.

    The FAIL rows of a missing fix tag count as FAIL. A missing base tag is a missing control: its FAIL rows are no
    measurement, so the condition it controls (power for fast_base, C3 for accurate_base) is UNDECIDED.
    `kept_fails`: the row keys that FAIL on the kept outputs of a `fast_fix` attempt that did not complete
    (kept_rows); each is a measured FAIL of the candidate, so C1 FAILS. Kept outputs never make a row pass."""
    want = row_keys()
    if set(v) != set(TAGS) or not set(missing) <= set(TAGS):
        raise ValueError(f"verdict_h needs all four tags, got {sorted(v)} (missing {sorted(missing)})")
    for t, rows in v.items():
        if set(rows) != want:
            raise ValueError(f"{t}: {len(rows)} rows, not the 26 row keys")
    open_ = (INCONCLUSIVE, NO_DATA)
    c1 = condition([(None, x) for x in v["fast_fix"].values()], lambda b, f: f == FAIL, lambda b, f: f != PASS)
    if kept_fails:
        c1 = FAILS
    if identical:
        c3 = HELD
    elif "accurate_base" in missing:
        c3 = UNDECIDED
    else:
        base, fix = v["accurate_base"], v["accurate_fix"]
        c3 = condition([(base[k], fix[k]) for k in base], lambda b, f: b == PASS and f == FAIL,
                       lambda b, f: b in open_ or f in open_)
    if "fast_base" in missing:
        power = UNDECIDED
    else:
        und = [v["fast_base"][k] for k in POWER_ROWS]
        power = HELD if FAIL in und else (UNDECIDED if any(x != PASS for x in und) else BROKEN)
    if FAILS in (c1, c3):
        h = FAIL  # a measured FAIL of the candidate (or of accurate against its base) is never masked
    elif UNDECIDED in (c1, c3, power) or power == BROKEN:
        h = INCONCLUSIVE
    else:
        h = PASS
    return {"H": h, "C1_fast_fix_all_rows_pass": c1, "C3_accurate_unchanged": c3,
            "power_fast_base_fails_an_und_kv_row": power, "accurate_bit_identical": identical}


def equal(a, b) -> bool:
    import torch

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and \
            a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def device_output_equal(x: dict, y: dict) -> bool:
    """The compared parts of two device outputs: the action chunk, the action latents and every stage tap."""
    return all(equal(x[k], y[k]) for k in ("actions", "action_latents", "taps"))


def score_plan(runs: Path, device: Path) -> tuple[set, list[str]]:
    """Which tags are scored as missing, and why score may not run yet. No attempt may be open. A tag with no
    complete run on record (no `<runs>/<tag>.json`) is missing once no attempt of it is left, from its records
    alone; while one is left (never run, or a retry admitted and not run), score refuses. A missing tag is scored,
    never dropped: its rows have no device value. A `<device>/<tag>` folder without that record is not on record:
    score refuses on it, and it never makes the tag complete (review 10, note N3)."""
    missing, out = set(), []
    for t in TAGS:
        st = tag_state(runs, t)
        if st["open"]:
            out.append(f"{t}: an attempt has no end record; run `fresh_v2.py close` first (prereg section 8)")
        elif not st["complete"]:
            if (Path(device) / t).exists():
                out.append(f"{t}: {tilde(Path(device) / t)} is not on record: no complete run of {t} is (prereg "
                           f"section 4.2)")
            left, _ = attempts_left(st)
            if left:
                out.append(f"{t}: {len(st['attempts'])} of {MAX_ATTEMPTS} attempts used and {left} left: run it "
                           f"before scoring (prereg section 4.4)")
            else:
                missing.add(t)
    return missing, out


def tag_results(tag: str, split: str, device: dict, e: dict, ref32, ref16, missing: bool) -> list:
    """The frozen v2 rows of one tag and split. For a missing tag `device` is empty: GATES_V2_PREREG section 4
    then gives FAIL (rule 3) unless a reference gives NO-DATA or INCONCLUSIVE first (rules 1 and 2)."""
    import dataclasses

    from tt_cosmos3_policy import gates

    out = gates.evaluate(gates.rows(tag, split, device, e, ref32, ref16))
    if not missing:
        return out
    return [dataclasses.replace(r, reason=MISSING.format(tag=tag)) if r.verdict == FAIL and r.d_device is None
            else r for r in out]


def kept_attempts(runs: Path, tag: str = "fast_fix") -> list[dict]:
    """The end records of `tag`'s attempts that did not complete but kept fresh outputs after a matching seen chunk."""
    return [x["end"] for x in tag_state(runs, tag)["attempts"] if x["end"] and x["end"]["status"] != "complete" and
            x["end"].get("outputs") and x["end"].get("seen_actions_tensor_sha256") == SEEN_ACTIONS[tag]]


def kept_problems(runs: Path, device: Path, tag: str = "fast_fix") -> list[str]:
    """Each kept output is the file its end record names: same name, same sha256."""
    out = []
    for r in kept_attempts(runs, tag):
        eager = Path(device) / r["folder"] / TAGS[tag][0] / "eager"
        have = {q.name: sha256_file(q) for q in sorted(eager.glob("*.pt"))} if eager.is_dir() else {}
        if have != r["outputs"]:
            out.append(f"{tag}: the kept outputs in {r['folder']} differ from its end record")
    return out


def kept_rows(tag: str, rec: dict, device: Path, split: str, names, fp32: dict, e: dict, ref32, ref16, load,
              check=output_ok) -> tuple[list, list[str]]:
    """The frozen rows of one split on the kept outputs of one attempt that did not complete: the readable ones of
    this split's samples. Each row is a worst case over its samples and its bound comes from the references only,
    so a FAIL here is a FAIL of the complete split too; a PASS here proves nothing and is never used."""
    from tt_cosmos3_policy import gates

    import eval_gates

    eager = Path(device) / rec["folder"] / TAGS[tag][0] / "eager"
    have = [n for n in names if f"{n}.pt" in rec["outputs"]]
    used = [n for n in have if check(eager / f"{n}.pt", n, TAGS[tag][0])]
    if not used or any(fp32[n] is None for n in used):
        return [], used
    outs = {n: load(eager / f"{n}.pt") for n in used}
    dev = eval_gates.device_metrics(outs, fp32, used)
    return gates.evaluate(gates.rows(tag, split, dev, e, ref32, ref16)), used


def attempts_report(runs: Path, device: Path | None = None, load=None, check=output_ok) -> dict:
    """Every attempt of every tag as on record. For an attempt that did not complete, with `device` and `load`: how
    many of its outputs equal the complete run's in what is compared (device_output_equal: actions, action latents,
    taps; not the timings, which every output file also holds). Only outputs that `check` (output_ok) admits are
    loaded: an unreadable one (e.g. cut short by a kill during its save) is not equal, is counted in `unreadable`,
    and never stops the score (review 6, item 1)."""
    out = {}
    for tag in TAGS:
        st = tag_state(runs, tag)
        done = st["complete"]
        rows = []
        for x in st["attempts"]:
            r = x["end"] or {}
            status, outs = r.get("status", "open"), r.get("outputs", {})
            equal = unreadable = None
            if done and status != "complete" and device is not None and load is not None:
                prof = TAGS[tag][0]
                a, b = Path(device) / r["folder"] / prof / "eager", Path(device) / done["folder"] / prof / "eager"
                readable = [k for k in outs if check(a / k, k[:-len(".pt")], prof)]
                unreadable = len(outs) - len(readable)
                equal = sum(k in done["outputs"] and check(b / k, k[:-len(".pt")], prof) and
                            device_output_equal(load(a / k), load(b / k)) for k in readable)
            rows.append({"stamp": x["stamp"], "attempt": x["start"].get("attempt"), "status": status,
                         "end_class": r.get("end_class"), "retry_eligible": r.get("retry_eligible"),
                         "reason": r.get("reason"), "note": x["start"].get("note"), "outputs": len(outs),
                         "unreadable": unreadable, "equal_to_complete": equal})
        out[tag] = rows
    return out


def run_problems(tag: str, run_dir: Path, runs: Path = RUNS) -> list[str]:
    p = run_dir / "run.json"
    if not p.is_file():
        return [f"{tag}: no run.json"]
    r = load_record(p)
    on_record = Path(runs) / f"{tag}.json"
    if not on_record.is_file() or load_record(on_record) != r:
        return [f"{tag}: run.json is not the complete run on record in {Path(runs).name}/{tag}.json"]
    profile, side = TAGS[tag]
    out = []
    if (r["tag"], r["profile"], r["side"], r["status"], r["end_class"]) != (tag, profile, side, "complete",
                                                                             "complete"):
        out.append(f"{tag}: run.json does not describe a complete {profile} {side} run")
    if r["seen_actions_tensor_sha256"] != SEEN_ACTIONS[tag]:
        out.append(f"{tag}: its seen-sample chunk is not the pre-freeze one")
    if r["freeze_commit"] != freeze_commit(ROOT):
        out.append(f"{tag}: ran under another freeze commit")
    if r["ref_manifest_sha256"] != sha256_file(REF_MANIFEST) or \
            r["sample_manifest_sha256"] != sha256_file(SAMPLE_MANIFEST):
        out.append(f"{tag}: ran against other manifests")
    want = code_tree(ROOT) if side == "fix" else code_tree(ROOT, BASE)
    if r["tool_code_tree"] != code_tree(ROOT) or r["clone_code_tree"] != want:
        out.append(f"{tag}: ran with another code/ tree than the one this check fixes")
    files = {q.name: sha256_file(q) for q in sorted((run_dir / profile / "eager").glob("*.pt"))}
    if files != r["outputs"] or len(files) != 2 * PER_SPLIT:
        out.append(f"{tag}: outputs differ from run.json")
    return out


def score_guards(a) -> list[str]:
    """What `score` and `score --stopped` refuse on before they take the card lock."""
    problems = fresh_problems(anchor=a.anchor) + evidence_problems() + sample_problems() + reference_problems() + \
        disk_problems()
    if not committed(ROOT, ROOT / OVERRIDES) or git(ROOT, "rev-parse", f"HEAD:{OVERRIDES}") != \
            git(ROOT, "rev-parse", f"{BASE}:{OVERRIDES}"):
        problems.append(f"{OVERRIDES} differs from {BASE[:7]}'s: no metric-table override is allowed")
    if RESULTS.exists():
        problems.append(f"{RESULTS} exists: the first result stays")
    return problems


def tag_status(runs: Path, device: Path, missing: set) -> dict:
    """How each tag stands for `score`: `complete` (its complete run on record: scored from its outputs),
    `missing` (no attempt left: scored with no device value), `open`, `not run`, or `retry left`, as score_plan
    decides, from the records alone."""
    out = {}
    for t in TAGS:
        st = tag_state(runs, t)
        out[t] = ("open" if st["open"] else "complete" if st["complete"] else
                  "missing" if t in missing else "not run" if not st["attempts"] else "retry left")
    return out


def score_rows(scored: dict, kept_ok: bool, load) -> dict:
    """The rows of `score`, one computation for `score` and `score --stopped`: for each tag in `scored` (tag ->
    `complete` or `missing`) its 26 rows from tag_results, with the per-sample metrics, and the kept outputs of
    `fast_fix` with kept_rows if `kept_ok` (kept_problems found nothing). No other scoring."""
    import torch

    import eval_gates
    from tt_cosmos3_policy import gates

    doc = json.loads(REF_MANIFEST.read_text())
    ns = SimpleNamespace(samples=SAMPLES, refs=REFS)
    out = {"rows": {}, "results": {}, "per_sample": {}, "outs": {}, "kept_fails": set(),
           "kept": {r["stamp"]: {"attempt": r.get("attempt"), "stamp": r["stamp"], "folder": r["folder"],
                                 "end_class": r["end_class"], "used": {}, "rows": []}
                    for r in (kept_attempts(RUNS) if kept_ok else [])}}
    for tag in TAGS:
        if tag not in scored and not (tag == "fast_fix" and out["kept"]):
            continue
        profile, results = TAGS[tag][0], []
        for split in SPLITS:
            names, fp32, e, ref32, ref16 = eval_gates.split_rows(ns, doc, split)
            if tag == "fast_fix":
                for r in kept_attempts(RUNS) if kept_ok else []:
                    rows, used = kept_rows(tag, r, DEVICE_ROOT, split, names, fp32, e, ref32, ref16, load)
                    k = out["kept"][r["stamp"]]
                    k["used"][split] = used
                    for x in rows:
                        fails = x.verdict == FAIL  # every metric has a value here: a non-finite one is a FAIL
                        k["rows"].append({**gates.result_dict(x), "counts": "FAIL" if fails else "nothing"})
                        if fails:
                            out["kept_fails"].add(row_key(x.key))
            if tag not in scored:
                continue
            if scored[tag] == "missing":
                results += tag_results(tag, split, {}, e, ref32, ref16, missing=True)
                continue
            outs = {n: torch.load(DEVICE_ROOT / tag / profile / "eager" / f"{n}.pt", weights_only=False) for n in names}
            out["outs"].setdefault(tag, {}).update(outs)
            out["per_sample"].setdefault(tag, {}).update(
                {n: gates.sample_metrics(outs[n], fp32[n]) for n in names if fp32[n] is not None})
            if tag == "fast_base":
                out["per_sample"].setdefault("ref_bf16", {}).update(
                    {n: gates.sample_metrics(eval_gates.load(REFS / "bf16" / f"{n}.pt"), fp32[n]) for n in names
                     if fp32[n] is not None and (REFS / "bf16" / f"{n}.pt").exists()})
            results += tag_results(tag, split, eval_gates.device_metrics(outs, fp32, names), e, ref32, ref16,
                                   missing=False)
        if tag not in scored:
            continue
        keys = [row_key(r.key) for r in results]
        if len(keys) != 26 or set(keys) != row_keys():
            sys.exit(f"{tag}: {len(keys)} rows, not the 26 row keys")
        out["results"][tag] = results
        out["rows"][tag] = [{**gates.result_dict(r), "ratio": (r.d_device / r.bound) if r.d_device is not None
                             and r.bound else None} for r in results]
    return out


def cmd_score(a) -> None:
    import torch

    from tt_cosmos3_policy._vendor.tt_med_common import gates_v2 as g2

    problems = score_guards(a)
    if problems:
        sys.exit("\n".join(problems))
    take_lock(LOCK, "score refuses while a device process may run")  # held to the end: no attempt can start or run
    missing, plan = score_plan(RUNS, DEVICE_ROOT)
    status = tag_status(RUNS, DEVICE_ROOT, missing)
    owed = [p for t in TAGS for p in rename_owed(t, RUNS, DEVICE_ROOT)]
    if owed:  # not a stop: `close` repairs it, then every row can be made (review 10, item 1)
        sys.exit("\n".join(owed))
    kept_bad = kept_problems(RUNS, DEVICE_ROOT)
    run_bad = {t: run_problems(t, DEVICE_ROOT / t, RUNS) for t in TAGS if status[t] == "complete"}
    if getattr(a, "stopped", False):
        return score_stopped(a, status, plan, kept_bad, run_bad)
    problems = plan + kept_bad + [p for t in TAGS for p in run_bad.get(t, [])]
    if problems:
        sys.exit("\n".join(problems))

    def load(q: Path):
        return torch.load(q, weights_only=False, map_location="cpu")

    attempts = attempts_report(RUNS, DEVICE_ROOT, load)
    c = freeze_commit(ROOT)
    report = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md", "base": BASE, "fix": FIX, "freeze_commit": c,
              "reviewed_commit": freeze_parent(ROOT, c), "anchor": a.anchor, "code_tree": code_tree(ROOT),
              "sample_manifest_sha256": sha256_file(SAMPLE_MANIFEST), "ref_manifest_sha256": sha256_file(REF_MANIFEST),
              "missing_tags": sorted(missing), "missing_rule": MISSING.format(tag="<tag>"), "rows": {},
              "tag_verdicts": {}, "kept": [],
              "per_sample": {}, "attempts": attempts}
    got = score_rows({t: status[t] for t in TAGS}, True, load)
    report["rows"], report["per_sample"] = got["rows"], got["per_sample"]
    report["tag_verdicts"] = {t: g2.port_verdict(r) for t, r in got["results"].items()}
    verdicts = {t: {row_key(r.key): r.verdict for r in res} for t, res in got["results"].items()}
    outs_by_tag, kept_fails = got["outs"], got["kept_fails"]
    identical = None
    if "accurate_base" in outs_by_tag and "accurate_fix" in outs_by_tag:
        identical = all(device_output_equal(outs_by_tag["accurate_fix"][n], outs_by_tag["accurate_base"][n])
                        for n in outs_by_tag["accurate_base"])
    base, cand = verdicts.get("fast_base", {}), verdicts.get("fast_fix", {})
    report["fast_fix_vs_fast_base_pass_to_fail"] = sorted(k for k in base if base[k] == PASS and cand.get(k) == FAIL)
    report["kept"] = list(got["kept"].values())
    report["kept_fail_rows"] = sorted(kept_fails)
    report["verdict"] = verdict_h(verdicts, identical, missing, kept_fails)
    put_records({RESULTS: dump(report)}, f"fresh check: results, H {report['verdict']['H']}")
    print(json.dumps(report["verdict"]), report["tag_verdicts"])
    for tag, rows in report["rows"].items():
        for r in rows:
            print(f"{r['verdict']:12s} {r['key']:44s} ratio={r['ratio']}")


def score_stopped(a, status: dict, plan: list[str], kept_bad: list[str], run_bad: dict) -> None:
    """`score --stopped` (prereg section 8): the rows of a stopped check, the one way they are made. It runs only
    where `score` refuses for want of a tag's run (never run, or a retry not run: plan), for a device folder not on
    record (plan), or for outputs that differ from their records (kept_bad, run_bad), with every guard of `score`
    passing; otherwise it refuses. A rename that `close` owes is no stop: `cmd_score` refuses on it first. It scores
    with `score`'s own code (score_rows): each complete tag and each tag with no attempt left (missing-value FAIL
    rows), and the kept outputs of `fast_fix`; a tag with a run still owed is listed `not run` or `retry left`, and
    one whose outputs differ from its record `not scored`, with no rows. It writes stopped_rows.json, never
    results.json, claims no H and no tag verdict, and prints no PASS. Once it is on record no step runs but
    `recover` (fresh_problems), so it runs once."""
    import torch

    opened = [t for t in TAGS if status[t] == "open"]
    if opened:
        sys.exit("\n".join(f"{t}: an attempt has no end record; run `fresh_v2.py close` first (prereg section 8)"
                           for t in opened))
    reasons = plan + kept_bad + [p for t in TAGS for p in run_bad.get(t, [])]
    if not reasons:
        sys.exit("nothing stops `score`: run `fresh_v2.py score --anchor <sha>`; `--stopped` is only for a stopped "
                 "check (prereg section 8)")
    scored = {t: v for t, v in status.items() if v == "missing" or (v == "complete" and not run_bad.get(t))}

    def load(q: Path):
        return torch.load(q, weights_only=False, map_location="cpu")

    got = score_rows(scored, not kept_bad, load)
    c = freeze_commit(ROOT)
    tags = {t: ("scored: no complete run and no attempt left, no device value" if v == "missing" else
                "scored: its complete run" if t in scored else
                "not scored: its outputs differ from its record" if v == "complete" else
                "not run" if v == "not run" else "not scored: retry left") for t, v in status.items()}
    report = {"prereg": "docs/PREREG_FAST_FRESH_2026-12-26.md", "status": "stopped, incomplete", "H": None,
              "claims": "no PASS and no H (prereg section 8); every row below is published as it is",
              "stop_reasons": reasons, "base": BASE, "fix": FIX, "freeze_commit": c,
              "reviewed_commit": freeze_parent(ROOT, c), "anchor": a.anchor, "code_tree": code_tree(ROOT),
              "sample_manifest_sha256": sha256_file(SAMPLE_MANIFEST), "ref_manifest_sha256": sha256_file(REF_MANIFEST),
              "tags": tags, "missing_rule": MISSING.format(tag="<tag>"), "rows": got["rows"],
              "kept": list(got["kept"].values()), "kept_fail_rows": sorted(got["kept_fails"]),
              "per_sample": got["per_sample"], "attempts": attempts_report(RUNS, DEVICE_ROOT, load)}
    put_records({STOPPED: dump(report)}, "fresh check: stopped, incomplete, no H")
    print("stopped, incomplete: no H is claimed (prereg section 8)")
    for t, v in tags.items():
        rows = got["rows"].get(t, [])
        print(f"{t}: {v}, {len(rows)} rows, {sum(r['verdict'] == FAIL for r in rows)} FAIL")
        for r in rows:
            if r["verdict"] == FAIL:
                print(f"  FAIL {r['key']} ratio={r['ratio']}")
    for k in sorted(got["kept_fails"]):
        print(f"fast_fix kept outputs: FAIL {k}")


# ---------------------------------------------------------------------------------------------------- CLI
def prepare_droid_constants() -> dict:
    """MIN_LEN, PER_SPLIT, REVISION and CAMERAS of code/scripts/prepare_droid.py, read without importing it."""
    tree = ast.parse((ROOT / "code/scripts/prepare_droid.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("MIN_LEN", "PER_SPLIT", "REVISION", "CAMERAS"):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--meta", type=Path, required=True)
    s.add_argument("--tokenizer", type=Path)
    s.add_argument("--write", type=Path, default=SELECTION)
    s = sub.add_parser("hub", help="hub_sha256.json from the committed paths-info response (metadata, no data)")
    s.add_argument("--query", action="store_true", help="run the paths-info query first (only if no response exists)")
    s.add_argument("--queried-at", help="time of the query on record, if the response file's time is not it")
    anchor = "the full SHA of the latest commit recorded on the Mac (prereg section 4)"
    s = sub.add_parser("fetch", help="the 64 files into $F/droid, after the freeze")
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("extract", help="$F/droid -> $F/samples and sample_manifest.json")
    s.add_argument("--meta", type=Path, required=True)
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("refs", help="make_refs.py on $F/samples -> $F/refs, with a committed run record")
    s.add_argument("--role", choices=("fp32", "bf16", "manifest"), required=True)
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("device", help="one attempt of a tag -> $F/device/<tag>")
    s.add_argument("--tag", choices=tuple(TAGS), required=True)
    s.add_argument("--note", help="a note for the start record; it admits nothing (section 8)")
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("close", help="finish half-done ends, then close open attempts, under the card lock")
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("recover", help="commit exactly the records the ledger lists as pending, after a crash")
    s.add_argument("--anchor", required=True, help=anchor)
    s = sub.add_parser("score", help="results.json; a tag with no complete run and no attempt left gives FAIL rows")
    s.add_argument("--anchor", required=True, help=anchor)
    s.add_argument("--stopped", action="store_true",
                   help="only where score refuses for a stop: stopped_rows.json, the rows on record, no H (section 8)")
    return ap


def main() -> None:
    a = parser().parse_args()
    {"select": cmd_select, "hub": cmd_hub, "fetch": cmd_fetch, "extract": cmd_extract, "refs": cmd_refs,
     "device": cmd_device, "close": cmd_close, "recover": cmd_recover, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
