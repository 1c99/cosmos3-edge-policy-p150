"""code/scripts/fresh_v2.py: the fresh selection, the Hub digests, the download, the freeze and output guards and
the verdict rule of docs/PREREG_FAST_FRESH_2026-12-26.md."""

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import fresh_v2 as fv  # noqa: E402
from tt_cosmos3_policy import gates  # noqa: E402
from tt_cosmos3_policy._vendor.tt_med_common import gates_v2 as g2  # noqa: E402

P, F, I, N = fv.PASS, fv.FAIL, fv.INCONCLUSIVE, fv.NO_DATA


# ------------------------------------------------------------------------------------------------ selection
def episodes(tasks: dict[int, str], n: int = 60, length: int = 200, lengths: dict | None = None) -> list[dict]:
    return [{"episode_index": i, "tasks": [tasks.get(i, f"Task number {i}")], "length": (lengths or {}).get(i, length)}
            for i in range(n)]


def test_constants_match_prepare_droid():
    c = fv.prepare_droid_constants()
    assert (c["MIN_LEN"], c["PER_SPLIT"], c["REVISION"]) == (fv.MIN_LEN, fv.PER_SPLIT, fv.REVISION)
    assert tuple(c["CAMERAS"].values()) == fv.VIDEO_KEYS


def test_exclusion_compares_the_caption_not_the_raw_task():
    assert fv.caption_sha256("Open the drawer") == fv.caption_sha256("Open the drawer.")
    assert fv.caption_sha256("Open the drawer") == fv.caption_sha256("  Open the drawer ")
    assert fv.caption_sha256("Open the drawer") != fv.caption_sha256("Open the drawer!")


def test_rule_skips_record_captions_duplicates_empty_and_short():
    tasks = {0: "", 17: "Task number 3.", 19: "Twice", 21: "Twice", 23: " "}
    sel = fv.choose(fv.derive(episodes(tasks, lengths={18: 98})))
    assert sel["record"] == [fv.sample_name(i, 200) for i in range(1, 17)]
    fresh = [i["episode"] for i in sel["fresh_a"] + sel["fresh_b"]]
    assert fresh == [19, 20, 22] + list(range(24, 37))
    assert not set(fresh) & set(range(1, 17))
    assert sel["skipped"] == [
        {"episode": 17, "reason": "caption equals that of a record or an earlier fresh episode"},
        {"episode": 18, "reason": "length 98 < 99"},
        {"episode": 21, "reason": "caption equals that of a record or an earlier fresh episode"},
        {"episode": 23, "reason": "empty task"}]
    assert all(i["frame"] == 200 // 3 for i in sel["fresh_a"])


def test_rule_refuses_too_few_episodes():
    with pytest.raises(ValueError):
        fv.choose(fv.derive(episodes({}, n=30)))


def test_stored_selection_follows_the_rule_on_its_stored_rows():
    doc = json.loads(fv.SELECTION.read_text())
    assert doc["source"]["meta_sha256"] == fv.META_SHA256 and len(doc["episodes"]) == fv.META_LINES
    sel = fv.choose(doc["episodes"])
    assert {k: sel[k] for k in ("record", "fresh_a", "fresh_b", "skipped")} == \
        {k: doc[k] for k in ("record", "fresh_a", "fresh_b", "skipped")}
    assert tuple(sel["record"]) == fv.RECORD
    fresh = sel["fresh_a"] + sel["fresh_b"]
    record_eps = {int(n.split("_")[1]) for n in fv.RECORD}
    assert record_eps == {1, 2, 3, *range(7, 20)}
    assert not record_eps & {i["episode"] for i in fresh}
    record_caps = {r["caption_sha256"] for r in doc["episodes"] if r["episode"] in record_eps}
    assert not record_caps & {i["caption_sha256"] for i in fresh}
    assert len({i["caption_sha256"] for i in fresh}) == 16
    assert [i["episode"] for i in sel["fresh_a"]] == [20, 21, 22, 23, 25, 26, 27, 28]
    assert [i["episode"] for i in sel["fresh_b"]] == [30, 31, 32, 35, 36, 37, 38, 39]
    assert sel["skipped"] == [{"episode": e, "reason": "empty task"} for e in (24, 29, 33, 34)]
    assert all(i["name"] == fv.sample_name(i["episode"], i["length"]) for i in fresh)
    assert doc["token_ids_distinct"] == "checked" and set(doc["cond_tokens"]) == {i["name"] for i in fresh}


def test_sources_are_checked_against_the_hub_digests(tmp_path):
    sel = {"fresh_a": [{"episode": 20}], "fresh_b": []}
    expected = {}
    for rel in fv.source_paths(20):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode())
        expected[rel] = hashlib.sha256(rel.encode()).hexdigest()
    assert len(expected) == 4 and fv.source_problems(tmp_path, expected, sel) == []
    first = fv.source_paths(20)[0]
    assert fv.source_problems(tmp_path, {**expected, first: "0" * 64}, sel) == [f"{first}: sha256 differs from the Hub's"]
    (tmp_path / first).unlink()
    assert fv.source_problems(tmp_path, expected, sel) == [f"{first}: missing"]


# ------------------------------------------------------------------------------------------------ Hub digests, fetch
def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_committed_hub_digests_follow_from_the_committed_response():
    doc = json.loads(fv.HUB.read_text())
    paths = fv.all_source_paths(json.loads(fv.SELECTION.read_text()))
    assert fv.sha256_file(fv.HUB) == fv.HUB_SHA256
    assert fv.hub_doc(fv.HUB_RAW.read_bytes(), paths, doc["query"]["queried_at"]) == doc
    assert list(doc["files"]) == paths and doc["count"] == 64 and doc["total_bytes"] == 70_247_959
    assert doc["dataset"] == f"cadene/droid_1.0.1@{fv.REVISION}" and doc["query"]["url"] == fv.HUB_API
    assert doc["query"]["response_sha256"] == fv.sha256_file(fv.HUB_RAW)


def test_hub_digests_need_an_lfs_sha256_for_every_path():
    paths = fv.source_paths(20)
    entries = [{"path": p, "size": 3, "lfs": {"oid": sha(p.encode()), "size": 3}} for p in paths]
    doc = fv.hub_doc(json.dumps(entries).encode(), paths, "t")
    assert doc["count"] == 4 and doc["total_bytes"] == 12 and doc["files"][paths[0]]["sha256"] == sha(paths[0].encode())
    no_lfs = [dict(e) for e in entries]
    del no_lfs[1]["lfs"]
    with pytest.raises(ValueError, match="no LFS sha256"):
        fv.hub_doc(json.dumps(no_lfs).encode(), paths, "t")
    with pytest.raises(ValueError, match="no LFS sha256"):
        fv.hub_doc(json.dumps(entries[:3]).encode(), paths, "t")
    with pytest.raises(ValueError, match="other paths"):
        fv.hub_doc(json.dumps(entries).encode(), paths[:3], "t")


def test_hub_method_check_on_two_record_files():
    """The paths-info LFS sha256 is the file's content sha256: the record's fetch_samples.sh pins the same values."""
    script = (fv.ROOT / "code/scripts/fetch_samples.sh").read_text().splitlines()
    pins = {rel: digest for _, digest, rel in (line.split()[:3] for line in script if line.startswith("fetch "))}
    entries = json.loads(fv.HUB_CHECK_RAW.read_text())
    assert {e["path"] for e in entries} == {"data/chunk-000/episode_000001.parquet",
                                            "videos/chunk-000/observation.images.wrist_left/episode_000001.mp4"}
    assert all(e["lfs"]["oid"] == pins[e["path"]] and e["lfs"]["size"] == e["size"] for e in entries)


def test_hub_guard(repo):
    r, _, _ = repo
    sel = {"fresh_a": [{"episode": 20}], "fresh_b": []}
    paths = fv.all_source_paths(sel)
    raw = json.dumps([{"path": p, "size": 3, "lfs": {"oid": sha(p.encode()), "size": 3}} for p in paths]).encode()
    hub, resp = r / "ev" / "hub.json", r / "ev" / "raw.json"
    hub.parent.mkdir()
    resp.write_bytes(raw)
    hub.write_text(fv.dump(fv.hub_doc(raw, paths, "t")))
    want = fv.sha256_file(hub)
    assert fv.hub_problems(r, hub, resp, sel, want) == [f"{hub.name} and {resp.name} must be committed"]
    git(r, "add", "-A")
    git(r, "commit", "-qm", "hub")
    assert fv.hub_problems(r, hub, resp, sel, want) == []
    assert fv.hub_problems(r, hub, resp, sel, "0" * 64) == [f"{hub.name}: sha256 is not the pinned {'0' * 64}"]
    assert fv.hub_problems(r, hub, resp, {"fresh_a": [{"episode": 21}], "fresh_b": []}, want) != []


def test_fetch_checks_each_file_and_stops_on_the_first_mismatch(tmp_path):
    served = {"a/x.parquet": b"x", "b/y.mp4": b"y", "c/z.mp4": b"z"}
    files = {rel: {"sha256": sha(b), "size": len(b)} for rel, b in served.items()}
    served["b/y.mp4"] = b"not y"
    asked = []

    def get(url, part):
        assert url.startswith(fv.RESOLVE + "/") and part.name.endswith(".part")
        rel = url[len(fv.RESOLVE) + 1:]
        asked.append(rel)
        part.write_bytes(served[rel])

    with pytest.raises(SystemExit, match="b/y.mp4: sha256 or size differs"):
        fv.fetch_all(tmp_path, files, get)
    assert asked == ["a/x.parquet", "b/y.mp4"]
    assert (tmp_path / "a/x.parquet").read_bytes() == b"x" and not (tmp_path / "a/x.parquet.part").exists()
    assert (tmp_path / "b/y.mp4.part").exists() and not (tmp_path / "b/y.mp4").exists()
    assert not (tmp_path / "c").exists()


def writer(log=None):
    """put_records without git and the ledger: each record written once, then its message logged."""
    def put(records, msg):
        for p, t in records.items():
            fv.write_once(p, t)
        if log is not None:
            log.append(msg)
    return put


# ------------------------------------------------------------------------------------------------ guards
def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "code" / "scripts").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / "code" / "a.py").write_text("a\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "base")
    base = git(r, "rev-parse", "HEAD")
    (r / "code" / "a.py").write_text("b\n")
    git(r, "commit", "-qam", "fix")
    return r, base, git(r, "rev-parse", "HEAD")


def test_code_guard(repo):
    r, base, fix = repo
    tooling = ("code/scripts/tool.py",)

    def problems(side):
        return fv.code_problems(r, side, base=base, fix=fix, tooling=tooling)

    assert problems("fix") == [] and problems("base") != []
    (r / "code" / "scripts" / "tool.py").write_text("t\n")
    assert problems("fix") == ["code/ has uncommitted or untracked files"]
    git(r, "add", "-A")
    git(r, "commit", "-qm", "tooling")
    assert problems("fix") == []
    (r / "code" / "a.py").write_text("c\n")
    git(r, "commit", "-qam", "another change")
    assert len(problems("fix")) == 1 and "outside the tooling" in problems("fix")[0]
    git(r, "checkout", "-q", base)
    assert problems("base") == []


B, X = "b" * 40, "f" * 40
PIN = ("code", "docs/P.md", "ev/hub.json")


@pytest.fixture
def draft(tmp_path):
    r = tmp_path / "f"
    for d in ("code", "docs", "ev"):
        (r / d).mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / "code" / "a.py").write_text("a\n")
    (r / "ev" / "hub.json").write_text("{}\n")
    (r / "docs" / "P.md").write_text(f"# P\n\n> **DRAFT, NOT FROZEN.** Binds once FROZEN.\n\nBASE {B}, FIX {X}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "draft")
    return r


def freeze(r):
    p = r / "docs" / "P.md"
    p.write_text(p.read_text().replace("> **DRAFT, NOT FROZEN.**", "> **FROZEN.**"))


def test_freeze_guard(draft):
    r = draft

    def problems():
        return fv.freeze_problems(r, prereg="docs/P.md", pinned=PIN, base=B, fix=X)

    assert problems() == ["docs/P.md is not FROZEN: nothing runs on fresh data before the freeze"]
    freeze(r)
    assert problems() == ["docs/P.md reads FROZEN, but no commit froze it"]
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    assert problems() == [] and fv.freeze_commit(r, "docs/P.md") == c
    (r / "ev" / "sample_manifest.json").write_text("{}\n")  # evidence after the freeze is not pinned
    git(r, "add", "-A")
    git(r, "commit", "-qm", "samples")
    assert problems() == []
    for path in ("code/a.py", "docs/P.md", "ev/hub.json"):
        (r / path).write_text((r / path).read_text() + "x\n")
        assert problems() == ["uncommitted or untracked changes under the frozen paths"]
        git(r, "checkout", "-q", "--", path)
    (r / "code" / "tool.py").write_text("t\n")
    assert problems() == ["uncommitted or untracked changes under the frozen paths"]
    git(r, "add", "-A")
    git(r, "commit", "-qm", "tooling after the freeze")
    assert len(problems()) == 1 and problems()[0].startswith(f"commits after the freeze commit {c[:7]}")
    git(r, "rm", "-q", "code/tool.py")
    git(r, "commit", "-qm", "revert")  # the change is undone, but the commits stay: still refused
    assert len(problems()) == 1 and "commits after the freeze" in problems()[0]


def test_freeze_guard_needs_the_tool_s_base_and_fix(draft):
    r = draft
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    assert fv.freeze_problems(r, prereg="docs/P.md", pinned=PIN, base=B, fix="e" * 40) == \
        [f"docs/P.md does not name this tool's BASE {B[:7]} and FIX eeeeeee"]


def test_the_freeze_commit_changes_the_status_line_only(draft):
    r = draft
    reviewed = git(r, "rev-parse", "HEAD")

    def problems():
        return fv.freeze_problems(r, prereg="docs/P.md", pinned=PIN, base=B, fix=X)

    def try_freeze(edit):
        git(r, "reset", "-q", "--hard", reviewed)
        freeze(r)
        edit()
        git(r, "add", "-A")
        git(r, "commit", "-qm", "freeze")
        return problems()

    assert try_freeze(lambda: None) == [] and fv.freeze_parent(r, fv.freeze_commit(r, "docs/P.md")) == reviewed
    tool = r / "code" / "tool.py"
    out = try_freeze(lambda: tool.write_text("loose = True\n"))  # the freeze commit also edits the tooling
    assert len(out) == 1 and out[0].endswith("changes ['code/tool.py', 'docs/P.md'], not only docs/P.md")
    prereg = r / "docs" / "P.md"
    out = try_freeze(lambda: prereg.write_text(prereg.read_text().replace("BASE", "BASE (rule loosened)")))
    assert out == [f"the freeze commit {git(r, 'rev-parse', 'HEAD')[:7]} must change only the status line, from DRAFT"
                   " to FROZEN"]
    out = try_freeze(lambda: prereg.write_text(prereg.read_text().replace("Binds once", "Binds")))
    assert len(out) == 1 and "must change only the status line" in out[0]
    hub = r / "ev" / "hub.json"
    out = try_freeze(lambda: hub.write_text("{\"other\": 1}\n"))
    assert len(out) == 1 and "not only docs/P.md" in out[0]


def test_post_freeze_evidence_is_append_only(draft):
    r = draft
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    runs = r / "ev" / "device_runs"
    runs.mkdir()

    def problems():
        return fv.append_only_problems(r, c, rel="ev", ledgers=("ev/device_runs",))

    (runs / "fast_fix.started-1.json").write_text("{}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "start record")
    assert problems() == []
    after_start = git(r, "rev-parse", "HEAD")
    (runs / "fast_fix.started-1.json").write_text("{\"edited\": 1}\n")
    git(r, "commit", "-qam", "edit a record")
    assert len(problems()) == 1 and "append-only" in problems()[0]
    git(r, "reset", "-q", "--hard", after_start)
    git(r, "rm", "-q", "ev/device_runs/fast_fix.started-1.json")
    git(r, "commit", "-qm", "drop a record")
    assert len(problems()) == 1 and "append-only" in problems()[0]


def test_no_run_record_may_predate_the_freeze(draft):
    r = draft
    (r / "ev" / "device_runs").mkdir()
    (r / "ev" / "device_runs" / "fast_fix.json").write_text("{}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "a record before the freeze")
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    assert fv.append_only_problems(r, c, rel="ev", ledgers=("ev/device_runs",)) == \
        ["run records exist at the freeze commit"]


def test_steps_run_only_from_the_registered_checkout(tmp_path):
    (tmp_path / "registered").mkdir()
    (tmp_path / "other").mkdir()
    assert fv.checkout_problems(tmp_path / "registered", tmp_path / "registered") == []
    out = fv.checkout_problems(tmp_path / "other", tmp_path / "registered")
    assert len(out) == 1 and out[0].startswith("steps on fresh data run only from the registered checkout")
    assert fv.tilde(fv.CHECKOUT) == "~/diag/cosmos3-fast"


def test_fresh_data_steps_refuse_unless_frozen_and_registered(monkeypatch, tmp_path):
    def never(*a, **k):
        raise AssertionError("ran past the guards")

    monkeypatch.setattr(fv, "freeze_problems", lambda *a, **k: ["NOT FROZEN"])
    monkeypatch.setattr(fv, "CHECKOUT", tmp_path / "registered")
    for name in ("fetch_all", "write_once", "take_lock", "put_records", "device_attempt", "step_attempt",
                 "open_fresh", "close_open", "recover_pending"):
        monkeypatch.setattr(fv, name, never)
    args = SimpleNamespace(meta=tmp_path / "meta", role="fp32", tag="fast_fix", note=None, anchor="a" * 40)
    for cmd in (fv.cmd_fetch, fv.cmd_extract, fv.cmd_refs, fv.cmd_device, fv.cmd_close, fv.cmd_recover, fv.cmd_score):
        with pytest.raises(SystemExit) as e:
            cmd(args)
        assert "NOT FROZEN" in str(e.value) and "registered checkout" in str(e.value), cmd.__name__


def test_records_are_committed_alone_in_the_repo_identity_and_ledgered(repo, tmp_path):
    r, _, _ = repo
    (r / "code" / "a.py").write_text("not this\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.touch()
    sha_ = fv.put_records({r / "ev" / "rec.json": "{}\n"}, "fresh check: a record", repo=r, ledger=ledger)
    assert sha_ == git(r, "rev-parse", "HEAD") and (r / "ev" / "rec.json").read_text() == "{}\n"
    assert git(r, "show", "--name-only", "--format=%an <%ae>|%s", "HEAD").split("\n") == \
        ["1c99 <1c99@users.noreply.github.com>|fresh check: a record", "", "ev/rec.json"]
    assert git(r, "status", "--porcelain") == "M code/a.py"
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]  # ledger first, then the commit SHA
    assert [(x["step"], x["path"], x["commit"], x["sha256"]) for x in lines] == \
        [("fresh check: a record", "ev/rec.json", c, sha(b"{}\n")) for c in ("pending", git(r, "rev-parse", "HEAD"))]


# ------------------------------------------------------------------------------------------------ the ledger
@pytest.fixture
def ledgered(repo, tmp_path):
    r, _, _ = repo
    fresh = tmp_path / "fresh"
    fv.open_fresh(fresh, fresh / "ledger.jsonl")
    for n in ("a", "b"):
        fv.put_records({r / "ev" / f"{n}.json": f'{{"{n}": 1}}\n'}, f"record {n}", repo=r, ledger=fresh / "ledger.jsonl")
    return r, fresh, fresh / "ledger.jsonl"


def test_the_ledger_holds_every_record_the_checkout_must_still_have(ledgered):
    r, fresh, ledger = ledgered
    assert fv.ledger_problems(r, ledger, fresh) == [] and fv.ledger_problems(r, ledger, fresh.parent / "none") == []
    git(r, "reset", "-q", "--hard", "HEAD~1")  # a record commit dropped on the test PC
    out = fv.ledger_problems(r, ledger, fresh)
    assert len(out) == 2 and out[0].startswith("ledger.jsonl line 3: ev/b.json is not at HEAD with its sha256")
    assert out[1].startswith("ledger.jsonl line 4: commit") and out[1].endswith("is not in HEAD's history")
    (r / "ev" / "b.json").write_text('{"b": 2}\n')  # the same path again, other content
    git(r, "add", "-A")
    git(r, "commit", "-qm", "rewritten")
    assert len(fv.ledger_problems(r, ledger, fresh)) == 2


def test_a_changed_or_lost_record_or_ledger_is_refused(ledgered):
    r, fresh, ledger = ledgered
    (r / "ev" / "a.json").write_text('{"a": 9}\n')
    git(r, "commit", "-qam", "edit a record")
    out = fv.ledger_problems(r, ledger, fresh)
    assert [x.split(":")[0] for x in out] == ["ledger.jsonl line 1", "ledger.jsonl line 2"]
    assert all("ev/a.json is not at HEAD with its sha256" in x for x in out)
    ledger.write_text(ledger.read_text() + "not json\n")
    assert "ledger.jsonl line 5 is not a ledger entry" in fv.ledger_problems(r, ledger, fresh)
    ledger.unlink()
    out = fv.ledger_problems(r, ledger, fresh)
    assert len(out) == 1 and out[0].endswith("exists without ledger.jsonl: the ledger of committed records is gone")


def test_a_crash_between_the_ledger_and_the_commit_is_recovered_or_refused(ledgered, monkeypatch):
    r, fresh, ledger = ledgered
    before = git(r, "rev-parse", "HEAD")
    (r / "code" / "a.py").write_text("not a record\n")

    def crash(*a):
        raise KeyboardInterrupt("power cut")

    monkeypatch.setattr(fv, "git_commit", crash)
    with pytest.raises(KeyboardInterrupt):
        fv.put_records({r / "ev" / "c.json": '{"c": 1}\n'}, "record c", repo=r, ledger=ledger)
    monkeypatch.undo()
    assert json.loads(ledger.read_text().splitlines()[-1])["commit"] == "pending"
    out = fv.ledger_problems(r, ledger, fresh)
    assert len(out) == 1 and "ev/c.json is not at HEAD" in out[0] and "run `fresh_v2.py recover`" in out[0]
    assert fv.ledger_problems(r, ledger, fresh, allow_pending=True) == []
    assert fv.recover_pending(r, ledger) == ["ev/c.json"]
    assert git(r, "show", "--name-only", "--format=%an|%s", "HEAD").split("\n") == \
        ["1c99|record c (committed by recover)", "", "ev/c.json"]
    assert git(r, "status", "--porcelain") == "M code/a.py"  # nothing else committed
    assert fv.ledger_problems(r, ledger, fresh) == [] and fv.recover_pending(r, ledger) == []
    git(r, "reset", "-q", "--hard", before)  # then a reset to the anchor the Mac knows
    assert any("ev/c.json is not at HEAD" in x for x in fv.ledger_problems(r, ledger, fresh))
    with pytest.raises(SystemExit, match="pending ev/c.json is not in the working tree .never written"):
        fv.recover_pending(r, ledger)
    (r / "ev" / "a.json").write_text('{"a": 7}\n')  # a pending line can only add a record, never change one
    fv.ledger_append(ledger, [{"step": "x", "path": "ev/a.json", "sha256": sha(b'{"a": 7}\n'), "commit": "pending"}])
    with pytest.raises(SystemExit, match="pending ev/a.json is in HEAD with other content"):
        fv.recover_pending(r, ledger)


def test_a_reset_after_a_crash_past_the_commit_is_refused(ledgered):
    r, fresh, ledger = ledgered
    before = git(r, "rev-parse", "HEAD")
    (r / "ev" / "d.json").write_text('{"d": 1}\n')
    fv.ledger_append(ledger, [{"step": "record d", "path": "ev/d.json", "sha256": sha(b'{"d": 1}\n'),
                               "commit": "pending"}])
    fv.git_commit(r, ["ev/d.json"], "record d")  # committed; the crash came before the commit's ledger line
    assert fv.ledger_problems(r, ledger, fresh) == []
    git(r, "reset", "-q", "--hard", before)
    out = fv.ledger_problems(r, ledger, fresh)
    assert len(out) == 1 and out[0].startswith("ledger.jsonl line 5: ev/d.json is not at HEAD")


def test_the_data_folder_never_exists_without_its_ledger(tmp_path):
    fresh = tmp_path / "d" / "fresh-2026-12-26"
    fv.open_fresh(fresh, fresh / "ledger.jsonl")
    assert sorted(p.name for p in fresh.iterdir()) == ["ledger.jsonl"] and not (fresh.parent / "fresh-2026-12-26.new").exists()
    (fresh / "ledger.jsonl").write_text("kept\n")
    fv.open_fresh(fresh, fresh / "ledger.jsonl")
    assert (fresh / "ledger.jsonl").read_text() == "kept\n"


def test_every_step_after_the_freeze_needs_an_anchor_from_the_mac(draft):
    r = draft
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    (r / "ev" / "rec.json").write_text("{}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "a record, brought to the Mac")
    mac = git(r, "rev-parse", "HEAD")
    assert fv.anchor_problems(r, c, c) == [] and fv.anchor_problems(r, mac, c) == []
    assert fv.anchor_problems(r, None, c) == fv.anchor_problems(r, "HEAD", c) == fv.anchor_problems(r, mac[:12], c) == \
        ["--anchor must be the full SHA of the latest commit recorded on the Mac (prereg section 4)"]
    assert fv.anchor_problems(r, "e" * 40, c) == [f"--anchor {'e' * 7} is not a commit in this checkout"]
    pre = git(r, "rev-parse", "HEAD~2")  # the reviewed commit, before the freeze
    assert fv.anchor_problems(r, pre, c) == [f"--anchor {pre[:7]} does not descend from the freeze commit {c[:7]}"]
    git(r, "reset", "-q", "--hard", c)  # the test PC checkout loses the record that reached the Mac
    assert fv.anchor_problems(r, mac, c) == \
        [f"HEAD does not descend from --anchor {mac[:7]}: records that reached the Mac are missing here"]


def test_the_parser_requires_the_anchor_after_the_freeze():
    ap, A = fv.parser(), "a" * 40
    for argv in (["fetch"], ["extract", "--meta", "m"], ["refs", "--role", "fp32"], ["device", "--tag", "fast_fix"],
                 ["close"], ["recover"], ["score"]):
        with pytest.raises(SystemExit):
            ap.parse_args(argv)
        assert ap.parse_args([*argv, "--anchor", A]).anchor == A
    assert ap.parse_args(["select", "--meta", "m"]).cmd == "select" and ap.parse_args(["hub"]).cmd == "hub"


def test_committed_means_tracked_and_unmodified(repo):
    r, _, _ = repo
    assert fv.committed(r, r / "code" / "a.py")
    (r / "code" / "a.py").write_text("changed\n")
    assert not fv.committed(r, r / "code" / "a.py")
    (r / "code" / "new.json").write_text("{}\n")
    assert not fv.committed(r, r / "code" / "new.json")


def test_outputs_are_written_once(tmp_path):
    p = tmp_path / "results.json"
    fv.write_once(p, "first\n")
    with pytest.raises(SystemExit):
        fv.write_once(p, "second\n")
    assert p.read_text() == "first\n"


def test_outputs_go_only_to_their_fixed_places():
    ap, A = fv.parser(), ["--anchor", "a" * 40]
    for argv in (["fetch", "--dest", "x"], ["extract", "--meta", "m", "--root", "r"],
                 ["extract", "--meta", "m", "--out", "o"], ["extract", "--meta", "m", "--write", "x.json"],
                 ["extract", "--meta", "m", "--expected", "hub.json"], ["refs", "--role", "fp32", "--out", "o"],
                 ["device", "--tag", "fast_fix", "--out", "o"], ["device", "--tag", "fast_fix", "--clone", "c"],
                 ["device", "--tag", "fast_fix", "--cache", "c"], ["device", "--tag", "fast_fix", "--samples", "s"],
                 ["device", "--tag", "fast_fix", "--retry-reason", "card hang"],
                 ["score", "--device", "d"], ["score", "--samples", "s"], ["score", "--write", "x.json"],
                 ["score", "--allow-missing", "fast_fix"], ["score", "--missing-reason", "x"]):
        with pytest.raises(SystemExit):
            ap.parse_args([*argv, *A])
    assert fv.RESULTS == fv.EVIDENCE / "results.json" and fv.SAMPLE_MANIFEST == fv.EVIDENCE / "sample_manifest.json"
    assert fv.RUNS == fv.EVIDENCE / "device_runs" and fv.REF_RUNS == fv.EVIDENCE / "reference_runs"
    assert fv.STEP_RUNS == fv.EVIDENCE / "step_runs" and fv.LEDGER == fv.FRESH / "ledger.jsonl"
    assert fv.tilde(fv.DEVICE_ROOT) == "~/data/cosmos3-edge-policy-p150/fresh-2026-12-26/device"
    assert (fv.DROID_DIR, fv.SAMPLES, fv.REFS) == (fv.FRESH / "droid", fv.FRESH / "samples", fv.FRESH / "refs")


def record(runs, name, **fields):
    runs.mkdir(exist_ok=True)
    (runs / name).write_text(json.dumps(fields))


def attempt(runs, tag, n, stamp, end=None, **fields):
    """A start record and, unless `end` is None, its end record: "complete" or an end class."""
    record(runs, f"{tag}.started-{stamp}.json", stamp=stamp, attempt=n)
    if end == "complete":
        record(runs, f"{tag}.json", stamp=stamp, attempt=n, status="complete", end_class="complete", **fields)
    elif end is not None:
        kind = "interrupted" if end == "interrupted" else "failed"
        record(runs, f"{tag}.{kind}-{stamp}.json", stamp=stamp, attempt=n, status=kind, end_class=end, **fields)


def test_a_tag_is_missing_only_when_its_attempts_are_used(tmp_path):
    runs, device = tmp_path / "device_runs", tmp_path / "device"
    runs.mkdir()

    def plan():
        missing, out = fv.score_plan(runs, device)
        return missing, {x.split(":")[0]: x for x in out}

    assert plan()[0] == set() and "0 of 2 attempts used and 2 left" in plan()[1]["fast_fix"]  # never run
    attempt(runs, "fast_fix", 1, "1", "timeout")
    assert "1 of 2 attempts used and 1 left" in plan()[1]["fast_fix"]  # not retried
    attempt(runs, "fast_fix", 2, "2", "card_hang")
    attempt(runs, "fast_base", 1, "3", "exit")  # admits no retry
    attempt(runs, "accurate_fix", 1, "4")  # open
    attempt(runs, "accurate_base", 1, "5", "exit")  # admits no retry
    missing, out = plan()
    assert missing == {"fast_fix", "fast_base", "accurate_base"}
    assert list(out) == ["accurate_fix"] and "an attempt has no end record; run `fresh_v2.py close` first" in \
        out["accurate_fix"]
    # review 10, note N3: a folder without a complete record never makes a tag complete; score refuses on it
    (device / "accurate_base").mkdir(parents=True)
    missing, problems = fv.score_plan(runs, device)
    assert missing == {"fast_fix", "fast_base", "accurate_base"}
    assert [x for x in problems if x.startswith("accurate_base")] == [
        f"accurate_base: {fv.tilde(device / 'accurate_base')} is not on record: no complete run of accurate_base is "
        f"(prereg section 4.2)"]
    assert fv.tag_status(runs, device, missing)["accurate_base"] == "missing"


def test_sixteen_outputs_then_the_watchdog_is_a_complete_run(rig):
    (rig.samples / "HANG_AFTER").write_text("")
    r = fv.device_attempt("fast_fix", None, {}, **rig.kw)
    assert (r["status"], r["end_class"], r["rc"], len(r["outputs"])) == ("complete", "complete", "timeout", 16)
    assert names(rig.dev) == ["fast_fix"] and (rig.runs / "fast_fix.json").is_file()
    with pytest.raises(SystemExit, match="a complete run exists"):
        fv.device_attempt("fast_fix", None, {}, **rig.kw)
    assert "fast_fix" not in fv.score_plan(rig.runs, rig.dev)[0]  # scored from its outputs


@pytest.fixture
def scoring(monkeypatch, tmp_path):
    for name in ("fresh_problems", "evidence_problems", "sample_problems", "reference_problems", "disk_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "put_records", lambda *a, **k: pytest.fail("scored"))
    runs = tmp_path / "device_runs"
    runs.mkdir()
    for name, value in (("RUNS", runs), ("DEVICE_ROOT", tmp_path / "device"), ("RESULTS", tmp_path / "results.json"),
                        ("LOCK", tmp_path / "p150.lock")):
        monkeypatch.setattr(fv, name, value)
    fds, take = [], fv.take_lock
    monkeypatch.setattr(fv, "take_lock", lambda *a, **k: fds.append(take(*a, **k)) or fds[-1])

    def score():  # one score process: its card lock ends with it
        try:
            with pytest.raises(SystemExit) as e:
                fv.cmd_score(SimpleNamespace(anchor="a" * 40))
            return str(e.value)
        finally:
            while fds:
                os.close(fds.pop())

    return SimpleNamespace(runs=runs, score=score, take=take)


def test_score_waits_until_every_tag_is_complete_or_used_up(scoring):
    runs, score = scoring.runs, scoring.score
    assert "fast_fix: 0 of 2 attempts used and 2 left: run it before scoring" in score()
    attempt(runs, "fast_fix", 1, "1", "timeout", rc="timeout", outputs={})
    assert "fast_fix: 1 of 2 attempts used and 1 left" in score()
    attempt(runs, "fast_fix", 2, "2", "timeout", rc="timeout", outputs={})
    assert "fast_fix:" not in score()  # used up: scored as missing, its rows FAIL
    attempt(runs, "accurate_fix", 1, "3", "complete", rc="timeout", outputs={})
    assert "accurate_fix: no run.json" in score()  # complete on record: scored from its outputs, which must exist


def test_score_refuses_while_an_attempt_is_open_or_the_card_is_busy(scoring):
    runs, score = scoring.runs, scoring.score
    attempt(runs, "fast_base", 1, "1")  # killed with no end record
    assert "fast_base: an attempt has no end record; run `fresh_v2.py close` first" in score()
    fd = scoring.take(fv.LOCK)  # a device process holds the card
    try:
        assert score().endswith("is busy: score refuses while a device process may run")
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------------------ missing is FAIL
def refs_of(fp32=None, bf16=None):
    """One split's references as eval_gates.split_rows gives them: e_ref values, and the two reference records."""
    e = {m: 0.5 for m in gates.METRICS}
    return e, fp32 or g2.Ref("ok", "a" * 64), bf16 or g2.Ref("ok", "b" * 64)


def scored(tag, missing, **refs):
    out = []
    for split in fv.SPLITS:
        e, r32, r16 = refs_of(**refs)
        out += fv.tag_results(tag, split, {} if missing else dict.fromkeys(gates.METRICS, 0.5), e, r32, r16, missing)
    return out


def verdicts_of(results):
    return {fv.row_key(r.key): r.verdict for r in results}


def test_a_missing_device_value_is_a_fail_row():
    rows = scored("fast_fix", True)
    assert len(rows) == 26 and {r.verdict for r in rows} == {F}
    assert {r.reason for r in rows} == {fv.MISSING.format(tag="fast_fix")} and g2.port_verdict(rows) == F
    assert {r.verdict for r in scored("fast_fix", False)} == {P}


def test_a_missing_reference_stays_inconclusive_before_the_device_value():
    rows = scored("fast_fix", True, bf16=g2.Ref("missing"))
    assert {r.verdict for r in rows} == {I} and g2.port_verdict(rows) == I
    v = {t: verdicts_of(scored(t, False)) for t in fv.TAGS}
    v["fast_base"] = base_fast()
    v["fast_fix"] = verdicts_of(rows)
    assert fv.verdict_h(v, True, {"fast_fix"})["H"] == I


def run_to_h(tmp_path, ends):
    """Records for fast_fix's attempts, every other tag complete; then H as score would give it."""
    runs, device = tmp_path / "device_runs", tmp_path / "device"
    runs.mkdir()
    for n, end in enumerate(ends, 1):
        attempt(runs, "fast_fix", n, str(n), end)
    for t in ("fast_base", "accurate_base", "accurate_fix"):
        attempt(runs, t, 1, t, "complete")
    missing, problems = fv.score_plan(runs, device)
    assert problems == [] and missing == {"fast_fix"}
    v = {t: verdicts_of(scored(t, t in missing)) for t in fv.TAGS}
    v["fast_base"] = base_fast()
    return fv.verdict_h(v, True, missing)


def test_an_incomplete_fast_fix_that_admits_no_retry_gives_h_fail(tmp_path):
    r = run_to_h(tmp_path, ["incomplete"])
    assert (r["H"], r["C1_fast_fix_all_rows_pass"]) == (F, "FAILS")


def test_two_used_up_fast_fix_attempts_give_h_fail(tmp_path):
    assert run_to_h(tmp_path, ["timeout", "killed"])["H"] == F


def test_a_missing_control_leaves_its_condition_undecided():
    v = ok(fast_base=tag(F), accurate_base=tag(F))  # what missing base tags score as: FAIL rows
    r = fv.verdict_h(v, None, {"fast_base", "accurate_base"})
    assert (r["H"], r["power_fast_base_fails_an_und_kv_row"], r["C3_accurate_unchanged"]) == (I, "UNDECIDED", "UNDECIDED")
    r = fv.verdict_h(ok(accurate_fix=tag(F)), None, {"accurate_fix"})  # a missing fix tag's rows count
    assert (r["H"], r["C3_accurate_unchanged"]) == (F, "FAILS")


def test_a_scored_run_must_be_the_one_on_record(tmp_path):
    runs = tmp_path / "device_runs"
    record(runs, "fast_fix.json", stamp="3", rc=0)
    run_dir = tmp_path / "device" / "fast_fix"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"stamp": "2", "rc": 0}))
    assert fv.run_problems("fast_fix", run_dir, runs) == \
        ["fast_fix: run.json is not the complete run on record in device_runs/fast_fix.json"]


def test_references_are_tied_to_the_sample_manifest(tmp_path):
    runs, S, M = tmp_path / "reference_runs", "s" * 64, "m" * 64
    assert len(fv.ref_run_problems(runs, S, M)) == 3
    record(runs, "fp32-1.json", role="fp32", rc=0, sample_manifest_sha256=S)
    record(runs, "bf16-1.json", role="bf16", rc=137, sample_manifest_sha256=S)  # OOM-killed, then run again
    record(runs, "bf16-2.json", role="bf16", rc=0, sample_manifest_sha256=S)
    record(runs, "manifest-3.json", role="manifest", rc=0, sample_manifest_sha256=S, ref_manifest_sha256=M)
    assert fv.ref_run_problems(runs, S, M) == []
    assert fv.ref_run_problems(runs, S, "x" * 64) == ["the reference manifest is not the one the manifest step wrote"]
    record(runs, "fp32-0.json", role="fp32", rc=0, sample_manifest_sha256="o" * 64)
    assert fv.ref_run_problems(runs, S, M) == ["a reference run on another sample manifest is on record"]


# ------------------------------------------------------------------------------------------------ fetch, extract
def test_fetch_and_extract_get_one_more_try_on_record(tmp_path):
    runs, final, commits = tmp_path / "step_runs", tmp_path / "F" / "droid", []
    final.parent.mkdir()

    def put(records, msg):
        writer()(records, msg)
        commits.append((msg, [p.name for p in records]))

    def broken(d):
        (d / "x.part").write_text("half")
        sys.exit("x: sha256 or size differs from hub_sha256.json; stopped")

    with pytest.raises(SystemExit, match="sha256 or size differs"):
        fv.step_attempt("fetch", final, broken, runs=runs, put=put)
    (r1,) = fv.step_records(runs, "fetch")
    assert (r1["status"], r1["try"], r1["folder"]) == ("failed", 1, f"droid.failed-{r1['stamp']}")
    assert (final.parent / r1["folder"] / "x.part").read_text() == "half" and not final.exists()
    r2 = fv.step_attempt("fetch", final, lambda d: {"files": 64}, runs=runs, put=put)
    assert (r2["status"], r2["try"], r2["files"], r2["folder"]) == ("complete", 2, 64, "droid")
    assert [m for m, _ in commits] == ["fresh check: fetch try 1 failed", "fresh check: fetch try 2 complete"]
    with pytest.raises(SystemExit, match="done already"):
        fv.step_attempt("fetch", final, lambda d: None, runs=runs, put=put)


def test_a_killed_try_counts_and_two_tries_are_all(tmp_path):
    runs, final = tmp_path / "step_runs", tmp_path / "samples"
    (tmp_path / "samples.partial").mkdir()  # a try killed before its record
    extra = []
    with pytest.raises(SystemExit, match="caption differs"):
        fv.step_attempt("extract", final, lambda d: sys.exit("episode 20: caption differs"), runs=runs,
                        put=writer(), on_complete=lambda d: extra.append(d) or {})
    assert [(r["try"], r["status"]) for r in fv.step_records(runs, "extract")] == [(1, "interrupted"), (2, "failed")]
    with pytest.raises(SystemExit, match="all 2 tries are used"):
        fv.step_attempt("extract", final, lambda d: None, runs=runs, put=writer())
    assert extra == [] and sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("samples")) == \
        sorted(f"samples.failed-{r['stamp']}" for r in fv.step_records(runs, "extract"))


# ------------------------------------------------------------------------------------------------ device attempts
FAKE_E2E = """import argparse, os, signal, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--samples", "--out", "--profile", "--mode", "--cache"):
    ap.add_argument(k)
ap.add_argument("--splits", nargs="*")
a = ap.parse_args()
out = Path(a.out) / a.profile / a.mode
out.mkdir(parents=True, exist_ok=True)
mode = {p.name for p in Path(a.samples).iterdir()}
if a.splits == ["seen"]:
    (out / "droid_000001_0088.pt").write_bytes(b"seen chunk")
    if os.environ.get("FAKE_SEEN_HANG"):  # the chunk is right, then the process hangs
        time.sleep(120)
    sys.exit(0)
if "HANG" in mode:
    time.sleep(120)
if "EXIT3" in mode:
    sys.exit(3)
if "KILL9" in mode:
    os.kill(os.getpid(), signal.SIGKILL)
if "TERM" in mode:
    os.kill(os.getpid(), signal.SIGTERM)
if "HUNG" in mode:
    print("TT_FATAL: Device 0: NOC0 is hung", flush=True)
    sys.exit(1)
for i in range(16):
    if ("FIFTEEN" in mode and i == 15) or ("EXIT_AT_11" in mode and i == 11):
        sys.exit(0 if "FIFTEEN" in mode else 1)
    (out / f"s{i:02d}.pt").write_bytes(b"%d" % i)
if "HANG_AFTER" in mode:  # all outputs written, then a hang at Device::close()
    time.sleep(120)
"""


@pytest.fixture
def rig(tmp_path):
    clone = tmp_path / "clone"
    (clone / "code" / "scripts").mkdir(parents=True)
    (clone / "code" / "scripts" / "e2e_device.py").write_text(FAKE_E2E)
    seen_src, samples = tmp_path / "seen", tmp_path / "samples"
    seen_src.mkdir()
    samples.mkdir()
    (seen_src / "droid_000001_0088.json").write_text("{}\n")
    commits = []
    kw = dict(clone=clone, runs=tmp_path / "device_runs", device_root=tmp_path / "device", samples=samples,
              names=[f"s{i:02d}" for i in range(16)], seen_src=seen_src,
              seen_files={"droid_000001_0088.json": sha(b"{}\n")}, seen_expected=sha(b"seen chunk"), cache=None,
              timeout=3, put=writer(commits),
              actions_sha=lambda p: sha(p.read_bytes()) if p.is_file() else None,
              check=lambda p, name, profile: p.read_bytes() == b"%d" % int(name[1:]))
    return SimpleNamespace(kw=kw, commits=commits, samples=samples, runs=kw["runs"], dev=kw["device_root"])


def names(d):
    return sorted(p.name for p in d.iterdir())


def load_bytes(p):
    """A fake output as device_output_equal sees it."""
    return {"actions": Path(p).read_bytes(), "action_latents": b"", "taps": {}}


def mode(rig, *flags):
    for p in rig.samples.iterdir():
        p.unlink()
    for f in flags:
        (rig.samples / f).write_text("")


@pytest.mark.parametrize("flag, cls, rc, eligible", [
    ("HANG", "timeout", "timeout", True),
    ("KILL9", "killed", -9, True),
    ("HUNG", "card_hang", 1, True),
    ("TERM", "exit", -15, False),
    ("EXIT3", "exit", 3, False),
    ("FIFTEEN", "incomplete", 0, False)])
def test_the_tool_classifies_each_end_and_only_faults_admit_the_retry(rig, flag, cls, rc, eligible):
    mode(rig, flag)
    r1 = fv.device_attempt("fast_fix", None, {"tool": "x"}, **rig.kw)
    assert (r1["status"], r1["end_class"], r1["rc"], r1["retry_eligible"], r1["tool"]) == ("failed", cls, rc, eligible,
                                                                                         "x")
    assert (r1["hang_line"] or "").endswith("NOC0 is hung") == (flag == "HUNG")
    assert names(rig.dev) == [f"fast_fix.failed-{r1['stamp']}"]
    assert names(rig.runs) == [f"fast_fix.failed-{r1['stamp']}.json", f"fast_fix.started-{r1['stamp']}.json"]
    assert rig.commits == ["fresh check: fast_fix attempt 1 started", f"fresh check: fast_fix attempt 1 failed ({cls})"]
    mode(rig)
    if not eligible:
        with pytest.raises(SystemExit, match=f"attempt 1 ended {cls}, which admits no retry"):
            fv.device_attempt("fast_fix", "a note admits nothing", {}, **rig.kw)
        assert "fast_fix" in fv.score_plan(rig.runs, rig.dev)[0]  # no attempt left: its rows will be FAIL
        return
    r2 = fv.device_attempt("fast_fix", None, {}, **rig.kw)  # no reason needed: the record decides
    assert (r2["status"], r2["attempt"], len(r2["outputs"])) == ("complete", 2, 16)
    assert json.loads((rig.runs / "fast_fix.json").read_text()) == r2 == \
        json.loads((rig.dev / "fast_fix" / "run.json").read_text())
    rep = fv.attempts_report(rig.runs, rig.dev, load_bytes, rig.kw["check"])["fast_fix"]
    assert [(x["status"], x["end_class"], x["equal_to_complete"]) for x in rep] == \
        [("failed", cls, 0), ("complete", "complete", None)]


def test_the_watchdog_ends_a_hang_quickly(rig):
    mode(rig, "HANG")
    t0 = time.monotonic()
    assert fv.device_attempt("fast_fix", None, {}, **rig.kw)["end_class"] == "timeout"
    assert time.monotonic() - t0 < 30  # the 3 s watchdog, not the 120 s hang


def test_two_failed_attempts_are_all(rig):
    mode(rig, "HANG")
    fv.device_attempt("fast_base", None, {}, **rig.kw)
    fv.device_attempt("fast_base", None, {}, **rig.kw)
    with pytest.raises(SystemExit, match="all 2 attempts are used"):
        fv.device_attempt("fast_base", None, {}, **rig.kw)
    assert "fast_base" in fv.score_plan(rig.runs, rig.dev)[0]


def close(rig):
    return fv.close_open(rig.runs, rig.dev, writer(rig.commits), rig.kw["names"],
                         actions_sha=rig.kw["actions_sha"], check=rig.kw["check"],
                         seen=dict.fromkeys(fv.TAGS, rig.kw["seen_expected"]))


def test_an_attempt_killed_without_an_end_record_is_closed_as_interrupted(rig):
    stamp = "2026-12-27T000000.000+0900"
    record(rig.runs, f"fast_fix.started-{stamp}.json", stamp=stamp, attempt=1)
    eager = rig.dev / "fast_fix.partial" / "fast" / "eager"
    eager.mkdir(parents=True)
    for i in range(3):
        (eager / f"s{i:02d}.pt").write_bytes(b"%d" % i)
    with pytest.raises(SystemExit, match="has no end record: run `fresh_v2.py close` first"):
        fv.device_attempt("fast_fix", None, {}, **rig.kw)  # device never closes it
    assert close(rig) == ["fast_fix attempt 1: interrupted (interrupted)"]
    closed = json.loads((rig.runs / f"fast_fix.interrupted-{stamp}.json").read_text())
    assert (closed["status"], closed["end_class"], closed["retry_eligible"], closed["folder"], len(closed["outputs"])) \
        == ("interrupted", "interrupted", False, f"fast_fix.interrupted-{stamp}", 3)
    assert names(rig.dev) == [f"fast_fix.interrupted-{stamp}"]
    assert rig.commits == ["fresh check: fast_fix attempt 1 interrupted (interrupted)"]
    with pytest.raises(SystemExit, match="attempt 1 ended interrupted, which admits no retry"):
        fv.device_attempt("fast_fix", None, {}, **rig.kw)
    assert "fast_fix" in fv.score_plan(rig.runs, rig.dev)[0]


def test_an_open_attempt_with_all_its_outputs_is_closed_as_complete(rig):
    stamp = "2026-12-27T000000.000+0900"
    record(rig.runs, f"accurate_fix.started-{stamp}.json", stamp=stamp, attempt=1)
    part = rig.dev / "accurate_fix.partial"
    (part / "seen" / "accurate" / "eager").mkdir(parents=True)
    (part / "seen" / "accurate" / "eager" / "droid_000001_0088.pt").write_bytes(b"seen chunk")
    (part / "accurate" / "eager").mkdir(parents=True)
    for i in range(16):
        (part / "accurate" / "eager" / f"s{i:02d}.pt").write_bytes(b"%d" % i)
    assert close(rig) == ["accurate_fix attempt 1: complete (complete)"]
    r = json.loads((rig.runs / "accurate_fix.json").read_text())
    assert (r["status"], r["end_class"], r["folder"], len(r["outputs"])) == ("complete", "complete", "accurate_fix", 16)
    with pytest.raises(SystemExit, match="a complete run exists"):
        fv.device_attempt("accurate_fix", None, {}, **rig.kw)


def test_close_closes_every_open_attempt(rig):
    record(rig.runs, "fast_fix.started-1.json", stamp="1", attempt=1)
    record(rig.runs, "fast_base.started-2.json", stamp="2", attempt=1)
    out = fv.close_open(rig.runs, rig.dev, writer(), rig.kw["names"], actions_sha=rig.kw["actions_sha"],
                        check=rig.kw["check"])
    assert out == ["fast_base attempt 1: interrupted (interrupted)", "fast_fix attempt 1: interrupted (interrupted)"]
    assert all(not fv.tag_state(rig.runs, t)["open"] for t in fv.TAGS)


def test_a_seen_sample_mismatch_stops_before_the_fresh_samples(rig):
    rig.kw["seen_expected"] = "0" * 64
    r = fv.device_attempt("fast_base", None, {}, **rig.kw)
    assert (r["status"], r["end_class"], r["rc_seen"], r["outputs"]) == ("failed", "seen_check", 0, {}) and "rc" not in r
    r = fv.device_attempt("fast_base", None, {}, **rig.kw)  # no fresh sample ran: the one retry is allowed
    assert r["end_class"] == "seen_check"
    with pytest.raises(SystemExit, match="all 2 attempts are used"):
        fv.device_attempt("fast_base", None, {}, **rig.kw)


def test_a_signal_still_writes_the_failed_record(rig):
    def stopped(*a):
        raise fv.Stopped("SIGTERM")

    r = fv.device_attempt("accurate_fix", None, {}, **{**rig.kw, "runner": stopped})
    assert (r["status"], r["end_class"], r["retry_eligible"]) == ("failed", "signal", False) and "SIGTERM" in r["reason"]
    assert names(rig.runs) == [f"accurate_fix.failed-{r['stamp']}.json", f"accurate_fix.started-{r['stamp']}.json"]


def test_an_exception_writes_the_failed_record_and_is_raised_again(rig):
    def broken(cmd, *a):
        if "fresh_a" in cmd:
            raise RuntimeError("planted")
        return fv.run_child(cmd, *a)

    with pytest.raises(RuntimeError, match="planted"):  # the fresh step had begun
        fv.device_attempt("accurate_base", None, {}, **{**rig.kw, "runner": broken})
    st = fv.tag_state(rig.runs, "accurate_base")
    (x,) = st["attempts"]
    assert (x["end"]["status"], x["end"]["end_class"], x["end"]["retry_eligible"], x["end"]["reason"]) == \
        ("failed", "exception", False, "RuntimeError: planted") and "fresh_started" in x["end"]
    assert rig.commits[-1] == "fresh check: accurate_base attempt 1 failed (exception)" and not st["open"]
    with pytest.raises(SystemExit, match="attempt 1 ended exception, which admits no retry"):
        fv.device_attempt("accurate_base", None, {}, **rig.kw)


def test_an_exception_before_the_fresh_step_admits_the_retry(rig):
    def full_disk(*a):
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError):  # during the seen step: no fresh process can have started
        fv.device_attempt("fast_base", None, {}, **{**rig.kw, "runner": full_disk})
    (x,) = fv.tag_state(rig.runs, "fast_base")["attempts"]
    assert (x["end"]["end_class"], x["end"]["retry_eligible"], x["end"]["outputs"]) == \
        ("exception_before_fresh", True, {}) and "fresh_started" not in x["end"] and "rc" not in x["end"]
    assert not (rig.dev / x["end"]["folder"] / "fresh.log").exists()
    assert fv.device_attempt("fast_base", None, {}, **rig.kw)["status"] == "complete"
    assert fv.end_class({"stopped": "exception"}, False, None, began=True) == "exception"


def test_a_seen_step_that_hangs_after_its_chunk_stops_the_attempt(rig, monkeypatch):
    monkeypatch.setenv("FAKE_SEEN_HANG", "1")
    r = fv.device_attempt("fast_fix", None, {}, **rig.kw)
    assert (r["status"], r["end_class"], r["rc_seen"], r["retry_eligible"], r["outputs"]) == \
        ("failed", "timeout", "timeout", True, {}) and "rc" not in r and "fresh_started" not in r
    assert r["seen_actions_tensor_sha256"] == rig.kw["seen_expected"]  # the chunk was right; the card is in doubt
    assert not (rig.dev / r["folder"] / "fresh.log").exists()


def test_device_refuses_what_is_not_on_record(rig):
    (rig.dev / "fast_fix.failed-x").mkdir(parents=True)
    out = fv.attempt_problems("fast_fix", rig.runs, rig.dev)
    assert out == [f"fast_fix: ['fast_fix.failed-x'] in {fv.tilde(rig.dev)} are not on record"]


def test_a_fresh_output_is_complete_when_it_loads_whatever_its_values(tmp_path):
    t = {k: torch.zeros(2) for k in ("latent_frame0", "und_kv_l0", "und_kv_l13", "und_kv_l27",
                                     "velocity_cond_vision", "velocity_cond_action")}
    good = {"actions": torch.full((2,), float("nan")), "action_latents": torch.zeros(2), "taps": t,
            "sample": "s00", "profile": "fast", "mode": "eager", "control": None}
    p = tmp_path / "s00.pt"
    torch.save(good, p)
    assert fv.output_ok(p, "s00", "fast")  # a NaN chunk is a FAIL row, not an incomplete run
    assert not fv.output_ok(p, "s01", "fast") and not fv.output_ok(p, "s00", "accurate")
    p.write_bytes(p.read_bytes()[:100])  # cut off by the watchdog while it was written
    assert not fv.output_ok(p, "s00", "fast")
    torch.save({**good, "taps": {k: v for k, v in t.items() if k != "und_kv_l27"}}, p)
    assert not fv.output_ok(p, "s00", "fast")


def test_the_seen_pins_are_the_record_s_chunks():
    doc = json.loads(fv.SEEN_RECORD.read_text())["files"]
    assert fv.SEEN_ACTIONS["fast_base"] == doc["device/fast/eager/droid_000001_0088.pt"]["actions_tensor_sha256"]
    assert fv.SEEN_ACTIONS["accurate_base"] == fv.SEEN_ACTIONS["accurate_fix"] == \
        doc["device/accurate/eager/droid_000001_0088.pt"]["actions_tensor_sha256"]
    pre = json.loads((fv.EVIDENCE / "prefreeze" / "prefreeze_check.json").read_text())
    assert fv.SEEN_ACTIONS["fast_fix"] in json.dumps(pre)
    base = json.loads((fv.EVIDENCE / "prefreeze" / "base_seen_check.json").read_text())  # today's setup, at BASE
    assert base["verdict"] == "PASS" and base["clone_head"] == fv.BASE
    for tag in ("fast_base", "accurate_base"):
        assert base[tag]["actions_tensor_sha256"] == fv.SEEN_ACTIONS[tag] and base[tag]["equal_record_actions_latents_taps"]


def test_a_busy_card_lock_starts_no_attempt(tmp_path):
    lock = tmp_path / "p150.lock"
    fd = fv.take_lock(lock)
    try:
        with pytest.raises(SystemExit, match="is busy: no attempt started"):
            fv.take_lock(lock)  # another open of the same lock, as `flock -n` or a second fresh_v2 would take it
    finally:
        os.close(fd)
    os.close(fv.take_lock(lock))


def test_port_verdict_as_written_in_section_5():
    def v(*xs):
        return g2.port_verdict([SimpleNamespace(verdict=x) for x in xs])

    assert (v(P, F, I), v(P, I, N), v(P, N), v(N, N)) == (F, I, P, N)



def test_bit_identity_covers_actions_latents_and_every_tap():
    a = {"actions": torch.zeros(32, 8), "action_latents": torch.ones(2), "taps": {"und_kv_l13": torch.ones(3)}}
    b = {k: (dict(v) if isinstance(v, dict) else v.clone()) for k, v in a.items()}
    assert fv.device_output_equal(a, b)
    b["taps"]["und_kv_l13"] = torch.tensor([1.0, 1.0, 1.0 + 2 ** -20])
    assert not fv.device_output_equal(a, b)
    b["taps"]["und_kv_l13"] = torch.ones(3, dtype=torch.float64)
    assert not fv.device_output_equal(a, b)


# ------------------------------------------------------------------------------------------------ verdict of H
KEYS = [f"{s}/{m}" for s in fv.SPLITS for m in gates.METRICS]


def tag(default=P, **changes):
    out = dict.fromkeys(KEYS, default)
    out.update({k.replace("__", "/"): v for k, v in changes.items()})
    return out


def base_fast(**changes):
    return tag(**{**{k.replace("/", "__"): F for k in fv.POWER_ROWS}, **changes})


def ok(**tags):
    return {"fast_base": base_fast(), "accurate_base": tag(), "fast_fix": tag(), "accurate_fix": tag(), **tags}


def test_rows_and_power_rows():
    assert len(KEYS) == 26 and set(fv.POWER_ROWS) <= set(KEYS) and len(fv.POWER_ROWS) == 4
    assert fv.row_keys() == set(KEYS)
    assert fv.row_key("fast_fix/fresh_a/und_kv_l13_pcc") == "fresh_a/und_kv_l13_pcc"
    assert fv.TAGS == {"fast_base": ("fast", "base"), "accurate_base": ("accurate", "base"),
                       "fast_fix": ("fast", "fix"), "accurate_fix": ("accurate", "fix")}


def test_h_passes_only_with_everything_in_place():
    assert fv.verdict_h(ok(), True)["H"] == P


def test_every_tag_has_the_26_rows():
    short = dict(list(tag().items())[:25])
    with pytest.raises(ValueError, match="fast_fix: 25 rows"):
        fv.verdict_h(ok(fast_fix=short), True)
    with pytest.raises(ValueError):
        fv.verdict_h(ok(fast_base={**base_fast(), "fresh_c/latent_pcc": P}), True)


def test_condition_labels():
    r = fv.verdict_h(ok(fast_fix=tag(fresh_a__latent_pcc=F), fast_base=tag()), True)
    assert r["C1_fast_fix_all_rows_pass"] == "FAILS" and r["power_fast_base_fails_an_und_kv_row"] == "BROKEN"
    r = fv.verdict_h(ok(), True)
    assert (r["C1_fast_fix_all_rows_pass"], r["power_fast_base_fails_an_und_kv_row"]) == ("HOLDS", "HOLDS")


def test_a_measured_candidate_fail_is_never_masked():
    v = ok(fast_fix=tag(fresh_b__gripper_abs_err=F, fresh_a__latent_pcc=I), fast_base=tag(F), accurate_fix=tag(F))
    assert fv.verdict_h(v, None, {"fast_base", "accurate_fix"})["H"] == F
    v = ok(fast_fix=tag(fresh_a__und_kv_l27_pcc=F), fast_base=tag())  # no power either
    assert fv.verdict_h(v, True)["H"] == F


def test_open_candidate_rows_make_h_inconclusive():
    assert fv.verdict_h(ok(fast_fix=tag(fresh_a__velocity_video_pcc=N)), True)["H"] == I
    assert fv.verdict_h(ok(fast_fix=tag(F)), True, {"fast_fix"})["H"] == F  # missing: FAIL rows, never open
    with pytest.raises(ValueError, match="needs all four tags"):
        fv.verdict_h({k: v for k, v in ok().items() if k != "fast_fix"}, True)


def test_power_check():
    assert fv.verdict_h(ok(fast_base=tag()), True)["H"] == I  # fast_base fails none of the 4 und K/V rows
    one_open = base_fast(fresh_a__und_kv_l13_pcc=I, fresh_a__und_kv_l27_pcc=P, fresh_b__und_kv_l13_pcc=P,
                         fresh_b__und_kv_l27_pcc=P)
    assert fv.verdict_h(ok(fast_base=one_open), True)["H"] == I
    one_fail = base_fast(fresh_a__und_kv_l13_pcc=I, fresh_a__und_kv_l27_pcc=P, fresh_b__und_kv_l13_pcc=P)
    assert fv.verdict_h(ok(fast_base=one_fail), True)["H"] == P
    assert fv.verdict_h(ok(fast_base=tag(fresh_a__gripper_abs_err=F)), True)["H"] == I  # not an und K/V row


def test_c3_accurate_unchanged():
    assert fv.verdict_h(ok(), False)["H"] == P  # changed, but no row went PASS -> FAIL
    assert fv.verdict_h(ok(accurate_fix=tag(fresh_b__joint_err_deg_max=F)), False)["H"] == F
    both_fail = ok(accurate_base=tag(fresh_b__joint_err_deg_max=F), accurate_fix=tag(fresh_b__joint_err_deg_max=F))
    assert fv.verdict_h(both_fail, False)["H"] == P
    assert fv.verdict_h(ok(accurate_fix=tag(fresh_b__joint_err_deg_max=I)), False)["H"] == I
    assert fv.verdict_h(ok(accurate_fix=tag(F)), None, {"accurate_fix"})["H"] == F
    r = fv.verdict_h(ok(), True)
    assert r["C3_accurate_unchanged"] == fv.HELD and r["accurate_bit_identical"] is True


# ------------------------------------------------------------------------------------------------ round 5
def test_no_step_runs_while_a_record_is_uncommitted(ledgered):
    r, fresh, ledger = ledgered
    (r / "ev" / "c.json").write_text("{}\n")  # a file the tool did not write: it writes a record after its line
    out = fv.uncommitted_problems(r, ledger, rel="ev")
    assert out == ["ev/c.json: uncommitted, and no pending ledger line names it: the tool did not write it: no step "
                   "runs until it is resolved (prereg section 4)"]
    fv.ledger_append(ledger, [{"step": "c", "path": "ev/c.json", "sha256": sha(b"{}\n"), "commit": "pending"}])
    assert fv.uncommitted_problems(r, ledger, rel="ev") == []  # pending: ledger_problems sends it to recover
    git(r, "add", "ev/c.json")  # review 7, note N4: staged by a commit that did not happen; still for recover
    assert fv.uncommitted_problems(r, ledger, rel="ev") == []
    (r / "ev" / "c.json").write_text("{")  # its bytes are not the pending line's: cut short by a kill
    (out,) = fv.uncommitted_problems(r, ledger, rel="ev")
    assert out.startswith("ev/c.json: a pending record whose bytes are not the ones its ledger line names")
    git(r, "reset", "-q", "--", "ev/c.json")
    assert fv.uncommitted_problems(r, ledger, rel="ev") == [out]  # the same, untracked
    (r / "ev" / "d.json").write_text("{}\n")
    git(r, "add", "ev/d.json")
    assert any(x.startswith("ev/d.json: uncommitted, and no pending ledger") for x in
               fv.uncommitted_problems(r, ledger, rel="ev"))
    (r / "ev" / "a.json").write_text('{"a": 2}\n')
    assert any(x.startswith("ev/a.json: changed after its commit") for x in fv.uncommitted_problems(r, ledger, rel="ev"))


def device_repo(repo, tmp_path, monkeypatch):
    """A rig whose run records live in a real repo and are written and committed by the real put_records.
    `fail["n"]`: how many of the next commits fail, as with a `.git/index.lock` in the way."""
    r, _, _ = repo
    fresh = tmp_path / "fresh"
    fv.open_fresh(fresh, fresh / "ledger.jsonl")
    ledger = fresh / "ledger.jsonl"
    fail = {"n": 0}
    real = fv.git_commit

    def flaky(*a):
        if fail["n"]:
            fail["n"] -= 1
            raise subprocess.CalledProcessError(128, ["git", "commit"], "index.lock exists")
        return real(*a)

    monkeypatch.setattr(fv, "git_commit", flaky)
    return r, ledger, fail, lambda records, msg: fv.put_records(records, msg, repo=r, ledger=ledger)


def test_a_failed_end_record_commit_is_recovered_and_admits_no_retry(rig, repo, tmp_path, monkeypatch):
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    kw = {**rig.kw, "runs": r / "ev" / "device_runs", "put": put}
    runs, dev = kw["runs"], kw["device_root"]
    mode(rig, "EXIT_AT_11")
    real_finish = fv.finish_attempt

    def finish(*a, **k):
        fail["n"] = 1  # the end record's commit fails
        return real_finish(*a, **k)

    monkeypatch.setattr(fv, "finish_attempt", finish)
    with pytest.raises(subprocess.CalledProcessError):
        fv.device_attempt("fast_fix", None, {}, **kw)
    monkeypatch.setattr(fv, "finish_attempt", real_finish)
    (end,) = runs.glob("fast_fix.failed-*.json")
    rec = json.loads(end.read_text())
    assert (rec["end_class"], len(rec["outputs"])) == ("exit", 11) and names(dev) == ["fast_fix.partial"]
    assert any("run `fresh_v2.py recover`" in x for x in fv.ledger_problems(r, ledger, ledger.parent))
    # the improvisation of review 5, finding 3: drop the record, put the folder back as it was
    saved = end.read_bytes()
    end.unlink()
    (dev / "fast_fix.partial" / "run.json").unlink()
    assert any("not at HEAD" in x for x in fv.ledger_problems(r, ledger, ledger.parent))  # every step refuses
    with pytest.raises(SystemExit, match="not in the working tree"):
        fv.recover_pending(r, ledger)
    # the rule instead: recover commits the written record unchanged, close finishes the rename
    end.write_bytes(saved)
    (dev / "fast_fix.partial" / "run.json").write_bytes(saved)
    assert fv.recover_pending(r, ledger) == [f"ev/device_runs/{end.name}"]
    assert fv.ledger_problems(r, ledger, ledger.parent) == []
    assert "run `fresh_v2.py close` first" in fv.attempt_problems("fast_fix", runs, dev)[0]
    assert fv.close_open(runs, dev, put, rig.kw["names"]) == [f"fast_fix.partial: renamed to {rec['folder']}"]
    assert names(dev) == [rec["folder"]] and (dev / rec["folder"] / "run.json").read_bytes() == saved
    with pytest.raises(SystemExit, match="attempt 1 ended exit, which admits no retry"):
        fv.device_attempt("fast_fix", None, {}, **kw)


def test_a_step_killed_after_its_commit_finishes_its_rename(tmp_path):
    runs, final, commits = tmp_path / "step_runs", tmp_path / "F" / "samples", []
    final.parent.mkdir()

    def killed(records, msg):
        writer()(records, msg)
        commits.append([p.name for p in records])
        raise KeyboardInterrupt("kill after the commit, before the rename")

    with pytest.raises(KeyboardInterrupt):
        fv.step_attempt("extract", final, lambda d: {"samples": 16}, runs=runs, put=killed, anchor="A",
                        on_complete=lambda d: {tmp_path / "m.json": "{}"} if (d / "index.json").write_text("{}") else {})
    (r1,) = fv.step_records(runs, "extract")
    assert (r1["status"], r1["folder"], r1["anchor"]) == ("complete", "samples", "A") and not final.exists()
    assert commits == [[f"extract-{r1['stamp']}.json", "m.json"]]  # the manifest was made from .partial
    with pytest.raises(SystemExit, match="done already"):
        fv.step_attempt("extract", final, lambda d: None, runs=runs, put=killed)
    assert (final / "index.json").exists() and not final.with_name("samples.partial").exists()


def synth(noise, seed=1, bad=0.0):
    base, g = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 100)

    def t(*shape):
        x = torch.randn(*shape, generator=base)
        return x + noise * torch.randn(*shape, generator=g) + bad

    return {"actions": t(32, 8), "action_latents": t(4), "taps": {"latent_frame0": t(48, 10), "und_kv_l0": t(16, 8),
            "und_kv_l13": t(16, 8), "und_kv_l27": t(16, 8), "velocity_cond_vision": t(48, 9),
            "velocity_cond_action": t(33, 8)}}


def test_kept_outputs_can_only_add_fails(tmp_path):
    names_ = [f"s{i}" for i in range(8)]
    fp32 = {n: synth(0.0, i) for i, n in enumerate(names_)}
    e = gates.worst([gates.sample_metrics(synth(1e-3, i), fp32[n]) for i, n in enumerate(names_)])
    ok32, ok16 = g2.Ref("ok", "a" * 64), g2.Ref("ok", "b" * 64)
    eager = tmp_path / "fast_fix.failed-1" / "fast" / "eager"
    eager.mkdir(parents=True)
    for i, n in enumerate(names_[:3]):  # 3 of 8 kept; one of them far off
        torch.save(synth(1e-4, i, bad=1.0 if i == 2 else 0.0), eager / f"{n}.pt")
    (eager / "s3.pt").write_bytes(b"cut short")  # unreadable: not used
    rec = {"folder": "fast_fix.failed-1", "outputs": {f"s{i}.pt": "x" for i in range(4)}}

    def check(p, name, profile):
        return p.read_bytes() != b"cut short"

    load = lambda p: torch.load(p, weights_only=False)  # noqa: E731
    rows, used = fv.kept_rows("fast_fix", rec, tmp_path, "fresh_a", names_, fp32, e, ok32, ok16, load, check)
    assert used == ["s0", "s1", "s2"] and len(rows) == 13
    fails = {fv.row_key(r.key) for r in rows if r.verdict == F}
    assert "fresh_a/action_pcc" in fails or "fresh_a/joint_err_deg_max" in fails
    good = {**rec, "outputs": {"s0.pt": "x", "s1.pt": "x"}}
    rows, _ = fv.kept_rows("fast_fix", good, tmp_path, "fresh_a", names_, fp32, e, ok32, ok16, load, check)
    assert {r.verdict for r in rows} == {P}  # a passing subset: recorded, counts for nothing
    rows, _ = fv.kept_rows("fast_fix", rec, tmp_path, "fresh_a", names_, fp32, e, g2.Ref("missing"), ok16, load, check)
    assert {r.verdict for r in rows} == {I}  # references first, as for any row
    assert fv.verdict_h(ok(), True, kept_fails={"fresh_a/action_pcc"})["H"] == F  # even with a complete PASS run
    assert fv.verdict_h(ok(), True, kept_fails=set())["H"] == P


def test_kept_outputs_must_be_the_ones_on_record(tmp_path):
    runs, dev = tmp_path / "device_runs", tmp_path / "device"
    eager = dev / "fast_fix.failed-1" / "fast" / "eager"
    eager.mkdir(parents=True)
    (eager / "s00.pt").write_bytes(b"0")
    attempt(runs, "fast_fix", 1, "1", "exit", folder="fast_fix.failed-1", outputs={"s00.pt": sha(b"0")},
            seen_actions_tensor_sha256=fv.SEEN_ACTIONS["fast_fix"])
    attempt(runs, "fast_fix", 2, "2", "exit", folder="fast_fix.failed-2", outputs={"s00.pt": sha(b"0")},
            seen_actions_tensor_sha256="0" * 64)  # its seen chunk did not match: never kept
    assert [r["stamp"] for r in fv.kept_attempts(runs)] == ["1"] and fv.kept_problems(runs, dev) == []
    (eager / "s00.pt").write_bytes(b"changed")
    assert fv.kept_problems(runs, dev) == ["fast_fix: the kept outputs in fast_fix.failed-1 differ from its end record"]


def test_equal_to_complete_compares_tensors_not_timings(tmp_path):
    runs, dev = tmp_path / "device_runs", tmp_path / "device"
    t = {"actions": torch.arange(256.).reshape(32, 8), "action_latents": torch.ones(16, 64), "taps": {"x": torch.zeros(3)}}
    for folder, ms, actions in (("fast_fix.failed-1", 1796.9, None), ("fast_fix", 2335.3, None),
                                ("fast_fix.failed-1", 1.0, torch.zeros(32, 8))):
        e = dev / folder / "fast" / "eager"
        e.mkdir(parents=True, exist_ok=True)
        name = "s01.pt" if actions is not None else "s00.pt"
        torch.save({**t, **({"actions": actions} if actions is not None else {}), "timing_ms": {"gen_pass": ms}},
                   e / name)
    a, b = dev / "fast_fix.failed-1" / "fast" / "eager", dev / "fast_fix" / "fast" / "eager"
    torch.save({**t, "timing_ms": {"gen_pass": 9.0}}, b / "s01.pt")
    assert fv.sha256_file(a / "s00.pt") != fv.sha256_file(b / "s00.pt")
    attempt(runs, "fast_fix", 1, "1", "timeout", folder="fast_fix.failed-1",
            outputs={q.name: fv.sha256_file(q) for q in a.glob("*.pt")})
    attempt(runs, "fast_fix", 2, "2", "complete", folder="fast_fix",
            outputs={q.name: fv.sha256_file(q) for q in b.glob("*.pt")})
    rep = fv.attempts_report(runs, dev, lambda q: torch.load(q, weights_only=False), check=lambda q, n, prof: True)
    assert [x["equal_to_complete"] for x in rep["fast_fix"]] == [1, None]  # s00 equal (timings differ), s01 not


# ------------------------------------------------------------------------------------------------ round 6
FAKE_TORCH_E2E = """import argparse, os, signal, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--samples", "--out", "--profile", "--mode", "--cache"):
    ap.add_argument(k)
ap.add_argument("--splits", nargs="*")
a = ap.parse_args()
out = Path(a.out) / a.profile / a.mode
out.mkdir(parents=True, exist_ok=True)
if a.splits == ["seen"]:
    (out / "droid_000001_0088.pt").write_bytes(b"seen chunk")
    sys.exit(0)
cut = os.environ.get("FAKE_CUT_AT")
for i, p in enumerate(sorted(Path(os.environ["FAKE_OUTPUTS"]).glob("*.pt"))):
    data, dest = p.read_bytes(), out / p.name.split("-", 1)[1]
    if cut is not None and i == int(cut):  # SIGKILL while torch.save writes this output, as e2e_device.py does
        with open(dest, "wb") as f:
            f.write(data[: len(data) // 2])
        os.kill(os.getpid(), signal.SIGKILL)
    dest.write_bytes(data)
"""


def test_an_output_cut_short_by_a_kill_never_stops_the_score(tmp_path, monkeypatch):
    """Review 6, item 1: fast_fix attempt 1 is SIGKILLed while it saves its 7th output; attempt 2 is complete.
    The real score then writes results.json: the cut output is unreadable, not equal, and adds nothing."""
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm

    items = [(s, i["name"]) for s, i in fv.fresh_items(json.loads(fv.SELECTION.read_text()))]
    S, R, D, runs = (tmp_path / n for n in ("samples", "refs", "device", "device_runs"))
    S.mkdir()
    runs.mkdir()
    (S / "index.json").write_text(json.dumps({n: s for s, n in items}))
    sm, rmf = tmp_path / "sample_manifest.json", tmp_path / "reference_manifest.v2.json"
    sm.write_text("{}\n")
    entries = []
    for role, noise in (("fp32", 0.0), ("bf16", 1e-3)):
        (R / role).mkdir(parents=True)
        for k, (s, n) in enumerate(items):
            o = synth(noise, k)
            torch.save({**o, "split": s}, R / role / f"{n}.pt")
            entries.append(rm.entry(R, R / role / f"{n}.pt", role=role, sample=n, split=s, tensor=o["actions"]))
    host = json.loads((fv.EVIDENCE.parent / "reference_manifest.v2.json").read_text())["host"]  # the record's
    rmf.write_text(json.dumps(rm.build("cosmos3-edge-policy-p150", "x", entries, host=host)))
    for name in ("fresh_problems", "evidence_problems", "sample_problems", "reference_problems", "disk_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    log, fds, take = [], [], fv.take_lock
    for name, value in (("SAMPLE_MANIFEST", sm), ("REF_MANIFEST", rmf), ("SAMPLES", S), ("REFS", R), ("RUNS", runs),
                        ("DEVICE_ROOT", D), ("RESULTS", tmp_path / "results.json"), ("LOCK", tmp_path / "p150.lock"),
                        ("freeze_commit", lambda *a, **k: "FREEZE"), ("freeze_parent", lambda *a, **k: "PARENT"),
                        ("put_records", writer(log)), ("take_lock", lambda *a, **k: fds.append(take(*a, **k)) or fds[-1]),
                        ("SEEN_ACTIONS", {**fv.SEEN_ACTIONS, "fast_fix": sha(b"seen chunk")})):
        monkeypatch.setattr(fv, name, value)
    tree = {"fix": fv.code_tree(fv.ROOT), "base": fv.code_tree(fv.ROOT, fv.BASE)}
    base = {"freeze_commit": "FREEZE", "ref_manifest_sha256": fv.sha256_file(rmf), "sample_manifest_sha256":
            fv.sha256_file(sm), "tool_code_tree": tree["fix"], "clone_code_tree": tree["fix"]}
    for tag in ("fast_base", "accurate_base", "accurate_fix"):  # complete on record; accurate_fix = accurate_base
        profile, side = fv.TAGS[tag]
        e = D / tag / profile / "eager"
        e.mkdir(parents=True)
        for k, (_, n) in enumerate(items):
            torch.save(synth(5e-3 if tag == "fast_base" else 1e-4, k), e / f"{n}.pt")
        rec = {**base, "tag": tag, "profile": profile, "side": side, "status": "complete", "end_class": "complete",
               "stamp": tag, "attempt": 1, "folder": tag, "clone_code_tree": tree[side],
               "seen_actions_tensor_sha256": fv.SEEN_ACTIONS[tag],
               "outputs": {q.name: fv.sha256_file(q) for q in sorted(e.glob("*.pt"))}}
        record(runs, f"{tag}.started-{tag}.json", stamp=tag, attempt=1)
        for q in (runs / f"{tag}.json", D / tag / "run.json"):
            q.write_text(json.dumps(rec))
    tpl, clone, seen = tmp_path / "outputs", tmp_path / "clone", tmp_path / "seen"
    for d in (tpl, clone / "code" / "scripts", seen):
        d.mkdir(parents=True)
    (clone / "code" / "scripts" / "e2e_device.py").write_text(FAKE_TORCH_E2E)
    (seen / "droid_000001_0088.json").write_text("{}\n")
    for k, (_, n) in enumerate(items):
        torch.save({**synth(2e-4, k), "sample": n, "profile": "fast", "mode": "eager", "control": None},
                   tpl / f"{k:02d}-{n}.pt")
    kw = dict(clone=clone, runs=runs, device_root=D, samples=S, names=[n for _, n in items], seen_src=seen,
              seen_files={"droid_000001_0088.json": sha(b"{}\n")}, seen_expected=sha(b"seen chunk"), cache=None,
              timeout=120, put=writer(log), actions_sha=lambda p: sha(p.read_bytes()) if p.is_file() else None)
    monkeypatch.setenv("FAKE_OUTPUTS", str(tpl))
    monkeypatch.setenv("FAKE_CUT_AT", "6")
    r1 = fv.device_attempt("fast_fix", None, base, **kw)
    assert (r1["status"], r1["end_class"], r1["rc"], r1["retry_eligible"], len(r1["outputs"])) == \
        ("failed", "killed", -9, True, 7)
    cut = D / r1["folder"] / "fast" / "eager" / f"{items[6][1]}.pt"
    assert cut.stat().st_size < (tpl / f"06-{items[6][1]}.pt").stat().st_size and not fv.output_ok(cut, items[6][1], "fast")
    with pytest.raises(Exception):
        torch.load(cut, weights_only=False)  # what crashed the score of round 5
    monkeypatch.delenv("FAKE_CUT_AT")
    r2 = fv.device_attempt("fast_fix", None, base, **kw)
    assert (r2["status"], r2["attempt"], len(r2["outputs"])) == ("complete", 2, 16)
    try:
        fv.cmd_score(SimpleNamespace(anchor="a" * 40))
    finally:
        while fds:
            os.close(fds.pop())
    rep = json.loads((tmp_path / "results.json").read_text())
    a1, a2 = rep["attempts"]["fast_fix"]
    assert (a1["end_class"], a1["outputs"], a1["unreadable"], a1["equal_to_complete"]) == ("killed", 7, 1, 6)
    assert (a2["status"], a2["unreadable"], a2["equal_to_complete"]) == ("complete", None, None)
    (kept,) = rep["kept"]
    assert kept["used"] == {"fresh_a": [n for _, n in items[:6]], "fresh_b": []} and rep["kept_fail_rows"] == []
    assert rep["verdict"]["H"] == P and log[-1] == "fresh check: results, H PASS"


@pytest.mark.parametrize("fails", [1, 2])
def test_a_failed_start_record_commit_ends_exception_before_fresh(rig, repo, tmp_path, monkeypatch, fails):
    """Review 6, item 2, with real git and the real ledger: the start record's commit fails (1), or git stays
    broken for the end record's commit too (2). No fresh process began, so the retry is admitted."""
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    kw = {**rig.kw, "runs": r / "ev" / "device_runs", "put": put}
    runs, dev = kw["runs"], kw["device_root"]
    fail["n"] = fails
    with pytest.raises(subprocess.CalledProcessError):
        fv.device_attempt("fast_fix", None, {}, **kw)
    (x,) = fv.tag_state(runs, "fast_fix")["attempts"]
    assert (x["end"]["end_class"], x["end"]["retry_eligible"], x["end"]["outputs"]) == ("exception_before_fresh", True, {})
    assert "fresh_started" not in x["end"] and "rc_seen" not in x["end"] and "CalledProcessError" in x["end"]["reason"]
    assert sum("run `fresh_v2.py recover`" in p for p in fv.ledger_problems(r, ledger, ledger.parent)) == fails
    want = [f"ev/device_runs/fast_fix.{k}-{x['stamp']}.json" for k in ("failed", "started")]
    assert fv.recover_pending(r, ledger) == want[2 - fails:]
    assert fv.ledger_problems(r, ledger, ledger.parent) == [] and fv.uncommitted_problems(r, ledger, rel="ev") == []
    if fails == 2:  # the end record's commit failed too: its rename waits for close
        assert names(dev) == ["fast_fix.partial"]
        assert fv.close_open(runs, dev, put, rig.kw["names"]) == [f"fast_fix.partial: renamed to {x['end']['folder']}"]
    assert names(dev) == [x["end"]["folder"]]
    r2 = fv.device_attempt("fast_fix", None, {}, **kw)  # the retry its class admits
    assert (r2["status"], r2["attempt"]) == ("complete", 2) and git(r, "status", "--porcelain", "--", "ev") == ""


class FaultyOpen:
    """open() as fresh_v2 sees it, failing once: the `n`-th open in `mode` raises OSError(`err`) at the open itself
    (`at_open`, as with too many open files), or writes half of its first write and then raises (a full disk, an
    I/O error)."""

    def __init__(self, mode, n, err, at_open=False):
        self.mode, self.n, self.err, self.at_open, self.seen = mode, n, err, at_open, 0

    def __call__(self, file, mode="r", *a, **k):
        if mode == self.mode:
            self.seen += 1
            if self.seen == self.n and self.at_open:
                raise OSError(self.err, os.strerror(self.err))
            if self.seen == self.n:
                return Half(open(file, mode, *a, **k), self.err)
        return open(file, mode, *a, **k)


class Half:
    def __init__(self, f, err):
        self.f, self.err = f, err

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def write(self, data):
        self.f.write(data[: len(data) // 2])
        self.f.flush()
        raise OSError(self.err, os.strerror(self.err))

    def __getattr__(self, k):
        return getattr(self.f, k)


def test_no_attempt_exists_if_the_tool_stops_before_its_start_record(rig, repo, tmp_path, monkeypatch):
    """Review 7, item 2 and note N1: a full disk cuts the start record's write (half its bytes written), and a
    signal comes while the tool waits for ledger.lock. Either leaves nothing: no attempt, nothing to recover."""
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    kw = {**rig.kw, "runs": r / "ev" / "device_runs", "put": put}

    def stopped(*a, **k):
        raise fv.Stopped("SIGTERM")  # while it waits for ledger.lock

    monkeypatch.setattr(fv, "open", FaultyOpen("xb", 1, errno.ENOSPC), raising=False)
    with pytest.raises(OSError) as e:
        fv.device_attempt("fast_fix", None, {}, **kw)
    assert e.value.errno == errno.ENOSPC
    monkeypatch.delattr(fv, "open")
    assert not kw["runs"].exists() and not rig.dev.exists() and ledger.read_text() == ""  # taken back
    monkeypatch.setattr(fv, "ledger_lock", stopped)
    with pytest.raises(SystemExit, match="SIGTERM.* before the start record was written: no attempt is on record"):
        fv.device_attempt("fast_fix", None, {}, **kw)
    monkeypatch.undo()
    assert not kw["runs"].exists() and not rig.dev.exists() and ledger.read_text() == ""
    assert fv.device_attempt("fast_fix", None, {}, **kw)["attempt"] == 1  # nothing to close or recover
    assert fv.ledger_problems(r, ledger, ledger.parent) == [] and git(r, "status", "--porcelain", "--", "ev") == ""


KILL_CHILD = """import os, signal, sys
from pathlib import Path
root, point, repo, ledger = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
sys.path[:0] = [str(root / "code"), str(root / "code" / "scripts")]
import fresh_v2 as fv


def then_killed(fn):
    def wrapped(*a, **k):
        out = fn(*a, **k)
        os.kill(os.getpid(), signal.SIGKILL)
        return out
    return wrapped


if point != "lock":
    setattr(fv, point, then_killed(getattr(fv, point)))
print("put", flush=True)
fv.put_records({repo / "ev" / "x.json": '{"x": 1}\\n'}, "record x", repo=repo, ledger=ledger)
"""


@pytest.mark.parametrize("point", ["lock", "ledger_append", "create_record", "git_commit"])
def test_a_kill_anywhere_in_put_records_leaves_nothing_or_a_pending_line(ledgered, point):
    """Review 6, item 3: SIGKILL while another process holds ledger.lock, and right after each write of
    put_records (the pending line, the record, the commit)."""
    r, fresh, ledger = ledgered
    x, before, lines = r / "ev" / "x.json", git(r, "rev-parse", "HEAD"), len(ledger.read_text().splitlines())
    holder = os.open(ledger.with_name("ledger.lock"), os.O_RDWR | os.O_CREAT)
    try:
        if point == "lock":
            fcntl.flock(holder, fcntl.LOCK_EX)
        child = subprocess.Popen([sys.executable, "-c", KILL_CHILD, str(fv.ROOT), point, str(r), str(ledger)],
                                 stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline() == "put\n"
        if point == "lock":
            time.sleep(1)
            assert child.poll() is None  # waiting for the lock, nothing written
            child.kill()
        assert child.wait(timeout=60) == -9
    finally:
        os.close(holder)
    new = [json.loads(line) for line in ledger.read_text().splitlines()[lines:]]

    def guards():
        return fv.ledger_problems(r, ledger, fresh) + fv.uncommitted_problems(r, ledger, rel="ev")

    if point == "lock":  # nothing written: the step can simply run again
        assert new == [] and not x.exists() and guards() == []
        fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
        assert guards() == [] and git(r, "show", "HEAD:ev/x.json") == '{"x": 1}'
        return
    assert [(e["path"], e["commit"], e["sha256"]) for e in new] == [("ev/x.json", "pending", sha(b'{"x": 1}\n'))]
    assert git(r, "rev-parse", "HEAD") == before or point == "git_commit"
    if point == "ledger_append":  # between the pending line and the write: never written; the check stops
        assert not x.exists() and any("run `fresh_v2.py recover`" in p for p in guards())
        with pytest.raises(SystemExit, match="pending ev/x.json is not in the working tree .never written"):
            fv.recover_pending(r, ledger)
        assert git(r, "rev-parse", "HEAD") == before and not x.exists()
        return
    if point == "create_record":  # written, not committed: every step refuses until recover commits it unchanged
        assert x.read_bytes() == b'{"x": 1}\n' and any("run `fresh_v2.py recover`" in p for p in guards())
        assert fv.recover_pending(r, ledger) == ["ev/x.json"]
    else:  # committed, its commit line missing: the record is at HEAD with its sha256; nothing to recover
        assert git(r, "log", "-1", "--format=%an|%s") == "1c99|record x" and fv.recover_pending(r, ledger) == []
    assert guards() == [] and git(r, "show", "HEAD:ev/x.json") == '{"x": 1}'


def test_every_record_at_head_has_a_ledger_line_and_the_data_folder_stays(ledgered):
    """Review 6, notes N3 and N4: a record committed by hand is refused, and so is a missing $F once HEAD holds a
    record of this check."""
    r, fresh, ledger = ledgered
    later = ("ev",)
    assert fv.ledger_problems(r, ledger, fresh, later=later) == []
    (r / "ev" / "hand.json").write_text("{}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "a record committed by hand")
    assert fv.ledger_problems(r, ledger, fresh, later=later) == \
        ["ev/hand.json is at HEAD with no ledger line for its sha256: not committed by this tool"]
    git(r, "reset", "-q", "--hard", "HEAD~1")
    shutil.rmtree(fresh)  # $F gone, with its ledger
    out = fv.ledger_problems(r, ledger, fresh, later=later)
    assert len(out) == 1 and out[0].endswith("is missing, but HEAD holds 2 records of this check: its data and "
                                             "ledger are gone")
    assert fv.ledger_problems(r, ledger, fresh, later=("none",)) == []  # before the first fetch
    assert set(fv.LATER) == {f"{fv.EVIDENCE_REL}/{n}" for n in ("step_runs", "sample_manifest.json",
                                                                "reference_runs", "reference_manifest.v2.json",
                                                                "device_runs", "results.json",
                                                                "stopped_rows.json")}


# ------------------------------------------------------------------------------------------------ review 7
@pytest.mark.parametrize("mode, n, err, at_open", [
    ("a", 1, errno.ENOSPC, False),   # step 1: the pending lines, cut part way
    ("a", 1, errno.EMFILE, True),    # step 1: the ledger does not open
    ("xb", 1, errno.EMFILE, True),   # step 2: the first record does not open
    ("xb", 1, errno.EIO, False),     # step 2: the first record, cut part way
    ("xb", 2, errno.ENOSPC, False),  # step 2: the second record, cut part way, after the first one was written
    ("a", 2, errno.ENOSPC, False)])  # step 4: the commit lines, cut part way
def test_an_error_inside_put_records_is_taken_back(ledgered, monkeypatch, mode, n, err, at_open):
    """Review 7, item 2: an error before the commit leaves nothing (the ledger as it was, no file, no new folder),
    and the same step runs again cleanly; one in the commit lines leaves the records committed with their pending
    lines, which needs nothing."""
    r, fresh, ledger = ledgered
    recs = {r / "ev" / "new" / "x.json": '{"x": 1}\n', r / "ev" / "new" / "y.json": '{"y": 1}\n'}
    before, head = ledger.read_bytes(), git(r, "rev-parse", "HEAD")

    def guards():
        return fv.ledger_problems(r, ledger, fresh) + fv.uncommitted_problems(r, ledger, rel="ev")

    monkeypatch.setattr(fv, "open", FaultyOpen(mode, n, err, at_open), raising=False)
    with pytest.raises(OSError) as e:
        fv.put_records(recs, "record x and y", repo=r, ledger=ledger)
    monkeypatch.delattr(fv, "open")
    assert e.value.errno == err and not getattr(e.value, "__notes__", None)  # every undo step worked
    if (mode, n) == ("a", 2):
        lines = ledger.read_bytes()[len(before):].decode().splitlines()
        assert [json.loads(x)["commit"] for x in lines] == ["pending", "pending"] and ledger.read_bytes().endswith(b"\n")
        assert git(r, "show", "HEAD:ev/new/x.json") == '{"x": 1}' and guards() == []
        assert fv.recover_pending(r, ledger) == []  # the state of a kill between steps 3 and 4
        fv.put_records({r / "ev" / "z.json": "{}\n"}, "record z", repo=r, ledger=ledger)
        assert guards() == []
        return
    assert ledger.read_bytes() == before and not (r / "ev" / "new").exists() and git(r, "rev-parse", "HEAD") == head
    assert guards() == [] and fv.recover_pending(r, ledger) == []
    fv.put_records(recs, "record x and y", repo=r, ledger=ledger)  # the same step, again
    assert guards() == [] and git(r, "show", "HEAD:ev/new/y.json") == '{"y": 1}'
    assert [json.loads(x)["commit"] for x in ledger.read_bytes()[len(before):].decode().splitlines()] == \
        ["pending", "pending", git(r, "rev-parse", "HEAD"), git(r, "rev-parse", "HEAD")]


def blocked_in_child() -> set:
    out = subprocess.run([sys.executable, "-c", "import signal; print(sorted(int(s) for s in "
                          "signal.pthread_sigmask(signal.SIG_BLOCK, [])))"], capture_output=True, text=True, check=True)
    return set(json.loads(out.stdout))


@pytest.mark.parametrize("thread", [False, True])
def test_a_signal_inside_put_records_waits_for_its_commit_line(ledgered, monkeypatch, thread):
    """Review 7, item 3: a SIGTERM that comes during the commit is held, not dropped: the record is committed and
    ledgered, then the signal is delivered (here the device step's handler, which raises Stopped). Also when
    another thread, which does not block it, takes the signal; and in the git processes, which inherit the block."""
    r, fresh, ledger = ledgered
    real, seen = fv.git_commit, []

    def term_then_commit(*a):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.2)  # time for any thread to take it
        seen.append(blocked_in_child())
        return real(*a)

    monkeypatch.setattr(fv, "git_commit", term_then_commit)
    other = threading.Event()
    if thread:
        threading.Thread(target=other.wait, daemon=True).start()
    old = signal.signal(signal.SIGTERM, fv._stop)
    try:
        with pytest.raises(fv.Stopped, match="SIGTERM"):
            fv.put_records({r / "ev" / "x.json": '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    finally:
        signal.signal(signal.SIGTERM, old)
        other.set()
    assert {int(s) for s in fv.STOP_SIGNALS} <= seen[0]
    assert not {int(s) for s in fv.STOP_SIGNALS} & {int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, [])}
    last = json.loads(ledger.read_text().splitlines()[-1])
    assert (last["path"], last["commit"]) == ("ev/x.json", git(r, "rev-parse", "HEAD"))
    assert fv.ledger_problems(r, ledger, fresh) == [] and git(r, "show", "HEAD:ev/x.json") == '{"x": 1}'


TERM_CHILD = """import os, signal, sys, threading
from pathlib import Path
root, repo, ledger = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(root / "code"), str(root / "code" / "scripts")]
import fresh_v2 as fv
threading.Thread(target=threading.Event().wait, daemon=True).start()  # a thread that does not block SIGTERM
real = fv.git_commit


def term_then_commit(*a):
    os.kill(os.getpid(), signal.SIGTERM)  # no handler: SIGTERM ends the process, as in fetch, extract, refs, score
    return real(*a)


fv.git_commit = term_then_commit
fv.put_records({repo / "ev" / "x.json": '{"x": 1}\\n'}, "record x", repo=repo, ledger=ledger)
print("not reached", flush=True)
"""


def test_a_sigterm_with_no_handler_ends_the_step_after_its_commit_line(ledgered):
    r, fresh, ledger = ledgered
    child = subprocess.run([sys.executable, "-c", TERM_CHILD, str(fv.ROOT), str(r), str(ledger)],
                           capture_output=True, text=True, timeout=120)
    assert (child.returncode, child.stdout) == (-signal.SIGTERM, "")
    last = json.loads(ledger.read_text().splitlines()[-1])
    assert (last["path"], last["commit"]) == ("ev/x.json", git(r, "rev-parse", "HEAD"))
    assert fv.ledger_problems(r, ledger, fresh) + fv.uncommitted_problems(r, ledger, rel="ev") == []


@pytest.mark.parametrize("which", [1, 2])
def test_a_sigterm_while_a_device_record_is_written(rig, repo, tmp_path, monkeypatch, which):
    """Review 7, item 3. (1) During the start record's commit: the record is committed, then the signal ends the
    attempt as `signal`, before any e2e process. (2) During the end record's commit: it waits until the record is
    committed and the folder renamed; the attempt keeps its class."""
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    kw = {**rig.kw, "runs": r / "ev" / "device_runs", "put": put}
    runs, dev = kw["runs"], kw["device_root"]
    real, calls = fv.git_commit, []

    def commit(*a):
        calls.append(1)
        if len(calls) == which:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(*a)

    monkeypatch.setattr(fv, "git_commit", commit)
    old = signal.signal(signal.SIGTERM, fv._stop)
    try:
        if which == 1:
            rec = fv.device_attempt("fast_fix", None, {}, **kw)
        else:
            with pytest.raises(SystemExit, match=r"stopped by Stopped\('SIGTERM'\) after its end record was written: "
                                                 r"the attempt ended complete \(complete\)"):
                fv.device_attempt("fast_fix", None, {}, **kw)
    finally:
        signal.signal(signal.SIGTERM, old)
    (x,) = fv.tag_state(runs, "fast_fix")["attempts"]
    if which == 1:
        assert (rec["status"], rec["end_class"], rec["retry_eligible"]) == ("failed", "signal", False)
        assert x["end"] == rec and "rc_seen" not in rec and "SIGTERM" in rec["reason"]
        assert names(dev / rec["folder"]) == ["run.json"]  # no seen.log: no e2e process started
    else:
        assert (x["end"]["status"], x["end"]["end_class"]) == ("complete", "complete") and names(dev) == ["fast_fix"]
    assert len(calls) == 2 and fv.ledger_problems(r, ledger, ledger.parent) == []
    assert git(r, "status", "--porcelain", "--", "ev") == ""


def test_record_commits_run_no_hook_and_no_attribute_filter(repo, tmp_path):
    """Review 7, note N5: hooks (the repo's own, or a hooks path in the configuration) and an attributes file with a
    clean filter can neither stop a record's commit nor change its bytes."""
    r, _, _ = repo
    marker, hooks = tmp_path / "hook-ran", tmp_path / "hooks"
    hooks.mkdir()
    for d in (r / ".git" / "hooks", hooks):
        d.mkdir(exist_ok=True)
        for name in ("pre-commit", "commit-msg", "post-commit"):
            (d / name).write_text(f"#!/bin/sh\necho {name} >> '{marker}'\nexit 1\n")
            (d / name).chmod(0o755)
    (tmp_path / "attributes").write_text("*.json filter=rewrite\n")
    git(r, "config", "core.attributesFile", str(tmp_path / "attributes"))
    git(r, "config", "filter.rewrite.clean", "sed s/1/2/")
    ledger = tmp_path / "ledger.jsonl"
    ledger.touch()
    fv.put_records({r / "ev" / "a.json": '{"a": 1}\n'}, "record a", repo=r, ledger=ledger)
    git(r, "config", "core.hooksPath", str(hooks))
    fv.put_records({r / "ev" / "b.json": '{"b": 1}\n'}, "record b", repo=r, ledger=ledger)
    assert not marker.exists() and git(r, "log", "-2", "--format=%s") == "record b\nrecord a"
    assert (git(r, "show", "HEAD:ev/b.json"), git(r, "show", "HEAD~1:ev/a.json")) == ('{"b": 1}', '{"a": 1}')
    assert fv.ledger_problems(r, ledger, tmp_path) == []
    (r / "ev" / "c.json").write_text('{"c": 1}\n')  # the control: a plain commit runs both
    git(r, "add", "ev/c.json")
    assert git(r, "show", ":ev/c.json") == '{"c": 2}'
    plain = subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit",
                            "-qm", "c"], capture_output=True, text=True)
    assert plain.returncode != 0 and marker.read_text() == "pre-commit\n", plain.stderr


class FakeFrame:
    """What cmd_extract reads from a parquet frame, for one row."""
    iloc = [{"observation.state.joint_position": [0.0] * 7, "observation.state.gripper_position": 0.0}]

    def __getitem__(self, k):
        return self

    def __eq__(self, other):
        return self


@pytest.mark.parametrize("stop", ["commit_fails", "killed_after_commit"])
def test_extract_finishes_a_stopped_rename_through_the_real_cmd_extract(rig, repo, tmp_path, monkeypatch, stop):
    """Review 7, item 1: the extract try that made the samples has its records written, but its commit fails
    (then `recover` commits them), or the tool dies after its commit. The next `extract` finishes the rename from
    the committed record and stops as done; the samples are then the ones the manifest names."""
    import numpy as np

    r, ledger, fail, _ = device_repo(repo, tmp_path, monkeypatch)
    F, items, real = tmp_path / "F", fv.fresh_items(json.loads(fv.SELECTION.read_text())), fv.put_records
    F.mkdir()

    def put(records, msg):
        return real(records, msg, repo=r, ledger=ledger)

    def killed(records, msg):
        put(records, msg)
        if any(p.name == "sample_manifest.json" for p in records):
            raise KeyboardInterrupt("killed after the commit, before the rename")

    for name, value in (("ROOT", r), ("LEDGER", ledger), ("SAMPLES", F / "samples"), ("DROID_DIR", F / "droid"),
                        ("STEP_RUNS", r / "ev" / "step_runs"), ("SAMPLE_MANIFEST", r / "ev" / "sample_manifest.json"),
                        ("put_records", put if stop == "commit_fails" else killed),
                        ("freeze_commit", lambda *a, **k: "FREEZE"), ("task_of", lambda e: e["cap"]),
                        ("caption_sha256", lambda t: t),
                        ("read_meta", lambda p: [{"episode_index": i["episode"], "cap": i["caption_sha256"]}
                                                 for _, i in items])):
        monkeypatch.setattr(fv, name, value)
    for name in ("fresh_problems", "evidence_problems", "hub_problems", "source_problems", "disk_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    droid = types.ModuleType("prepare_droid")
    droid.CAMERAS, droid.frame_at = {"wrist": "observation.images.wrist_left"}, lambda p, f: np.zeros((2, 2, 3), "uint8")
    pandas = types.ModuleType("pandas")
    pandas.read_parquet = lambda p: FakeFrame()
    monkeypatch.setitem(sys.modules, "prepare_droid", droid)
    monkeypatch.setitem(sys.modules, "pandas", pandas)
    args = SimpleNamespace(meta=tmp_path / "meta", anchor="a" * 40)
    if stop == "commit_fails":
        fail["n"] = 1  # the complete try's commit
    with pytest.raises(subprocess.CalledProcessError if stop == "commit_fails" else KeyboardInterrupt):
        fv.cmd_extract(args)
    (rec,) = fv.step_records(r / "ev" / "step_runs", "extract")
    assert (rec["status"], rec["folder"], rec["samples"]) == ("complete", "samples", 16)
    assert names(F) == ["samples.partial"]
    if stop == "commit_fails":
        assert any("run `fresh_v2.py recover`" in x for x in fv.ledger_problems(r, ledger, ledger.parent))
        assert fv.recover_pending(r, ledger) == ["ev/sample_manifest.json", f"ev/step_runs/extract-{rec['stamp']}.json"]
    assert fv.ledger_problems(r, ledger, ledger.parent) == []
    with pytest.raises(SystemExit, match="extract: done already"):  # round 6 refused on the manifest, and stayed
        fv.cmd_extract(args)
    assert names(F) == ["samples"] and fv.sample_problems(F / "samples") == []
    assert len(list((F / "samples").glob("*_wrist.png"))) == 16


def test_device_refuses_a_cut_end_record_before_it_reads_a_record(rig, repo, tmp_path, monkeypatch):
    """Review 7, note N3: an end record cut short by a kill during its write (its pending line, half its bytes):
    `device` refuses on the guards, `recover` refuses, and a reader of the records refuses rather than crash."""
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    runs, dev = r / "ev" / "device_runs", tmp_path / "device"
    put({runs / "fast_fix.started-1.json": json.dumps({"stamp": "1", "attempt": 1})}, "start")
    text = json.dumps({"stamp": "1", "status": "failed", "end_class": "exit", "folder": "fast_fix.failed-1"})
    fv.ledger_append(ledger, [{"step": "end", "path": "ev/device_runs/fast_fix.failed-1.json",
                               "sha256": sha(text.encode()), "commit": "pending"}])
    (runs / "fast_fix.failed-1.json").write_text(text[:20])
    with pytest.raises(SystemExit, match="fast_fix.failed-1.json does not parse .JSONDecodeError.: a record cut short"):
        fv.tag_state(runs, "fast_fix")
    with pytest.raises(SystemExit, match="pending ev/device_runs/fast_fix.failed-1.json is in the working tree with "
                                         "another sha256"):
        fv.recover_pending(r, ledger)
    evidence = fv.evidence_problems
    for name, value in (("RUNS", runs), ("DEVICE_ROOT", dev),
                        ("fresh_problems", lambda **k: fv.ledger_problems(r, ledger, ledger.parent) +
                         fv.uncommitted_problems(r, ledger, rel="ev")),
                        ("evidence_problems", lambda: evidence(r, "ev"))):
        monkeypatch.setattr(fv, name, value)
    with pytest.raises(SystemExit) as e:
        fv.cmd_device(SimpleNamespace(tag="fast_fix", note=None, anchor="a" * 40))
    msg = str(e.value)
    assert "(pending: run `fresh_v2.py recover`)" in msg and "a pending record whose bytes are not the ones" in msg
    assert msg.endswith("no attempt started") and not dev.exists()


def test_a_reset_after_the_freeze_is_refused_from_the_reflog(draft, monkeypatch):
    """Review 7, note N7: a reset that drops a record commit is refused from HEAD's reflog, which the ledger cannot
    see after it is replaced by a new, empty $F. Amends before the freeze do not count."""
    r = draft
    (r / "code" / "a.py").write_text("amended\n")
    git(r, "commit", "-qa", "--amend", "-m", "draft 2")
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    assert fv.reflog_problems(r, c) == []
    (r / "ev" / "rec.json").write_text("{}\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "a record")
    rec = git(r, "rev-parse", "HEAD")
    assert fv.reflog_problems(r, c) == []
    git(r, "reset", "-q", "--hard", c)
    want = [f"HEAD was at ['{rec[:7]}'] after the freeze, which are not in its history now: a reset dropped commits "
            f"of this check"]
    assert fv.reflog_problems(r, c) == want
    for name in ("checkout_problems", "freeze_problems", "code_problems", "append_only_problems", "anchor_problems",
                 "ledger_problems", "uncommitted_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "freeze_commit", lambda *a, **k: c)
    assert fv.fresh_problems(r, "a" * 40) == fv.fresh_problems(r, "a" * 40, recovering=True) == want  # every step
    git(r, "merge", "-q", "--ff-only", rec)  # back in HEAD's history
    assert fv.reflog_problems(r, c) == [] and fv.fresh_problems(r, "a" * 40) == []


def test_every_step_that_writes_needs_room_on_both_disks(monkeypatch, tmp_path):
    """Review 7, item 2: fetch, extract, refs, device, close and score refuse unless the data disk and the repo's
    disk have MIN_FREE free; a disk is checked once."""
    assert fv.disk_problems((tmp_path, tmp_path / "not" / "yet"), need=1) == []
    out = fv.disk_problems((tmp_path, tmp_path / "x"), need=2**62)
    assert len(out) == 1 and out[0].endswith("GiB needed")

    def never(*a, **k):
        raise AssertionError("ran past the guards")

    for name in ("fresh_problems", "evidence_problems", "hub_problems", "source_problems", "sample_problems",
                 "reference_problems", "env_problems", "seen_file_problems", "attempt_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "disk_problems", lambda *a, **k: ["FULL"])
    for name in ("fetch_all", "put_records", "take_lock", "device_attempt", "step_attempt", "open_fresh", "close_open"):
        monkeypatch.setattr(fv, name, never)
    monkeypatch.setattr(fv, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(fv, "REF_RUNS", tmp_path / "reference_runs")
    monkeypatch.setattr(fv, "SAMPLE_MANIFEST", tmp_path / "sample_manifest.json")
    args = SimpleNamespace(meta=tmp_path / "meta", role="fp32", tag="fast_fix", note=None, anchor="a" * 40)
    for cmd in (fv.cmd_fetch, fv.cmd_extract, fv.cmd_refs, fv.cmd_device, fv.cmd_close, fv.cmd_score):
        with pytest.raises(SystemExit) as e:
            cmd(args)
        assert "FULL" in str(e.value), cmd.__name__


# ------------------------------------------------------------------------------------------------ review 8
SLOW_CHILD = """import subprocess, sys
from pathlib import Path
root, repo, ledger, hooks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
sys.path[:0] = [str(root / "code"), str(root / "code" / "scripts")]
import fresh_v2 as fv


def slow_commit(repo, rel, message):  # the real add and commit, slowed by a hook so that the kill lands inside it
    subprocess.run(["git", "-C", str(repo), "add", "--", *rel], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", f"core.hooksPath={hooks}", "-c", "user.name=1c99", "-c",
                    "user.email=1c99@users.noreply.github.com", "commit", "-q", "-m", message, "--", *rel], check=True)


fv.git_commit = slow_commit
fv.put_records({repo / "ev" / "results.json": '{"H": "FAIL"}\\n'}, "fresh check: score", repo=repo, ledger=ledger)
"""


def test_a_stale_index_lock_behind_a_complete_results_json_stops_the_check(ledgered, tmp_path, monkeypatch):
    """Review 8, D1: a kill of the tool and its git (a power loss) during results.json's commit leaves the record
    complete, with its pending line, and a stale .git/index.lock. It is never removed by hand, so no commit can
    succeed: `recover` refuses and commits nothing, every step refuses, and the check stops at `score` with no H.
    Only this test's own child process group is killed."""
    r, fresh, ledger = ledgered
    hooks = tmp_path / "slow-hooks"
    hooks.mkdir()
    (hooks / "pre-commit").write_text("#!/bin/sh\nsleep 30\n")
    (hooks / "pre-commit").chmod(0o755)
    before, res, lock = git(r, "rev-parse", "HEAD"), r / "ev" / "results.json", r / ".git" / "index.lock"
    child = subprocess.Popen([sys.executable, "-c", SLOW_CHILD, str(fv.ROOT), str(r), str(ledger), str(hooks)],
                             start_new_session=True)
    try:
        for _ in range(600):
            if lock.exists() and res.is_file():
                break
            time.sleep(0.05)
        time.sleep(0.5)
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=60)
    last = json.loads(ledger.read_text().splitlines()[-1])
    assert (last["path"], last["commit"], last["sha256"]) == ("ev/results.json", "pending", sha(res.read_bytes()))
    assert lock.exists() and git(r, "rev-parse", "HEAD") == before
    stale = f"{fv.tilde(lock)} exists: an index lock"
    assert fv.git_state_problems(r)[0].startswith(stale)
    with pytest.raises(SystemExit) as e:
        fv.recover_pending(r, ledger)
    assert str(e.value).startswith(stale) and str(e.value).endswith("nothing recovered")
    assert lock.exists() and git(r, "rev-parse", "HEAD") == before and res.read_text() == '{"H": "FAIL"}\n'
    for name in ("checkout_problems", "freeze_problems", "code_problems", "ledger_problems", "uncommitted_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "freeze_commit", lambda *a, **k: None)
    for recovering in (False, True):  # every step, `recover` and `score` included
        assert [p for p in fv.fresh_problems(r, "a" * 40, recovering=recovering) if p.startswith(stale)]


FAKE_GIT = """#!/bin/sh
case " $* " in
  *" {sub} "*) {lock}exec sleep 30 ;;
esac
exec {git} "$@"
"""


@pytest.mark.parametrize("sub", ["add", "commit"])
def test_a_stuck_git_under_the_hold_is_ended_by_its_timeout(ledgered, tmp_path, monkeypatch, sub):
    """Review 8, item 2: git runs with the stop signals blocked, so only SIGKILL could end a stuck one; each git
    process of a record commit gets GIT_TIMEOUT. At the limit it is killed and TimeoutExpired is raised, an error
    of step 3: the record stays with its pending line, the hold is lifted. A stuck add (no lock left here) is
    recovered; a commit killed with the index lock taken leaves the stale lock, which stops the check."""
    r, fresh, ledger = ledgered
    bindir = tmp_path / "bin"
    bindir.mkdir()
    lock = r / ".git" / "index.lock"
    take = f": > '{lock}'; " if sub == "commit" else ""
    (bindir / "git").write_text(FAKE_GIT.format(sub=sub, lock=take, git=shutil.which("git")))
    (bindir / "git").chmod(0o755)
    x, before = r / "ev" / "x.json", git(r, "rev-parse", "HEAD")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(fv, "GIT_TIMEOUT", 1)
    t = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    assert time.monotonic() - t < 20
    assert not {int(s) for s in fv.STOP_SIGNALS} & {int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, [])}
    monkeypatch.setenv("PATH", os.environ["PATH"].split(os.pathsep, 1)[1])
    last = json.loads(ledger.read_text().splitlines()[-1])
    assert (last["path"], last["commit"]) == ("ev/x.json", "pending") and x.read_text() == '{"x": 1}\n'
    assert git(r, "rev-parse", "HEAD") == before
    if sub == "add":
        assert not lock.exists() and fv.recover_pending(r, ledger) == ["ev/x.json"]
        assert fv.ledger_problems(r, ledger, fresh) == [] and git(r, "show", "HEAD:ev/x.json") == '{"x": 1}'
    else:
        with pytest.raises(SystemExit, match="exists: an index lock"):
            fv.recover_pending(r, ledger)
        assert lock.exists() and git(r, "rev-parse", "HEAD") == before


def test_record_commits_refuse_an_attributes_file_in_the_git_folder(ledgered):
    """Review 8, note N5: core.attributesFile=/dev/null does not switch off $GIT_DIR/info/attributes. While it holds
    anything, no record is written or committed (a filter it names could change the bytes) and every step refuses;
    an empty one is no problem."""
    r, fresh, ledger = ledgered
    attrs = r / ".git" / "info" / "attributes"
    attrs.parent.mkdir(exist_ok=True)
    attrs.write_text("*.json filter=rewrite\n")
    git(r, "config", "filter.rewrite.clean", "sed s/1/2/")
    x, before, text = r / "ev" / "x.json", git(r, "rev-parse", "HEAD"), ledger.read_text()
    want = "attributes in the git folder is not empty: no record is committed while an attributes file can change"
    assert fv.git_state_problems(r)[0].startswith(want)
    with pytest.raises(SystemExit, match=want):
        fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    assert not x.exists() and ledger.read_text() == text and git(r, "rev-parse", "HEAD") == before
    with pytest.raises(SystemExit, match=want):  # git_commit itself refuses too (recover, the device steps)
        fv.git_commit(r, ["ev/a.json"], "never")
    attrs.write_text("")
    assert fv.git_state_problems(r) == []
    fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    assert git(r, "show", "HEAD:ev/x.json") == '{"x": 1}' and fv.ledger_problems(r, ledger, fresh) == []


def test_the_reflog_guard_fails_closed(draft, tmp_path):
    """Review 8, item 5: the reflog must be readable, kept, and hold the freeze commit itself; an expired reflog or a
    checkout cloned at a later commit is refused. The legitimate flows pass: a clone at the freeze, a clone from
    before it moved forward to it, record commits, a branch switch."""
    r = draft
    early = tmp_path / "early"
    subprocess.run(["git", "clone", "-q", str(r), str(early)], check=True)  # cloned before the freeze
    freeze(r)
    git(r, "commit", "-qam", "freeze")
    c = git(r, "rev-parse", "HEAD")
    at = tmp_path / "at"
    subprocess.run(["git", "clone", "-q", str(r), str(at)], check=True)  # cloned at the freeze
    git(early, "pull", "-q", "--ff-only")  # moved forward to it
    for k in (early, at):
        assert fv.reflog_problems(k, c) == []
        (k / "ev" / "rec.json").write_text("{}\n")
        git(k, "add", "-A")
        git(k, "commit", "-qm", "a record")
        git(k, "checkout", "-q", "-b", "other")
        git(k, "checkout", "-q", "-")
        assert fv.reflog_problems(k, c) == [], k.name
    late = tmp_path / "late"
    subprocess.run(["git", "clone", "-q", str(at), str(late)], check=True)  # cloned after a record commit
    want = f"the freeze commit {c[:7]} is not in HEAD's reflog"
    assert fv.reflog_problems(late, c)[0].startswith(want)
    git(at, "reflog", "expire", "--expire=now", "--all")  # an expired reflog
    assert fv.reflog_problems(at, c)[0].startswith(want)
    git(early, "config", "core.logAllRefUpdates", "false")
    assert fv.reflog_problems(early, c) == ["core.logAllRefUpdates is false, not the default: the reflog cannot "
                                            "be relied on to show a reset"]
    (tmp_path / "plain").mkdir()
    assert fv.reflog_problems(tmp_path / "plain", c)[0].startswith("HEAD's reflog cannot be read (git log -g: rc ")


def test_held_signals_put_every_handler_back_and_deliver_each_signal_once(monkeypatch):
    """Review 8, item 2 and note N1: repeats of one signal coalesce, each signal is delivered once, after the hold;
    the handlers come back while the signals are still blocked, all of them also when a signal handled meanwhile
    raises, and the mask is lifted after them."""
    got = []
    old = {s: signal.signal(s, lambda n, f: got.append(n)) for s in fv.STOP_SIGNALS}
    try:
        with fv.held_signals():
            for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGHUP, signal.SIGTERM):
                os.kill(os.getpid(), s)
            time.sleep(0.1)
            assert got == []
        time.sleep(0.1)
        assert sorted(got) == sorted([signal.SIGHUP, signal.SIGTERM]), got
        mine = {s: signal.getsignal(s) for s in fv.STOP_SIGNALS}
        real, calls = signal.signal, []

        def flaky(s, h):  # the first handler put back raises, as a Stopped from a signal handled there would
            out = real(s, h)
            calls.append(s)
            if len(calls) == len(fv.STOP_SIGNALS) + 1:
                raise fv.Stopped("SIGHUP")
            return out

        monkeypatch.setattr(fv.signal, "signal", flaky)
        with pytest.raises(fv.Stopped):
            with fv.held_signals():
                pass
        monkeypatch.setattr(fv.signal, "signal", real)
        assert {s: signal.getsignal(s) for s in fv.STOP_SIGNALS} == mine
        assert not {int(s) for s in fv.STOP_SIGNALS} & {int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, [])}
    finally:
        for s, h in old.items():
            signal.signal(s, h)


@pytest.mark.parametrize("flag", [None, "FIFTEEN"])
def test_messages_never_claim_a_record_that_was_taken_back(rig, repo, tmp_path, monkeypatch, flag):
    """Review 8, item 1: a SIGTERM held during an end record whose write fails and is taken back does not claim an
    end record: the attempt is open, for `close`, which ends it complete if its outputs are, else `interrupted`,
    which admits no retry (for `fast_fix`, FAIL rows for a missing device value)."""
    if flag:
        mode(rig, flag)
    r, ledger, fail, put = device_repo(repo, tmp_path, monkeypatch)
    kw = {**rig.kw, "runs": r / "ev" / "device_runs", "put": put}
    runs, real, calls = kw["runs"], fv.create_record, []

    def create(p, data, made):
        calls.append(p.name)
        if len(calls) == 2:  # the end record
            os.kill(os.getpid(), signal.SIGTERM)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(p, data, made)

    monkeypatch.setattr(fv, "create_record", create)
    old = signal.signal(signal.SIGTERM, fv._stop)
    try:
        with pytest.raises(SystemExit) as e:
            fv.device_attempt("fast_fix", None, {}, **kw)
    finally:
        signal.signal(signal.SIGTERM, old)
    assert "its end record was not written (its write failed and was taken back): the attempt is open" in str(e.value)
    (x,) = fv.tag_state(runs, "fast_fix")["attempts"]
    assert x["end"] is None and fv.ledger_problems(r, ledger, ledger.parent) == []
    with pytest.raises(SystemExit, match="has no end record: run `fresh_v2.py close` first"):
        fv.device_attempt("fast_fix", None, {}, **kw)  # open: only `close` ends it
    monkeypatch.setattr(fv, "create_record", real)
    end = "interrupted" if flag else "complete"
    assert fv.close_open(runs, kw["device_root"], put, kw["names"], actions_sha=kw["actions_sha"], check=kw["check"],
                         seen=dict.fromkeys(fv.TAGS, kw["seen_expected"])) == [f"fast_fix attempt 1: {end} ({end})"]
    (x,) = fv.tag_state(runs, "fast_fix")["attempts"]
    assert (x["end"]["status"], x["end"]["retry_eligible"]) == (end, False)
    assert "its end record's write failed and was taken back" in x["end"]["reason"]
    assert fv.ledger_problems(r, ledger, ledger.parent) == [] and git(r, "status", "--porcelain", "--", "ev") == ""


# ------------------------------------------------------------------------------------------------ review 9
def score_case(tmp_path, monkeypatch, complete=("fast_base", "accurate_base", "accurate_fix"), ff="exit", kept=3,
               open_tag=None):
    """A check on record for the real `score`: references and manifests on synthetic outputs; the `complete` tags
    complete on record; fast_fix attempt 1 ended `ff` after a matching seen chunk, keeping `kept` outputs of
    fresh_a (the third far off), or complete if `ff` is "complete"; `open_tag` has a start record only. The guards
    that need the test PC give nothing, but fresh_problems keeps its stopped_rows.json check."""
    from tt_cosmos3_policy._vendor.tt_med_common import refmanifest as rm

    items = [(s, i["name"]) for s, i in fv.fresh_items(json.loads(fv.SELECTION.read_text()))]
    root, S, R, D, runs = (tmp_path / n for n in ("root", "samples", "refs", "device", "device_runs"))
    S.mkdir(parents=True)
    runs.mkdir()
    (S / "index.json").write_text(json.dumps({n: s for s, n in items}))
    sm, rmf = tmp_path / "sample_manifest.json", tmp_path / "reference_manifest.v2.json"
    sm.write_text("{}\n")
    entries = []
    for role, noise in (("fp32", 0.0), ("bf16", 1e-3)):
        (R / role).mkdir(parents=True)
        for k, (s, n) in enumerate(items):
            o = synth(noise, k)
            torch.save({**o, "split": s}, R / role / f"{n}.pt")
            entries.append(rm.entry(R, R / role / f"{n}.pt", role=role, sample=n, split=s, tensor=o["actions"]))
    host = json.loads((fv.EVIDENCE.parent / "reference_manifest.v2.json").read_text())["host"]  # the record's
    rmf.write_text(json.dumps(rm.build("cosmos3-edge-policy-p150", "x", entries, host=host)))
    for name in ("evidence_problems", "sample_problems", "reference_problems", "disk_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "fresh_problems", lambda *a, **k: fv.stopped_problems(root))
    log, fds, take = [], [], fv.take_lock
    for name, value in (("SAMPLE_MANIFEST", sm), ("REF_MANIFEST", rmf), ("SAMPLES", S), ("REFS", R), ("RUNS", runs),
                        ("DEVICE_ROOT", D), ("RESULTS", tmp_path / "results.json"),
                        ("STOPPED", root / fv.STOPPED_REL), ("LOCK", tmp_path / "p150.lock"),
                        ("freeze_commit", lambda *a, **k: "FREEZE"), ("freeze_parent", lambda *a, **k: "PARENT"),
                        ("put_records", writer(log)), ("take_lock", lambda *a, **k: fds.append(take(*a, **k)) or fds[-1])):
        monkeypatch.setattr(fv, name, value)
    tree = {"fix": fv.code_tree(fv.ROOT), "base": fv.code_tree(fv.ROOT, fv.BASE)}
    base = {"freeze_commit": "FREEZE", "ref_manifest_sha256": fv.sha256_file(rmf), "sample_manifest_sha256":
            fv.sha256_file(sm), "tool_code_tree": tree["fix"]}
    for tag in (*complete, *(("fast_fix",) if ff == "complete" else ())):
        profile, side = fv.TAGS[tag]
        e = D / tag / profile / "eager"
        e.mkdir(parents=True)
        for k, (_, n) in enumerate(items):
            torch.save(synth({"fast_base": 5e-3, "fast_fix": 2e-4}.get(tag, 1e-4), k), e / f"{n}.pt")
        rec = {**base, "tag": tag, "profile": profile, "side": side, "status": "complete", "end_class": "complete",
               "stamp": tag, "attempt": 1, "folder": tag, "clone_code_tree": tree[side],
               "seen_actions_tensor_sha256": fv.SEEN_ACTIONS[tag],
               "outputs": {q.name: fv.sha256_file(q) for q in sorted(e.glob("*.pt"))}}
        record(runs, f"{tag}.started-{tag}.json", stamp=tag, attempt=1)
        for q in (runs / f"{tag}.json", D / tag / "run.json"):
            q.write_text(json.dumps(rec))
    if ff != "complete":
        e = D / "fast_fix.failed-1" / "fast" / "eager"
        e.mkdir(parents=True)
        for k, (_, n) in enumerate(items[:kept]):
            torch.save({**synth(2e-4, k, bad=1.0 if k == 2 else 0.0), "sample": n, "profile": "fast", "mode": "eager",
                        "control": None}, e / f"{n}.pt")
        attempt(runs, "fast_fix", 1, "1", ff, folder="fast_fix.failed-1", seen_actions_tensor_sha256=fv.SEEN_ACTIONS[
            "fast_fix"], outputs={q.name: fv.sha256_file(q) for q in sorted(e.glob("*.pt"))})
    if open_tag:
        record(runs, f"{open_tag}.started-open.json", stamp="open", attempt=1)

    def score(stopped=False):
        try:
            fv.cmd_score(SimpleNamespace(anchor="a" * 40, stopped=stopped))
        except SystemExit as e:
            return str(e)
        finally:
            while fds:
                os.close(fds.pop())

    return SimpleNamespace(score=score, log=log, results=tmp_path / "results.json", stopped=root / fv.STOPPED_REL)


@pytest.mark.parametrize("ff", ["exit", "timeout"])
def test_score_stopped_publishes_the_rows_of_a_stopped_check(tmp_path, monkeypatch, capsys, ff):
    """Review 9, finding 1 (its r9_stop_rows case): fast_fix ended `exit` (no retry) after a matching seen chunk,
    with kept outputs, and accurate_base never ran. `score` refuses; `score --stopped` writes stopped_rows.json with
    fast_fix's missing-value FAIL rows and its kept-output FAIL rows, accurate_base `not run`, no H, and prints no
    PASS. With `timeout` (a retry left, not run) fast_fix has no rows but its kept ones. Then nothing runs again."""
    c = score_case(tmp_path, monkeypatch, complete=("fast_base", "accurate_fix"), ff=ff)
    left = "accurate_base: 0 of 2 attempts used and 2 left: run it before scoring"
    assert left in c.score()
    capsys.readouterr()
    assert c.score(stopped=True) is None and c.log == ["fresh check: stopped, incomplete, no H"]
    out = capsys.readouterr().out
    assert "PASS" not in out and out.startswith("stopped, incomplete: no H is claimed")
    doc = json.loads(c.stopped.read_text())
    assert (doc["status"], doc["H"]) == ("stopped, incomplete", None) and "verdict" not in doc
    assert "tag_verdicts" not in doc and not c.results.exists() and any(left in x for x in doc["stop_reasons"])
    assert doc["tags"]["accurate_base"] == "not run" and "accurate_base" not in doc["rows"]
    assert {doc["tags"][t] for t in ("fast_base", "accurate_fix")} == {"scored: its complete run"}
    assert {len(doc["rows"][t]) for t in ("fast_base", "accurate_fix")} == {26}
    if ff == "exit":
        assert doc["tags"]["fast_fix"] == "scored: no complete run and no attempt left, no device value"
        rows = doc["rows"]["fast_fix"]
        assert len(rows) == 26 and {r["verdict"] for r in rows} == {F}
        assert {r["reason"] for r in rows} == {fv.MISSING.format(tag="fast_fix")}
    else:
        assert doc["tags"]["fast_fix"] == "not scored: retry left" and "fast_fix" not in doc["rows"]
    (k,) = doc["kept"]
    assert len(k["used"]["fresh_a"]) == 3 and k["used"]["fresh_b"] == [] and len(k["rows"]) == 13
    assert doc["kept_fail_rows"] and "fast_fix kept outputs: FAIL" in out
    assert [a["end_class"] for a in doc["attempts"]["fast_fix"]] == [ff] and doc["attempts"]["accurate_base"] == []
    for stopped in (True, False):  # once: neither a second --stopped nor score runs after it
        assert c.score(stopped=stopped).startswith("stopped_rows.json exists: the check is stopped, incomplete")
    assert c.log == ["fresh check: stopped, incomplete, no H"] and not c.results.exists()


def test_score_stopped_rows_are_the_rows_score_computes(tmp_path, monkeypatch):
    """Review 9: the rows of `score --stopped` are `score`'s, value for value: the same check with accurate_base
    complete is scored by plain `score`, and every row, kept row and per-sample metric of the other tags agrees."""
    c = score_case(tmp_path / "stopped", monkeypatch, complete=("fast_base", "accurate_fix"))
    assert c.score(stopped=True) is None
    stopped = json.loads(c.stopped.read_text())
    c = score_case(tmp_path / "scored", monkeypatch)
    assert c.score() is None and c.log == ["fresh check: results, H FAIL"]
    full = json.loads(c.results.read_text())
    for t in ("fast_fix", "fast_base", "accurate_fix"):
        assert stopped["rows"][t] == full["rows"][t], t
    for t in ("fast_base", "accurate_fix", "ref_bf16"):
        assert stopped["per_sample"][t] == full["per_sample"][t], t
    assert stopped["kept"] == full["kept"] and stopped["kept_fail_rows"] == full["kept_fail_rows"] != []
    assert stopped["attempts"]["fast_fix"] == full["attempts"]["fast_fix"]


def test_score_stopped_refuses_where_score_would_run_or_an_attempt_is_open(tmp_path, monkeypatch):
    """Review 9: `--stopped` is only for a stop. Where `score` would run it refuses and points to `score`; while an
    attempt is open it refuses as `score` does (`close` first). Neither writes anything."""
    c = score_case(tmp_path / "all", monkeypatch)
    msg = c.score(stopped=True)
    assert msg.startswith("nothing stops `score`: run `fresh_v2.py score") and c.log == []
    assert not c.stopped.exists() and not c.results.exists()
    c = score_case(tmp_path / "open", monkeypatch, complete=("fast_base", "accurate_fix"), open_tag="accurate_base")
    assert c.score(stopped=True) == ("accurate_base: an attempt has no end record; run `fresh_v2.py close` first "
                                     "(prereg section 8)")
    assert c.log == [] and not c.stopped.exists()


def test_score_stopped_scores_no_output_that_differs_from_its_record(tmp_path, monkeypatch):
    """Review 9: outputs that differ from their records stop `score`; `--stopped` then scores the rest and lists the
    complete run whose outputs differ as `not scored`, with no rows, and scores no kept output that differs from
    its end record. The differences are its recorded reasons."""
    c = score_case(tmp_path, monkeypatch)
    (q,) = [x for x in sorted((tmp_path / "device" / "fast_base" / "fast" / "eager").glob("*.pt"))][:1]
    q.write_bytes(q.read_bytes() + b"x")
    (k,) = sorted((tmp_path / "device" / "fast_fix.failed-1" / "fast" / "eager").glob("*.pt"))[:1]
    k.write_bytes(k.read_bytes() + b"x")
    want = {"fast_base: outputs differ from run.json",
            "fast_fix: the kept outputs in fast_fix.failed-1 differ from its end record"}
    assert set(c.score().splitlines()) == want
    assert c.score(stopped=True) is None
    doc = json.loads(c.stopped.read_text())
    assert set(doc["stop_reasons"]) == want and doc["kept"] == [] and doc["kept_fail_rows"] == []
    assert doc["tags"]["fast_base"] == "not scored: its outputs differ from its record" and "fast_base" not in doc["rows"]
    assert sorted(doc["rows"]) == ["accurate_base", "accurate_fix", "fast_fix"]
    assert {r["verdict"] for r in doc["rows"]["fast_fix"]} == {F}


def fresh_pairs():
    return [(sp, i["name"]) for sp, i in fv.fresh_items(json.loads(fv.SELECTION.read_text()))]


def far_off_complete_fast_fix(tmp_path):
    """fast_fix's complete run of score_case with its first output far off, its records made to match."""
    D, runs = tmp_path / "device", tmp_path / "device_runs"
    e = D / "fast_fix" / "fast" / "eager"
    torch.save(synth(2e-4, 0, bad=1.0), e / f"{fresh_pairs()[0][1]}.pt")
    rec = json.loads((runs / "fast_fix.json").read_text())
    rec["outputs"] = {q.name: fv.sha256_file(q) for q in sorted(e.glob("*.pt"))}
    for q in (runs / "fast_fix.json", D / "fast_fix" / "run.json"):
        q.write_text(json.dumps(rec))


def kill_before_rename(tmp_path, folder):
    """A kill between an end record's commit and its folder's rename: the folder is still `<tag>.partial`, with the
    record's copy `run.json`, which finish_attempt writes first."""
    D = tmp_path / "device"
    (D / folder).rename(D / "fast_fix.partial")
    (D / "fast_fix.partial" / "run.json").write_bytes((tmp_path / "device_runs" / f"{folder}.json").read_bytes())


def close_then(c, monkeypatch):
    """`close` (one process here: no card lock), then plain `score`."""
    take = fv.take_lock
    monkeypatch.setattr(fv, "take_lock", lambda *a, **k: None)
    fv.cmd_close(SimpleNamespace(anchor="a" * 40))
    monkeypatch.setattr(fv, "take_lock", take)
    assert c.score() is None
    return json.loads(c.results.read_text())


def refuses_for_close(c):
    for stopped in (False, True):
        assert c.score(stopped=stopped) == ("fast_fix.partial belongs to an ended attempt whose rename was not done: "
                                            "run `fresh_v2.py close` first (prereg section 4.2)")
    assert not c.stopped.exists() and not c.results.exists() and c.log == []


def test_score_and_score_stopped_refuse_while_close_owes_a_complete_runs_rename(tmp_path, monkeypatch):
    """Review 10, item 1 (A1): a kill after fast_fix's complete end record is committed, before its rename. Both
    modes refuse and point to `close`; after `close`, plain score gives H FAIL with fast_fix's FAIL rows."""
    c = score_case(tmp_path, monkeypatch, ff="complete")
    far_off_complete_fast_fix(tmp_path)
    kill_before_rename(tmp_path, "fast_fix")
    refuses_for_close(c)
    doc = close_then(c, monkeypatch)
    assert doc["verdict"]["H"] == F and F in {r["verdict"] for r in doc["rows"]["fast_fix"]}


def test_score_and_score_stopped_refuse_while_close_owes_a_kept_attempts_rename(tmp_path, monkeypatch):
    """Review 10, item 1 (A2): fast_fix used up (attempt 1 ended `exit`, kept outputs, one far off); a kill before
    its folder's rename. Both modes refuse; after `close` the kept FAIL rows are on record."""
    c = score_case(tmp_path, monkeypatch, ff="exit")
    kill_before_rename(tmp_path, "fast_fix.failed-1")
    refuses_for_close(c)
    doc = close_then(c, monkeypatch)
    assert doc["verdict"]["H"] == F and doc["kept_fail_rows"] and [k["folder"] for k in doc["kept"]] == [
        "fast_fix.failed-1"]


def test_an_owed_rename_of_a_second_kept_attempt_keeps_the_first_ones_fail_rows(tmp_path, monkeypatch):
    """Review 10, item 1 (A3): attempt 1 ended `timeout` with kept outputs (one far off), attempt 2 `exit` with good
    kept outputs, and only attempt 2's rename is owed. Both modes refuse; after `close` attempt 1's kept FAIL rows
    are on record, with attempt 2's kept outputs."""
    c = score_case(tmp_path, monkeypatch, ff="timeout")
    runs, e2 = tmp_path / "device_runs", tmp_path / "device" / "fast_fix.failed-2" / "fast" / "eager"
    e2.mkdir(parents=True)
    for k, (_, n) in enumerate(fresh_pairs()[3:5]):
        torch.save({**synth(2e-4, k + 3), "sample": n, "profile": "fast", "mode": "eager", "control": None},
                   e2 / f"{n}.pt")
    attempt(runs, "fast_fix", 2, "2", "exit", folder="fast_fix.failed-2", seen_actions_tensor_sha256=fv.SEEN_ACTIONS[
        "fast_fix"], outputs={q.name: fv.sha256_file(q) for q in sorted(e2.glob("*.pt"))})
    kill_before_rename(tmp_path, "fast_fix.failed-2")
    refuses_for_close(c)
    doc = close_then(c, monkeypatch)
    assert [k["folder"] for k in doc["kept"]] == ["fast_fix.failed-1", "fast_fix.failed-2"]
    assert doc["kept_fail_rows"] and {r["counts"] for r in doc["kept"][0]["rows"]} == {"FAIL", "nothing"}
    assert {r["counts"] for r in doc["kept"][1]["rows"]} == {"nothing"}


def test_an_open_attempts_partial_is_no_owed_rename(tmp_path, monkeypatch):
    """Review 10, item 1: the `<tag>.partial` of an open attempt (no end record) is that attempt's, not a rename
    `close` owes: both modes refuse on the open attempt itself, as before."""
    c = score_case(tmp_path, monkeypatch, complete=("fast_base", "accurate_fix"), open_tag="accurate_base")
    (tmp_path / "device" / "accurate_base.partial").mkdir()
    assert fv.rename_owed("accurate_base", fv.RUNS, fv.DEVICE_ROOT) == []
    for stopped in (False, True):
        assert c.score(stopped=stopped) == ("accurate_base: an attempt has no end record; run `fresh_v2.py close` "
                                            "first (prereg section 8)")
    assert not c.stopped.exists() and c.log == []


def test_a_hand_made_device_folder_never_makes_a_used_up_tag_complete(tmp_path, monkeypatch):
    """Review 10, note N3: fast_fix used up (attempt 1 `exit`), and an empty `$F/device/fast_fix` made by hand.
    Plain score refuses on the folder; `--stopped` makes fast_fix's 26 missing-value FAIL rows from its records,
    and its kept FAIL rows."""
    c = score_case(tmp_path, monkeypatch, ff="exit")
    (tmp_path / "device" / "fast_fix").mkdir()
    why = f"fast_fix: {fv.tilde(tmp_path / 'device' / 'fast_fix')} is not on record: no complete run of fast_fix is " \
          f"(prereg section 4.2)"
    assert c.score() == why
    assert c.score(stopped=True) is None
    doc = json.loads(c.stopped.read_text())
    assert doc["stop_reasons"] == [why]
    assert doc["tags"]["fast_fix"] == "scored: no complete run and no attempt left, no device value"
    rows = doc["rows"]["fast_fix"]
    assert len(rows) == 26 and {r["verdict"] for r in rows} == {F} and doc["kept_fail_rows"]


def test_record_commits_refuse_a_working_tree_attributes_file(ledgered):
    """Review 9, note N1: a `.gitattributes` in the working tree that gives a record's path a filter: no record is
    written or committed, and every step refuses (the record paths are probed); without it all is as before."""
    r, fresh, ledger = ledgered
    attrs = r / ".gitattributes"
    attrs.write_text("*.json filter=rw\n")  # untracked: it still applies
    git(r, "config", "filter.rw.clean", "sed s/1/2/")
    x, before, text = r / "ev" / "x.json", git(r, "rev-parse", "HEAD"), ledger.read_text()
    want = "git gives a record's path attributes ("
    with pytest.raises(SystemExit, match=re.escape(want)):
        fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    assert not x.exists() and ledger.read_text() == text and git(r, "rev-parse", "HEAD") == before
    with pytest.raises(SystemExit, match=re.escape(want)):
        fv.git_commit(r, ["ev/a.json"], "never")
    assert any(p.startswith(want) and "filter: rw" in p for p in fv.git_state_problems(r))
    attrs.unlink()
    assert fv.git_state_problems(r) == []
    fv.put_records({x: '{"x": 1}\n'}, "record x", repo=r, ledger=ledger)
    assert git(r, "show", "HEAD:ev/x.json") == '{"x": 1}' and fv.ledger_problems(r, ledger, fresh) == []


def test_fetch_runs_the_git_state_and_reflog_guards_before_any_download(monkeypatch, tmp_path):
    """Review 9, note N4: a stale lock, an attributes file or a reflog problem on the test PC stops the first
    `fetch` at its guards, before $F exists or any file is fetched: no episode is used."""
    for name in ("checkout_problems", "freeze_problems", "code_problems", "append_only_problems", "anchor_problems",
                 "ledger_problems", "uncommitted_problems", "stopped_problems", "evidence_problems", "hub_problems",
                 "disk_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "freeze_commit", lambda *a, **k: "c" * 40)
    monkeypatch.setattr(fv, "git_state_problems", lambda *a, **k: ["LOCK"])
    monkeypatch.setattr(fv, "reflog_problems", lambda *a, **k: ["REFLOG"])

    def never(*a, **k):
        raise AssertionError("ran past the guards")

    for name in ("open_fresh", "fetch_all", "step_attempt"):
        monkeypatch.setattr(fv, name, never)
    with pytest.raises(SystemExit) as e:
        fv.cmd_fetch(SimpleNamespace(anchor="a" * 40))
    assert str(e.value).splitlines() == ["REFLOG", "LOCK"]


def test_read_only_git_under_a_hold_has_its_timeout_too(repo, tmp_path, monkeypatch):
    """Review 9, note N4: the read-only git processes, which extract's manifest runs under a hold (rev-parse via
    `git`, `show`, `git_path`), end at GIT_TIMEOUT too."""
    r, _, _ = repo
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "git").write_text(f'#!/bin/sh\ncase " $* " in *" rev-parse "*|*" show "*) exec sleep 30 ;; esac\n'
                                f'exec {shutil.which("git")} "$@"\n')
    (bindir / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(fv, "GIT_TIMEOUT", 1)
    t = time.monotonic()
    for call in (lambda: fv.git(r, "rev-parse", "HEAD"), lambda: fv.show(r, "HEAD", "code/a.py"),
                 lambda: fv.git_path(r, "index.lock"), lambda: fv.code_tree(r)):
        with pytest.raises(subprocess.TimeoutExpired):
            call()
    assert time.monotonic() - t < 30


def test_no_step_but_recover_runs_once_stopped_rows_json_exists(monkeypatch, tmp_path):
    """Review 9: fresh_problems, the guards of every step, refuses once stopped_rows.json exists, but not for
    `recover`, which may still have to commit it."""
    for name in ("checkout_problems", "freeze_problems", "code_problems", "git_state_problems", "ledger_problems",
                 "uncommitted_problems"):
        monkeypatch.setattr(fv, name, lambda *a, **k: [])
    monkeypatch.setattr(fv, "freeze_commit", lambda *a, **k: None)
    assert fv.fresh_problems(tmp_path, "a" * 40) == []
    p = tmp_path / fv.STOPPED_REL
    p.parent.mkdir(parents=True)
    p.write_text("{}\n")
    (out,) = fv.fresh_problems(tmp_path, "a" * 40)
    assert out.startswith("stopped_rows.json exists: the check is stopped, incomplete")
    assert fv.fresh_problems(tmp_path, "a" * 40, recovering=True) == []
