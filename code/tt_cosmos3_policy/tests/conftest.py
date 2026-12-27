"""The fresh check's host tests that read this port's development commits (4c469fc, 4ed8674) cannot run in a tree
without that history, such as the public repository. They are skipped there, by name; every other test runs."""

import subprocess
from pathlib import Path

import pytest

DEV_COMMITS = ("4c469fcbd8b5944d27c373f44039f008469d434b", "4ed8674213d146905c54e9a066b77b3fb85ef380")
NEED_DEV_HISTORY = {
    "test_a_hand_made_device_folder_never_makes_a_used_up_tag_complete",
    "test_an_open_attempts_partial_is_no_owed_rename",
    "test_an_output_cut_short_by_a_kill_never_stops_the_score",
    "test_an_owed_rename_of_a_second_kept_attempt_keeps_the_first_ones_fail_rows",
    "test_every_step_that_writes_needs_room_on_both_disks",
    "test_fresh_data_steps_refuse_unless_frozen_and_registered",
    "test_score_and_score_stopped_refuse_while_close_owes_a_complete_runs_rename",
    "test_score_and_score_stopped_refuse_while_close_owes_a_kept_attempts_rename",
    "test_score_refuses_while_an_attempt_is_open_or_the_card_is_busy",
    "test_score_stopped_publishes_the_rows_of_a_stopped_check",
    "test_score_stopped_refuses_where_score_would_run_or_an_attempt_is_open",
    "test_score_stopped_rows_are_the_rows_score_computes",
    "test_score_stopped_scores_no_output_that_differs_from_its_record",
    "test_score_waits_until_every_tag_is_complete_or_used_up",
}


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parents[3]
    if all(subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{c}^{{commit}}"], capture_output=True).returncode
           == 0 for c in DEV_COMMITS):
        return
    skip = pytest.mark.skip(reason="needs the development commits of the fresh check, absent from this repository")
    for item in items:
        if item.path.name == "test_fresh_v2_host.py" and item.originalname in NEED_DEV_HISTORY:
            item.add_marker(skip)
