"""scripts/freeze.py: the checks before the test tracks are touched, and the summary."""
import importlib.util
import json
from pathlib import Path

import pytest

from smk import splits

spec = importlib.util.spec_from_file_location("freeze", Path(__file__).parents[1] / "scripts" / "freeze.py")
freeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freeze)


@pytest.fixture
def ready(tmp_path):
    """Arguments of freeze.problems for a repo that is ready, with empty logs under tmp_path."""
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    folders = [tmp_path / "raw" / "rita" / f"{t}.TimeTrial" for t in splits.tracks("test")]
    return dict(branch="main", dirty=False, head="a" * 40, upstream="a" * 40, model=model, folders=folders,
                again=False, freeze_dir=tmp_path / "freeze", test_log=tmp_path / "log.jsonl",
                closed_loop=tmp_path / "results.jsonl")


def test_ready_repo_passes(ready):
    assert freeze.problems(**ready) == []


@pytest.mark.parametrize("change, expected", [
    (dict(branch="feat/x"), "not main"),
    (dict(dirty=True), "uncommitted"),
    (dict(upstream="b" * 40), "not origin/main"),
    (dict(model=Path("/nowhere/model.pt")), "model not found"),
    (dict(folders=[]), "no human runs"),
])
def test_each_problem_is_reported(ready, change, expected):
    found = freeze.problems(**{**ready, **change})
    assert len(found) >= 1 and any(expected in f for f in found)


def test_a_second_look_at_the_test_tracks_needs_again(ready, tmp_path):
    (tmp_path / "freeze" / "20261214-100000").mkdir(parents=True)
    (tmp_path / "freeze" / "20261214-100000" / "manifest.json").write_text("{}")
    (tmp_path / "log.jsonl").write_text('{"time": "x"}\n')
    test_track = splits.tracks("test")[0]
    (tmp_path / "results.jsonl").write_text(json.dumps({"track": "MarioCircuit1"}) + "\n"
                                            + json.dumps({"track": test_track}) + "\n")
    found = freeze.problems(**ready)
    assert len(found) == 3
    assert freeze.problems(**{**ready, "again": True}) == []


def test_train_rows_in_the_closed_loop_log_are_fine(ready, tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"track": "MarioCircuit1"}) + "\n")
    assert freeze.problems(**ready) == []


def test_summary_averages_tracks_per_seed():
    a, b = splits.tracks("test")
    rows = [dict(condition="oracle", track=a, seed=0, progress_laps=1.0),
            dict(condition="oracle", track=b, seed=0, progress_laps=0.0),
            dict(condition="oracle", track=a, seed=1, progress_laps=1.0),
            dict(condition="oracle", track=b, seed=1, progress_laps=1.0)]
    s = freeze.summarize(rows)["oracle"]
    assert s["tracks"] == {a: 1.0, b: 0.5}
    assert s["all"] == 0.75 and s["se"] == 0.25 and s["seeds"] == [0, 1]
    assert "| oracle | 1.00 | 0.50 | 0.75 ± 0.25 |" in freeze.summary_table({"oracle": s})
