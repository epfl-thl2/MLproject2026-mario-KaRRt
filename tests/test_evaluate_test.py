"""scripts/evaluate_test.py on synthetic runs: the real test-track data is never read here."""
import json
import sys
from dataclasses import asdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smk.dataset import RunFiles  # noqa: E402
from smk.inference import export  # noqa: E402
from smk.models import build_model  # noqa: E402
from smk.training import TrainConfig  # noqa: E402
from test_training import make_runs  # noqa: E402

script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_test.py"
spec = spec_from_file_location("evaluate_test", script)
ev = module_from_spec(spec)
spec.loader.exec_module(ev)

TEST_TRACKS = ["MarioCircuit2", "VanillaLake1"]


def exported_model(tmp_path):
    torch.manual_seed(0)
    cfg = TrainConfig(width=8, n_stack=2)
    ckpt = tmp_path / "best.pt"
    torch.save({"model": build_model(cfg, pretrained=False).state_dict(), "config": asdict(cfg), "epoch": 0}, ckpt)
    return export(ckpt, tmp_path / "model.pt")


def synthetic_test_runs():
    """Synthetic runs labelled with the test tracks' names (56 x 128 frames, as loaded)."""
    runs = make_runs(n_runs=3, n=40)
    for run, track in zip(runs, TEST_TRACKS + TEST_TRACKS[:1]):
        run.track = track
    return runs


def files(player, state):
    p = Path("x")
    return RunFiles("r", player, state, p, p, p, p)


def test_only_human_runs_on_test_tracks_are_used(monkeypatch):
    monkeypatch.setattr(ev.splits, "tracks", lambda part: TEST_TRACKS if part == "test" else ["MarioCircuit1"])
    found = [files("kenza", "MarioCircuit2.TimeTrial"), files("bot", "VanillaLake1.TimeTrial"),
             files("rita", "MarioCircuit1.TimeTrial"), files("rihab", "VanillaLake1.TimeTrial")]
    assert [(f.player, f.track) for f in ev.test_files(found)] == [("kenza", "MarioCircuit2"),
                                                                   ("rihab", "VanillaLake1")]


def test_always_straight_reference():
    runs = synthetic_test_runs()
    y = np.concatenate([r.targets["turn_class_16"] for r in runs])
    share = np.mean(y == 0)
    expected = 2 * share / (share + 1) / len(np.unique(y))      # F1 of STRAIGHT, the other classes 0
    assert ev.straight_reference(runs)["macro_f1"] == pytest.approx(expected)


def run_main(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(ev, "OUT", tmp_path / "out")
    monkeypatch.setattr(ev, "LOG", tmp_path / "out" / "log.jsonl")
    monkeypatch.setattr(ev.splits, "tracks", lambda part: TEST_TRACKS)
    monkeypatch.setattr(ev, "find_runs", lambda tracks: [files("kenza", f"{t}.TimeTrial") for t in tracks])
    monkeypatch.setattr(ev, "load_runs", lambda found, factor: synthetic_test_runs())
    monkeypatch.setattr(sys, "argv", ["evaluate_test.py", *map(str, args)])
    ev.main()


def test_needs_final_and_logs_every_evaluation(monkeypatch, tmp_path, capsys):
    model = exported_model(tmp_path)
    with pytest.raises(SystemExit, match="--final"):
        run_main(monkeypatch, tmp_path, model)
    assert not (tmp_path / "out").exists()                      # nothing was loaded or written

    run_main(monkeypatch, tmp_path, model, "--final")
    log = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["models"][0]["sha256"] == ev.file_hash(model)
    report = json.loads((tmp_path / "out" / log[0]["result"]).read_text())
    res = report["models"][str(model)]
    assert set(res["tracks"]) == set(TEST_TRACKS) and res["n_runs"] == {"MarioCircuit2": 2, "VanillaLake1": 1,
                                                                        "all": 3}
    assert 0 <= res["all"]["turn_class_16"]["macro_f1"] <= 1 and len(res["runs"]) == 3
    assert "always straight" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="already evaluated"):     # a second look must be deliberate
        run_main(monkeypatch, tmp_path, model, "--final")
    run_main(monkeypatch, tmp_path, model, "--final", "--again")
    assert len((tmp_path / "out" / "log.jsonl").read_text().splitlines()) == 2
