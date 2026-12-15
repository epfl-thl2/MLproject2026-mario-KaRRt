"""Run comparison tests on fake run folders."""
import json

import pytest

from smk.results import compare, cross_validation, format_cross_validation, format_table, load_results


def val_metrics(f1):
    val = {f"turn_class_{d}": {"macro_f1": f1, "accuracy": 0.5} for d in (8, 16, 32)}
    return val | {"turn_warning": {"f1": 0.5}, "turn_ahead_16": {"mae_deg": 10.0},
                  "wrong_way": {"f1": 0.1}, "act_steer": {"accuracy": 0.7}}


def write_run(train_dir, name, seed, f1, model="cnn", n_stack=1, final_f1=None, **extra):
    """A finished run: summary.json holds ``f1`` (best epoch); with ``final_f1``, metrics.jsonl
    has two epochs, the last one at ``final_f1``."""
    run = train_dir / name
    run.mkdir(parents=True)
    config = {"model": model, "n_stack": n_stack, "seed": seed, "device": "auto", "val_runs": ["v1"], **extra}
    (run / "config.json").write_text(json.dumps(config))
    (run / "summary.json").write_text(json.dumps({"val": val_metrics(f1)}))
    if final_f1 is not None:
        epochs = [{"epoch": 1, "val": val_metrics(f1)}, {"epoch": 2, "val": val_metrics(final_f1)}]
        (run / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in epochs))


def test_groups_seeds_and_reports_mean_std(tmp_path):
    write_run(tmp_path, "a", 0, 0.70)
    write_run(tmp_path, "b", 1, 0.80)
    write_run(tmp_path, "c", 0, 0.90, n_stack=4)
    (tmp_path / "unfinished").mkdir()                            # no summary.json: ignored
    rows = compare(load_results(train_dir=tmp_path))
    assert [r["label"] for r in rows] == ["cnn-s1", "cnn-s4"]
    mean, std = rows[0]["F1@16"]
    assert rows[0]["seeds"] == [0, 1] and mean == pytest.approx(0.75)
    assert std == pytest.approx(0.0707, abs=1e-3)
    assert rows[1]["F1@16"] == (pytest.approx(0.9), 0.0)
    table = format_table(rows)
    assert "0.750 ± 0.071" in table and table.count("\n") == 3


def test_load_results_filters_names(tmp_path):
    write_run(tmp_path, "a", 0, 0.7)
    write_run(tmp_path, "b", 1, 0.8)
    assert [r.name for r in load_results(["b"], train_dir=tmp_path)] == ["b"]


def test_runs_from_different_code_are_not_averaged(tmp_path):
    write_run(tmp_path, "old", 0, 0.70)
    write_run(tmp_path, "new", 0, 0.80)
    for name, commit in [("old", "aaaaaaa1111"), ("new", "bbbbbbb2222")]:
        path = tmp_path / name / "config.json"
        config = json.loads(path.read_text())
        config["code"] = {"commit": commit, "dirty": name == "new"}
        path.write_text(json.dumps(config))
    rows = compare(load_results(train_dir=tmp_path))
    assert [r["label"] for r in rows] == ["cnn-s1 @aaaaaaa", "cnn-s1 @bbbbbbb+dirty"]


def test_labels_name_the_encoder_and_camera_augmentation(tmp_path):
    write_run(tmp_path, "a", 0, 0.7, model="pretrained", encoder="resnet18")
    write_run(tmp_path, "b", 0, 0.7, model="gru", n_stack=8, camera_p=0.5)
    assert sorted(r["label"] for r in compare(load_results(train_dir=tmp_path))) == ["gru-s8-cam", "resnet18-s1"]


def test_cross_validation_averages_seeds_then_tracks(tmp_path):
    write_run(tmp_path, "a0", 0, 0.4, holdout_track="A")
    write_run(tmp_path, "a1", 1, 0.6, holdout_track="A")                   # track A: mean 0.5
    write_run(tmp_path, "b0", 0, 0.9, holdout_track="B")                   # track B: 0.9
    cv = cross_validation(load_results(train_dir=tmp_path), epoch="best")
    assert cv["label"] == "cnn-s1" and list(cv["folds"]) == ["A", "B"]
    assert cv["folds"]["A"]["F1@16"] == pytest.approx(0.5) and cv["folds"]["A"]["seeds"] == [0, 1]
    mean, std = cv["overall"]["F1@16"]
    assert mean == pytest.approx(0.7) and std == pytest.approx(0.2828, abs=1e-3)   # tracks weigh the same
    table = format_cross_validation(cv)
    assert "| A | 2 |" in table and "**0.700 ± 0.283**" in table


def test_cross_validation_rejects_mixed_runs(tmp_path):
    write_run(tmp_path, "a", 0, 0.5, holdout_track="A")
    write_run(tmp_path, "b", 0, 0.5, n_stack=4, holdout_track="B")
    with pytest.raises(ValueError, match="configuration"):
        cross_validation(load_results(train_dir=tmp_path))
    write_run(tmp_path, "c", 0, 0.5)
    with pytest.raises(ValueError, match="held-out"):
        cross_validation(load_results(["c"], train_dir=tmp_path))


def test_label_names_the_held_out_track(tmp_path):
    write_run(tmp_path, "a", 0, 0.5, holdout_track="GhostValley1")
    assert compare(load_results(train_dir=tmp_path))[0]["label"] == "cnn-s1 [GhostValley1]"


def test_label_names_track_balancing_options(tmp_path):
    write_run(tmp_path, "a", 0, 0.5, n_stack=4, max_runs_per_track=4, balance_tracks=True)
    assert compare(load_results(train_dir=tmp_path))[0]["label"] == "cnn-s4-max4-bal"


def test_label_names_the_players(tmp_path):
    write_run(tmp_path, "a", 0, 0.5, players=["rita", "kenza"])
    assert compare(load_results(train_dir=tmp_path))[0]["label"] == "cnn-s1-kenza+rita"


def test_cross_validation_scores_the_final_epoch_by_default(tmp_path):
    """The best epoch is picked on the held-out track; the final one does not use it."""
    write_run(tmp_path, "a", 0, 0.8, final_f1=0.6, holdout_track="A")
    write_run(tmp_path, "b", 0, 0.7, final_f1=0.5, holdout_track="B")
    results = load_results(train_dir=tmp_path)
    final, best = cross_validation(results), cross_validation(results, epoch="best")
    assert final["epoch"] == "final" and final["overall"]["F1@16"][0] == pytest.approx(0.55)
    assert best["overall"]["F1@16"][0] == pytest.approx(0.75)
    write_run(tmp_path, "c", 0, 0.7, holdout_track="C")                    # no metrics.jsonl
    with pytest.raises(ValueError, match="final epoch"):
        cross_validation(load_results(train_dir=tmp_path))


def test_metrics_of_heads_a_run_lacks_show_as_dashes(tmp_path):
    write_run(tmp_path, "a", 0, 0.5)                                       # trained before the steering head
    rows = compare(load_results(train_dir=tmp_path))
    assert "| – |" in format_table(rows) and "0.500" in format_table(rows)


def test_label_names_the_number_of_training_tracks(tmp_path):
    write_run(tmp_path, "a", 0, 0.5, train_tracks=["A", "B", "C", "D"])
    assert compare(load_results(train_dir=tmp_path))[0]["label"] == "cnn-s1-t4"
