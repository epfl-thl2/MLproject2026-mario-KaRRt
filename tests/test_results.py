"""Run comparison tests on fake run folders."""
import json

import pytest

from smk.results import compare, format_table, load_results


def write_run(train_dir, name, seed, f1, model="cnn", n_stack=1, **extra):
    run = train_dir / name
    run.mkdir(parents=True)
    config = {"model": model, "n_stack": n_stack, "seed": seed, "device": "auto", "val_runs": ["v1"], **extra}
    val = {f"turn_class_{d}": {"macro_f1": f1, "accuracy": 0.5} for d in (8, 16, 32)}
    val |= {"turn_warning": {"f1": 0.5}, "turn_ahead_16": {"mae_deg": 10.0},
            "wrong_way": {"f1": 0.1}, "act_steer": {"accuracy": 0.7}}
    (run / "config.json").write_text(json.dumps(config))
    (run / "summary.json").write_text(json.dumps({"val": val}))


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
