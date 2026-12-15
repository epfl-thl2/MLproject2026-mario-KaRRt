"""scripts/evaluate_camera.py --runs: pairing of the aligned runs and the ±4-frame tolerant F1."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smk.dataset import IGNORE  # noqa: E402
from test_dataset import make_run  # noqa: E402

script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_camera.py"
spec = spec_from_file_location("evaluate_camera", script)
ev = module_from_spec(spec)
spec.loader.exec_module(ev)


def test_tolerant_targets_accept_a_neighbouring_label_of_the_same_run():
    y = np.array([0, 1, 1, 2, IGNORE, 0])
    p = np.array([1, 1, 2, 2, 3, 1])
    run = np.array([0, 0, 0, 0, 0, 1])
    pos = np.array([0, 1, 2, 3, 4, 0])
    out = ev.tolerant_targets(y, p, run, pos, radius=1)
    # 0: label 1 next door -> right; 2: label 2 next door -> right; 4: ignored stays ignored;
    # 5: another run, its neighbours are not in run 0
    assert out.tolist() == [1, 1, 2, 2, IGNORE, 0]


def test_camera_runs_pairs_clean_and_phone(tmp_path):
    raw, labels = tmp_path / "raw", tmp_path / "labels"
    for player in ("clean", "phone"):
        make_run(raw, labels, "r1", player=player, state="A.TimeTrial")
        make_run(raw, labels, "r2", player=player, state="B.TimeTrial")
    make_run(raw, labels, "lonely", player="phone", state="A.TimeTrial")
    runs = ev.camera_runs(["r1", "r2"], tmp_path, factor=1)
    assert sorted(runs) == ["r1", "r2"]
    assert runs["r1"]["phone"].player == "phone" and runs["r2"]["clean"].track == "B"
    with pytest.raises(SystemExit, match="without its clean run"):
        ev.camera_runs(["lonely"], tmp_path, factor=1)
    with pytest.raises(SystemExit, match="no aligned camera run"):
        ev.camera_runs(["nope"], tmp_path, factor=1)
