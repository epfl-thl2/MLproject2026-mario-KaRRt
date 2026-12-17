"""scripts/align_camera.py: the filmed run is kept out of data/raw, so it is never trained on."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

pytest.importorskip("PIL")
script = Path(__file__).resolve().parents[1] / "scripts" / "align_camera.py"
spec = spec_from_file_location("align_camera", script)
al = module_from_spec(spec)
spec.loader.exec_module(al)


def run(folder: Path, name="20261214-163939", extra=(".json", ".frames_s4.npz")) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in (".npz", *extra):
        (folder / f"{name}{suffix}").write_bytes(b"x")
    return folder / f"{name}.npz"


def test_a_run_in_data_raw_is_refused_or_moved_with_its_files(tmp_path):
    raw, source = tmp_path / "raw", tmp_path / "source"
    episode = run(raw / "rihab" / "MarioCircuit1.TimeTrial")
    run(raw / "rihab" / "MarioCircuit1.TimeTrial", "other")              # another run: stays
    with pytest.raises(SystemExit, match="--move-source"):
        al.source_run(episode, move=False, raw_dir=raw, source_dir=source)
    assert episode.exists()
    moved = al.source_run(episode, move=True, raw_dir=raw, source_dir=source)
    assert moved == (source / "rihab" / "MarioCircuit1.TimeTrial" / episode.name).resolve()
    assert sorted(p.name for p in moved.parent.iterdir()) == [
        "20261214-163939.frames_s4.npz", "20261214-163939.json", "20261214-163939.npz"]
    assert sorted(p.name for p in episode.parent.iterdir()) == ["other.frames_s4.npz", "other.json", "other.npz"]


def test_a_source_run_is_used_as_is_unless_a_copy_is_still_in_data_raw(tmp_path):
    raw, source = tmp_path / "raw", tmp_path / "source"
    episode = run(source / "rihab" / "MarioCircuit1.TimeTrial")
    assert al.source_run(episode, move=False, raw_dir=raw, source_dir=source) == episode.resolve()
    run(raw / "kenza" / "MarioCircuit1.TimeTrial")                        # the same run, shared in data/raw
    with pytest.raises(SystemExit, match="also in"):
        al.source_run(episode, move=False, raw_dir=raw, source_dir=source)
