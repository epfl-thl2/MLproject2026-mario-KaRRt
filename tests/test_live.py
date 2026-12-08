from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

# CI installs smk, while scripts/live.py is a standalone entry point.
script_path = Path(__file__).resolve().parents[1] / "scripts" / "live.py"
spec = spec_from_file_location("live", script_path)
assert spec is not None and spec.loader is not None
live = module_from_spec(spec)
spec.loader.exec_module(live)


def test_save_demo_places_cues_and_preserves_stereo_interruptions(tmp_path, monkeypatch):
    encode = Mock()
    monkeypatch.setattr(live.subprocess, "run", encode)
    video = tmp_path / "frames.rgb"
    output = tmp_path / "demo.mp4"
    start, interrupt = (round(frame * live.AUDIO_RATE / live.FPS) for frame in (1, 2))
    speech = np.full((2 * interrupt, 2), 30_000, dtype="<i2")
    tone = np.tile(np.array([10_000, 0], dtype="<i2"), (4, 1))
    cues = {0: [(1, speech.tobytes()), (2, b"")], 1: [(2, tone.tobytes())]}

    live.save_demo(output, video, cues, frames=3)

    audio = np.fromfile(video.with_suffix(".pcm"), dtype="<i2").reshape(-1, 2)
    assert len(audio) == round(3 * live.AUDIO_RATE / live.FPS)
    assert not audio[:start].any()
    assert (audio[start:interrupt] == 30_000).all()
    assert np.array_equal(audio[interrupt:interrupt + len(tone)], tone)
    assert not audio[interrupt + len(tone):].any()
    command = encode.call_args.args[0]
    assert command[0] == "ffmpeg" and command[-1] == str(output)


@pytest.mark.parametrize("steering_head", [False, True], ids=["without-steering", "with-steering"])
def test_vision_loads_exported_model_and_resets_movement(tmp_path, steering_head):
    torch = pytest.importorskip("torch")
    from smk.inference import export
    from smk.models import HEADS, Head, SmallCNN

    heads = tuple(head for head in HEADS if head.name != "steer_to_line_8")
    if steering_head:
        heads += (Head("steer_to_line_8", "regression"),)
    checkpoint = tmp_path / "best.pt"
    model = SmallCNN(n_stack=2, width=8, heads=heads)
    torch.save({"config": {"model": "cnn", "n_stack": 2, "width": 8},
                "model": model.state_dict(), "epoch": 0}, checkpoint)
    vision = live.Vision(export(checkpoint, tmp_path / "model.pt", heads=heads))
    frame = np.zeros((224, 256, 3), dtype=np.uint8)
    assert not vision(frame, 0.0).moving
    assert vision(frame + 10, 0.1).moving
    vision.reset()
    assert not vision.predictor.frames
    assert not vision(frame, 1.0).moving
