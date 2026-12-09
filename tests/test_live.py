from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import numpy as np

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
