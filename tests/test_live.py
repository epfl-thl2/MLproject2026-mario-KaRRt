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


def test_pick_corners_maps_clicks_to_camera_pixels_with_undo(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((640, 480))          # a 1280x720 frame is shown at 0.5, 60 px down
        frame = np.zeros((720, 1280, 3), np.uint8)
        clicks = [(110, 110), (300, 300),                     # a wrong click, undone with Backspace
                  (400, 120), (390, 340), (100, 330)]
        events = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1) for p in clicks[:2]]
        events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE))
        events += [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1) for p in clicks[2:]]
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        corners = live.pick_corners(screen, frame)
        assert np.allclose(corners, [[220, 100], [800, 120], [780, 560], [200, 540]])
    finally:
        pygame.display.quit()


def test_camera_needs_a_model():
    args = Mock(camera="rihab Camera", checkpoint=None, demo=None)
    try:
        live.run(args)
    except ValueError as err:
        assert "--checkpoint" in str(err)
    else:
        raise AssertionError("--camera without --checkpoint must fail")
