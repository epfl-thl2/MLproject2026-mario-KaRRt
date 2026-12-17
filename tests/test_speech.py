from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest

from smk import speech


def test_speech_command():
    path = Path("clips/cue.wav")
    text = "Turn left!"
    assert speech.speech_command(text, path, None) == [
        "say", "--file-format=WAVE", "--data-format=LEI16@22050", "-o", str(path), text,
    ]
    assert speech.speech_command(text, path, Path("voice.onnx")) == [
        sys.executable, "-m", "piper", "-m", "voice.onnx", "-f", str(path), "--", text,
    ]


def test_silent_say_clip_preserves_other_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "REPO", tmp_path)
    monkeypatch.setattr(speech, "TOKENS", {})
    monkeypatch.setattr(speech, "LAP_CUES", speech.LAP_CUES[:1])
    monkeypatch.setattr(speech, "COUNTDOWN", ())
    monkeypatch.setattr(speech, "trim_go_silence", lambda sound: sound)
    cached = Mock(get_raw=Mock(return_value=b"cached"))
    silent = Mock(get_raw=Mock(return_value=b"\0"))
    generated = Mock(get_raw=Mock(return_value=b"generated"))

    def synthesize(command, *, check):
        Path(command[-2]).write_bytes(b"wave")

    with (
        patch.object(speech.pygame.mixer, "Sound", side_effect=[
            cached, FileNotFoundError(), silent, FileNotFoundError(), generated,
        ]),
        patch.object(speech.subprocess, "run", side_effect=synthesize) as run,
    ):
        sounds = speech.load_speech()

    assert sounds == {"GO": cached, "FINISH": generated}
    assert run.call_count == 2
    assert [clip.name.split("-")[0] for clip in (tmp_path / "runs" / "speech-cache").glob("*.wav")] == ["FINISH"]


def test_recorded_clips_replace_synthesis_for_their_cues(tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "REPO", tmp_path)
    monkeypatch.setattr(speech, "TOKENS", {})
    monkeypatch.setattr(speech, "LAP_CUES", ())
    monkeypatch.setattr(speech, "COUNTDOWN", ())
    monkeypatch.setattr(speech, "trim_go_silence", lambda sound: sound)
    monkeypatch.setattr(speech, "trim_silence", lambda sound: sound)
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "GO.mp3").write_bytes(b"mp3")
    recorded = Mock(get_raw=Mock(return_value=b"mario"))
    generated = Mock(get_raw=Mock(return_value=b"say"))

    def synthesize(command, *, check):
        Path(command[-2]).write_bytes(b"wave")

    def sound(file):
        if file.endswith("GO.mp3"):
            return recorded
        if "speech-cache" in file and "FINISH" in file:
            raise FileNotFoundError
        return generated

    with (
        patch.object(speech.pygame.mixer, "Sound", side_effect=sound),
        patch.object(speech.subprocess, "run", side_effect=synthesize) as run,
    ):
        sounds = speech.load_speech(voice_dir=voices)

    assert sounds == {"GO": recorded, "FINISH": generated}
    assert run.call_count == 1 and "GO" not in run.call_args.args[0][-1]      # only FINISH synthesized


def test_unreadable_or_silent_clip_is_an_error(tmp_path):
    clip = tmp_path / "GO.wav"
    clip.write_bytes(b"x")
    with patch.object(speech.pygame.mixer, "Sound", return_value=Mock(get_raw=Mock(return_value=b"\0"))):
        with pytest.raises(ValueError, match="silent"):
            speech.load_clip(clip)
    with (
        patch.object(speech.pygame.mixer, "Sound", side_effect=speech.pygame.error("bad")),
        patch.object(speech.subprocess, "run", side_effect=speech.subprocess.CalledProcessError(1, "afconvert")),
    ):
        with pytest.raises(ValueError, match="convert"):
            speech.load_clip(clip)


def test_voice_lines_check(tmp_path):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("voice_lines", Path(__file__).resolve().parents[1] / "scripts" / "voice_lines.py")
    voice_lines = module_from_spec(spec)
    spec.loader.exec_module(voice_lines)
    for name in ("LEFT_NOW.mp3", "GO.wav", "LEFT_NOWW.mp3", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    present, missing, unknown = voice_lines.check(tmp_path)
    assert present == ["LEFT_NOW", "GO"] and "RIGHT_NOW" in missing and unknown == ["LEFT_NOWW.mp3"]
    assert len(present) + len(missing) == len(speech.cue_lines())


def test_recorded_clips_lose_their_leading_and_trailing_silence():
    """Pure sample arithmetic: no audio device needed (CI has none)."""
    rate = speech.AUDIO_RATE
    samples = np.zeros((rate, 2), "<i2")
    samples[rate // 10: rate // 2] = 5000                          # 0.1 s silence, 0.4 s sound, 0.5 s silence
    samples[-100:] = 100                                            # noise below the threshold
    start, end = speech.sound_bounds(samples)
    assert abs(start - (rate // 10 - rate // 200)) <= rate // 200 and end == rate // 2 + round(0.05 * rate)
    assert speech.sound_bounds(np.zeros((rate, 2), "<i2")) is None
    # breath / room noise before the voice: above the fixed threshold, far below the voice
    samples[rate // 20: rate // 10] = 350
    samples[rate // 15] = 3000                                      # a click
    start, _ = speech.sound_bounds(samples)
    assert abs(start - (rate // 10 - rate // 200)) <= rate // 200


def test_only_urgent_cues_interrupt_a_lap_cue():
    """The policy lets a message interrupt only a less urgent one (lower priority number)."""
    lap = speech.LAP_CUES[0].priority
    tokens = speech.TOKENS
    assert all(tokens[n].priority >= lap for n in ("STRAIGHT", "LEFT_SOON", "SHARP_RIGHT_SOON", "NICE"))
    assert all(tokens[n].priority < lap for n in ("LEFT_NOW", "NUDGE_LEFT", "BACK_RIGHT", "WRONG_WAY"))


def test_a_cue_without_a_clip_uses_its_stand_in(tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "one_ear", lambda sound, direction: sound)
    for name, _ in speech.cue_lines():
        if name != "ON_TRACK":
            (tmp_path / f"{name}.mp3").touch()
    monkeypatch.setattr(speech, "load_clip", lambda path: path.stem)
    monkeypatch.setattr(speech, "trim_silence", lambda sound: sound)
    assert speech.load_speech(voice_dir=tmp_path)["ON_TRACK"] == "NICE"
    (tmp_path / "ON_TRACK.mp3").touch()
    assert speech.load_speech(voice_dir=tmp_path)["ON_TRACK"] == "ON_TRACK"


def test_left_and_right_cues_play_in_one_ear():
    both = np.full((100, 2), 1000, "<i2")
    def sound(buffer):
        return np.frombuffer(buffer, "<i2").reshape(-1, 2)

    with patch.object(speech.pygame.mixer, "Sound", side_effect=sound):
        left, right = (speech.one_ear(Mock(get_raw=lambda: both.tobytes()), d) for d in (-1, 1))
    assert left[:, 0].all() and not left[:, 1].any()
    assert right[:, 1].all() and not right[:, 0].any()
