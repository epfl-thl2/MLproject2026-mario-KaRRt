from pathlib import Path
import sys
from unittest.mock import Mock, patch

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
