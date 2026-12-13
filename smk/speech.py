"""Speech synthesis commands and cached cue audio.

Cues come from a folder of recorded clips when one is given (``voice_dir``: one file per cue,
named after the cue, e.g. ``LEFT_NOW.mp3``; ``python scripts/voice_lines.py`` lists them), and
from speech synthesis (macOS ``say`` or Piper) for every cue without a clip.
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pygame

from smk.env import REPO
from smk.guidance import TONE_SPEC, TOKENS, Token

AUDIO_RATE = 22050
GO = Token("GO", 0, "Go!")
LAP_CUES = tuple(Token(f"LAP_{n}", 4, f"Lap {word} complete!")
                 for n, word in enumerate(("one", "two", "three", "four"), start=1))
FINISH = Token("FINISH", 0, "Lap five complete. Finish!")


CLIP_SUFFIXES = (".wav", ".mp3", ".ogg", ".m4a", ".aiff", ".flac")


def cue_lines():
    """Every spoken cue as (name, text): the guidance tokens, then start, laps and finish. The
    finish time ("Your time was ...") is synthesized after the race and cannot be recorded."""
    return [(t.name, t.text) for t in (*TOKENS.values(), GO, *LAP_CUES, FINISH)]


def find_clip(voice_dir, name):
    """The recorded clip for cue ``name`` in ``voice_dir`` (any of CLIP_SUFFIXES), or None."""
    for suffix in CLIP_SUFFIXES:
        path = Path(voice_dir) / f"{name}{suffix}"
        if path.is_file():
            return path
    return None


def load_clip(path):
    """A pygame Sound from a recorded clip. Formats pygame cannot read (e.g. .m4a) are converted
    to WAV with macOS ``afconvert`` first."""
    try:
        sound = pygame.mixer.Sound(file=str(path))
    except pygame.error:
        with TemporaryDirectory() as temp:
            wav = Path(temp) / "clip.wav"
            try:
                subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{AUDIO_RATE}", str(path), str(wav)],
                               check=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"cannot read voice clip {path}: convert it to WAV") from exc
            sound = pygame.mixer.Sound(file=str(wav))
    if not any(sound.get_raw()):
        raise ValueError(f"voice clip {path} is silent")
    return sound


def speech_command(text, path, piper_model):
    if piper_model is not None:
        return [sys.executable, "-m", "piper", "-m", str(piper_model),
                "-f", str(path), "--", text]
    return ["say", "--file-format=WAVE", "--data-format=LEI16@22050",
            "-o", str(path), text]


def load_speech(piper_model=None, tones=False, voice_dir=None):
    """Load the recorded clips of ``voice_dir`` (if given), then cached speech, and generate the
    missing clips before opening the game window."""
    cache = REPO / "runs" / "speech-cache"
    cache.mkdir(parents=True, exist_ok=True)
    if piper_model is not None:
        piper_model = piper_model.resolve(strict=True)
        config = piper_model.with_suffix(piper_model.suffix + ".json")
        voice_version = [str(piper_model.stat().st_mtime_ns), str(config.stat().st_mtime_ns)]
    else:
        voice_version = []
    sounds = {}
    generating = False
    for token in (*TOKENS.values(), GO, *LAP_CUES, FINISH):
        name = token.name
        if tones and name in TONE_SPEC:
            continue
        clip = find_clip(voice_dir, name) if voice_dir is not None else None
        if clip is not None:
            sound = load_clip(clip)
            sounds[name] = trim_go_silence(sound) if name == GO.name else sound
            continue
        cache_key = speech_command(token.text, "", piper_model) + voice_version
        digest = sha256("\0".join(cache_key).encode()).hexdigest()[:16]
        path = cache / f"{name}-{digest}.wav"
        try:
            sound = pygame.mixer.Sound(file=str(path))
            if any(sound.get_raw()):
                sounds[name] = trim_go_silence(sound) if name == GO.name else sound
                continue
        except (FileNotFoundError, pygame.error):
            pass
        if not generating:
            print("Preparing missing voice clips for this and future launches…", flush=True)
            generating = True
        with TemporaryDirectory(dir=cache) as temp:
            clip = Path(temp) / "speech.wav"
            subprocess.run(speech_command(token.text, clip, piper_model), check=True)
            sound = pygame.mixer.Sound(file=str(clip))
            if not any(sound.get_raw()):
                if piper_model is not None:
                    raise ValueError("Piper generated a silent clip")
                print(f"say generated a silent clip for {name}. Using live speech for this cue.",
                      flush=True)
                continue
            sounds[name] = trim_go_silence(sound) if name == GO.name else sound
            clip.replace(path)
    return sounds


def trim_go_silence(sound):
    samples = np.frombuffer(sound.get_raw(), dtype="<i2").reshape(-1, 2)
    onset = np.flatnonzero(np.any(np.abs(samples.astype(np.int32)) >= 128, axis=1))
    if not onset.size:
        return sound
    start = max(0, onset[0] - AUDIO_RATE // 200)
    return pygame.mixer.Sound(buffer=samples[start:].tobytes())
