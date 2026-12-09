"""Speech synthesis commands and cached cue audio."""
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


def speech_command(text, path, piper_model):
    if piper_model is not None:
        return [sys.executable, "-m", "piper", "-m", str(piper_model),
                "-f", str(path), "--", text]
    return ["say", "--file-format=WAVE", "--data-format=LEI16@22050",
            "-o", str(path), text]


def load_speech(piper_model=None, tones=False):
    """Load cached speech and generate missing clips before opening the game window."""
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
