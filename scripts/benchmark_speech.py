"""Compare uncached speech synthesis and inspect clip onset.

Run with python -m scripts.benchmark_speech --piper-model /path/to/voice.onnx.
"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

import numpy as np

from scripts.live import speech_command
from smk.guidance import TOKENS

CUES = ("LEFT_NOW", "BACK_RIGHT", "WRONG_WAY", "SHARP_LEFT_SOON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piper-model", type=Path)
    args = parser.parse_args()
    engines = {"say": None}
    if args.piper_model:
        engines["piper"] = args.piper_model.resolve(strict=True)
    with TemporaryDirectory() as temp:
        for engine, model in engines.items():
            for cue in CUES:
                path = Path(temp) / f"{engine}-{cue}.wav"
                started = perf_counter()
                subprocess.run(speech_command(TOKENS[cue].text, path, model), check=True)
                synthesis_ms = (perf_counter() - started) * 1000
                with wave.open(str(path)) as clip:
                    samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
                    onset = np.flatnonzero(np.abs(samples.astype(np.int32)) >= 128)
                    first = f"{onset[0] / clip.getframerate() * 1000:.0f} ms" if onset.size else "silent"
                print(f"{engine:5} {cue:18} synthesis {synthesis_ms:6.0f} ms | clip onset {first}")


if __name__ == "__main__":
    main()
