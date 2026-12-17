"""The lines to record for a custom copilot voice, and a check of a folder of recorded clips.

    .venv/bin/python scripts/voice_lines.py                         # table: file name, line to say
    .venv/bin/python scripts/voice_lines.py --csv voice_lines.csv   # the same as a CSV
    .venv/bin/python scripts/voice_lines.py --check voices/mario    # which clips are there / missing

Record or generate one clip per line and name it after the cue, e.g. LEFT_NOW.mp3 (any of .wav,
.mp3, .ogg, .m4a, .aiff, .flac). Then run the copilot with ``scripts/live.py --voice-dir <folder>``;
cues without a clip are synthesized as before. The wording can differ from the suggested line, but
keep the meaning (and the side: LEFT / RIGHT) and keep it short: a steering cue that lasts longer
arrives later. With --tones, NUDGE and BACK are always tones and need no clip; the *_NOW cues are
tones too, except for a turn that got no spoken warning, so record them.
Keep voice clips out of git (e.g. under data/ or runs/).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smk.guidance import TONE_SPEC  # noqa: E402

ALWAYS_TONE = {n for n in TONE_SPEC if not n.endswith("_NOW")}   # with --tones
from smk.speech import CLIP_SUFFIXES, STAND_INS, cue_lines, find_clip  # noqa: E402


def check(voice_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """(cues with a clip, cues without one, files that match no cue) in ``voice_dir``."""
    names = [name for name, _ in cue_lines()]
    present = [n for n in names if find_clip(voice_dir, n) is not None]
    missing = [n for n in names if n not in present]
    unknown = sorted(p.name for p in voice_dir.iterdir()
                     if p.suffix.lower() in CLIP_SUFFIXES and p.stem not in names)
    return present, missing, unknown


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, help="write the lines as a CSV (file, line, tone with --tones)")
    p.add_argument("--check", type=Path, metavar="DIR", help="report which clips DIR has and lacks")
    args = p.parse_args()
    lines = cue_lines()
    if args.check:
        if not args.check.is_dir():
            raise SystemExit(f"{args.check} is not a folder")
        present, missing, unknown = check(args.check)
        print(f"{len(present)} / {len(lines)} cues have a clip")
        if missing:
            print("synthesized instead (no clip): " + ", ".join(
                n + (" (tone with --tones)" if n in ALWAYS_TONE else
                     f" (plays {STAND_INS[n]} instead)" if STAND_INS.get(n) in present else "") for n in missing))
        if unknown:
            print("files matching no cue (check the spelling): " + ", ".join(unknown))
        return
    if args.csv:
        with args.csv.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "line", "tone_with_--tones"])
            writer.writerows([name, text, "yes" if name in ALWAYS_TONE else ""] for name, text in lines)
        print(f"{len(lines)} lines written to {args.csv}")
        return
    width = max(len(name) for name, _ in lines)
    for name, text in lines:
        print(f"{name:<{width}}  {text}" + ("   (a tone with --tones)" if name in ALWAYS_TONE else ""))


if __name__ == "__main__":
    main()
