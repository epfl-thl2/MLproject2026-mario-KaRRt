# MLproject2026-mario-KaRRt

Accessible Mario Kart copilot — EPFL Machine Learning Project 2 (2026).

A real-time audio copilot that helps blind players play Super Mario Kart (SNES): it watches gameplay, anticipates upcoming turns and hazards, and speaks short instructions in time for the player to react.

## Documentation

- [Technical assessment & plan](docs/01_technical_assessment.md) — prior work (MariFlow, TensorKart), emulator choice, architecture, label design, evaluation, roadmap.
- [Emulator go/no-go check](docs/02_emulator_check.md) — results on Apple Silicon, verified RAM map, setup instructions.
- [Label generator](docs/03_labels.md) — reference lines, per-frame anticipation labels, checks.
- [Dataset loader](docs/04_dataset.md) — frames ↔ labels alignment, masks, mirror augmentation, splits.
- [Training and baselines](docs/05_training.md) — models M0–M2, heads, losses and balancing, seeds, metrics, outputs.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # builds stable-retro from source (~8 min)
uv pip install --python .venv/bin/python -e .                    # our `smk` package
cp "/path/to/Super Mario Kart (USA).sfc" integration/SuperMarioKart-Snes-v0/rom.sfc
```

Then follow the "Reproduce" section of the [emulator check](docs/02_emulator_check.md) to create the start state.

## Recording gameplay

```bash
.venv/bin/python scripts/record.py --player <your-name>                    # Mario Circuit 1 time trial
.venv/bin/python scripts/record.py --player <your-name> --state <name>     # another start state
.venv/bin/python scripts/record.py --list-states
```

| Key | Action |
|---|---|
| Arrow keys | D-pad |
| X / Z | accelerate (B) / brake (Y) |
| S / A | item (A) / X |
| Q / W | hop/drift (L / R) |
| Enter / Right Shift | Start / Select |
| **Tab (hold)** | flag frames as "do not learn": hold while deliberately driving into a bad spot, release to record the recovery |
| P | pause |
| Backspace | save episode, restart from the start state |
| Delete | discard episode, restart |
| F5 | save the current moment as a new start state (name typed in the terminal) |
| Esc | save episode and quit |

Episodes go to `data/raw/<player>/<state>/<timestamp>.npz` + `.json` (git-ignored). We store only **actions + RAM variables per frame** (~0.5 KB/s) plus frame checksums; the emulator is deterministic, so frames are regenerated when needed:

```bash
.venv/bin/python scripts/rerender.py data/raw --stride 4    # 15 Hz top-half frames, checksums verified
```

**New tracks:** `python scripts/record.py --state none --no-record` boots the game; pick Time Trial and a course with the keyboard, press **F5** on the start line before the timer starts, and name the state `<Course>.TimeTrial` (e.g. `DonutPlains1.TimeTrial`). Share `.state` files with the team directly (they are git-ignored).

**Important:** keep the stable-retro commit pinned in `requirements.txt` — a different emulator build may replay recordings differently (`rerender.py` will report the divergence).

## Layout

- `integration/SuperMarioKart-Snes-v0/` — our stable-retro game integration (RAM variables, ROM hash).
- `smk/` — shared package: environment helpers (`env.py`), episode recording / loading / re-rendering (`recording.py`), track surfaces (`track.py`), RAM autopilot (`autopilot.py`), reference lines (`reference.py`), labels (`labels.py`), training data (`dataset.py`), models (`models.py`), training and metrics (`training.py`), run comparison (`results.py`).
- `scripts/record.py`, `scripts/rerender.py` — keyboard recorder and frame regeneration.
- `scripts/make_reference.py`, `scripts/make_labels.py` — reference line per track, labels per episode.
- `scripts/check_dataset.py` — dataset sizes, class balance and labelled sample images.
- `scripts/train.py` — train and evaluate a model (M0 constant baseline, M1/M2 small CNN).
- `scripts/compare_runs.py` — compare finished runs, mean ± std over seeds (Markdown table).
- `references/` — committed reference lines (one per track).
- `tests/` — `python -m pytest tests`.
- `scripts/emulator_check/` — go/no-go scripts: render check, menu navigation, RAM check, lap record/replay, label sanity.
- `docs/` — design notes and results.

## Notes

- ROMs, recorded gameplay data and model checkpoints are **not** committed (see `.gitignore`). Each team member uses their own legally owned ROM.
- The original MariFlow release (GPL-3.0) is kept outside this repository as a reference.
