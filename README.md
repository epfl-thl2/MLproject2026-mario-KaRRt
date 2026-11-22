# MLproject2026-mario-KaRRt

Accessible Mario Kart copilot — EPFL Machine Learning Project 2 (2026).

A real-time audio copilot that helps blind players play Super Mario Kart (SNES): it watches gameplay, anticipates upcoming turns and hazards, and speaks short instructions in time for the player to react.

## Documentation

- [Technical assessment & plan](docs/01_technical_assessment.md) — prior work (MariFlow, TensorKart), emulator choice, architecture, label design, evaluation, roadmap.
- [Emulator go/no-go check](docs/02_emulator_check.md) — results on Apple Silicon, verified RAM map, setup instructions.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # builds stable-retro from source (~8 min)
cp "/path/to/Super Mario Kart (USA).sfc" integration/SuperMarioKart-Snes-v0/rom.sfc
```

Then follow the "Reproduce" section of the [emulator check](docs/02_emulator_check.md) to create the start state.

## Layout

- `integration/SuperMarioKart-Snes-v0/` — our stable-retro game integration (RAM variables, ROM hash).
- `scripts/emulator_check/` — go/no-go scripts: render check, menu navigation, RAM check, lap record/replay, label sanity.
- `docs/` — design notes and results.

## Notes

- ROMs, recorded gameplay data and model checkpoints are **not** committed (see `.gitignore`). Each team member uses their own legally owned ROM.
- The original MariFlow release (GPL-3.0) is kept outside this repository as a reference.
