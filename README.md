# MLproject2026-mario-KaRRt

Accessible Mario Kart copilot — EPFL Machine Learning Project 2 (2026).

A real-time audio copilot that helps blind players play Super Mario Kart (SNES): it watches gameplay, anticipates upcoming turns and hazards, and speaks short instructions in time for the player to react.

## Documentation

- [Technical assessment & plan](docs/01_technical_assessment.md) — prior work (MariFlow, TensorKart), emulator choice, architecture, label design, evaluation, roadmap.
- [Emulator go/no-go check](docs/02_emulator_check.md) — results on Apple Silicon, verified RAM map, setup instructions.
- [Label generator](docs/03_labels.md) — reference lines, per-frame anticipation labels, checks.
- [Dataset loader](docs/04_dataset.md) — frames ↔ labels alignment, masks, mirror augmentation, splits.
- **[Results](docs/10_results.md)** — current results: cross-validation, new player, model and data comparisons, steering, camera, closed loop.
- [Training and baselines](docs/05_training.md) — models M0–M2, heads, losses and balancing, seeds, metrics, outputs.
- [Plan Nov 26 – Dec 3](docs/06_plan_nov26_dec03.md) — this week's goals, decisions and tasks per person.
- [Guidance layer](docs/07_guidance.md) — model ↔ guidance ↔ TTS interface, oracle, audio-only driver, closed-loop results.
- [Live voice copilot and demo](docs/08_live_copilot.md) — live loop, speech benchmarking, MP4 capture, and remaining work.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # builds stable-retro from source (~8 min)
uv pip install --python .venv/bin/python -e .                    # our `smk` package
cp "/path/to/Super Mario Kart (USA).sfc" integration/SuperMarioKart-Snes-v0/rom.sfc
```

Run the commands below from the repository root. Generate the Time Trial start states once with `.venv/bin/python -m scripts.make_start_states`. See the [emulator check](docs/02_emulator_check.md) for setup and troubleshooting.

## Live voice copilot

```bash
.venv/bin/python scripts/live.py
```

This opens Mario Circuit 1 Time Trial with guidance from the RAM oracle. Hold **X** to accelerate, steer with the **arrow keys**, and press **Esc** to quit. See the [live copilot guide](docs/08_live_copilot.md) for speech setup, checkpoints, demo recording, and verification status.

With Mario's voice (clips on the shared drive, copied into `data/voices/`; see [Mario voice in English or Swedish](docs/08_live_copilot.md#mario-voice-in-english-or-swedish)):

```bash
.venv/bin/python scripts/live.py --voice-dir data/voices/mario --tones       # English
.venv/bin/python scripts/live.py --voice-dir data/voices/mario-sv --tones    # Swedish
```

With the copilot reading a camera that films the screen instead of the emulator frames (an iPhone as a webcam: Continuity Camera, on a stand facing the monitor). At the start, click the 4 corners of the game screen on the camera still (press Space for a new still if it does not show the game); the corners are printed for `--camera-corners` next time. A live check follows: the bottom half of the window shows what the model gets from the camera, framed green when it matches the game (press Enter to start) and red when it does not (press R to click the corners again). Turn off Center Stage (Video Effects in the menu bar): it zooms and pans the camera, so the corners stop matching. The kart's speed comes from the game, so that turn cues are timed for the speed you drive at (not at a fixed 32 tiles, which is seconds early when driving slowly) and stop while you are stuck. For a person playing blind, add `--coach`: it says when to stop turning (“Enough left / right”) and “Good, straight” when the kart is lined up again, gives one kind of message at a time (at least 1 s apart, a turn cue excepted) and no turn cues while warning “wrong way”. In camera mode “wrong way” comes from the game's heading (the model raised many false ones), and with `--coach` it says which way to turn back (“Wrong way! Turn left.”, the shorter way), beeps that side while you turn, and “Stop! Back on track.” once you face the track. Off the road (more than 4 tiles, from the game) or stuck, it says where the road is (“Road on your left!”), “Straight.” once you point at it and “On the road.” once you are back on it. Add `--steer-tone` for two stereo sounds instead of the correction beeps: ticks in the ear of the side to steer to, faster and higher the further off the line, silent on it; and off the road, a low hum in the ear of the road's side, louder the further off, which stops back on the road; with `--coach`, speech is then only “left / right turn ahead”, “Wrong way!”, “on track”, start, laps and finish (docs/08_live_copilot.md). The ticks count on your reaction time (`--reaction MS`, default 650). `--camera-debug DIR` saves what the model saw at each wrong-way warning, and the whole run as `DIR/session.npz` (game and camera frames, what the model perceived, the game's true turns, every message); `scripts/analyze_live.py DIR/session.npz --turns` then says, turn by turn, whether it got a cue and, if not, why (camera, model or policy):

```bash
.venv/bin/python scripts/live.py --camera list                                          # camera names
.venv/bin/python scripts/live.py --checkpoint path/to/model.pt --camera "<iPhone name> Camera"
```

For a guided setup (photo with retake, corners with a magnifier, live match meter), add `--camera-wizard`; `scripts/camera_setup.py --fake` tries the setup screen without a phone:

```bash
.venv/bin/python scripts/live.py --checkpoint path/to/model.pt --camera "<iPhone name> Camera" --camera-wizard
.venv/bin/python scripts/camera_setup.py --fake                                         # no phone needed
```

## Recording gameplay

```bash
.venv/bin/python -m scripts.record --player '<your-name>'  # Mario Circuit 1 time trial
.venv/bin/python -m scripts.record --player '<your-name>' --state DonutPlains1.TimeTrial
.venv/bin/python -m scripts.record --list-states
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
| Backspace (⌫, labeled Delete on Mac) | save episode, restart from the start state |
| Forward Delete (Fn + ⌫ on Mac) | discard episode, restart |
| F5 | save the current moment as a new start state (name typed in the terminal) |
| Esc | save episode and quit |

Episodes go to `data/raw/<player>/<state>/<timestamp>.npz` + `.json` (git-ignored). We store only **actions + RAM variables per frame** (~0.5 KB/s) plus frame checksums; the emulator is deterministic, so frames are regenerated when needed:

```bash
.venv/bin/python scripts/rerender.py data/raw --stride 4    # 15 Hz top-half frames, checksums verified; skips runs already rendered
```

**Start states for all tracks:** `.venv/bin/python -m scripts.make_start_states` creates `<Course>.TimeTrial` for the 15 courses of the Mushroom, Flower and Star cups in about a minute. Each teammate generates their own git-ignored `.state` files. For other characters or Grand Prix, use `.venv/bin/python -m scripts.record --state none --no-record`, navigate with the keyboard and press **F5** on the start line before the timer starts.

The [team plan](docs/06_plan_nov26_dec03.md) lists the recording quota and assigned reference laps. Upload both files for each run to the shared drive and preserve the player and state folders. Use `--no-record` if you only want to practice.

**Bot runs (no human needed):** `python scripts/autorecord.py --runs 5` drives every train track that has a reference line with Kenza's autopilot, a line follower that recovers whenever the kart is off the road or going the wrong way, and a random mistake about every 6 s (drift to an edge, coast, U-turn and drive the wrong way), flagged like Tab. Runs are saved like human ones under `data/raw/bot/`, headless and faster than real time; then run `make_labels.py` and `rerender.py` on `data/raw/bot`. Validation and test tracks are refused, so they keep human runs only. Options: `--tracks`, `--laps`, `--mistakes-every` (0 = clean runs), `--seed` (in each run's name, to reproduce it). Driving logic: `smk/bot.py`.

**Important:** keep the stable-retro commit pinned in `requirements.txt` — a different emulator build may replay recordings differently (`rerender.py` will report the divergence).

## Layout

- `integration/SuperMarioKart-Snes-v0/` — our stable-retro game integration (RAM variables, ROM hash).
- `smk/` — shared package: environment helpers (`env.py`), episode recording / loading / re-rendering (`recording.py`), track surfaces (`track.py`), RAM autopilot (`autopilot.py`), reference lines (`reference.py`), labels (`labels.py`), training data (`dataset.py`), models (`models.py`), training and metrics (`training.py`), camera augmentation (`augment.py`), phone footage registration and alignment (`camera.py`), live camera capture (`webcam.py`), live inference (`inference.py`), run comparison and cross-validation (`results.py`).
- `scripts/record.py`, `scripts/rerender.py` — keyboard recorder and frame regeneration.
- `scripts/live.py`, `scripts/voice_lines.py`, `scripts/benchmark_speech.py` — live voice copilot (synthesized or recorded voice), MP4 recording, and TTS benchmarking.
- `scripts/autorecord.py`, `smk/bot.py` — automatic recording: autopilot + recovery + deliberate mistakes.
- `scripts/make_start_states.py` — Time Trial start states for all 15 unlocked courses (`<Course>.TimeTrial`).
- `scripts/make_reference.py`, `scripts/make_labels.py` — reference line per track (`--all` for every track), labels per episode.
- `scripts/check_dataset.py` — dataset sizes, class balance and labelled sample images.
- `scripts/train.py` — train and evaluate a model (M0 constant baseline, M1/M2 small CNN, M3 CNN + GRU, M4 frozen pretrained encoder; `--camera-p` camera augmentation; `--balance-tracks` / `--max-runs-per-track` track balance; `--players` to select whose runs).
- `scripts/compare_runs.py` — compare finished runs, mean ± std over seeds (Markdown table).
- `scripts/cross_validate.py` — leave-one-track-out cross-validation of one configuration.
- `scripts/export_model.py`, `smk/inference.py` — export the best model for the live loop (`Predictor`) and measure its latency.
- `scripts/evaluate_camera.py` — camera robustness test: clean vs synthetically degraded frames, or with `--runs` clean vs phone vs synthetic on the aligned phone runs (paired, per track).
- `scripts/analyze_live.py` — after `live.py --camera ... --camera-debug DIR`: turn detection on the camera vs the game frames, and for every turn whether it got a cue, and if not why (missed by the camera, by the model, held back by the policy).
- `scripts/align_camera.py` — turn a phone clip of the screen into a test run: click the 4 screen corners, align it in time to the replayed run by matching frame content (the emulator does not run at exactly 60 fps while recording), write `phone` and `clean` runs under `data/camera/` (never trained on) and check images under `runs/camera/`. The filmed run itself is read from `data/camera/source/<player>/<state>/`, outside `data/raw`, so it is never re-rendered and trained on either (`--move-source` moves a run that is still in `data/raw`).
- `scripts/freeze.py` — the freeze in one command: checks (`--check`), prepares the test runs, runs `evaluate_test.py` and the closed loop on the test tracks once (`--final`), saves everything in `runs/freeze/<time>/` and prints the tag commands.
- `scripts/evaluate_test.py` — final evaluation on the frozen test tracks, once, at the freeze (`--final`; every evaluation is logged in `runs/test/log.jsonl`).
- `smk/guidance.py`, `smk/oracle.py`, `smk/blind_driver.py`, `scripts/closed_loop.py` — guidance policy, live RAM perception, audio-only driver, closed-loop evaluation.
- `configs/splits.json` (`smk/splits.py`) — the frozen train / val / test tracks.
- `references/` — committed reference lines (one per track).
- `tests/` — `python -m pytest` (tests); `uvx ruff@0.16.9 check .` (lint, same ruff version as CI: other versions can flag different things). Both run on every pull request (`.github/workflows/ci.yml`); tests that need the emulator are skipped there.
- `scripts/emulator_check/` — go/no-go scripts: render check, menu navigation, RAM check, lap record/replay, label sanity.
- `docs/` — design notes and results.

## Notes

- ROMs, recorded gameplay data and model checkpoints are **not** committed (see `.gitignore`). Each team member uses their own legally owned ROM.
- The original MariFlow release (GPL-3.0) is kept outside this repository as a reference.
