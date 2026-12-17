# Hearing the Road: an audio copilot for blind players of Super Mario Kart

*EPFL CS-433 Machine Learning, Project 2 (2026) · Kenza Oudrhiri, Rihab Belmekki, Rita Naimi*

A real-time **audio copilot for blind players of Super Mario Kart (SNES)**. A small convolutional network reads the game screen and predicts the road ahead:
- the direction and sharpness of the turn 8, 16 and 32 tiles ahead;
- an early turn warning;
- wrong-way driving;
- the distance to the road edge;
- which way to steer back to the racing line.

A rule-based policy turns these predictions into short spoken cues ("Left turn ahead", "Hard right!", "Wrong way!") and stereo tones, played in Mario's voice.

**No frame is labelled by hand:** every label is computed from the emulator's memory (RAM) and a reference racing line per track.

The model runs in about 1 ms per frame on a laptop CPU, from the emulator's frames or from a phone camera filming the screen.

> **Report:** [`report/`](report/) (LaTeX; build it with `cd report && latexmk -pdf report.tex`) · **All results:** [`docs/10_results.md`](docs/10_results.md) · **Frozen evaluation:** git tag [`freeze-dec15`](../../releases/tag/freeze-dec15)

---

## Demo

| | |
|---|---|
| **The setup**: a phone, propped on the desk, films the laptop screen. A helper runs the guided setup screen (`--camera-wizard`: photo, then clicking the 4 corners of the game picture), and the race starts with the copilot reading the game from the camera. The video is silent. | [video (33 s)](https://drive.google.com/file/d/1A2qr7RfkNRruxfuPMLqNHW8WYGSNvk9u/view) |
| **A race with the copilot**: a blindfolded player on Mario Circuit 1, guided by Mario's voice and stereo tones, including a recovery back onto the track. Recorded on Dec 16 with `--camera-wizard --coach --steer-tone` (`game`): the model read every camera frame and gave the "left / right turn ahead" calls (since #33, `--steer-tone game` takes these calls from the game's map instead); the ticks, the off-road hum, "wrong way", "back on track" and the kart's speed came from the game's memory (section 4.2). The cues played in the player's earphones, so the video is silent. | [video (37 s)](https://drive.google.com/file/d/11OHV2HqCa8O13VTRKpe7GFs1CBIteI8B/view) |

---

## Quick start: play with the copilot

You need the setup of [section 1](#1-setup) (with the game ROM), the model `m2-final` from [section 2](#2-get-the-data-and-the-models), an iPhone filming the screen (Continuity Camera) and headphones. Then:

```bash
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --camera "<iPhone name> Camera" --camera-wizard --tones
```

- `.venv/bin/python scripts/live.py --camera list` shows the camera names.
- Hold **X** to accelerate, steer with the **arrow keys**, **Esc** to quit.
- Add `--coach --steer-tone` for the steering ticks and the off-road hum ([section 4.2](#42-for-a-blind-player)).
- Add `--voice-dir data/voices/mario` for Mario's voice, if you have the clips (available on request).
- No phone? Drop `--camera "<iPhone name> Camera" --camera-wizard` and the model reads the emulator's frames (then use `--steer-tone model`).

---

## Results at a glance

All numbers use the final model **`m2-final`** (a CNN on 4 stacked frames) and one training seed. The test tracks were evaluated **once**, at the freeze (tag `freeze-dec15`).

**Perception.** Macro-F1 of the 5-class turn 16 tiles ahead (F1@16), at the last epoch.

| Setting | F1@16 |
|---|---|
| Constant baseline (M0) | 0.13 |
| New track layout: leave-one-track-out cross-validation, 11 tracks | **0.42 ± 0.12** |
| Known tracks, new player | **0.76** |
| Test, Mario Circuit 2 (visual theme seen in training) | **0.42** (always "straight": 0.12) |
| Test, Vanilla Lake 1 (new theme: ice) | 0.13 (always "straight": 0.10) |
| Real phone camera, `m2-final`: clean → phone frames (one clip, Mario Circuit 1, a training track) | 0.71 → 0.37 |
| Real phone camera, `m2-cam-final` (camera augmentation): clean → phone (synthetic damage) | 0.65 → 0.43 (0.57) |
| Synthetic camera damage (Ghost Valley 2): drop without / with camera augmentation | −27 % / −4 % |

**Closed loop.** Laps completed in 90 s by a simulated driver that only hears the guidance, mean over 6 seeds.

| Guidance | Train / val (11 tracks) | Test: Mario Circuit 2 | Test: Vanilla Lake 1 |
|---|---|---|---|
| None | 0.34 | 0.04 | 0.35 |
| Model, speech | 0.57 | 0.24 | 0.09 |
| Model, tones | **0.62** | **0.42** | 0.09 |
| Perfect guidance (game memory), speech | 0.74 | 0.23 | 0.83 |
| Perfect guidance (game memory), tones | 0.83 | 0.51 | 1.46 |

**What it means:**
- The model helps a lot on tracks whose look it knows. On training tracks its guidance closes about 57 % of the gap between no guidance and perfect guidance.
- It fails on a visual theme it has never seen. On ice (Vanilla Lake 1), false "wrong way" alarms make it worse than no guidance.
- A real phone camera roughly halves the F1, even on a known track. Camera augmentation helps on turns, but our synthetic damage overstates how robust it makes the model (0.57 on synthetic damage vs 0.43 on the real phone).
- More frames, a recurrent model, a pretrained encoder, bot data and more training tracks all score within noise of each other on the validation track.

Details, ablations and limitations: [`docs/10_results.md`](docs/10_results.md) and the report.

---

## How it works

```
 record.py (human, keyboard) ─┐
 autorecord.py (scripted bot) ┴─► data/raw/<player>/<Track>.TimeTrial/<run>.npz + .json
                                     buttons + RAM per frame (~0.5 KB/s); the emulator is deterministic
          │
          ├─ make_labels.py ─► data/labels/…/<run>.labels.npz     labels from RAM + references/<Track>.npz
          └─ rerender.py    ─► <run>.frames_s4.npz                replay → every 4th frame (15 Hz)
          │
 smk/dataset.py   frames (top half, HUD masked, 56×128) + labels, mirror augmentation
          │
 scripts/train.py ─► checkpoints/<run>/best.pt ─► export_model.py ─► model.pt (self-contained)
          │
 smk/inference.Predictor ─► smk/guidance.GuidancePolicy ─► speech (recorded voice / say / Piper) + stereo tones
          │
 scripts/closed_loop.py   simulated audio-only driver: scores guidance in laps per 90 s
 scripts/live.py          a person plays, from the emulator frames or a phone camera filming the screen
```

**The model** (`smk/models.py`): one small CNN encoder on 4 stacked frames, with several heads:

| Head | Kind | Predicts |
|---|---|---|
| `turn_class_8/16/32` | 5 classes | straight / left / right / sharp left / sharp right, 8, 16 and 32 tiles ahead |
| `turn_ahead_*` | regression | turn angle at each distance |
| `turn_warning` | binary | a turn starts in 1–3 s |
| `wrong_way` | binary | driving the wrong way |
| `road_margin` | regression | distance to the road edge (tiles) |
| `steer_to_line_8` | regression | bearing to the racing line 8 tiles ahead |
| `act_steer` | 3 classes | the human's steering (auxiliary task) |

**The split** (`configs/splits.json`):

| Role | Tracks |
|---|---|
| Train (10) | Mario Circuit 1, 3, 4 · Donut Plains 1, 2 · Ghost Valley 1 · Choco Island 1 · Bowser Castle 1, 2, 3 |
| Validation | Ghost Valley 2 |
| Test (used once, at the freeze) | Mario Circuit 2 (seen theme) · Vanilla Lake 1 (new theme) |

Validation and test use **human runs only**. Bot runs are training data only.

---

## Contents

- [Quick start: play with the copilot](#quick-start-play-with-the-copilot)

1. [Setup](#1-setup)
2. [Get the data and the models](#2-get-the-data-and-the-models)
3. [Reproduce the results](#3-reproduce-the-results)
4. [Play with the copilot](#4-play-with-the-copilot)
5. [Record new data](#5-record-new-data)
6. [Repository layout](#6-repository-layout)
7. [Tests and development](#7-tests-and-development)
8. [Documentation](#8-documentation)
9. [Limitations and responsible use](#9-limitations-and-responsible-use)
10. [Team and acknowledgements](#10-team-and-acknowledgements)
11. [AI disclosure](#11-ai-disclosure)

Run every command from the repository root. The code blocks hold one command per line, with no inline comments, so they can be pasted into zsh or bash.

---

## 1. Setup

**Tested on** macOS 15 (Apple Silicon M3), Python 3.12. Training uses the Apple GPU (`mps`), CUDA or the CPU (`--device auto`). The CI runs the tests on Linux without the emulator.

**You need:**
- [`uv`](https://docs.astral.sh/uv/) and Python 3.12;
- `ffmpeg` (demo videos and the camera mode): `brew install ffmpeg`;
- your own legally owned **Super Mario Kart (USA)** ROM. It is not included. SHA-1: `47e103d8398cf5b7cbb42b95df3a3c270691163b`.

Install. Building `stable-retro` from source takes about 8 min; the PyPI wheel boots SNES games to a black screen on Apple Silicon:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
cp "/path/to/Super Mario Kart (USA).sfc" integration/SuperMarioKart-Snes-v0/rom.sfc
```

Create the Time Trial start states (all 15 courses of the Mushroom, Flower and Star cups, about 1 min):

```bash
.venv/bin/python -m scripts.make_start_states
```

Check the install (the emulator tests run too when the ROM is present):

```bash
.venv/bin/python -m pytest -q
```

> Keep the `stable-retro` commit pinned in `requirements.txt`. Another emulator build may replay the recordings differently, and `rerender.py` reports such a divergence.

---

## 2. Get the data and the models

Recordings and model files are not in git. They are on the [team's Google Drive](https://drive.google.com/drive/folders/1cDymBi0XlAWYCmPkKwMTsrJC-_tQ2Cew), whose `README.md` says what each folder is:

| What | Where | Put it in |
|---|---|---|
| All recorded runs (77 human: 63 Rita, 14 Kenza; 217 bot), as raw recordings | [`dataset-dec13`](https://drive.google.com/drive/folders/1BLJcDRhxvaJk5O6ydr5iMYxegedmi1X3): `smk_raw_human_dec13.tar.gz` (75 human runs), `smk_raw_human_kenza_missing.tar.gz` (2 more: one on Mario Circuit 1, one on Vanilla Lake 1, a test run), `smk_raw_bot_dec13.tar.gz` | the repository root (the archives contain `data/raw/…`) |
| Rendered frames of 23 Mario Circuit 1 runs from Nov 24 (they can no longer be replayed) | same folder: `smk_mc1_nov24_frames.tar` | the repository root |
| Exported models (`model.pt` + README each): `m2-final` (final), `m2-cam-final` | [`models`](https://drive.google.com/drive/folders/1PttAU8f0pcMmCfTsZwbA0kx_RkAcWb_E) | `checkpoints/<name>/model.pt` |
| Mario voice clips (English, Swedish) | available on request (a generated character voice, not shared publicly) | `data/voices/mario`, `data/voices/mario-sv` |

Extract the data:

```bash
tar xzf smk_raw_human_dec13.tar.gz
tar xzf smk_raw_human_kenza_missing.tar.gz
tar xzf smk_raw_bot_dec13.tar.gz
tar xf smk_mc1_nov24_frames.tar
```

Labels and frames, for the **training and validation tracks only**. The test tracks stay untouched until a final evaluation; `scripts/freeze.py` prepares them itself.

```bash
for d in data/raw/*/*.TimeTrial; do case "$d" in *MarioCircuit2*|*VanillaLake1*) ;; *) .venv/bin/python scripts/make_labels.py "$d"; .venv/bin/python scripts/rerender.py "$d" --stride 4;; esac; done
```

- `make_labels.py` skips Choco Island 2 and Koopa Beach 1: they have no reference line, so they're not used.
- `rerender.py` reports the 23 Nov 24 Mario Circuit 1 runs as failed replays if their frames are missing; the archive above provides them.

Check the data and look at labelled samples:

```bash
.venv/bin/python scripts/check_dataset.py
```

> **Memory:** training loads every frame into RAM (about 21 KB per frame, 8 GB for all the training and validation runs). `--max-runs-per-track` is applied after loading, so plan for **16 GB of RAM** for the full data.

---

## 3. Reproduce the results

Each run writes `runs/train/<name>/` (`config.json` with the git commit, `metrics.jsonl`, `summary.json`, confusion matrices) and `checkpoints/<name>/best.pt`. All are git-ignored.

**Shared settings for every run in `docs/10_results.md`:** 8 epochs, seed 0, batch 128, AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 50 % mirroring, at most 15 training runs per track.

> **Provenance of `m2-final`.** The reported models were trained at commit `7ec2049`. At that commit, the 15-runs-per-track limit drew its subset among all runs of a track. Since #26 it keeps every human run and fills up with bot runs, so retraining today picks slightly different runs: Kenza's retrain scored 0.344 vs 0.342 on Ghost Valley 2 at the best epoch (both 0.329 at the last). The exact runs and settings of the final models are in [`docs/manifests/`](docs/manifests/).

### 3.1 Final model and model comparison (Ghost Valley 2)

```bash
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --name m2-final
.venv/bin/python scripts/train.py --model constant --epochs 8 --max-runs-per-track 15 --name m0-final
.venv/bin/python scripts/train.py --model cnn --n-stack 1 --epochs 8 --max-runs-per-track 15 --name m1-final
.venv/bin/python scripts/train.py --model gru --n-stack 8 --epochs 8 --max-runs-per-track 15 --name m3-final
.venv/bin/python scripts/train.py --model pretrained --epochs 8 --max-runs-per-track 15 --name m4-final
```

M0 constant · M1 CNN on 1 frame · **M2 CNN on 4 frames** · M3 CNN + GRU on 8 frames · M4 frozen ImageNet ResNet-18.

### 3.2 Variants

Camera augmentation, human runs only (no bot), and 4 or 7 training tracks:

```bash
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --camera-p 0.5 --name m2-cam-final
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --players rita kenza rihab --name m2-human
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --train-tracks MarioCircuit1 DonutPlains1 GhostValley1 ChocoIsland1 --name m2-t4
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --train-tracks MarioCircuit1 DonutPlains1 GhostValley1 ChocoIsland1 BowserCastle1 BowserCastle2 BowserCastle3 --name m2-t7
```

New player on known tracks, validated on Kenza's 12 Bowser Castle runs:

```bash
KENZA=(20261202-150343 20261202-150738 20261202-151022 20261202-153402 20261202-151323 20261202-152335 20261202-153644 20261202-153934 20261202-154226 20261202-155131 20261202-155800 20261202-160054)
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15 --split runs --val-runs "${KENZA[@]}" --name m2-newplayer
```

### 3.3 Leave-one-track-out cross-validation

Each of the 11 training and validation tracks is held out in turn and scored on its human runs, at the last epoch. It takes about 30 min per track on an M3.

```bash
.venv/bin/python scripts/cross_validate.py --tag m2 --seeds 0 --model cnn --n-stack 4 --epochs 8 --max-runs-per-track 15
```

Writes `runs/cv/m2.md` and `runs/cv/m2.json`. Finished folds are reused, so an interrupted run resumes. Add seeds with `--seeds 0 1 2`.

### 3.4 Tables

```bash
.venv/bin/python scripts/compare_runs.py --names m0-final m1-final m2-final m3-final m4-final m2-cam-final m2-human m2-t4 m2-t7 --out runs/compare.md
```

### 3.5 Export and latency

```bash
.venv/bin/python scripts/export_model.py m2-final
.venv/bin/python scripts/export_model.py m2-cam-final
```

Writes `checkpoints/<run>/model.pt`: weights, config, head layout and preprocessing, loaded by `smk.inference.Predictor`. Also writes `latency.json`: about 1 ms per prediction on CPU, 3.3 ms on the Apple GPU, against a 67 ms budget at 15 Hz.

### 3.6 Synthetic camera robustness

```bash
.venv/bin/python scripts/evaluate_camera.py checkpoints/m2-final/model.pt checkpoints/m2-cam-final/model.pt
```

### 3.7 Closed loop (training and validation tracks)

5 conditions × 6 seeds on the 11 training and validation tracks:

```bash
.venv/bin/python scripts/closed_loop.py --conditions none oracle tones model model_tones --seeds 0 1 2 3 4 5 --model checkpoints/m2-final/model.pt
```

- The model's outputs are calibrated for the guidance by default (steering ×3, wrong way at 0.9; `smk/inference.py`, chosen on training and validation tracks).
- `--steer-scale 1 --wrong-way-threshold 0.5` gives the raw model.
- Results go to `runs/closed_loop/results.jsonl`.

The figure in the report: `.venv/bin/python scripts/figure_closed_loop.py`.

### 3.8 Test tracks (done once, at the freeze)

The test tracks were evaluated **once**, at commit `e5bb0fe` (tag `freeze-dec15`), with one command:

```bash
.venv/bin/python scripts/freeze.py --check
.venv/bin/python scripts/freeze.py --final
```

It prepares the test runs, scores `m2-final` offline (`scripts/evaluate_test.py`) and runs the closed loop on both test tracks. Everything is written to `runs/freeze/<time>/`.

A second evaluation is refused unless `--again` is passed, and every evaluation is logged in `runs/test/log.jsonl`. **Please don't use the test tracks to choose anything.** To check our numbers, a logged repeat is:

```bash
.venv/bin/python scripts/evaluate_test.py checkpoints/m2-final/model.pt --final --again
```

### 3.9 Real phone camera

Film the screen with a phone while recording a run. Then turn the clip into a paired test run: register the screen from its 4 corners, align it in time to the replay, and score models on clean vs phone vs synthetic frames.

```bash
.venv/bin/python scripts/make_labels.py data/raw/<player>/<Track>.TimeTrial/<run>.npz
.venv/bin/python scripts/align_camera.py data/raw/<player>/<Track>.TimeTrial/<run>.npz <clip.mov> --move-source
.venv/bin/python scripts/evaluate_camera.py checkpoints/m2-final/model.pt checkpoints/m2-cam-final/model.pt --runs
```

- `--move-source` moves the filmed run to `data/camera/source/`, so it can never be trained on.
- Check images are written to `runs/camera/<run>/`.
- Our result comes from one clip, on Mario Circuit 1, a training track for both models: it says nothing about unseen tracks.

---

## 4. Play with the copilot

Controls: hold **X** to accelerate, steer with the **arrow keys**, **Esc** to quit. Headphones are recommended: tones and some cues play in one ear.

**Guidance from the game's memory (perfect perception, no model):**

```bash
.venv/bin/python scripts/live.py
```

**Guidance from the model, reading the emulator's frames:**

```bash
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --tones
```

**Mario's voice**, in English or Swedish (clips in `data/voices/`, see [docs/08](docs/08_live_copilot.md#mario-voice-in-english-or-swedish)):

```bash
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --tones --voice-dir data/voices/mario
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --tones --voice-dir data/voices/mario-sv
```

Other tracks: `--state DonutPlains1.TimeTrial`. Record a demo video: `--demo runs/demo.mp4`.

### 4.1 With a phone camera filming the screen

Use an iPhone as a webcam (Continuity Camera) on a stand, in landscape, facing the monitor, with Center Stage turned off.

**A guided setup screen walks the helper through it:** checklist, photo with retake, clicking the 4 corners with a magnifier, and a live check that the camera matches the game.

```bash
.venv/bin/python scripts/camera_setup.py --fake
.venv/bin/python scripts/live.py --camera list
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --camera "<iPhone name> Camera" --camera-wizard --tones
```

- `camera_setup.py --fake` tries the setup without a phone.
- The corners are printed at the end, so `--camera-corners` skips the clicks next time.

### 4.2 For a blind player

`--coach` makes the guidance calmer and more complete:
- "Enough left / right" when to stop turning, and "Good, straight";
- one kind of message at a time;
- after a wrong way, which way to turn back.

`--steer-tone` replaces the correction words with sound:
- ticks in the ear of the side to steer to, faster the further off the line;
- a hum on the road's side when off it.

> **Which cues come from the model?** In camera mode, these come from the game's memory, not from the camera: the race events (start, laps, finish); the kart's speed, which also times "turn now" and mutes turn cues when the kart is stuck; "wrong way", the way back after it, "back on track" and "on track". With `--steer-tone` (`game`, the default), the ticks, the hum and "turn ahead" come from the game too. With `--steer-tone model`, the ticks and the turn calls come from the model, but the hum, "wrong way" and the way back still come from the game. In the closed-loop and test tables above, only the "Model" rows use the model.

Record and analyse a session, turn by turn (did a cue come, and if not, was it the camera, the model or the policy?):

```bash
.venv/bin/python scripts/live.py --checkpoint checkpoints/m2-final/model.pt --camera "<iPhone name> Camera" --camera-wizard --coach --steer-tone --tones --voice-dir data/voices/mario --camera-debug runs/live_debug
.venv/bin/python scripts/analyze_live.py runs/live_debug/session.npz --turns
```

All options: [`docs/08_live_copilot.md`](docs/08_live_copilot.md).

---

## 5. Record new data

**Human runs** (the keyboard recorder):

```bash
.venv/bin/python -m scripts.record --player <your-name> --state DonutPlains1.TimeTrial
```

| Key | Action |
|---|---|
| Arrow keys | D-pad |
| X / Z | accelerate (B) / brake (Y) |
| S / A | item (A) / X |
| Q / W | hop/drift (L / R) |
| Enter / Right Shift | Start / Select |
| **Tab (hold)** | flag frames as "do not learn": hold from the start of a deliberate mistake until you are back in control |
| P | pause |
| Backspace (⌫) | save the run, restart |
| Forward Delete (Fn + ⌫) | discard the run, restart |
| F5 | save the current moment as a new start state |
| Esc | save and quit |

**Bot runs** (headless, about 30× real time, training tracks only):

```bash
.venv/bin/python scripts/autorecord.py --runs 10 --laps 1 --mistakes-every 0 --seed 0
.venv/bin/python scripts/autorecord.py --runs 8 --laps 2 --seed 1000
```

The first command records clean runs. The second adds a deliberate mistake about every 6 s, flagged like Tab: drifting to an edge, coasting, or a U-turn and driving the wrong way.

**Reference line** for a new track (labels and the bot need one; a lap must be at least 95 % on the road):

```bash
.venv/bin/python scripts/make_reference.py --state <Course>.TimeTrial
.venv/bin/python scripts/make_reference.py --episode data/raw/<player>/<Course>.TimeTrial/<run>.npz --lap 2
```

The first command uses the autopilot; the second uses a clean human lap. Then label and render the new runs (section 2).

---

## 6. Repository layout

| Path | What |
|---|---|
| `smk/` | the package |
| `smk/env.py`, `smk/recording.py` | emulator, recording, deterministic replay |
| `smk/track.py`, `smk/reference.py`, `smk/labels.py`, `smk/oracle.py` | track surfaces, reference lines, labels from RAM, live RAM perception |
| `smk/dataset.py`, `smk/augment.py` | loading frames and labels, mirroring, synthetic camera degradation |
| `smk/models.py`, `smk/training.py`, `smk/results.py` | M0–M4, training and metrics, comparison and cross-validation tables |
| `smk/inference.py` | `Predictor`: model file → perception, with the guidance calibration |
| `smk/guidance.py`, `smk/blind_driver.py`, `smk/speech.py` | guidance policy and cues, simulated audio-only driver, speech and voice clips |
| `smk/camera.py`, `smk/webcam.py`, `smk/camera_ui.py` | phone footage registration and alignment, live camera, setup screen |
| `smk/steer_tone.py`, `smk/anticipate.py` | stereo steering ticks and off-road hum, reaction-aware ticks |
| `smk/bot.py`, `smk/autopilot.py` | scripted driver for bot runs |
| `scripts/` | one script per step: `record`, `autorecord`, `make_reference`, `make_labels`, `rerender`, `check_dataset`, `train`, `cross_validate`, `compare_runs`, `export_model`, `evaluate_camera`, `align_camera`, `closed_loop`, `evaluate_test`, `freeze`, `live`, `camera_setup`, `analyze_live`, `voice_lines`, `make_start_states`, `benchmark_speech` |
| `scripts/emulator_check/` | the go/no-go checks of the emulator (render, RAM, record/replay, labels) |
| `configs/splits.json` | the frozen train / validation / test tracks, with a log of changes |
| `references/` | one reference racing line per track (`.npz` + picture) |
| `docs/` | design notes, results, plans, run lists of the final models (`docs/manifests/`) |
| `report/` | the report (LaTeX) and its figures |
| `tests/` | unit tests (`pytest`) |
| `integration/SuperMarioKart-Snes-v0/` | our stable-retro game integration (RAM map, ROM hash); the ROM and start states are git-ignored |

---

## 7. Tests and development

```bash
.venv/bin/python -m pytest -q
uvx ruff@0.16.9 check .
```

CI (`.github/workflows/ci.yml`) runs both on every pull request, on Linux, without the emulator: tests that need it are skipped there.

**Conventions:**
- conventional commits;
- one purpose per pull request, reviewed by a teammate;
- merges, not rebases;
- every reported number states the data, code commit and settings that produced it.

---

## 8. Documentation

| Doc | What |
|---|---|
| [`docs/01_technical_assessment.md`](docs/01_technical_assessment.md) | prior work (MariFlow, TensorKart), emulator choice, label design, evaluation plan |
| [`docs/02_emulator_check.md`](docs/02_emulator_check.md) | emulator on Apple Silicon, verified RAM map, determinism |
| [`docs/03_labels.md`](docs/03_labels.md) | reference lines and labels |
| [`docs/04_dataset.md`](docs/04_dataset.md) | frames ↔ labels, masks, mirroring, splits |
| [`docs/05_training.md`](docs/05_training.md) | models, heads, losses, metrics, cross-validation, test evaluation |
| [`docs/07_guidance.md`](docs/07_guidance.md) | guidance policy, simulated driver, closed loop, calibration |
| [`docs/08_live_copilot.md`](docs/08_live_copilot.md) | live copilot, voices, camera mode, coach, steering tones, demo videos |
| [`docs/10_results.md`](docs/10_results.md) | all results |
| [`docs/06_plan_nov26_dec03.md`](docs/06_plan_nov26_dec03.md), [`docs/09_plan_dec07_dec10.md`](docs/09_plan_dec07_dec10.md) | the team's weekly plans |

---

## 9. Limitations and responsible use

- **No blind player tested the copilot.** The closed loop uses a simulated driver; the live tests were played by team members with their eyes covered.
- **It does not generalise to unseen visual themes.** Choco Island 1 (brown dirt) and the ice of Vanilla Lake 1 defeat it, and false "wrong way" alarms then make the guidance worse than none. A player would need a model trained on every track they play.
- **One training seed** for every result. Bot runs are 70 % of the training samples; validation and test use human runs only.
- **The camera mode still reads some information from the game's memory** (section 4.2), so the copilot does not yet work from the camera alone.
- **The live races are a pilot.** They were played by team members, one race per condition, with the ticks, the hum and "wrong way" from the game's memory: a first test of the sound design, not evidence that it helps (on Mario Circuit 1 the time off the road stayed at 44 %).
- **It is a game aid only.** It is not designed or tested for any real-world navigation and must not be used for it.

---

## 10. Team and acknowledgements

| | Main contributions |
|---|---|
| **Kenza Oudrhiri** | labels and reference lines, oracle, guidance policy and calibration, closed-loop evaluation, test evaluation and freeze, voice clips, report |
| **Rita Naimi** | vision models (M0–M4), training, cross-validation, steering head, camera augmentation, model export, bot recorder, data pipeline and dataset |
| **Rihab Belmekki** | live copilot and demo recording, speech, real phone camera (alignment, live camera mode, setup screen), coach mode, steering tones |

- Emulator: [stable-retro](https://github.com/Farama-Foundation/stable-retro) (Farama Foundation).
- Prior work: MariFlow and TensorKart. The MariFlow release (GPL-3.0) was consulted as a reference and is not included here.
- **ROMs, recordings and model files are not committed.** Each team member used their own legally owned ROM.

---

## 11. AI disclosure

We used AI assistants during the project: **Claude Code** (Anthropic) and **Codex** (OpenAI). They helped with:
- writing, refactoring and testing code;
- debugging;
- drafting and editing documentation, polishing the README.

Code changes went through pull requests reviewed by a team member, with the tests of section 7 passing. The project idea, the experimental design (split, baselines, metrics, closed-loop protocol), the data collection and the conclusions are ours, and we take responsibility for all the content of this repository and the report.

Mario's voice clips (section 4) were generated with a text-to-speech service (fish.audio). No other generated media is in the repository or the report.
