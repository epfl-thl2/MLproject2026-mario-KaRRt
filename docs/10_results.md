# Results

*Current results, Dec 9–10, 2026. Code: commit `7ec2049`. Earlier results (Dec 3, one player's runs) are in [05_training.md §8](05_training.md#8-results) and are not comparable with these.*

**Summary.** On a track it has never seen, M2 reaches **0.42 ± 0.12** F1@16 (leave-one-track-out over 11 tracks). With a new player on known tracks it reaches **0.76**. On the validation track (Ghost Valley 2, one of the hardest), every model and data choice scores 0.32–0.36, within single-seed noise.

## Setup

| | |
|---|---|
| Training tracks | 10: Mario Circuit 1, 3, 4, Donut Plains 1, 2, Ghost Valley 1, Choco Island 1, Bowser Castle 1, 2, 3 |
| Validation | Ghost Valley 2: 5 human runs, 11,352 samples |
| Test (not used yet) | Mario Circuit 2, Vanilla Lake 1, evaluated once at the Dec 13 freeze |
| Training data | 143 runs, 171,290 samples, at most 15 runs per track: bot 116 runs (70 % of samples), Rita 21, Kenza 6 |
| Training | 8 epochs, seed 0, batch 128, AdamW lr 1e-3, cosine schedule, mirror p = 0.5, Apple GPU (8 GB) |
| Scores | F1@16 = macro-F1 of the 5-class turn 16 tiles ahead, **at the last epoch** unless stated. M0 (constant) = 0.13 |

Each run's settings, git commit and exact list of runs are saved in `runs/train/<name>/` (`config.json`, `data_manifest.json`). The runs were started through a local launcher that applies the 15-runs-per-track cap before loading frames (to fit in 8 GB), which `scripts/train.py` does after loading at this commit.

## Generalisation

### Leave-one-track-out cross-validation (M2, seed 0)

Each track is held out in turn and scored on its human runs; the model trains on the other 10 tracks.

| Held-out track | Human runs | F1@16 |
|---|---|---|
| Bowser Castle 1 | 4 | 0.55 |
| Bowser Castle 3 | 8 | 0.53 |
| Mario Circuit 4 | 1 | 0.51 |
| Donut Plains 2 | 3 | 0.51 |
| Mario Circuit 3 | 1 | 0.50 |
| Bowser Castle 2 | 3 | 0.42 |
| Mario Circuit 1 | 23 | 0.42 |
| Donut Plains 1 | 4 | 0.37 |
| Ghost Valley 2 | 5 | 0.33 |
| Ghost Valley 1 | 3 | 0.32 |
| Choco Island 1 | 3 | 0.11 |
| **Mean ± std over tracks** | | **0.42 ± 0.12** |

Mario Circuit 3 and 4 have one human run each. On Choco Island 1 the held-out model predicts "straight" for every frame and its angle predictions barely move: the road and the off-road are the same brown dirt, and a model that never saw this track does not find the road. The data are fine: `m2-final`, which trained on Choco Island 1, predicts all five classes on the same runs. Without this track the mean would be 0.45; it stays in the mean as a real failure case.

### New player on known tracks

M2 trained on everything except Kenza's 12 Bowser Castle runs (`--split runs --val-runs`), validated on them: **F1@16 0.76**. Earlier seen-track control (Dec 3, held-out Mario Circuit 1 runs): 0.78.

### Left / right swaps

Share of left turns predicted as right (or the reverse), at the last epoch:

| Validated on | 8 tiles ahead | 16 tiles ahead |
|---|---|---|
| New player, known tracks | 8 % | 4 % |
| 7 of the 11 held-out tracks (BC1, BC3, DP1, DP2, MC1, MC3, MC4) | 5–11 % | 4–9 % |
| Ghost Valley 1 | 15 % | 11 % |
| Bowser Castle 2 | 21 % | 18 % |
| Ghost Valley 2 | 25 % | 13 % |

## Comparisons on Ghost Valley 2

Same data (except where stated), budget and seed. Best epoch in brackets.

| Run | Change | F1@16 | Steer side acc. (guided) |
|---|---|---|---|
| `m1-final` | M1, 1 frame | 0.33 (0.35) | |
| `m2-final` | M2, 4 frames (reference) | 0.33 (0.34) | 80 % |
| `m3-final` | M3, CNN + GRU, 8 frames | 0.36 (0.41) | |
| `m4-final` | M4, frozen ResNet-18 | 0.33 (0.33) | 82 % |
| `m2-cam-final` | M2 with `--camera-p 0.5` | 0.34 (0.36) | 84 % |
| `m2-human` | M2, human runs only (45 runs, 85,017 samples) | 0.34 (0.35) | |
| `m2-t4` | M2, 4 training tracks (MC1, DP1, GV1, CI1; 60 runs) | 0.33 (0.35) | |
| `m2-t7` | M2, 7 training tracks (+ BC1, BC2, BC3; 98 runs) | 0.32 (0.33) | |

Averaging each prediction with the one on the mirrored frame does not change F1@16 (`m2-final`: 0.342 → 0.342), and smoothing the predictions over 0.5–1 s adds about 0.01 (0.351), within noise.

Reading: none of these changes moves the Ghost Valley 2 score beyond single-seed noise (about ±0.03), and the score reaches its final level after 1–2 epochs. One validation track cannot separate these choices; they need cross-validation. In `m2-human` and `m2-t4` / `m2-t7`, the number of samples (and of updates in 8 epochs) changes together with the data, so they are not causal measures.

## Steering head (`steer_to_line_8`, Ghost Valley 2)

| Run | MAE | Side accuracy | Side accuracy where the guidance uses it |
|---|---|---|---|
| M0 constant | 32.9° | 55 % | 49 % |
| `m2-final` | 27.5° | 75 % | 80 % |
| `m2-cam-final` | 26.9° | 77 % | 84 % |

## Synthetic camera degradation (Ghost Valley 2)

Same frames and degradation seed for both models (best-epoch checkpoints, `scripts/evaluate_camera.py`).

| Run | Clean F1@16 | Degraded F1@16 | Change |
|---|---|---|---|
| `m2-final` | 0.342 | 0.251 | −27 % |
| `m2-cam-final` | 0.364 | 0.350 | −4 % |

Real phone footage: see the next section.

## Real phone camera (Mario Circuit 1)

One phone clip (iPhone 15 Pro Max) of a human run on Mario Circuit 1, a **training track for both models**, aligned frame by frame to the replayed run (`scripts/align_camera.py`; median error 0.35 frames) and scored on the same 1,346 samples in three conditions (`scripts/evaluate_camera.py … --runs`, best-epoch exports).

| Model | Frames | F1@16 | F1@16 ±4 frames | Warning F1 | Road-margin MAE (tiles) |
|---|---|---|---|---|---|
| `m2-final` | clean | 0.706 | 0.815 | 0.735 | 0.96 |
| `m2-final` | phone | 0.368 | 0.439 | 0.533 | 1.44 |
| `m2-final` | synthetic | 0.329 | 0.399 | 0.431 | 2.36 |
| `m2-cam-final` | clean | 0.645 | 0.748 | 0.706 | 0.77 |
| `m2-cam-final` | phone | 0.434 | 0.527 | 0.483 | 2.60 |
| `m2-cam-final` | synthetic | 0.574 | 0.675 | 0.655 | 0.87 |

Reading: a real phone camera roughly halves F1@16, even on a known track. Camera augmentation helps on turns (0.434 vs 0.368) at a cost on clean frames (0.645 vs 0.706), and not on every output (warning F1 and road margin are better without it). The synthetic degradation is harsher than the real phone for `m2-final` but much milder for `m2-cam-final` (0.574 vs 0.434), so synthetic results overstate the camera robustness of the augmented model. The clip has no wrong-way driving and no clip of an unseen track exists, so this is a seen-track result only.

## Closed loop (`m2-final`, 1 seed, 90 s per episode)

Laps completed by the scripted driver that only hears the guidance ([07_guidance.md](07_guidance.md)).

| Track | No guidance | Oracle speech | Oracle tones | Model speech | Model tones |
|---|---|---|---|---|---|
| Mario Circuit 1 (training track) | 0.07 | 0.82 | 1.03 | 0.21 | 0.34 |
| Ghost Valley 2 (validation) | 1.13 | 1.63 | 1.58 | 1.07 | 1.10 |

## Exported models

`checkpoints/m2-final/model.pt` and `checkpoints/m2-cam-final/model.pt` (best epoch), with a README each, are on the team Drive (`models/`). Latency of `predict()`: median 1.0 ms on CPU, 3.3 ms on the Apple GPU (budget at 15 Hz: 67 ms per frame).

## Limitations

- One seed everywhere; cross-validation seeds 1 and 2 are still to run.
- Bot runs are 70 % of the training samples; validation and test use human runs only.
- Rihab has no usable runs yet, so "new player" means Kenza only.
- Choco Island 2 and Koopa Beach 1 are not used: no lap good enough for a reference line.
- Preprocessing before these runs regenerated the labels of 6 test-track recordings (labels only: no frames rendered, nothing scored). The test tracks are excluded from every run's data.
- The closed loop covers 2 tracks and 1 seed.
