# Training and baselines

*Code: `smk/models.py`, `smk/training.py`, `smk/augment.py`, `smk/inference.py`, `smk/results.py`, `scripts/train.py`, `scripts/cross_validate.py`, `scripts/export_model.py`, `scripts/evaluate_camera.py`, `scripts/evaluate_test.py`. Tests: `tests/test_training.py`, `tests/test_results.py`, `tests/test_augment.py`, `tests/test_inference.py`, `tests/test_evaluate_test.py` (synthetic runs, random weights).*

Implements the first baselines of §3 Q4–Q5 of the [technical assessment](01_technical_assessment.md) on the samples of [04_dataset.md](04_dataset.md).

```bash
.venv/bin/python scripts/train.py --model constant
.venv/bin/python scripts/train.py --model cnn --n-stack 1
.venv/bin/python scripts/train.py --model cnn --n-stack 4
.venv/bin/python scripts/train.py --model gru --n-stack 8
.venv/bin/python scripts/train.py --model pretrained --encoder resnet18
```

These train M0 to M4 on the train tracks of the frozen split (`configs/splits.json`) and validate on its val tracks; see §3.

## 1. Models

| Model | Input | Description |
|---|---|---|
| **M0** `ConstantBaseline` | none | Training majority class (class heads), majority value (binary heads), mean (regression heads). The floor every model must beat. |
| **M1** `SmallCNN(n_stack=1)` | 1 frame, 3 × 56 × 128 | 4 stride-2 conv blocks (5×5 then 3×3, 32-64-128-128 channels, BatchNorm, ReLU) → global average pooling → dropout → heads. ~0.25 M parameters. |
| **M2** `SmallCNN(n_stack=4)` | 4 frames, 12 × 56 × 128 | Same network; only the first layer differs. Consecutive 15 Hz frames show motion (speed, rotation, drift). |
| **M3** `RecurrentCNN(n_stack=8)` | 8 frames (0.5 s) | The M1 encoder applied to each frame separately (shared weights), a GRU (hidden 128) over the 8 feature vectors, its last state → heads. Unlike M2, which mixes the frames in its first layer, it can use a longer history. |
| **M4** `PretrainedEncoder` | 1 frame (or more), upsampled to 112 × 256 | Frozen ImageNet encoder (`--encoder resnet18` or `mobilenet_v3_small`, torchvision weights, BatchNorm kept in eval mode), ImageNet normalisation. The last feature map keeps its spatial layout (no global pooling, so the heads see *where* the road is): a trained 1×1 conv reduces it to 32 channels on a 4 × 8 grid → MLP (128) → heads. Only these layers train, which suits a small dataset. The weights are downloaded once by torchvision. |

All models share the multi-head interface and are built from the training config by `smk.models.build_model`.

**Camera augmentation** (`--camera-p p`, default 0): with probability p, a training sample gets a random subset of perspective warp (screen filmed off-axis), Gaussian blur, moiré pattern, glare blob and colour/exposure changes with sensor noise (`smk/augment.py`), with the same parameters for every frame of a stack. `scripts/evaluate_camera.py <run> ...` scores trained models on the clean and on the degraded validation frames, to compare a model trained with and without it.

## 2. Heads and losses

One shared encoder, one linear head per target (assessment §3 Q5):

| Head | Kind | Loss | Balanced | Weight | Role |
|---|---|---|---|---|---|
| `turn_class_{8,16,32}` | 5 classes | cross-entropy | class weights | 1 | main (`turn_class_16` = headline metric and model selection) |
| `turn_ahead_{8,16,32}` | angle (rad) | smooth L1 | – | 1 | main |
| `turn_warning` | binary | BCE | – (~37 % positives) | 1 | main |
| `wrong_way` | binary | BCE | `pos_weight` | 0.5 | secondary |
| `road_margin` | tiles | smooth L1 | – | 0.2 | secondary |
| `steer_to_line_8` | angle (rad, + = right) to the line 8 tiles ahead | smooth L1 | – | 1 | guidance corrections (`NUDGE` / `BACK`); not trained on wrong-way frames, where the bearing is ~180° and its sign arbitrary |
| `act_steer` | 3 classes | cross-entropy | class weights | 0.2 | auxiliary (behaviour cloning) |

**Balancing** (`Head.balanced`, `make_balancing`): class heads get inverse-frequency class weights computed on the training runs (mirror-aware when mirroring is on); binary heads get `pos_weight = negatives / positives`, capped at 20. Without it the rare wrong-way frames (~3 % of training) were mostly predicted as "not wrong way" (recall ~10 % in the first runs).

Each loss uses only the non-masked samples of the batch (`IGNORE` / NaN from the dataset masks), so e.g. Tab-flagged frames do not train `act_steer` and frames far from the line do not train `turn_class_*`.

## 3. Training

AdamW (lr 1e-3, weight decay 1e-4), cosine learning-rate schedule, 15 epochs, batch 128, mirror augmentation p = 0.5, seed 0. After every epoch the model is evaluated on the validation runs; the epoch with the best `turn_class_16` macro-F1 is kept. Device: Apple GPU (`mps`) when available, else CUDA, else CPU. All settings are command-line options (`--help`) and saved with each run.

**Validation.** Two modes (`--split`, saved with each run):

- `tracks` (default): train on every run of the train tracks, validate on every run of the val tracks (`smk/splits.py`). This measures generalisation to an unseen track, the main claim of the report. Runs on the test tracks are never loaded, and tracks outside the split (recorded only to build references) are not used.
- `runs`: validate on chosen runs of the train tracks (`--val-runs`, the array form `VAL=(...)` with `"${VAL[@]}"` works in both zsh and bash). This was the single-track setup on Mario Circuit 1 (2 clean runs + 1 wrong-way run) and stays useful to compare against the held-out-track score.

```bash
VAL=(20261124-153813 20261124-164733 20261124-183442)
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --split runs --val-runs "${VAL[@]}"
```

**Track balance.** The training runs are unevenly spread over tracks (Mario Circuit 1: 23 of 36 runs, about 60 % of the samples on Dec 3), so the model can learn that track's look more than turns in general. Two options, to compare against the unbalanced default:

- `--max-runs-per-track N`: about N training runs per track: every human run is kept, and bot runs (a random subset drawn with `--seed`) fill the track up to N; a track with N human runs or more keeps them all and no bot run. Validation runs are never capped. Roughly equal data per track, but fewer samples. Until Dec 13 the subset was drawn among all runs, so bot runs could replace human ones (`m2-final` used 27 of its 45 human training runs).
- `--balance-tracks`: keep every run but draw the samples of each epoch so every training track counts the same (`WeightedRandomSampler`, with replacement). The loss class weights and positive weights are computed on that same balanced distribution, so they match the class mix the model actually sees.

```bash
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --max-runs-per-track 4
.venv/bin/python scripts/train.py --model cnn --n-stack 4 --balance-tracks
```

**Number of training tracks.** `--train-tracks A B ...` trains on a subset of the train tracks (validation unchanged; not combinable with `--holdout-track`), e.g. to measure how the unseen-track score changes with the number of training tracks; run names and labels show the count (`cnn-s4-t4`). Each track may be listed once and must keep at least one training run after `--players`, otherwise training stops with an error, so `-tN` always means N tracks.

**Players.** By default every player folder under `data/raw/` is used, including the `bot` runs of `scripts/autorecord.py`. `--players rita kenza rihab` trains only on those players' runs, e.g. to compare training with and without bot data; run names and labels show the selection (`cnn-s4-kenza+rihab+rita`). Validation is the same whatever `--players` is: every human player's runs on the validation track(s), never the bot's, so the compared models are scored on the same runs.

## 4. Seeds and comparison

A single training run is noisy (validation macro-F1 can swing by several points between epochs and seeds). To compare models, train each configuration with several seeds and report mean ± standard deviation:

```bash
for seed in 0 1 2; do
  .venv/bin/python scripts/train.py --model cnn --n-stack 1 --seed $seed
  .venv/bin/python scripts/train.py --model cnn --n-stack 4 --seed $seed
done
.venv/bin/python scripts/compare_runs.py --out runs/compare.md
```

`compare_runs.py` (`smk/results.py`) groups runs whose configuration differs only by the seed and prints a Markdown table, warning if the runs do not share the same validation runs. Each run also records its **code version** in `config.json` (git commit + whether there were uncommitted changes); runs from different code are never averaged together, and the table labels each group with its commit (e.g. `cnn-s4 @e840aa4`). Without it, a run trained before a loss change was once averaged with runs trained after it.

**Leave-one-track-out cross-validation.** One validation track is a thin basis for the main claim (generalisation to unseen tracks), and the best epoch is chosen on it. `cross_validate.py` holds out each train / val track with recorded runs in turn (`train.py --holdout-track`): train on the other tracks, validate on it, for each seed. Each track gets the mean over its seeds; the result is the mean ± standard deviation over tracks, every track counting the same. Each fold is scored at its **final epoch**, so the held-out track is only used for scoring, never to pick the model; the best-epoch table (picked on the held-out track, so optimistic) is written next to it for reference. The test tracks are never used.

```bash
.venv/bin/python scripts/cross_validate.py --tag m2 --seeds 0 1 2 --model cnn --n-stack 4 --epochs 8
```

Options other than `--tag`, `--seeds` and `--tracks` go to `train.py`. Output: a Markdown table in the terminal and `runs/cv/<tag>.md` / `.json`. Runs are named `cv-<tag>-<track>-s<seed>` and reused if finished, so an interrupted run resumes. Cost: (tracks × seeds) trainings, e.g. 6 × 3 = 18; the best validation epoch usually comes early, so `--epochs 8` keeps it to about an hour for M1 / M2 on an M3 Mac. Use the same `--epochs` for every model (8 for M1 to M4) so the comparison is like-for-like, unlike the single runs of §8 where M3 had fewer epochs.

**Test evaluation (once, at the freeze).** Nothing above loads the test tracks. After the final model is chosen on cross-validation and exported, `evaluate_test.py` scores it on the human runs of Mario Circuit 2 (theme seen in training) and Vanilla Lake 1 (new theme), each reported separately and together, with the metrics of §5, the F1@16 of each run, and the F1@16 of always predicting "straight" as a floor. Render and label the test runs first (`rerender.py` / `make_labels.py` on their folders). `scripts/freeze.py --final` does all of it in order (labels, frames, this evaluation, then the closed loop on the test tracks) after checking that the code is a clean, pushed `main` and that the test tracks were never evaluated; `--check` runs only the checks.

```bash
.venv/bin/python scripts/evaluate_test.py checkpoints/m2-final/model.pt --final
```

`--final` is required, and every evaluation is appended to `runs/test/log.jsonl` (time, model file hash, git commit, runs); a second one needs `--again`, so any repeat is deliberate and the report can say how many there were. Results: `runs/test/<time>.json`. Run it from a clean commit (it warns otherwise) and tag that commit.

## 5. Metrics

| Target | Metrics |
|---|---|
| turn classes | accuracy, **macro-F1** (mean F1 over the classes present in the validation data, so rare classes count as much as frequent ones), per-class precision / recall / F1, confusion matrix |
| turn angle | mean absolute error (degrees) |
| steering to the line (`steer_to_line_8`) | mean absolute error (degrees); **side accuracy**: share of frames where the predicted sign is right, among frames where the line is more than 5° to one side (what the guidance's `steer_side` uses); **side accuracy (guided)**: the same on the frames where the guidance actually says it (off the road, or more than 25° off the line), the number that predicts the closed loop |
| warning, wrong way | precision, recall, F1 of the positive class |
| steering | accuracy, macro-F1 |

All metrics are computed with `sklearn.metrics`, always with the explicit class list, so every class is reported even when absent from a validation set.

## 6. Outputs (git-ignored)

```
runs/train/<name>/      config.json, metrics.jsonl (one line per epoch), summary.json (best epoch),
                        confusion_turn_class_{8,16,32}.png (row-normalised)
checkpoints/<name>/     best.pt  {"model": state_dict, "config": ..., "epoch": ..., "heads": layout}
```

Default name: `<model>-s<n_stack>[-cam]-<timestamp>`, e.g. `cnn-s4-20261125-143000` (`<model>` is the encoder name for M4, `-cam` marks camera augmentation).

## 7. Export for the live loop

```bash
.venv/bin/python scripts/export_model.py --best
```

`--best` picks the run with the best validation `turn_class_16` macro-F1 on the track split (M0 and cross-validation runs excluded); a run name can be given instead. It writes `checkpoints/<run>/model.pt` (weights, training config, head layout, validation metrics) and `checkpoints/<run>/latency.json` (median and 95th percentile time per prediction on each available device; the budget at 15 Hz is 67 ms). In the live loop:

```python
from smk.inference import Predictor
predictor = Predictor("checkpoints/<run>/model.pt")
perception = predictor.perception(obs, t)     # every 4th emulator frame (15 Hz), obs = full screen
message = policy.step(perception)             # smk.guidance.GuidancePolicy
```

`Predictor` rebuilds the model from the heads and pooling factor stored in the file, not from the current code, so files exported before a head is added still load. It keeps the frame history and applies the training preprocessing (top half of the screen, HUD blacked out, average pooling by the stored factor, 2× by default). `perception()` fills the turn classes, warning and wrong-way probabilities and road margin, and `steer_angle` / `steer_side` from the `steer_to_line_8` head (models trained before Dec 8 have none, so they give no corrections); `moving` comes from the caller, and the fields the model does not predict (`next_turn_*`) keep their defaults. Call `reset()` at the start of a race.

## 8. Results

**The current results are in [10_results.md](10_results.md).** This section keeps the first results (Dec 3) for reference: one player's runs, earlier data, not comparable with the current ones. One seed, best epoch on the validation set.

**Track split**: validated on Ghost Valley 2 (3 runs), a track never seen in training. Trained on one player's runs only (the team's runs on the Drive were not included yet): 36 runs on 5 of the 7 training tracks (Mario Circuit 1, Donut Plains 1, Ghost Valley 1, Choco Island 1, Bowser Castle 2), 23 of them on Mario Circuit 1. Bowser Castle 1 and 3 had no runs yet.

| Model | Epochs | F1@16 | F1@32 | Warning F1 | Angle MAE@16 |
|---|---|---|---|---|---|
| M0 constant | – | 0.13 | 0.07 | 0.00 | 35.3° |
| M1 SmallCNN, 1 frame | 15 | 0.40 | 0.39 | 0.46 | 29.6° |
| M2 SmallCNN, 4 frames | 15 | 0.38 | 0.38 | 0.46 | 28.2° |
| M3 RecurrentCNN, 8 frames | 8 | 0.38 | 0.39 | 0.36 | 29.0° |
| M4 frozen ResNet-18, 1 frame | 15 | 0.39 | 0.37 | 0.48 | 27.2° |

**Seen-track control**: M2 with `--split runs`, validated on 3 held-out runs of Mario Circuit 1, a track that is also in training: F1@16 0.78, F1@32 0.83, warning F1 0.80, angle MAE@16 12.8°.

Reading: the models learn the task on a track they have seen but transfer poorly to a new one (0.78 → 0.40). With 5 training tracks, one player and most runs on a single track, the gap comes from the lack of variety in the data rather than from the architecture; the next step is to retrain on all the team's runs. On the new track the four image models are within noise of each other (one seed: differences of about 0.02 are not meaningful): more frames (M2, M3) or a pretrained encoder (M4) do not help yet. M4 has the lowest angle error but also the lowest steering accuracy (`act_steer` 0.59, against 0.73 for M1). M3 was trained for 8 epochs instead of 15 because it is slower; with the cosine schedule this changes the whole learning-rate curve, not only the stopping point, so its row is not a like-for-like comparison.

## 9. Limitations

- The best epoch is selected on the validation track and reported on the same track, which is slightly optimistic; leave-one-track-out cross-validation (§4) avoids it by scoring the final epoch, and the final numbers come from the test tracks, evaluated once at the end (see *Test evaluation* in §4).
- One validation track (Ghost Valley 2), recorded by one player with clean runs only so far: few wrong-way frames, so the `wrong_way` scores are not meaningful until the planned messy runs are recorded.
- Label version: the results above use the current labels (thresholds scaled with the horizon, see [03_labels.md](03_labels.md)). The earlier single-track numbers (macro-F1 ≈ 0.81 on Mario Circuit 1) used the first version, with the same 15° / 60° thresholds at every horizon, and are not comparable. The labels were regenerated after the line-match fix (#14); the current results ([10_results.md](10_results.md)) use them. Classes absent from a validation set show `n/a` and are left out of macro-F1.
- M4 receives the 2×-pooled frames upsampled back to 112 × 256, so the ResNet sees an interpolated image rather than the real pixels. Loading the frames at full resolution (`factor=1`, `upsample=1`) would fix this but keeps 4× more pixels in memory (all frames are loaded at once), so it is left for later.
- Some tracks share a theme (Ghost Valley 1 / 2, the Bowser Castles, Mario Circuit 1 / 2), so holding one out can mean "unseen layout, seen theme". The test tracks cover both cases (Mario Circuit 2: seen theme; Vanilla Lake 1: new theme) and are reported separately.
- Loss weights, width and epochs are first choices, not tuned.
- GPU kernels (mps / cuda) are not bit-for-bit deterministic; small run-to-run differences are expected.
