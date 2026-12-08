# Dataset loader

*Code: `smk/dataset.py`. Check: `scripts/check_dataset.py`. Tests: `tests/test_dataset.py` (synthetic runs, no ROM needed).*

Turns recorded runs into training samples for the vision models: frames paired with the RAM labels of [03_labels.md](03_labels.md).

```bash
.venv/bin/python scripts/make_labels.py data/raw          # labels  (60 Hz)
.venv/bin/python scripts/rerender.py data/raw --stride 4  # frames  (15 Hz)
.venv/bin/python scripts/check_dataset.py                 # sizes, class balance, sample images
```

```python
from torch.utils.data import DataLoader
from smk.dataset import SMKDataset, class_weights, load_runs, split_by_run

runs = load_runs()                                    # every run with frames + labels
train, val = split_by_run(runs, val_names=["20261124-153813", "20261124-200855"])
train_ds = SMKDataset(train, n_stack=4, mirror_p=0.5)
weights = class_weights(train, "turn_class_16", mirror=True)
loader = DataLoader(train_ds, batch_size=64, shuffle=True)
```

## 1. Alignment

Frames are re-rendered every 4th frame (15 Hz); labels exist for every 60 Hz frame. Each frames file stores `frame_idx`, the 60 Hz index of every frame, which selects the label row: alignment is exact, not inferred from the stride.

**HUD masking.** Before downsampling, the top band of the frame (full-resolution rows 0–23, all columns) is blacked out (`mask_hud=True`). It contains the lap counter and the race timer (rows 4–22, columns 146–240). On a single track the timer reveals the position in the lap, so a model could memorize turns by time instead of reading the road. The whole band is masked, not only the box, so that mirrored images look the same as originals there; the road starts below row ~24, so no road is lost (only sky, hills and treetops).

Frames are average-pooled by `factor` (default 2: 112×256 → 56×128). The whole Mario Circuit 1 dataset of 23 runs (~36k frames) then takes ~0.8 GB in memory.

## 2. Masks

| Mask | Rule | Applies to |
|---|---|---|
| `valid` | racing frame, after the kart first moves (`drop_start_idle=True`) | which frames are samples (earlier frames can still appear in a stack) |
| `geo` | valid and \|lateral offset\| ≤ `max_offset` (10 tiles) | `turn_class_*`, `turn_ahead_*`, `turn_warning` |
| `bc` | valid, not Tab-flagged, optionally on a lap ≥ `min_lap_on_road` on road | `act_steer`, `act_accel`, `act_brake` |

- Far from the line, "the turn ahead" is ambiguous (03_labels.md §4), so those geometry targets are ignored; `steer_needed_*`, `road_margin` and `wrong_way` stay valid.
- **Tab-flagged frames are kept for geometry targets.** Their labels are correct and they are the off-course, wrong-way and collision situations the copilot must handle. They are only removed from behaviour cloning ("do not copy these actions").
- The ~4 s countdown at the start of a run (kart standing still, speed ≤ 0.5 tiles/s) gives ~60 near-identical frames per run; they are not used as samples by default.
- Ignored targets are `IGNORE = -100` for class targets (PyTorch's default `ignore_index`) and NaN for float targets.

## 3. Samples

`SMKDataset(runs, n_stack, mirror_p)` returns `(x, y)`:

- `x`: float tensor `(n_stack · 3, H, W)` in [0, 1], consecutive 15 Hz frames of the same run, oldest first (the first frame is repeated at the start of a run).
- `y`: dict of 0-d tensors: `turn_class_{8,16,32}` (5 classes), `turn_ahead_*`, `steer_needed_*` (rad), `turn_warning`, `wrong_way`, `road_margin`, `steer_to_line_8` (rad, + = right; NaN on wrong-way frames), `act_steer` (0 left / 1 none / 2 right), `act_accel`, `act_brake`.

**Extra per-frame values** (`Run.info`, not training targets and not mirrored): progress `s`, `lateral_offset`, `heading_error`, `speed`, `time_to_turn`, the next turn (`next_turn_dist` in tiles, `next_turn_dir` −1 left / +1 right, `next_turn_angle` in rad), `in_turn`, `surface_cat`, the Tab `flags` and the `geo` / `bc` masks. They are useful for analysis and for the guidance / audio side (see [03_labels.md](03_labels.md)).

## 4. Mirror augmentation

Flipping the image left-right and swapping left ↔ right in the labels (`turn_class`, `act_steer`; sign of `turn_ahead`, `steer_needed`, `steer_to_line_8`) produces a valid sample of a mirrored track. With `mirror_p = 0.5` it balances left and right turns: Mario Circuit 1 alone has ~46 % left / sharp-left vs ~8 % right / sharp-right frames at 16 tiles ahead. `class_weights(..., mirror=True)` gives the matching inverse-frequency weights. The flip is drawn with the torch RNG so `DataLoader` workers draw independent flips.

## 5. Splits

Always split whole runs, never frames: neighbouring frames are near-copies and would leak.

- `split_by_run(runs, val_names=[...])`: the validation runs chosen by name (unknown names raise). Use this to make sure validation contains the hard scenarios (recovery, wrong way, collisions); a random split can put them all in training.
- `split_by_run(runs, val_fraction, seed)`: random runs, as a fallback.
- `split_by_track(runs, test_tracks)`: leave-tracks-out, the main generalisation test once more tracks are recorded.
- `split_by_track_lists(runs, train_tracks, val_tracks)`: the runs of the given train and val tracks, every other track left out. `scripts/train.py` uses it with the frozen split of `smk/splits.py`.

## 6. Known limitations

- `max_offset = 10` tiles and the 0.5 mirror probability are first choices, to revisit with validation results.
- The lap-quality filter (`min_lap_on_road`) only affects behaviour cloning; whether to filter geometry targets as well is an experiment, not a default.
- The module does not import the emulator, so it can run where stable-retro is not installed (it needs numpy and scipy, plus PyTorch for `SMKDataset`).
