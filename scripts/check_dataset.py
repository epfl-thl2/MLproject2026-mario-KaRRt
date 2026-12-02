"""Sanity check of the training data before any model is trained.

    .venv/bin/python scripts/check_dataset.py
    .venv/bin/python scripts/check_dataset.py --factor 2 --max-offset 10 --samples 8
    .venv/bin/python scripts/check_dataset.py --val-runs 20261124-153813 20261124-200855

Prints a per-run table (samples, Tab-flagged frames, mean signed offset from the reference line,
...), dataset sizes for a run-level train/val split, class balance and class weights. Saves
runs/dataset_check/samples.png: random samples with their labels, next to their mirrored version,
to check by eye that labels match what is on screen.
"""
import argparse
import logging

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from smk.dataset import (DEFAULT_FACTOR, DEFAULT_MAX_OFFSET, HORIZONS, IGNORE, REPO,  # noqa: E402
                         STEER_CLASSES, TURN_CLASSES, class_weights, find_runs, load_runs,
                         mirror_sample, split_by_run, summary)

OUT_DIR = REPO / "runs" / "dataset_check"


def per_run_table(runs):
    header = (f"{'run':16} {'track':14} {'samples':>7} {'flagged':>7} {'geo':>6} "
              f"{'mean offset':>11} {'|off|>3':>7} {'wrong way':>9}")
    rows = [header, "-" * len(header)]
    for r in runs:
        v = r.valid
        offset = r.info["lateral_offset"][v]
        rows.append(f"{r.name:16} {r.track:14} {len(r):7d} {int(r.info['flags'][v].sum()):7d} "
                    f"{r.info['geo'][v].mean():6.1%} {np.nanmean(offset):+11.2f} "
                    f"{np.mean(np.abs(offset) > 3):7.1%} {np.nanmean(r.targets['wrong_way'][v]):9.1%}")
    return "\n".join(rows)


def describe(y):
    """One-line-per-group text of a sample's main targets."""
    def name(value, names):
        return "--" if value == IGNORE else names[int(value)]

    classes = " ".join(f"{d}:{name(y[f'turn_class_{d}'], TURN_CLASSES)}" for d in HORIZONS)
    ahead = y["turn_ahead_16"]
    warn = y["turn_warning"]
    return (f"{classes}\n"
            f"ahead16={'--' if np.isnan(ahead) else f'{np.degrees(ahead):+.0f}°'}  "
            f"warn={'--' if np.isnan(warn) else int(warn)}  "
            f"steer={name(y['act_steer'], STEER_CLASSES)}  wrong_way={int(y['wrong_way'])}")


def sample_figure(runs, n_samples, seed):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(n_samples, 2, figsize=(10, 2.4 * n_samples), squeeze=False)
    for row in range(n_samples):
        run = runs[rng.integers(len(runs))]
        i = int(rng.choice(np.flatnonzero(run.valid)))
        y = {k: v[i] for k, v in run.targets.items()}
        frames, y_mirror = mirror_sample(run.frames[[i]], y)
        for col, (img, labels, tag) in enumerate([(run.frames[i], y, "original"),
                                                  (frames[0], y_mirror, "mirrored")]):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_title(f"{run.name} #{i} ({tag})\n{describe(labels)}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--factor", type=int, default=DEFAULT_FACTOR, help="downsampling factor")
    p.add_argument("--max-offset", type=float, default=DEFAULT_MAX_OFFSET,
                   help="tiles from the line beyond which geometry targets are ignored")
    p.add_argument("--val-runs", nargs="+", metavar="RUN",
                   help="validation run names (default: 20%% of the runs at random)")
    p.add_argument("--no-mask-hud", action="store_true", help="keep the HUD band (lap counter + timer)")
    p.add_argument("--keep-countdown", action="store_true",
                   help="keep the stationary frames before the kart first moves")
    p.add_argument("--samples", type=int, default=8, help="rows in samples.png")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    runs = load_runs(find_runs(), factor=args.factor, max_offset=args.max_offset,
                     mask_hud=not args.no_mask_hud, drop_start_idle=not args.keep_countdown)
    if not runs:
        raise SystemExit("no runs with frames and labels under data/: run make_labels.py and rerender.py")

    print(f"frames {runs[0].frames.shape[1:]} after x{args.factor} downsampling, "
          f"{sum(r.frames.nbytes for r in runs) / 1e6:.0f} MB in memory\n")
    print(per_run_table(runs), "\n")
    print(summary(runs, "all"))
    if len(runs) >= 2:
        train, val = split_by_run(runs, val_fraction=0.2, seed=args.seed, val_names=args.val_runs)
        print(summary(train, "train"))
        print(summary(val, "val"))
        print(f"  val runs: {[r.name for r in val]}")
        print("\nclass weights turn_class_16, no mirroring:   ", np.round(class_weights(train), 2))
        print("class weights turn_class_16, mirror p = 0.5:", np.round(class_weights(train, mirror=True), 2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = sample_figure(runs, args.samples, args.seed)
    fig.savefig(OUT_DIR / "samples.png", dpi=110)
    print(f"\nsaved {OUT_DIR / 'samples.png'}")


if __name__ == "__main__":
    main()
