"""Train and evaluate a model on the recorded runs.

    .venv/bin/python scripts/train.py --model constant
    .venv/bin/python scripts/train.py --model cnn --n-stack 1
    .venv/bin/python scripts/train.py --model cnn --n-stack 4
    .venv/bin/python scripts/train.py --model gru --n-stack 8
    .venv/bin/python scripts/train.py --model pretrained --encoder resnet18

M0 = constant baseline, M1 = CNN on 1 frame, M2 = CNN on 4 stacked frames, M3 = CNN per frame + GRU,
M4 = frozen ImageNet encoder + trained heads (smk/models.py). By default (--split tracks) the
model trains on the train tracks of configs/splits.json and is validated on the val tracks; runs on
the test tracks are never loaded. --split runs validates on chosen runs of the train tracks:

    VAL=(20261124-153813 20261124-164733 20261124-183442)
    .venv/bin/python scripts/train.py --model cnn --split runs --val-runs "${VAL[@]}"

The array form works in both zsh and bash (a plain string variable is not split into words by zsh).

Outputs (git-ignored):
    runs/train/<name>/      config.json, metrics.jsonl (every epoch), summary.json (best epoch),
                            confusion_<head>.png
    checkpoints/<name>/     best.pt (weights of the best epoch by validation macro-F1)
"""
import argparse
import dataclasses
import datetime as dt
import logging
from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from smk import splits  # noqa: E402
from smk.dataset import (REPO, TURN_CLASSES, Run, find_runs, load_runs, split_by_run,  # noqa: E402
                         split_by_track_lists)
from smk.models import ENCODERS, HEADS, MAIN_HEAD, MODELS, build_model, count_parameters  # noqa: E402
from smk.training import TrainConfig, fit, seed_everything  # noqa: E402

log = logging.getLogger("train")


def parse_args() -> tuple[TrainConfig, argparse.Namespace]:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, default=defaults.model)
    p.add_argument("--n-stack", type=int, default=defaults.n_stack, help="frames per sample (history)")
    p.add_argument("--width", type=int, default=defaults.width, help="cnn / gru: channels of the first conv layer")
    p.add_argument("--dropout", type=float, default=defaults.dropout)
    p.add_argument("--hidden", type=int, default=defaults.hidden, help="gru: hidden size; pretrained: MLP size")
    p.add_argument("--encoder", choices=ENCODERS, default=defaults.encoder, help="pretrained: ImageNet encoder")
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--mirror-p", type=float, default=defaults.mirror_p,
                   help="mirror augmentation probability")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--device", default=defaults.device, help="auto, mps, cuda or cpu")
    p.add_argument("--split", choices=["tracks", "runs"], default=defaults.split,
                   help="tracks: frozen train / val tracks (configs/splits.json); "
                        "runs: validation runs chosen among the train-track runs")
    p.add_argument("--val-runs", nargs="+", metavar="RUN", default=[],
                   help="with --split runs: validation run names "
                        "(default: 20%% of the runs at random, not recommended)")
    p.add_argument("--name", help="run name (default: <model>-s<n_stack>-<timestamp>)")
    args = p.parse_args()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in fields})
    if cfg.split == "tracks" and cfg.val_runs:
        p.error("--val-runs only applies to --split runs (--split tracks validates on the val tracks)")
    return cfg, args


def load_split(cfg: TrainConfig) -> tuple[list[Run], list[Run]]:
    """(train, val) runs. Test-track runs are never loaded, so they cannot leak into training."""
    train_tracks, val_tracks = splits.tracks("train"), splits.tracks("val")
    if cfg.split == "tracks":
        train_runs, val_runs = split_by_track_lists(load_runs(find_runs(tracks=train_tracks + val_tracks)),
                                                    train_tracks, val_tracks)
        if not train_runs or not val_runs:
            raise SystemExit(f"need runs on both the train tracks {train_tracks} and the val tracks "
                             f"{val_tracks} (with frames and labels: make_labels.py + rerender.py)")
        return train_runs, val_runs
    runs = load_runs(find_runs(tracks=train_tracks))
    if len(runs) < 2:
        raise SystemExit("need at least 2 runs with frames and labels (make_labels.py + rerender.py)")
    if not cfg.val_runs:
        log.warning("no --val-runs given: random validation split (may contain no hard scenarios)")
    return split_by_run(runs, seed=cfg.seed, val_names=cfg.val_runs or None)


def save_confusion(cm: np.ndarray, classes: list[str], title: str, path) -> None:
    """Row-normalised confusion matrix (each row = 100 % of that true class)."""
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{rates[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(val: dict) -> str:
    lines = []
    for name in (f"turn_class_{d}" for d in (8, 16, 32)):
        m = val[name]
        recall = ", ".join(f"{c} {r:.0%}" if n else f"{c} n/a"       # n/a: class absent from validation
                           for c, r, n in zip(TURN_CLASSES, m["recall"], m["support"], strict=True))
        lines.append(f"  {name:14} macro-F1 {m['macro_f1']:.3f}  acc {m['accuracy']:.3f}  | recall: {recall}")
    for name in ("turn_ahead_8", "turn_ahead_16", "turn_ahead_32"):
        lines.append(f"  {name:14} MAE {val[name]['mae_deg']:.1f} deg")
    for name in ("turn_warning", "wrong_way"):
        m = val[name]
        lines.append(f"  {name:14} F1 {m['f1']:.3f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}"
                     f"  (positives {m['positive_rate']:.1%})")
    lines.append(f"  {'act_steer':14} acc {val['act_steer']['accuracy']:.3f}  "
                 f"macro-F1 {val['act_steer']['macro_f1']:.3f}")
    return "\n".join(lines)


def main() -> None:
    cfg, args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    seed_everything(cfg.seed)
    label = cfg.encoder if cfg.model == "pretrained" else cfg.model
    name = args.name or f"{label}-s{cfg.n_stack}-{dt.datetime.now():%Y%m%d-%H%M%S}"

    train_runs, val_runs = load_split(cfg)
    for part, part_runs in (("train", train_runs), ("val", val_runs)):
        per_track = sorted(Counter(r.track for r in part_runs).items())
        log.info("%s: %d runs, %d samples | %s", part, len(part_runs), sum(len(r) for r in part_runs),
                 ", ".join(f"{t} {n}" for t, n in per_track))

    model = build_model(cfg, train_runs)
    log.info("model %s, %d trainable parameters", cfg.model, count_parameters(model))

    out_dir, ckpt_dir = REPO / "runs" / "train" / name, REPO / "checkpoints" / name
    val = fit(model, train_runs, val_runs, cfg, out_dir, ckpt_dir, HEADS)

    for d in (8, 16, 32):
        head = f"turn_class_{d}"
        save_confusion(np.array(val[head]["confusion"]), TURN_CLASSES,
                       f"{name} | {head} (validation)", out_dir / f"confusion_{head}.png")
    print(f"\n{name}: best validation metrics (selection: {MAIN_HEAD} macro-F1; "
          f"macro-F1 averages the classes present, n/a = class absent from validation)\n{report(val)}")
    print(f"\noutputs: {out_dir}\ncheckpoint: {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
