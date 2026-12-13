"""Train and evaluate a model on the recorded runs.

    .venv/bin/python scripts/train.py --model constant
    .venv/bin/python scripts/train.py --model cnn --n-stack 1
    .venv/bin/python scripts/train.py --model cnn --n-stack 4
    .venv/bin/python scripts/train.py --model gru --n-stack 8
    .venv/bin/python scripts/train.py --model pretrained --encoder resnet18

M0 = constant baseline, M1 = CNN on 1 frame, M2 = CNN on 4 stacked frames, M3 = CNN per frame + GRU,
M4 = frozen ImageNet encoder + trained heads (smk/models.py). --camera-p adds the synthetic camera
degradation of smk/augment.py to the training samples. By default (--split tracks) the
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

from smk.dataset import REPO, TURN_CLASSES  # noqa: E402
from smk.models import ENCODERS, HEADS, MAIN_HEAD, MODELS, build_model, count_parameters  # noqa: E402
from smk.training import TrainConfig, fit, load_split, seed_everything  # noqa: E402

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
    p.add_argument("--camera-p", type=float, default=defaults.camera_p,
                   help="synthetic camera degradation probability (smk/augment.py)")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--device", default=defaults.device, help="auto, mps, cuda or cpu")
    p.add_argument("--split", choices=["tracks", "runs"], default=defaults.split,
                   help="tracks: frozen train / val tracks (configs/splits.json); "
                        "runs: validation runs chosen among the train-track runs")
    p.add_argument("--max-runs-per-track", type=int, metavar="N",
                   help="about N training runs per track: every human run, bot runs (random, drawn with --seed) "
                        "up to N")
    p.add_argument("--players", nargs="+", metavar="PLAYER",
                   help="train only on these players' runs (data/raw/<player>/), e.g. rita kenza rihab to leave out "
                        "bot runs; validation always uses every human player's runs")
    p.add_argument("--train-tracks", nargs="+", metavar="TRACK",
                   help="train only on these train tracks (default: all), e.g. to measure the effect of the "
                        "number of training tracks; validation is unchanged")
    p.add_argument("--balance-tracks", action="store_true",
                   help="sample so every training track counts the same per epoch")
    p.add_argument("--holdout-track", metavar="TRACK",
                   help="leave-one-track-out: validate on this train / val track, train on the others "
                        "(see scripts/cross_validate.py)")
    p.add_argument("--val-runs", nargs="+", metavar="RUN", default=[],
                   help="with --split runs: validation run names "
                        "(default: 20%% of the runs at random, not recommended)")
    p.add_argument("--name", help="run name (default: <model>-s<n_stack>-<timestamp>)")
    args = p.parse_args()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in fields})
    if cfg.split == "tracks" and cfg.val_runs:
        p.error("--val-runs only applies to --split runs (--split tracks validates on the val tracks)")
    if cfg.holdout_track and cfg.split != "tracks":
        p.error("--holdout-track only applies to --split tracks")
    return cfg, args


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
    lines.append(f"  {'road_margin':14} MAE {val['road_margin']['mae']:.2f} tiles")
    if "steer_to_line_8" in val:                  # runs trained before Dec 8 have no steering head
        m = val["steer_to_line_8"]
        lines.append(f"  {'steer_to_line_8':14} MAE {m['mae_deg']:.1f} deg  side acc {m['side_acc']:.3f}"
                     f"  side acc where the guidance uses it {m.get('side_acc_guided', float('nan')):.3f}")
    lines.append(f"  {'act_steer':14} acc {val['act_steer']['accuracy']:.3f}  "
                 f"macro-F1 {val['act_steer']['macro_f1']:.3f}")
    return "\n".join(lines)


def main() -> None:
    cfg, args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    seed_everything(cfg.seed)
    label = cfg.encoder if cfg.model == "pretrained" else cfg.model
    suffix = (("-cam" if cfg.camera_p else "") + (f"-max{cfg.max_runs_per_track}" if cfg.max_runs_per_track else "")
              + ("-bal" if cfg.balance_tracks else "") + (f"-{'+'.join(sorted(cfg.players))}" if cfg.players else "")
              + (f"-ho{cfg.holdout_track}" if cfg.holdout_track else "")
              + (f"-t{len(cfg.train_tracks)}" if cfg.train_tracks else ""))
    name = args.name or f"{label}-s{cfg.n_stack}{suffix}-{dt.datetime.now():%Y%m%d-%H%M%S}"

    try:
        train_runs, val_runs = load_split(cfg)
    except ValueError as err:
        raise SystemExit(str(err)) from None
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
