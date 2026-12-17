"""Training and evaluation of the multi-head models (smk/models.py) on smk.dataset samples.

Losses skip masked targets (``IGNORE`` for class targets, NaN for float targets), so each head
only learns from the frames where its label is meaningful. Metrics come from scikit-learn, with
the class list always passed explicitly so every class is reported even when absent.
"""
from __future__ import annotations

import json
import logging
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from smk import splits
from smk.dataset import (BOT_PLAYER, IGNORE, REPO, Run, RunFiles, SMKDataset, cap_runs_per_track, class_weights,
                         find_runs, load_runs, split_by_run, split_by_track_lists, track_frame_weights)
from smk.guidance import CORRECT_ANGLE
from smk.models import HEADS, MAIN_HEAD, Head, build_model, head_layout, heads_from_layout, heads_in_state_dict

log = logging.getLogger(__name__)

ANGLE_HEADS = ("turn_ahead", "steer_to_line")   # regression heads in radians: MAE also in degrees
SIDE_DEADBAND = np.deg2rad(5)   # steer_to_line side accuracy: only frames where the line is clearly to one side
MAX_POS_WEIGHT = 20.0     # cap on the binary positive weight, so very rare targets do not dominate


# --------------------------------------------------------------------------- setup

def pick_device(name: str = "auto") -> torch.device:
    """'auto' = Apple GPU (mps) if available, else CUDA, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def code_version(repo: Path = REPO) -> dict:
    """Git commit of the code and whether it had uncommitted changes, saved with every run so
    results from different code are never compared as if they were the same configuration.
    Unknown (not a git checkout, git missing) -> {"commit": None, "dirty": None}."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
    try:
        return {"commit": git("rev-parse", "HEAD").strip(),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch. GPU kernels may still be slightly non-deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- losses

def masked_loss(head: Head, pred: torch.Tensor, target: torch.Tensor,
                balance: torch.Tensor | None = None) -> torch.Tensor | None:
    """Loss of one head over the non-masked samples of a batch; None if all are masked.

    ``balance`` is the class-weight vector of a class head or the ``pos_weight`` of a binary head
    (see ``make_balancing``); it is ignored for regression heads.
    """
    if head.kind == "class":
        keep = target != IGNORE
        if not keep.any():
            return None
        return F.cross_entropy(pred[keep], target[keep], weight=balance)
    keep = ~torch.isnan(target)
    if not keep.any():
        return None
    if head.kind == "binary":
        return F.binary_cross_entropy_with_logits(pred[keep], target[keep], pos_weight=balance)
    return F.smooth_l1_loss(pred[keep], target[keep])


def total_loss(outputs: dict, targets: dict, heads=HEADS, balancing: dict | None = None):
    """Weighted sum of the head losses. Returns (total, {head: loss value})."""
    balancing = balancing or {}
    total, parts = 0.0, {}
    for h in heads:
        loss = masked_loss(h, outputs[h.name], targets[h.name], balancing.get(h.name))
        if loss is not None:
            total = total + h.weight * loss
            parts[h.name] = float(loss.detach())
    return total, parts


# --------------------------------------------------------------------------- metrics

def class_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    """Accuracy, macro-F1, per-class precision / recall / F1 / support and the confusion matrix
    (rows = true class, columns = predicted class).

    Macro-F1 averages the F1 of the classes *present in y_true*, so rare classes count as much as
    frequent ones (a majority-class predictor gets a low macro-F1 despite a high accuracy) and a
    class absent from the validation data does not count as F1 = 0.
    """
    labels = np.arange(n_classes)
    if len(y_true) == 0:
        zeros = [0.0] * n_classes
        return {"accuracy": 0.0, "macro_f1": 0.0, "precision": zeros, "recall": zeros, "f1": zeros,
                "support": [0] * n_classes, "confusion": np.zeros((n_classes, n_classes), int).tolist()}
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro",
                                   zero_division=0)),
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
        "support": support.tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Precision, recall and F1 of the positive class, plus its rate in the data."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "positive_rate": float(np.mean(y_true)) if len(y_true) else 0.0}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, heads=HEADS):
    """Run the model over a loader. Returns ({head: predictions}, {head: targets}) as numpy,
    with class predictions as indices, binary as bool (logit > 0), regression as values."""
    model.eval()
    preds = {h.name: [] for h in heads}
    trues = {h.name: [] for h in heads}
    for x, y in loader:
        out = model(x.to(device))
        for h in heads:
            p = out[h.name].float().cpu()
            preds[h.name].append(p.argmax(-1) if h.kind == "class" else (p > 0) if h.kind == "binary" else p)
            trues[h.name].append(y[h.name])
    return ({k: torch.cat(v).numpy() for k, v in preds.items()},
            {k: torch.cat(v).numpy() for k, v in trues.items()})


def side_accuracy(pred: np.ndarray, true: np.ndarray, deadband: float = SIDE_DEADBAND) -> float:
    """Share of frames where the predicted bearing has the true sign (steer left vs right), over the
    frames where the line is more than ``deadband`` to one side: what the guidance's ``steer_side`` uses."""
    clear = np.abs(true) > deadband
    return float(np.mean(np.sign(pred[clear]) == np.sign(true[clear]))) if clear.any() else float("nan")


def guidance_uses_side(bearing: np.ndarray, road_margin: np.ndarray) -> np.ndarray:
    """Frames where the guidance turns ``steer_side`` into a message: off the road (``BACK``) or
    heading more than ``CORRECT_ANGLE`` away from the line (``NUDGE``)."""
    return (road_margin < 0) | (np.abs(bearing) > CORRECT_ANGLE)        # NaN compares False


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, heads=HEADS) -> dict:
    """Validation metrics for every head (masked targets excluded)."""
    preds, trues = predict(model, loader, device, heads)
    return head_metrics(preds, trues, heads)


def head_metrics(preds: dict, trues: dict, heads=HEADS) -> dict:
    """The metrics of ``evaluate`` from predictions and targets already computed (``predict``)."""
    metrics = {}
    for h in heads:
        p, t = preds[h.name], trues[h.name]
        if h.kind == "class":
            keep = t != IGNORE
            metrics[h.name] = class_metrics(t[keep], p[keep], h.n_classes)
        elif h.kind == "binary":
            keep = ~np.isnan(t)
            metrics[h.name] = binary_metrics(t[keep].astype(bool), p[keep].astype(bool))
        else:
            keep = ~np.isnan(t)
            mae = float(np.mean(np.abs(p[keep] - t[keep]))) if keep.any() else float("nan")
            metrics[h.name] = {"mae": mae}
            if h.name.startswith(ANGLE_HEADS):
                metrics[h.name]["mae_deg"] = float(np.degrees(mae))
            if h.name.startswith("steer_to_line"):
                metrics[h.name]["side_acc"] = side_accuracy(p[keep], t[keep])
                if "road_margin" in trues:            # the side where the copilot actually says it
                    used = keep & guidance_uses_side(t, trues["road_margin"])
                    metrics[h.name]["side_acc_guided"] = side_accuracy(p[used], t[used], deadband=0.0)
    return metrics


# --------------------------------------------------------------------------- training loop

@dataclass
class TrainConfig:
    model: str = "cnn"                  # "constant" (M0), "cnn" (M1 / M2 via n_stack), "gru" (M3),
                                        # "pretrained" (M4), see smk.models.build_model
    n_stack: int = 1
    width: int = 32                     # cnn / gru: channels of the first conv layer
    dropout: float = 0.2
    hidden: int = 128                   # gru: hidden state size; pretrained: MLP size
    encoder: str = "resnet18"           # pretrained: "resnet18" or "mobilenet_v3_small"
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    mirror_p: float = 0.5
    camera_p: float = 0.0               # probability of the synthetic camera degradation (smk.augment)
    seed: int = 0
    device: str = "auto"
    split: str = "tracks"               # "tracks" (frozen split, configs/splits.json) or "runs"
    holdout_track: str | None = None    # leave-one-track-out: validate on this train / val track
    max_runs_per_track: int | None = None   # ~this many training runs per track: all human, bots fill up
    balance_tracks: bool = False        # sample so every training track counts the same per epoch
    players: list[str] | None = None    # train only on these players' runs (folder names, e.g. "rita", "bot")
    train_tracks: list[str] | None = None   # train only on these train tracks (all by default)
    val_runs: list[str] = field(default_factory=list)


def load_split(cfg: TrainConfig) -> tuple[list[Run], list[Run]]:
    """(train, val) runs for ``cfg.split``, with about ``cfg.max_runs_per_track`` training runs
    per track (all human runs, bot runs drawn with ``cfg.seed``; smk.dataset.cap_runs_per_track).
    Test-track runs are never loaded, so they
    cannot leak into training or model selection.

    'tracks': runs of the train tracks / of the val tracks of the frozen split (smk.splits).
              With ``cfg.holdout_track`` (leave-one-track-out): validate on that track, train on
              the other train and val tracks. ``cfg.players`` only selects the *training* runs;
              validation always uses every human player's runs (never the bot's), so models
              trained on different players are scored on the same runs.
    'runs':   runs of the train tracks (only of ``cfg.players`` if given), validation =
              ``cfg.val_runs`` (random if empty).
    """
    train_runs, val_runs = _split_runs(cfg)
    if cfg.max_runs_per_track:
        train_runs = cap_runs_per_track(train_runs, cfg.max_runs_per_track, cfg.seed)
    return train_runs, val_runs


def _split_runs(cfg: TrainConfig) -> tuple[list[Run], list[Run]]:
    train_tracks, val_tracks = splits.tracks("train"), splits.tracks("val")
    if cfg.train_tracks:                      # a subset, e.g. to measure the effect of the number of tracks
        unknown = sorted(set(cfg.train_tracks) - set(train_tracks))
        if unknown:
            raise ValueError(f"{unknown} are not train tracks {train_tracks}")
        repeated = sorted({t for t in cfg.train_tracks if cfg.train_tracks.count(t) > 1})
        if repeated:
            raise ValueError(f"train_tracks lists {repeated} more than once")
        if cfg.holdout_track:
            raise ValueError("train_tracks and holdout_track cannot be combined")
        train_tracks = [t for t in train_tracks if t in cfg.train_tracks]
    if cfg.holdout_track:
        pool = train_tracks + val_tracks
        if cfg.split != "tracks":
            raise ValueError("a held-out track needs split='tracks'")
        if cfg.holdout_track not in pool:
            raise ValueError(f"{cfg.holdout_track!r} is not a train or val track {pool}; "
                             "test tracks are only used for the final evaluation")
        train_tracks = [t for t in pool if t != cfg.holdout_track]
        val_tracks = [cfg.holdout_track]
    if cfg.split == "tracks":
        files = select_files(find_runs(tracks=train_tracks + val_tracks), val_tracks, cfg.players)
        _require_train_tracks(cfg, {f.track for f in files if f.track in train_tracks})   # before loading frames
        train_runs, val_runs = split_by_track_lists(load_runs(files), train_tracks, val_tracks)
        if not train_runs or not val_runs:
            raise ValueError(f"need runs on both the train tracks {train_tracks} and the val tracks "
                             f"{val_tracks} (with frames and labels: make_labels.py + rerender.py)")
        return train_runs, val_runs
    if cfg.split != "runs":
        raise ValueError(f"unknown split {cfg.split!r}, expected 'tracks' or 'runs'")
    runs = load_runs(find_runs(tracks=train_tracks, players=cfg.players))
    if len(runs) < 2:
        raise ValueError("need at least 2 runs with frames and labels (make_labels.py + rerender.py)")
    if not cfg.val_runs:
        log.warning("no --val-runs given: random validation split (may contain no hard scenarios)")
    train_runs, val_runs = split_by_run(runs, seed=cfg.seed, val_names=cfg.val_runs or None)
    _require_train_tracks(cfg, {r.track for r in train_runs})
    return train_runs, val_runs


def _require_train_tracks(cfg: TrainConfig, tracks_with_runs: set[str]) -> None:
    """With ``cfg.train_tracks``, every selected track must keep a training run (after ``cfg.players``
    and the validation runs are taken out), so a run labelled -tN really trains on N tracks."""
    empty = sorted(set(cfg.train_tracks or []) - tracks_with_runs)
    if empty:
        raise ValueError(f"no training runs on {empty} (players: {cfg.players or 'all'}), "
                         f"so the run would train on fewer than the {len(cfg.train_tracks)} selected tracks")


def select_files(found: list[RunFiles], val_tracks, players=None) -> list[RunFiles]:
    """Runs to load for a track split: on the val tracks every human player's runs (never the
    bot's), whatever ``players`` is; on the other tracks only ``players``' runs (all if None)."""
    return [f for f in found
            if (f.player != BOT_PLAYER if f.track in val_tracks else not players or f.player in players)]


def track_balanced_sampler(dataset: SMKDataset) -> WeightedRandomSampler:
    """Draws samples (with replacement, ``len(dataset)`` per epoch) so that every track has the same
    expected number of samples, however many runs and frames it has."""
    tracks = np.array([dataset.runs[ri].track for ri in dataset.index[:, 0]])
    _, inverse, counts = np.unique(tracks, return_inverse=True, return_counts=True)
    weights = torch.as_tensor(1.0 / counts[inverse], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


def positive_weight(train_runs, key: str, cap: float = MAX_POS_WEIGHT, balance_tracks: bool = False) -> float:
    """negatives / positives of a binary target over valid, non-masked frames, in [1, cap];
    with ``balance_tracks``, under track-balanced sampling (every track weighs the same)."""
    run_weights = track_frame_weights(train_runs) if balance_tracks else [1.0] * len(train_runs)
    y = np.concatenate([r.targets[key][r.valid] for r in train_runs])
    w = np.concatenate([np.full(len(r), weight) for r, weight in zip(train_runs, run_weights)])
    keep = ~np.isnan(y)
    y, w = y[keep], w[keep]
    positives = float(w[y > 0].sum())
    if positives == 0:
        return 1.0
    return float(np.clip((w.sum() - positives) / positives, 1.0, cap))


def make_balancing(train_runs, heads=HEADS, mirror: bool = True, device=None, balance_tracks: bool = False) -> dict:
    """Loss balancing for every ``balanced`` head: inverse-frequency class weights for class heads
    (mirror-aware when mirroring is used), ``pos_weight`` for binary heads. With ``balance_tracks``
    the frequencies are those the track-balanced sampler produces, not those of the raw runs."""
    balancing = {}
    for h in heads:
        if not h.balanced:
            continue
        if h.kind == "class":
            value = class_weights(train_runs, h.name, mirror=mirror, balance_tracks=balance_tracks)
        elif h.kind == "binary":
            value = positive_weight(train_runs, h.name, balance_tracks=balance_tracks)
        else:
            raise ValueError(f"head {h.name}: balancing is only defined for class and binary heads")
        balancing[h.name] = torch.tensor(value, dtype=torch.float32, device=device)
    return balancing


def train_epoch(model, loader, optimizer, device, heads=HEADS, balancing=None) -> dict:
    """One pass over the training loader. Returns the mean loss per head and in total."""
    model.train()
    sums, counts = {}, {}
    for x, y in loader:
        x = x.to(device)
        y = {k: v.to(device) for k, v in y.items()}
        loss, parts = total_loss(model(x), y, heads, balancing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for k, v in {"total": float(loss.detach()), **parts}.items():
            sums[k] = sums.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}


def save_checkpoint(model: nn.Module, cfg: TrainConfig, epoch: int, heads, path: Path) -> None:
    """best.pt: weights, training config, epoch and head layout (so the model can be rebuilt
    even after ``HEADS`` changes)."""
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch,
                "heads": head_layout(heads)}, path)


def checkpoint_heads(ckpt: dict) -> tuple[Head, ...]:
    """Heads of a loaded checkpoint or model file: its stored layout, or for checkpoints saved
    before the layout was stored, the heads present in its weights."""
    return heads_from_layout(ckpt["heads"]) if "heads" in ckpt else heads_in_state_dict(ckpt["model"])


def load_checkpoint(path: Path) -> tuple[nn.Module, TrainConfig, tuple[Head, ...]]:
    """Model (on the CPU, in eval mode), training config and heads of a training checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**ckpt["config"])
    if cfg.model == "constant":
        raise ValueError(f"{path}: the constant baseline (M0) is rebuilt from the training runs, not loaded")
    heads = checkpoint_heads(ckpt)
    model = build_model(cfg, pretrained=False, heads=heads)    # the weights come from the checkpoint
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, heads


def fit(model: nn.Module, train_runs, val_runs, cfg: TrainConfig, out_dir: Path, ckpt_dir: Path,
        heads=HEADS) -> dict:
    """Train with AdamW, evaluate on validation after every epoch, keep the best epoch by
    ``MAIN_HEAD`` macro-F1. Writes config.json, metrics.jsonl and summary.json to ``out_dir`` and
    best.pt to ``ckpt_dir``. Returns the best validation metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    model.to(device)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "code": code_version()}, indent=2))

    train_set = SMKDataset(train_runs, cfg.n_stack, cfg.mirror_p, cfg.camera_p)
    sampler = track_balanced_sampler(train_set) if cfg.balance_tracks else None
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                              drop_last=True)
    val_loader = DataLoader(SMKDataset(val_runs, cfg.n_stack, mirror_p=0.0), batch_size=4 * cfg.batch_size)
    balancing = make_balancing(train_runs, heads, mirror=cfg.mirror_p > 0, device=device,
                               balance_tracks=cfg.balance_tracks)
    log.info("loss balancing: %s",
             {k: np.round(v.cpu().numpy().astype(float), 2).tolist() for k, v in balancing.items()})
    trainable = [p for p in model.parameters() if p.requires_grad]

    best, best_score = None, -1.0
    if not trainable:                       # M0: nothing to train, evaluate once
        best = {"epoch": 0, "val": evaluate(model, val_loader, device, heads)}
        save_checkpoint(model, cfg, 0, heads, ckpt_dir / "best.pt")
    else:
        optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        with open(out_dir / "metrics.jsonl", "w") as log_file:
            for epoch in range(1, cfg.epochs + 1):
                start = time.time()
                train_losses = train_epoch(model, train_loader, optimizer, device, heads, balancing)
                scheduler.step()
                val = evaluate(model, val_loader, device, heads)
                score = val[MAIN_HEAD]["macro_f1"]
                log_file.write(json.dumps({"epoch": epoch, "train_loss": train_losses, "val": val}) + "\n")
                log_file.flush()
                log.info("epoch %2d | loss %.3f | val %s macro-F1 %.3f acc %.3f | warning F1 %.3f | "
                         "ahead16 MAE %.1f deg | %.0fs", epoch, train_losses["total"], MAIN_HEAD, score,
                         val[MAIN_HEAD]["accuracy"], val["turn_warning"]["f1"],
                         val["turn_ahead_16"]["mae_deg"], time.time() - start)
                if score > best_score:
                    best_score, best = score, {"epoch": epoch, "val": val}
                    save_checkpoint(model, cfg, epoch, heads, ckpt_dir / "best.pt")

    summary = {"best_epoch": best["epoch"], "n_train_samples": len(train_loader.dataset),
               "n_val_samples": len(val_loader.dataset), "train_runs": [r.name for r in train_runs],
               "val_runs": [r.name for r in val_runs], "val": best["val"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return best["val"]
