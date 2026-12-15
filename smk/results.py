"""Collect training runs (runs/train/<name>/summary.json) and compare them across seeds.

A *group* is a set of runs with the same configuration AND the same code (git commit + whether
it had uncommitted changes, saved by smk.training.code_version) except the seed and the device;
the comparison reports the mean and standard deviation of each metric over the seeds of a group.
Runs from different code are never averaged together, even with identical settings.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smk.dataset import REPO

TRAIN_DIR = REPO / "runs" / "train"
NOT_IN_GROUP_KEY = {"seed", "device"}

# (column label, head, metric) of the comparison table
METRICS = [
    ("F1@8", "turn_class_8", "macro_f1"),
    ("F1@16", "turn_class_16", "macro_f1"),
    ("F1@32", "turn_class_32", "macro_f1"),
    ("acc@16", "turn_class_16", "accuracy"),
    ("warn F1", "turn_warning", "f1"),
    ("MAE@16 (deg)", "turn_ahead_16", "mae_deg"),
    ("wrong-way F1", "wrong_way", "f1"),
    ("steer acc", "act_steer", "accuracy"),
    ("MAE steer (deg)", "steer_to_line_8", "mae_deg"),
    ("steer side acc", "steer_to_line_8", "side_acc"),
    ("steer side acc (guided)", "steer_to_line_8", "side_acc_guided"),
]


EPOCHS = ("best", "final")


@dataclass
class RunResult:
    """One finished run. ``summary`` is summary.json (the best epoch, picked on the validation
    set); ``final`` holds the validation metrics of the last epoch (last line of metrics.jsonl),
    for comparisons where picking the epoch on the validation set would be optimistic."""
    name: str
    config: dict
    summary: dict
    final: dict | None = None

    @property
    def group_key(self) -> str:
        cfg = {k: v for k, v in self.config.items() if k not in NOT_IN_GROUP_KEY}
        return json.dumps(cfg, sort_keys=True)

    @property
    def label(self) -> str:
        """e.g. 'cnn-s4 @e840aa4' or 'resnet18-s1-cam [GhostValley1] @e840aa4' ('+dirty' = uncommitted
        changes, no '@' = code not recorded, '-cam' = camera augmentation, '-max4' = at most 4 training
        runs per track, '-bal' = track-balanced sampling, '-kenza+rita' = only those players' runs,
        '-t4' = trained on 4 of the train tracks, [track] = held-out track)."""
        cfg = self.config
        code = cfg.get("code") or {}
        commit = f" @{code['commit'][:7]}" if code.get("commit") else ""
        dirty = "+dirty" if code.get("dirty") else ""
        model = cfg.get("encoder", "pretrained") if cfg["model"] == "pretrained" else cfg["model"]
        options = ("-cam" if cfg.get("camera_p") else "") \
            + (f"-max{cfg['max_runs_per_track']}" if cfg.get("max_runs_per_track") else "") \
            + ("-bal" if cfg.get("balance_tracks") else "") \
            + (f"-{'+'.join(sorted(cfg['players']))}" if cfg.get("players") else "") \
            + (f"-t{len(cfg['train_tracks'])}" if cfg.get("train_tracks") else "")
        holdout = f" [{cfg['holdout_track']}]" if cfg.get("holdout_track") else ""
        return f"{model}-s{cfg['n_stack']}{options}{holdout}{commit}{dirty}"

    def metric(self, head: str, key: str, epoch: str = "best") -> float:
        """Validation metric at the best epoch (picked on the validation set) or the final one;
        NaN for a head the run does not have (trained before the head existed)."""
        if epoch not in EPOCHS:
            raise ValueError(f"epoch must be one of {EPOCHS}, got {epoch!r}")
        if epoch == "final" and self.final is None:
            raise ValueError(f"{self.name} has no metrics.jsonl: the final epoch is unknown")
        val = self.summary["val"] if epoch == "best" else self.final
        return float(val.get(head, {}).get(key, np.nan))


def load_results(names=None, train_dir: Path = TRAIN_DIR) -> list[RunResult]:
    """Finished runs (those with a summary.json), optionally restricted to ``names``."""
    results = []
    for summary_path in sorted(Path(train_dir).glob("*/summary.json")):
        run_dir = summary_path.parent
        if names and run_dir.name not in names:
            continue
        config = json.loads((run_dir / "config.json").read_text())
        epochs_path = run_dir / "metrics.jsonl"
        lines = epochs_path.read_text().splitlines() if epochs_path.exists() else []
        final = json.loads(lines[-1])["val"] if lines else None
        results.append(RunResult(run_dir.name, config, json.loads(summary_path.read_text()), final))
    return results


def group_by_config(results: list[RunResult]) -> dict[str, list[RunResult]]:
    groups = defaultdict(list)
    for r in results:
        groups[r.group_key].append(r)
    return dict(groups)


def compare(results: list[RunResult], metrics=METRICS) -> list[dict]:
    """One row per configuration: label, seeds, and (mean, std) of every metric over the seeds."""
    rows = []
    for runs in group_by_config(results).values():
        row = {"label": runs[0].label, "seeds": sorted(r.config["seed"] for r in runs),
               "val_runs": runs[0].config.get("val_runs", [])}
        for column, head, key in metrics:
            values = np.array([r.metric(head, key) for r in runs])
            row[column] = (float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        rows.append(row)
    return sorted(rows, key=lambda row: row["label"])


def cell(column: str, mean: float, std: float | None = None) -> str:
    """One table cell (1 decimal for MAE columns, 3 otherwise); '–' for a metric the runs lack."""
    if np.isnan(mean):
        return "–"
    precision = 1 if column.startswith("MAE") else 3
    return f"{mean:.{precision}f}" + ("" if std is None else f" ± {std:.{precision}f}")


def format_table(rows: list[dict], metrics=METRICS) -> str:
    """Markdown table with mean ± std over seeds."""
    header = ["model", "seeds"] + [column for column, _, _ in metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["label"], str(len(row["seeds"]))]
        for column, _, _ in metrics:
            mean, std = row[column]
            cells.append(cell(column, mean, std if len(row["seeds"]) > 1 else None))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cross_validation(results: list[RunResult], metrics=METRICS, epoch: str = "final") -> dict:
    """Leave-one-track-out summary of runs trained with ``--holdout-track``.

    ``epoch="final"`` (default) scores the last epoch: the held-out track is then only used for
    scoring. ``epoch="best"`` scores the epoch picked on the held-out track itself (optimistic).

    Per held-out track: the mean over its seeds. Overall: mean and standard deviation over the
    tracks of those per-track means, so every track counts the same whatever its number of runs.
    All runs must share one configuration (same settings and code, apart from track and seed).
    """
    by_track = defaultdict(list)
    for r in results:
        if not r.config.get("holdout_track"):
            raise ValueError(f"{r.name} was not trained with a held-out track")
        by_track[r.config["holdout_track"]].append(r)
    configs = {json.dumps({k: v for k, v in r.config.items() if k not in NOT_IN_GROUP_KEY | {"holdout_track"}},
                          sort_keys=True) for r in results}
    if len(configs) > 1:
        raise ValueError("the runs do not share one configuration (settings or code differ)")
    folds = {}
    for track, runs in sorted(by_track.items()):
        folds[track] = {"seeds": sorted(r.config["seed"] for r in runs)}
        for column, head, key in metrics:
            folds[track][column] = float(np.mean([r.metric(head, key, epoch) for r in runs]))
    overall = {}
    for column, _, _ in metrics:
        values = np.array([fold[column] for fold in folds.values()])
        overall[column] = (float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0)
    return {"label": results[0].label.split(" [")[0], "epoch": epoch, "folds": folds, "overall": overall}


def format_cross_validation(cv: dict, metrics=METRICS) -> str:
    """Markdown table: one row per held-out track (mean over seeds), then mean ± std over tracks."""
    header = ["held-out track", "seeds"] + [column for column, _, _ in metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for track, fold in cv["folds"].items():
        cells = [track, str(len(fold["seeds"]))]
        cells += [cell(column, fold[column]) for column, _, _ in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    cells = [f"**mean ± std over {len(cv['folds'])} tracks**", ""]
    for column, _, _ in metrics:
        value = cell(column, *cv["overall"][column])
        cells.append(value if value == "–" else f"**{value}**")
    lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
