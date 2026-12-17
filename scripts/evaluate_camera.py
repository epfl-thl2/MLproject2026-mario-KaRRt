"""Camera robustness test: score trained models on clean, synthetically degraded and phone frames.

    # synthetic only: each model's own validation runs, clean vs smk.augment degradation
    .venv/bin/python scripts/evaluate_camera.py m2-final m2-cam-final

    # real camera: the runs written by scripts/align_camera.py (data/camera), all or by name
    .venv/bin/python scripts/evaluate_camera.py m2-final m2-cam-final --runs
    .venv/bin/python scripts/evaluate_camera.py m2-final path/to/model.pt --runs 20261208-150000

A model is a run name under checkpoints/ (its best.pt) or a path to a checkpoint or an exported
model.pt. Without --runs, each model is evaluated on its own validation runs (same split as in
training), once clean and once with the synthetic camera degradation (fixed seed).

With --runs, every model is evaluated on the same camera runs in three conditions, on exactly the
same samples (paired):
    clean      the replayed emulator frames
    phone      the phone frames aligned to them
    synthetic  the clean frames with the synthetic degradation (fixed seed)
F1@16 ±4f also counts a turn prediction as right when it matches the label within ±4 emulator
frames (one sample at stride 4), since the phone frames are aligned to about a frame. The table
has one line per model, condition and track (the seen and the held-out track) plus "all".

Writes runs/camera_eval.json (synthetic) or runs/camera_eval_phone.json (--runs).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from smk.dataset import DEFAULT_FACTOR, IGNORE, REPO, SMKDataset, find_runs, load_run
from smk.results import METRICS
from smk.training import class_metrics, evaluate, head_metrics, load_checkpoint, load_split, pick_device, predict

CKPT_DIR = REPO / "checkpoints"
CAMERA_DIR = REPO / "data" / "camera"
TOLERANCE_FRAMES = 4                      # emulator frames, for F1@16 ±4f
CONDITIONS = (("clean", "clean", 0.0), ("phone", "phone", 0.0), ("synthetic", "clean", 1.0))
PHONE_COLUMNS = [("F1@16", "turn_class_16", "macro_f1"), ("F1@16 ±4f", "turn_class_16", "macro_f1_tol"),
                 ("warn F1", "turn_warning", "f1"), ("wrong-way F1", "wrong_way", "f1"),
                 ("margin MAE", "road_margin", "mae"), ("MAE steer (deg)", "steer_to_line_8", "mae_deg")]


def model_path(name: str) -> Path:
    path = Path(name)
    return path if path.suffix in (".pt", ".pth") and path.exists() else CKPT_DIR / name / "best.pt"


def load_model(name: str):
    """(model, config, heads, pooling factor) of a run name, checkpoint or exported model."""
    path = model_path(name)
    try:
        model, cfg, heads = load_checkpoint(path)
    except (ValueError, FileNotFoundError) as err:
        raise SystemExit(f"{name}: {err}") from err
    stored = torch.load(path, map_location="cpu", weights_only=True).get("preprocess", {})
    return model, cfg, heads, stored.get("factor", DEFAULT_FACTOR)


def evaluate_run(name: str, camera_p: float, seed: int, device: torch.device) -> dict:
    model, cfg, heads, _ = load_model(name)
    model.to(device)
    _, val_runs = load_split(cfg)
    loader = DataLoader(SMKDataset(val_runs, cfg.n_stack, camera_p=camera_p), batch_size=256)
    torch.manual_seed(seed)                       # repeatable degradations
    return evaluate(model, loader, device, heads)


# --------------------------------------------------------------------------- real camera (--runs)

def camera_runs(names, camera_dir: Path, factor: int) -> dict[str, dict]:
    """{name: {"clean": Run, "phone": Run}} of the aligned runs (all if ``names`` is empty)."""
    raw, labels = camera_dir / "raw", camera_dir / "labels"
    found = {(f.player, f.name): f for f in find_runs(raw, labels, players=["clean", "phone"])}
    available = sorted({n for p, n in found if p == "phone"})
    names = names or available
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise SystemExit(f"no aligned camera run {unknown} under {raw} (scripts/align_camera.py); "
                         f"available: {available}")
    runs = {}
    for n in names:
        if ("clean", n) not in found:
            raise SystemExit(f"{n}: phone run without its clean run; rerun scripts/align_camera.py")
        pair = {p: load_run(found[(p, n)], factor=factor) for p in ("clean", "phone")}
        if not np.array_equal(pair["clean"].frame_idx, pair["phone"].frame_idx) or \
                not np.array_equal(pair["clean"].valid, pair["phone"].valid):
            raise SystemExit(f"{n}: clean and phone runs are not on the same frames")
        runs[n] = pair
    return runs


def tolerant_targets(y_true: np.ndarray, y_pred: np.ndarray, run_ids: np.ndarray, positions: np.ndarray,
                     radius: int) -> np.ndarray:
    """Targets where a prediction counts as right if it equals the label of any sample within
    ``radius`` samples of the same run (labels of ignored samples do not count)."""
    out = y_true.copy()
    lookup = {(r, i): t for r, i, t in zip(run_ids, positions, y_true)}
    for k, (r, i, p) in enumerate(zip(run_ids, positions, y_pred)):
        if out[k] != IGNORE and out[k] != p and any(lookup.get((r, i + d)) == p for d in range(-radius, radius + 1)):
            out[k] = p
    return out


def score(model, runs, n_stack, heads, camera_p, seed, device, stride) -> dict:
    """Metrics over ``runs`` (as evaluate(), from one pass of the model) plus F1@16 within ±TOLERANCE_FRAMES."""
    dataset = SMKDataset(runs, n_stack, camera_p=camera_p)
    loader = DataLoader(dataset, batch_size=256)
    torch.manual_seed(seed)                       # repeatable degradations
    preds, trues = predict(model, loader, device, heads)
    metrics = head_metrics(preds, trues, heads)
    head = next(h for h in heads if h.name == "turn_class_16")
    y = tolerant_targets(trues[head.name], preds[head.name], dataset.index[:, 0], dataset.index[:, 1],
                         max(1, TOLERANCE_FRAMES // stride))
    keep = y != IGNORE
    metrics[head.name]["macro_f1_tol"] = class_metrics(y[keep], preds[head.name][keep], head.n_classes)["macro_f1"]
    return metrics


def evaluate_phone(models, names, seed, device, camera_dir: Path, stride: int) -> dict:
    results = {}
    for name in models:
        model, cfg, heads, factor = load_model(name)
        model.to(device)
        runs = camera_runs(names, camera_dir, factor)
        by_track = {}
        for pair in runs.values():
            by_track.setdefault(pair["clean"].track, []).append(pair)
        groups = {"all": list(runs.values())} | by_track
        results[name] = {
            cond: {group: score(model, [pair[source] for pair in pairs], cfg.n_stack, heads, camera_p, seed,
                                device, stride)
                   for group, pairs in groups.items()}
            for cond, source, camera_p in CONDITIONS}
        results[name]["runs"] = sorted(runs)
        results[name]["samples"] = {g: sum(len(p["clean"]) for p in pairs) for g, pairs in groups.items()}
    return results


def label(name: str) -> str:
    """Short table label: a run name as is, a file as <folder>/<file>."""
    path = Path(name)
    return f"{path.parent.name}/{path.name}" if path.suffix in (".pt", ".pth") else name


def print_phone_table(results: dict) -> None:
    header = ["model", "frames", "track", "samples"] + [c[0] for c in PHONE_COLUMNS]
    print("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for name, res in results.items():
        for cond, _, _ in CONDITIONS:
            for group, val in res[cond].items():
                cells = [label(name), cond, group, str(res["samples"][group])]
                cells += [f"{val[h][k]:.3f}" if h in val and k in val[h] else "–" for _, h, k in PHONE_COLUMNS]
                print("| " + " | ".join(cells) + " |")


# --------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="run names under checkpoints/, or paths to .pt files")
    p.add_argument("--runs", nargs="*", metavar="RUN",
                   help="evaluate on the aligned camera runs (all if no name is given)")
    p.add_argument("--camera-dir", type=Path, default=CAMERA_DIR)
    p.add_argument("--stride", type=int, default=4, help="stride of the camera runs' frames")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = pick_device(args.device)
    (REPO / "runs").mkdir(exist_ok=True)

    if args.runs is not None:
        results = evaluate_phone(args.models, args.runs, args.seed, device, args.camera_dir, args.stride)
        (REPO / "runs" / "camera_eval_phone.json").write_text(json.dumps(results, indent=2))
        print_phone_table(results)
        return

    results = {}
    for name in args.models:
        results[name] = {cond: evaluate_run(name, camera_p, args.seed, device)
                         for cond, camera_p in (("clean", 0.0), ("camera", 1.0))}
    (REPO / "runs" / "camera_eval.json").write_text(json.dumps(results, indent=2))

    columns = [c for c in METRICS if c[0] in ("F1@16", "warn F1", "MAE@16 (deg)")]
    header = ["run", "frames"] + [c[0] for c in columns]
    print("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for name, by_cond in results.items():
        for cond, val in by_cond.items():
            cells = [name, cond] + [f"{val[head][key]:.3f}" for _, head, key in columns]
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
