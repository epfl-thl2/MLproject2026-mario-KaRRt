"""Export a trained model for the live loop and measure its inference latency.

    .venv/bin/python scripts/export_model.py --best
    .venv/bin/python scripts/export_model.py cnn-s4-20261203-190000

--best picks the run with the highest validation turn_class_16 macro-F1 among the runs trained
on the frozen track split (--split tracks), M0 and cross-validation runs excluded (a run that
holds out another track trains on the validation track). Writes, next to the checkpoint:

    checkpoints/<run>/model.pt       weights + config + head layout + validation metrics
                                     (load with smk.inference.Predictor)
    checkpoints/<run>/latency.json   time per predict() call (preprocessing + model), per device
"""
import argparse
import json
import time

import numpy as np
import torch

from smk.dataset import REPO
from smk.inference import Predictor, export
from smk.models import MAIN_HEAD
from smk.results import load_results

CKPT_DIR = REPO / "checkpoints"


def best_run() -> str:
    candidates = [r for r in load_results()
                  if r.config.get("split") == "tracks" and r.config["model"] != "constant"
                  and not r.config.get("holdout_track")]
    if not candidates:
        raise SystemExit("no finished run on the track split (train with scripts/train.py first)")
    best = max(candidates, key=lambda r: r.metric(MAIN_HEAD, "macro_f1"))
    print(f"best run: {best.name} ({best.label}, {MAIN_HEAD} macro-F1 {best.metric(MAIN_HEAD, 'macro_f1'):.3f})")
    return best.name


def measure_latency(model_path, device: str, n: int, warmup: int = 20) -> dict:
    """Median and 95th percentile of one predict() call on random screen frames, in ms."""
    predictor = Predictor(model_path, device=device)
    frames = np.random.default_rng(0).integers(0, 256, (n + warmup, 224, 256, 3), dtype=np.uint8)
    times = []
    for i, frame in enumerate(frames):
        start = time.perf_counter()
        predictor.predict(frame)              # returns CPU values, so GPU work is finished here
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return {"device": str(predictor.device), "calls": n, "median_ms": round(float(np.median(times)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?", help="run name under runs/train/ (or use --best)")
    p.add_argument("--best", action="store_true", help="export the best run on the track split")
    p.add_argument("--calls", type=int, default=300, help="timed predict() calls per device")
    args = p.parse_args()
    if bool(args.run) == args.best:
        p.error("give either a run name or --best")
    name = best_run() if args.best else args.run

    checkpoint = CKPT_DIR / name / "best.pt"
    if not checkpoint.exists():
        raise SystemExit(f"{checkpoint} not found")
    result = load_results([name])
    metrics = result[0].summary["val"] if result else {}
    model_path = export(checkpoint, CKPT_DIR / name / "model.pt", metrics)
    print(f"exported {model_path}")

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) \
        + (["cuda"] if torch.cuda.is_available() else [])
    latency = [measure_latency(model_path, d, args.calls) for d in devices]
    (CKPT_DIR / name / "latency.json").write_text(json.dumps(latency, indent=2))
    budget_ms = 1000 / 15
    for row in latency:
        print(f"  {row['device']:5} median {row['median_ms']:6.2f} ms  p95 {row['p95_ms']:6.2f} ms  "
              f"(budget at 15 Hz: {budget_ms:.0f} ms per frame)")


if __name__ == "__main__":
    main()
