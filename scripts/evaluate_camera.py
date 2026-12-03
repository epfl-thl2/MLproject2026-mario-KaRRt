"""Camera robustness test: score trained models on clean and camera-degraded validation frames.

    .venv/bin/python scripts/evaluate_camera.py cnn-s4-20261203-190000 cnn-s4-cam-20261203-200000

Each run is evaluated on its own validation runs (same split as in training), once on the clean
frames and once with the synthetic camera degradation of smk/augment.py applied to every sample
(fixed seed, so the test is repeatable). Prints one table and writes
runs/camera_eval.json. Compare a model trained with --camera-p against the same model without.
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from smk.dataset import REPO, SMKDataset
from smk.models import build_model
from smk.results import METRICS
from smk.training import TrainConfig, evaluate, load_split, pick_device

CKPT_DIR = REPO / "checkpoints"


def evaluate_run(name: str, camera_p: float, seed: int, device: torch.device) -> dict:
    ckpt = torch.load(CKPT_DIR / name / "best.pt", map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    if cfg.model == "constant":
        raise SystemExit(f"{name}: the constant baseline ignores the image, nothing to test")
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    _, val_runs = load_split(cfg)
    loader = DataLoader(SMKDataset(val_runs, cfg.n_stack, camera_p=camera_p), batch_size=256)
    torch.manual_seed(seed)                       # repeatable degradations
    return evaluate(model, loader, device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run names under checkpoints/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = pick_device(args.device)

    results = {}
    for name in args.runs:
        results[name] = {cond: evaluate_run(name, camera_p, args.seed, device)
                         for cond, camera_p in (("clean", 0.0), ("camera", 1.0))}
    (REPO / "runs").mkdir(exist_ok=True)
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
