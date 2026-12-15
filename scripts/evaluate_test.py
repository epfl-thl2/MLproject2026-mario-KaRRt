"""Final evaluation on the frozen test tracks: run it ONCE, at the freeze, on the chosen model(s).

    .venv/bin/python scripts/evaluate_test.py checkpoints/m2-final/model.pt --final
    .venv/bin/python scripts/evaluate_test.py checkpoints/m2-final/model.pt checkpoints/m2-cam-final/model.pt --final

Scores exported models (scripts/export_model.py) on the human runs of the test tracks
(configs/splits.json: Mario Circuit 2, a theme seen in training, and Vanilla Lake 1, a new theme),
each track reported separately and both together, with the validation metrics (smk.results.METRICS)
and an "always straight" reference for F1. Frames and labels of the test runs must exist
(rerender.py / make_labels.py on their folders); nothing else in the repo loads them.

Safeguards, so the test set stays a test set:
    --final is required.
    Every evaluation is appended to runs/test/log.jsonl (time, model file hash, git commit, runs).
    If the log already has an entry, a new evaluation needs --again: repeats are possible, but
    deliberate and visible, and the report must say how many there were.

Writes runs/test/<time>.json (all metrics, per track and per run) and prints one table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from smk import splits
from smk.dataset import BOT_PLAYER, REPO, SMKDataset, find_runs, load_runs
from smk.results import METRICS
from smk.training import class_metrics, code_version, evaluate

OUT = REPO / "runs" / "test"
LOG = OUT / "log.jsonl"
MAIN = ("turn_class_16", "macro_f1")       # headline metric, also given per run


def test_files(found):
    """Human runs on the test tracks (the bot never records on them; skip it anyway)."""
    test = set(splits.tracks("test"))
    return [f for f in found if f.track in test and f.player != BOT_PLAYER]


def previous_evaluations() -> list[dict]:
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()] if LOG.exists() else []


def model_label(path: Path) -> str:
    """checkpoints/m2-final/model.pt -> 'm2-final'."""
    path = Path(path)
    return path.parent.name if path.name == "model.pt" and path.parent.name else path.stem


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def straight_reference(runs) -> dict:
    """Macro-F1 of always predicting STRAIGHT (class 0) for turn_class_16: the floor to beat."""
    y = np.concatenate([r.targets[MAIN[0]][r.valid] for r in runs])
    y = y[y >= 0].astype(int)
    return class_metrics(y, np.zeros_like(y), 5)


def score(predictor, runs, device) -> dict:
    heads = tuple(predictor.heads.values())
    loader = DataLoader(SMKDataset(runs, predictor.config.n_stack), batch_size=256)
    return evaluate(predictor.model, loader, device, heads)


def evaluate_model(predictor, runs_by_track: dict, device) -> dict:
    """Metrics per test track, over all test runs, and the headline metric per run."""
    all_runs = [r for runs in runs_by_track.values() for r in runs]
    out = {"tracks": {t: score(predictor, runs, device) for t, runs in runs_by_track.items()},
           "all": score(predictor, all_runs, device), "runs": {}}
    if MAIN[0] in predictor.heads:
        for r in all_runs:
            out["runs"][f"{r.track}/{r.player}/{r.name}"] = score(predictor, [r], device)[MAIN[0]][MAIN[1]]
    return out


def cell(metrics: dict, head: str, key: str) -> str:
    value = metrics.get(head, {}).get(key)
    return "–" if value is None or np.isnan(value) else f"{value:.3f}"


def table(results: dict, references: dict) -> str:
    header = ["model", "test track", "runs"] + [label for label, _, _ in METRICS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model, res in results.items():
        for track, metrics in [*res["tracks"].items(), ("all", res["all"])]:
            lines.append("| " + " | ".join([model_label(model), track, str(res["n_runs"][track])]
                                           + [cell(metrics, h, k) for _, h, k in METRICS]) + " |")
    for track, ref in references.items():
        cells = ["always straight", track, ""] + [f"{ref['macro_f1']:.3f}" if (h, k) == MAIN else ""
                                                  for _, h, k in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", type=Path, help="exported model.pt files")
    p.add_argument("--final", action="store_true", help="required: this looks at the test tracks")
    p.add_argument("--again", action="store_true", help="allow another evaluation after a logged one")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if not args.final:
        raise SystemExit("this evaluates on the frozen test tracks; pass --final only for the final evaluation")
    previous = previous_evaluations()
    if previous and not args.again:
        listed = "\n".join(f"  {e['time']}  {', '.join(m['path'] for m in e['models'])}" for e in previous)
        raise SystemExit(f"the test tracks were already evaluated ({LOG}):\n{listed}\n"
                         "pass --again to evaluate again (the report must say so)")

    from smk.inference import Predictor       # torch: only once the checks have passed
    predictors = {path: Predictor(path, args.device) for path in args.models}
    factors = {pr.factor for pr in predictors.values()}
    files = test_files(find_runs(tracks=splits.tracks("test")))
    if not files:
        raise SystemExit("no test runs with frames and labels: run make_labels.py and rerender.py on "
                         "their folders first (see the warning above)")

    runs_by_factor = {f: load_runs(files, factor=f) for f in factors}
    references, results = {}, {}
    for path, predictor in predictors.items():
        runs = runs_by_factor[predictor.factor]
        by_track = {t: [r for r in runs if r.track == t] for t in splits.tracks("test")}
        by_track = {t: rs for t, rs in by_track.items() if rs}
        res = evaluate_model(predictor, by_track, predictor.device)
        res["n_runs"] = {**{t: len(rs) for t, rs in by_track.items()}, "all": len(runs)}
        res["sha256"] = file_hash(path)
        results[str(path)] = res
        if not references:
            references = {t: straight_reference(rs) for t, rs in by_track.items()}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    code = code_version()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"time": stamp, "code": code, "test_tracks": splits.tracks("test"),
              "runs": [f"{f.player}/{f.state}/{f.name}" for f in files],
              "always_straight": references, "models": results}
    (OUT / f"{stamp}.json").write_text(json.dumps(report, indent=2))
    with LOG.open("a") as fh:
        fh.write(json.dumps({"time": stamp, "code": code, "result": f"{stamp}.json", "n_runs": len(files),
                             "models": [{"path": m, "sha256": r["sha256"]} for m, r in results.items()]})
                 + "\n")
    if code.get("dirty"):
        print("warning: the code had uncommitted changes; the report should use a run from a clean commit")
    print(table(results, references))
    print(f"\nEvaluation {len(previous) + 1} on the test tracks; written to {OUT / (stamp + '.json')}")


if __name__ == "__main__":
    main()
