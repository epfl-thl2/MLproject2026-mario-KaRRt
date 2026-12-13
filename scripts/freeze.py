"""The freeze: the one look at the test tracks, every step in order, in one command.

    .venv/bin/python scripts/freeze.py --check        # checks only: touches no test data (run it first)
    .venv/bin/python scripts/freeze.py --final        # the freeze itself (~15 min)

Steps:
  0. Checks, before anything runs: on branch main, no uncommitted changes, same commit as
     origin/main, the final model exists, references and human runs of both test tracks exist,
     and the test tracks were never evaluated (no runs/freeze/ manifest, no entry in
     runs/test/log.jsonl, no test-track row in runs/closed_loop/results.jsonl).
  1. Prepare the test runs: labels (make_labels.py) and frames (rerender.py) of the human runs on
     Mario Circuit 2 and Vanilla Lake 1. Nothing is scored here; a run that fails to replay stops
     the freeze before any evaluation.
  2. Offline: scripts/evaluate_test.py <model> --final.
  3. Closed loop on the test tracks: the same conditions and seeds as the last train/val check,
     one process per condition, each with its own results file.
  4. Writes runs/freeze/<time>/ (manifest.json, the evaluation output, closed_loop.jsonl,
     summary.md) and prints the commands to tag the commit. It never tags or pushes itself.

A second freeze is refused; --again allows it, and the report must then say so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from smk import splits  # noqa: E402

PY = sys.executable
MODEL = REPO / "checkpoints" / "m2-final" / "model.pt"
CONDITIONS = ["none", "oracle", "tones", "model", "model_tones"]
SEEDS = [0, 1, 2, 3, 4, 5]
FREEZE_DIR = REPO / "runs" / "freeze"
TEST_LOG = REPO / "runs" / "test" / "log.jsonl"
CLOSED_LOOP = REPO / "runs" / "closed_loop" / "results.jsonl"
RAW = REPO / "data" / "raw"
TAG = "freeze-dec14"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def test_folders(raw: Path = RAW) -> list[Path]:
    """data/raw/<player>/<test track>.TimeTrial folders (the bot never records on test tracks)."""
    return sorted(d for t in splits.tracks("test") for d in raw.glob(f"*/{t}.TimeTrial")
                  if d.parent.name != "bot")


def episodes(folder: Path) -> list[Path]:
    return sorted(f for f in folder.glob("*.npz") if ".frames_" not in f.name)


def test_track_rows(path: Path = CLOSED_LOOP) -> int:
    """Closed-loop rows already run on a test track."""
    if not path.exists():
        return 0
    test = set(splits.tracks("test"))
    return sum(json.loads(line)["track"] in test for line in path.read_text().splitlines() if line.strip())


def problems(branch, dirty, head, upstream, model: Path, folders, again,
             freeze_dir: Path = FREEZE_DIR, test_log: Path = TEST_LOG, closed_loop: Path = CLOSED_LOOP) -> list[str]:
    """Everything that must hold before the test tracks are touched; [] if ready."""
    out = []
    if branch != "main":
        out.append(f"on branch {branch!r}, not main (git checkout main && git pull)")
    if dirty:
        out.append("uncommitted changes to tracked files (commit or stash them)")
    if head != upstream:
        out.append(f"HEAD {head[:7]} is not origin/main {upstream[:7]} (git pull, or push your commits)")
    if not model.exists():
        out.append(f"final model not found: {model}")
    for track in splits.tracks("test"):
        if not (REPO / "references" / f"{track}.npz").exists():
            out.append(f"no reference line for {track}")
        if not any(f.name.startswith(track) for f in folders):
            out.append(f"no human runs on {track} under data/raw/<player>/")
    if not again:
        if list(freeze_dir.glob("*/manifest.json")):
            out.append(f"a freeze already ran ({freeze_dir}); --again only if the team agrees, and report it")
        if test_log.exists() and test_log.read_text().strip():
            out.append(f"the test tracks were already evaluated offline ({test_log})")
        if test_track_rows(closed_loop):
            out.append(f"the closed loop already ran on a test track ({closed_loop})")
    return out


def summarize(rows: list[dict]) -> dict:
    """Mean progress (laps in 90 s) per condition, per test track and over both, with the standard
    error over seeds of the per-seed mean across tracks."""
    by = defaultdict(lambda: defaultdict(dict))          # condition -> track -> seed -> progress
    for r in rows:
        by[r["condition"]][r["track"]][r["seed"]] = r["progress_laps"]
    out = {}
    for cond, tracks in by.items():
        seeds = sorted(set.intersection(*(set(s) for s in tracks.values())))
        per_seed = [np.mean([tracks[t][s] for t in tracks]) for s in seeds]
        out[cond] = {"tracks": {t: round(float(np.mean(list(v.values()))), 3) for t, v in tracks.items()},
                     "all": round(float(np.mean(per_seed)), 3),
                     "se": round(float(np.std(per_seed, ddof=1) / np.sqrt(len(per_seed))), 3)
                     if len(per_seed) > 1 else None,
                     "seeds": seeds}
    return out


def summary_table(summary: dict) -> str:
    tracks = splits.tracks("test")
    lines = ["| condition | " + " | ".join(tracks) + " | both (± s.e. over seeds) |",
             "|---|" + "---|" * (len(tracks) + 1)]
    for cond in [c for c in CONDITIONS if c in summary] + [c for c in summary if c not in CONDITIONS]:
        s = summary[cond]
        both = f"{s['all']:.2f}" + (f" ± {s['se']:.2f}" if s["se"] is not None else "")
        lines.append(f"| {cond} | " + " | ".join(f"{s['tracks'].get(t, float('nan')):.2f}" for t in tracks)
                     + f" | {both} |")
    return "\n".join(lines)


def run(cmd: list, log: Path) -> None:
    """Run a step, its output shown and saved; stop the freeze if it fails."""
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    with log.open("w") as fh:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=REPO, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        if proc.wait():
            raise SystemExit(f"step failed ({log.name}); the freeze stopped here, nothing after it ran")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="only the checks; touches no test data")
    mode.add_argument("--final", action="store_true", help="run the freeze (once)")
    p.add_argument("--again", action="store_true", help="allow a second freeze (the report must say so)")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    model = args.model if args.model.is_absolute() else REPO / args.model

    git("fetch", "-q", "origin")
    branch, head, upstream = git("branch", "--show-current"), git("rev-parse", "HEAD"), git("rev-parse", "origin/main")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    folders = test_folders()
    found = problems(branch, dirty, head, upstream, model, folders, args.again)
    n_runs = sum(len(episodes(f)) for f in folders)
    print(f"commit {head[:7]} on {branch}; model {model.relative_to(REPO) if model.is_relative_to(REPO) else model}")
    print(f"test runs: {n_runs} in " + ", ".join(str(f.relative_to(RAW)) for f in folders))
    print(f"closed loop: {', '.join(args.conditions)} x seeds {args.seeds} on {', '.join(splits.tracks('test'))}")
    if found:
        raise SystemExit("not ready:\n  - " + "\n  - ".join(found))
    if args.check:
        print("ready: all checks passed. Nothing was run on the test tracks.")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = FREEZE_DIR / stamp
    out.mkdir(parents=True)
    t0 = time.time()
    manifest = {"time": stamp, "commit": head, "model": str(model.relative_to(REPO)), "model_sha256": sha256(model),
                "conditions": args.conditions, "seeds": args.seeds, "test_tracks": splits.tracks("test"),
                "test_runs": [str(f.relative_to(RAW)) for d in folders for f in episodes(d)], "again": args.again,
                "status": "started"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))     # a started freeze counts

    print("\n== 1. prepare the test runs (labels, frames)")
    for i, folder in enumerate(folders):
        run([PY, "scripts/make_labels.py", folder], out / f"prepare_labels_{i}.txt")
        run([PY, "scripts/rerender.py", folder, "--stride", "4"], out / f"prepare_frames_{i}.txt")

    print("\n== 2. offline evaluation")
    run([PY, "scripts/evaluate_test.py", model, "--final"] + (["--again"] if args.again else []),
        out / "evaluate_test.txt")

    print("\n== 3. closed loop on the test tracks (one process per condition)")
    procs = []
    for cond in args.conditions:
        cmd = [PY, "scripts/closed_loop.py", "--final", "--tracks", *splits.tracks("test"), "--conditions", cond,
               "--seeds", *args.seeds, "--model", model, "--out", out / f"closed_loop_{cond}.jsonl"]
        log = (out / f"closed_loop_{cond}.txt").open("w")
        procs.append((cond, subprocess.Popen([str(c) for c in cmd], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)))
    failed = [cond for cond, pr in procs if pr.wait()]
    if failed:
        raise SystemExit(f"closed loop failed for {failed}: see {out}/closed_loop_<condition>.txt")
    rows = [json.loads(line) for cond in args.conditions
            for line in (out / f"closed_loop_{cond}.jsonl").read_text().splitlines() if line.strip()]
    (out / "closed_loop.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with CLOSED_LOOP.open("a") as fh:                   # keep the shared log complete
        fh.writelines(json.dumps(r) + "\n" for r in rows)

    summary = summarize(rows)
    table = summary_table(summary)
    (out / "summary.md").write_text(f"# Freeze {stamp}\n\ncommit `{head}`, model `{manifest['model']}` "
                                    f"(sha256 {manifest['model_sha256'][:16]})\n\n## Closed loop, test tracks "
                                    f"(progress in laps, 90 s)\n\n{table}\n\n## Offline\n\nSee evaluate_test.txt.\n")
    manifest.update(status="done", minutes=round((time.time() - t0) / 60, 1), closed_loop=summary)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n== done in {manifest['minutes']} min; everything is in {out.relative_to(REPO)}\n\n{table}\n")
    print("Tag the frozen commit (check the numbers first):\n"
          f"  git tag -a {TAG} {head[:7]} -m \"Freeze: final evaluation on the test tracks ({stamp})\"\n"
          f"  git push origin {TAG}")


if __name__ == "__main__":
    main()
