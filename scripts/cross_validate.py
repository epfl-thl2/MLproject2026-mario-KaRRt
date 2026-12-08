"""Leave-one-track-out cross-validation of one model configuration.

    .venv/bin/python scripts/cross_validate.py --tag m2 --seeds 0 1 2 --model cnn --n-stack 4 --epochs 8

Every train and val track that has recorded runs is held out in turn: the model trains on the
other tracks and is validated on it (scripts/train.py --holdout-track), once per seed. The test
tracks are never used. Options other than --tag, --seeds and --tracks go to train.py unchanged.

Reports each held-out track (mean over seeds) and the mean ± standard deviation over tracks, at
the final epoch (the headline: the held-out track is only used for scoring) and at the best epoch
(picked on the held-out track, so optimistic). Prints both Markdown tables and writes
runs/cv/<tag>.md and runs/cv/<tag>.json. Runs are named
cv-<tag>-<track>-s<seed>; finished runs are reused, so an interrupted cross-validation resumes
where it stopped (delete runs/train/cv-<tag>-* to start over).
"""
import argparse
import json
import subprocess
import sys
from collections import Counter

from smk import splits
from smk.dataset import REPO, find_runs
from smk.results import TRAIN_DIR, cross_validation, format_cross_validation, load_results

RESERVED = ("--holdout-track", "--seed", "--name", "--split", "--val-runs")


def option_values(args: list[str], name: str) -> list[str] | None:
    """Values given to a train.py option, e.g. ``--players rita kenza`` -> ["rita", "kenza"]."""
    values = []
    for i, arg in enumerate(args):
        if arg.startswith(f"{name}="):
            values.append(arg.split("=", 1)[1])
        elif arg == name:
            for value in args[i + 1:]:
                if value.startswith("--"):
                    break
                values.append(value)
    return values or None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)    # so a train.py option is never read as one of ours
    p.add_argument("--tag", required=True, help="short name of the configuration, e.g. m2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tracks", nargs="+", help="held-out tracks (default: every train / val track with runs)")
    args, train_args = p.parse_known_args()
    reserved = [a for a in train_args if a.split("=")[0] in RESERVED]
    if reserved:
        p.error(f"{reserved} are set by the cross-validation itself")

    pool = splits.tracks("train") + splits.tracks("val")
    players = option_values(train_args, "--players")       # count only the runs train.py will load
    runs_per_track = Counter(f.track for f in find_runs(tracks=pool, players=players))
    tracks = args.tracks or [t for t in pool if runs_per_track[t]]
    unknown = [t for t in tracks if t not in pool]
    if unknown:
        p.error(f"{unknown} are not train / val tracks {pool}")
    if len(tracks) < 2:
        raise SystemExit(f"need runs on at least 2 tracks, found {dict(runs_per_track)}")
    print(f"held-out tracks: {', '.join(f'{t} ({runs_per_track[t]} runs)' for t in tracks)}; "
          f"seeds {args.seeds}; train.py {' '.join(train_args)}")

    names, failed = [], []
    for track in tracks:
        for seed in args.seeds:
            name = f"cv-{args.tag}-{track}-s{seed}"
            if (TRAIN_DIR / name / "summary.json").exists():
                print(f"{name}: done, reused")
                names.append(name)
                continue
            print(f"\n=== {name} ({len(names) + len(failed) + 1} / {len(tracks) * len(args.seeds)})")
            result = subprocess.run([sys.executable, str(REPO / "scripts" / "train.py"), *train_args,
                                     "--holdout-track", track, "--seed", str(seed), "--name", name])
            # one failed fold must not end an overnight run: report it and go on with the others
            (names if result.returncode == 0 else failed).append(name)
    if failed:
        print(f"\nWARNING: {len(failed)} run(s) failed and are left out of the summary: {failed}")
    if not names:
        raise SystemExit("no finished run to summarise")

    results = load_results(names)
    cv = {epoch: cross_validation(results, epoch=epoch) for epoch in ("final", "best")}
    report = (f"{cv['final']['label']}, leave-one-track-out\n\n"
              f"Final epoch (headline: the held-out track is only used for scoring)\n\n"
              f"{format_cross_validation(cv['final'])}\n\n"
              f"Best epoch (picked on the held-out track: optimistic)\n\n"
              f"{format_cross_validation(cv['best'])}\n")
    out_dir = REPO / "runs" / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.md").write_text(report)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(cv, indent=2))
    print(f"\n{report}\nsaved {out_dir / args.tag}.md / .json")


if __name__ == "__main__":
    main()
