"""Compare finished training runs: mean ± standard deviation over seeds, per configuration.

    .venv/bin/python scripts/compare_runs.py                       # every run in runs/train/
    .venv/bin/python scripts/compare_runs.py --names cnn-s1-seed0 cnn-s1-seed1 cnn-s4-seed0 ...
    .venv/bin/python scripts/compare_runs.py --out runs/compare.md

Runs that differ only by seed are grouped; runs trained with different code (git commit, or
uncommitted changes) are kept apart even with identical settings. Prints a Markdown table.
"""
import argparse
from pathlib import Path

from smk.results import compare, format_table, load_results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--names", nargs="+", metavar="RUN", help="run names (default: all finished runs)")
    p.add_argument("--out", type=Path, help="also write the table to this Markdown file")
    args = p.parse_args()

    results = load_results(args.names)
    if not results:
        raise SystemExit("no finished runs (runs/train/<name>/summary.json) found")
    rows = compare(results)
    table = format_table(rows)
    val_sets = {tuple(row["val_runs"]) for row in rows}
    note = ("" if len(val_sets) == 1 else
            "\nWARNING: the runs do not all use the same validation runs; the numbers are not comparable.")
    print(f"{len(results)} runs, {len(rows)} configurations (validation: {sorted(val_sets)[0]})\n")
    print(table + note)
    if args.out:
        args.out.write_text(table + "\n")
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
