"""Report figure: one closed-loop episode per guidance condition, drawn on the track map.

    .venv/bin/python scripts/figure_closed_loop.py                      # Mario Circuit 1, seed 0
    .venv/bin/python scripts/figure_closed_loop.py --track GhostValley2 --seed 1

Runs the audio-only driver (scripts/closed_loop.py) with no guidance, with the model's guidance
(m2-final, tones) and with the oracle's (tones), same seed, and draws for each: the road, the
reference line, the kart's path (red where it drives the wrong way) and where each guidance
message started. Writes report/figures/closed_loop_<track>.pdf and .png. Test tracks are refused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_loop as cl  # noqa: E402
from smk import splits  # noqa: E402
from smk.reference import Reference  # noqa: E402
from smk.track import road_mask  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = [("none", "No guidance"), ("model_tones", "Model guidance (tones)"),
              ("oracle_tones", "Perfect guidance (tones)")]
# Reference palette, categorical slots 1-2 (blue / orange) for left / right, with a shape too
# (triangle = turn now, circle = turn soon) so identity is never colour alone.
LEFT, RIGHT, INK, MUTED, WRONG = "#257de0", "#f47230", "#191919", "#9c9c9c", "#ec4647"
ROAD, OFF = "#e6e6e6", "#ffffff"


def episode(track, condition, seed, seconds, predictor):
    trace = {}
    cond = "tones" if condition == "oracle_tones" else condition
    row = cl.run_episode(track, cond, seed, seconds, predictor if cond in cl.MODEL else None, trace=trace)
    return row, trace


def side(name):
    return -1 if "LEFT" in name else (+1 if "RIGHT" in name else 0)


def draw(ax, ref, trace, row, title, box):
    road = road_mask(trace["physics_map"])
    ax.imshow(np.where(road[..., None], np.array(matplotlib.colors.to_rgb(ROAD)),
                       np.array(matplotlib.colors.to_rgb(OFF))), interpolation="nearest")
    ax.plot(*np.vstack([ref.xy, ref.xy[:1]]).T, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    xy = np.array([p[1:3] for p in trace["xy"]])
    wrong = np.array([p[3] for p in trace["xy"]])
    jump = np.r_[False, np.hypot(*np.diff(xy, axis=0).T) > 2]        # respawn: do not join
    path = xy.copy()
    path[jump] = np.nan
    ax.plot(*path.T, color=INK, lw=0.9)
    w = path.copy()
    w[~wrong] = np.nan
    ax.plot(*w.T, color=WRONG, lw=1.4)
    ax.plot(*xy[0], marker="*", color=INK, ms=7, mec="white", mew=0.5, zorder=5)
    for _t, x, y, name, _ in trace.get("messages", []):
        if name.endswith("_NOW") or name.endswith("_SOON"):
            ax.plot(x, y, marker="^" if name.endswith("_NOW") else "o", ms=4.5,
                    color=LEFT if side(name) < 0 else RIGHT, mec="white", mew=0.5, zorder=4)
        elif name.startswith(("NUDGE", "BACK")):
            ax.plot(x, y, marker=".", ms=2.5, color=MUTED, zorder=3)
        elif name == "WRONG_WAY":
            ax.plot(x, y, marker="x", ms=4.5, color=WRONG, mew=1.2, zorder=4)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[3], box[2])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{title}\n{row['progress_laps']:.2f} laps in {row['seconds']:.0f} s", fontsize=8, color=INK)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="MarioCircuit1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--model", type=Path, default=REPO / "checkpoints" / "m2-final" / "model.pt")
    p.add_argument("--out", type=Path, default=REPO / "report" / "figures")
    args = p.parse_args()
    if splits.split_of(args.track) == "test":
        raise SystemExit(f"{args.track} is a test track: no figures before the freeze")
    from smk.inference import Predictor
    predictor = Predictor(args.model)
    ref = Reference.load(args.track)
    runs = [(episode(args.track, c, args.seed, args.seconds, predictor), title) for c, title in CONDITIONS]
    pts = np.vstack([ref.xy] + [np.array([q[1:3] for q in tr["xy"]]) for (_, tr), _ in runs])
    lo, hi = np.percentile(pts, 0.5, axis=0) - 4, np.percentile(pts, 99.5, axis=0) + 4
    box = (lo[0], hi[0], lo[1], hi[1])

    plt.rcParams.update({"font.family": "serif", "font.size": 7})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    for ax, ((row, trace), title) in zip(axes, runs):
        draw(ax, ref, trace, row, title, box)
        print(f"{title}: {row['progress_laps']} laps, {len(trace.get('messages', []))} messages")
    handles = [Line2D([], [], color=INK, lw=0.9, label="kart path"),
               Line2D([], [], color=WRONG, lw=1.4, label="wrong way"),
               Line2D([], [], color=MUTED, lw=0.6, ls=(0, (3, 2)), label="reference line"),
               Line2D([], [], marker="*", color=INK, ls="", ms=7, label="start"),
               Line2D([], [], marker="^", color=LEFT, ls="", ms=5, label="left now"),
               Line2D([], [], marker="^", color=RIGHT, ls="", ms=5, label="right now"),
               Line2D([], [], marker="o", color=LEFT, ls="", ms=4.5, label="left soon"),
               Line2D([], [], marker="o", color=RIGHT, ls="", ms=4.5, label="right soon"),
               Line2D([], [], marker=".", color=MUTED, ls="", ms=5, label="correction"),
               Line2D([], [], marker="x", color=WRONG, ls="", ms=5, mew=1.2, label="\"wrong way\"")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.15, top=0.86, wspace=0.03)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"closed_loop_{args.track}"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    print(f"wrote {stem}.pdf / .png")


if __name__ == "__main__":
    main()
