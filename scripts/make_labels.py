"""Compute labels for recorded episodes.

    python scripts/make_labels.py data/raw                 # every episode (tracks without a reference are skipped)
    python scripts/make_labels.py data/raw/kenza/.../x.npz --plot

Writes data/labels/<player>/<state>/<timestamp>.labels.npz (+ .json). With --plot, also a
QA figure next to it.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smk.labels import HORIZONS, TURN_CLASSES, label_episode
from smk.recording import load
from smk.reference import REFERENCE_DIR, Reference, course_key
from smk.track import road_mask


def qa_plot(ep_path, labels, out):
    ep = load(ep_path)
    ref = Reference.load(course_key(ep["meta"]["state"]))
    r = labels["racing"]
    t = np.arange(len(r)) / 60
    fig = plt.figure(figsize=(14, 9))
    ax0 = fig.add_subplot(2, 3, 1)
    ax0.imshow(road_mask(ep["physics_map"]), cmap="gray")
    ax0.plot(ref.xy[:, 0], ref.xy[:, 1], "c-", lw=1)
    ram = ep["ram"]
    ax0.scatter(ram[r, 0] / 32, ram[r, 1] / 32, c=t[r], s=1, cmap="viridis")
    ax0.set_title("trajectory (colour = time) + reference")
    rows = [
        ("lateral_offset", "offset from line (tiles, + right)"),
        ("heading_error", "heading error (rad, + right)"),
        ("road_margin", "road margin (tiles, < 0 off road)"),
    ]
    axes = [fig.add_subplot(6, 3, i) for i in (2, 3, 5, 6, 8, 9)]
    for ax, (k, title) in zip(axes[:3], rows):
        ax.plot(t, labels[k], lw=0.7)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(title, fontsize=8)
    for d in HORIZONS:
        axes[3].plot(t, np.rad2deg(labels[f"turn_ahead_{d}"]), lw=0.7, label=f"{d} tiles")
    axes[3].legend(fontsize=6)
    axes[3].set_title("track turn ahead (deg)", fontsize=8)
    axes[4].plot(t, labels["time_to_turn"].clip(0, 6), lw=0.7)
    axes[4].fill_between(t, 0, 6, where=labels["turn_warning"], color="orange", alpha=0.3)
    axes[4].set_title("time to next turn (s); shaded = warn window 1-3 s", fontsize=8)
    axes[5].plot(t, labels["act_steer"], lw=0.5)
    axes[5].set_title("player steering (-1 left, +1 right)", fontsize=8)
    ax6 = fig.add_subplot(2, 1, 2)
    cls = labels["turn_class_16"]
    ax6.scatter(t[r], cls[r], s=1, c=cls[r], cmap="tab10")
    ax6.set_yticks(range(len(TURN_CLASSES)), TURN_CLASSES)
    ax6.set_xlabel("time (s)")
    ax6.set_title("turn class 16 tiles ahead")
    fig.tight_layout()
    fig.savefig(out, dpi=90)


p = argparse.ArgumentParser()
p.add_argument("path", type=Path)
p.add_argument("--plot", action="store_true")
args = p.parse_args()

files = sorted(args.path.rglob("*.npz")) if args.path.is_dir() else [args.path]
no_reference = {}                      # course -> number of episodes skipped
for f in files:
    if ".frames_" in f.name:
        continue
    course = course_key(json.loads(f.with_suffix(".json").read_text())["state"])
    if not (REFERENCE_DIR / f"{course}.npz").exists():     # labels need the course's reference line
        no_reference[course] = no_reference.get(course, 0) + 1
        continue
    out, labels = label_episode(f)
    r = labels["racing"]
    counts = np.bincount(labels["turn_class_16"][r], minlength=len(TURN_CLASSES))
    print(f"{f.name}: {r.sum()} racing frames -> {out}")
    print("   turn_class_16:", dict(zip(TURN_CLASSES, counts.tolist())),
          f"| warning frames {labels['turn_warning'][r].mean():.1%}",
          f"| on-line |offset|<3: {np.mean(np.abs(labels['lateral_offset'][r]) < 3):.1%}")
    if args.plot:
        qa_plot(f, labels, out.with_name(out.name.replace(".labels.npz", ".labels.png")))
if no_reference:
    print("skipped (no reference line, see scripts/make_reference.py): "
          + ", ".join(f"{course} ({n} episodes)" for course, n in sorted(no_reference.items())))
