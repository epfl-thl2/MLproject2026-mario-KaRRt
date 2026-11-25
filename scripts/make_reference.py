"""Build the reference line for one or more tracks.

    python scripts/make_reference.py --state MarioCircuit1.TimeTrial   # autopilot lap
    python scripts/make_reference.py --all                             # every *.TimeTrial start state
    python scripts/make_reference.py --episode data/raw/rita/.../x.npz --lap 2   # a clean human lap

With the autopilot, the default settings are tried first; if the lap fails the quality checks
(< 95 % on road, respawn, or not finished), a small grid of autopilot settings is searched and the
cleanest finished lap is used. Writes references/<Course>.npz and references/<Course>.png.
"""
import argparse
import itertools

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smk.autopilot import Autopilot
from smk.env import RAM_VARS, action, list_states, make_env, physics_map
from smk.recording import load
from smk.reference import REFERENCE_DIR, build_reference, course_key
from smk.track import road_mask

DEFAULTS = dict(brake_distance=18, brake_speed=550, deadband_deg=5)
GRID = dict(brake_distance=[14, 18, 24, 30], brake_speed=[350, 450, 550, 650], deadband_deg=[3, 5])


def drive_lap(state, lap, max_seconds, **params):
    env = make_env(state=state)
    env.reset()
    *_, info = env.step(action(env))
    phys = physics_map(env)
    ap, rows = Autopilot(phys, **params), []
    for _ in range(int(max_seconds * 60)):
        *_, info = env.step(action(env, *ap.buttons(info)))
        rows.append([info[k] for k in RAM_VARS])
        if info["lap_raw"] >= 127 + lap + 1:
            break
    env.close()
    return np.array(rows), phys


def autopilot_reference(state, lap, max_seconds):
    course = course_key(state)
    ram, phys = drive_lap(state, lap, max_seconds, **DEFAULTS)
    try:
        return build_reference(ram, course, f"autopilot {DEFAULTS}", lap_value=127 + lap), phys
    except ValueError as e:
        print(f"  default autopilot settings rejected: {e}; searching settings...")
    best = None
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        ram, phys = drive_lap(state, lap, max_seconds, **params)
        try:
            ref = build_reference(ram, course, f"autopilot {params}", lap_value=127 + lap)
        except ValueError:
            continue
        on_road = float(ref.source.split(", ")[-1].split("%")[0])
        frames = int((ram[:, RAM_VARS.index("lap_raw")] == 127 + lap).sum())
        key = (on_road, -frames)
        if best is None or key > best[0]:
            best = (key, ref, phys)
    if best is None:
        raise RuntimeError(f"{course}: no autopilot setting gave a clean lap; "
                           "record a clean human lap and use --episode")
    return best[1], best[2]


def save_with_plot(ref, phys):
    path = ref.save()
    print(f"  {path.name}: length {ref.length:.1f} tiles, {len(ref.turns)} turns, source: {ref.source}")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(road_mask(phys), cmap="gray")
    ax.plot(ref.xy[:, 0], ref.xy[:, 1], "c-", lw=1)
    for i, (a, b, d, g) in enumerate(ref.turns):
        m = ((ref.s - a) % ref.length) <= (b - a)
        ax.plot(ref.xy[m, 0], ref.xy[m, 1], ".", ms=3, color="tab:red" if d > 0 else "tab:orange")
        j = np.flatnonzero(m)[len(np.flatnonzero(m)) // 2]
        ax.annotate(f"T{i + 1} {np.rad2deg(g):+.0f}°", ref.xy[j], color="yellow", fontsize=7)
    ax.plot(*ref.xy[0], "g*", ms=12)
    ax.set_title(f"{ref.course}: reference line (orange = left, red = right)", fontsize=9)
    fig.savefig(REFERENCE_DIR / f"{ref.course}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="start state; drive with the autopilot")
    p.add_argument("--all", action="store_true", help="every *.TimeTrial start state")
    p.add_argument("--episode", help="recorded episode to take the lap from")
    p.add_argument("--lap", type=int, default=1, help="which lap (1 = first)")
    p.add_argument("--max-seconds", type=float, default=90)
    args = p.parse_args()

    if args.episode:
        ep = load(args.episode)
        ref = build_reference(ep["ram"], course_key(ep["meta"]["state"]), f"episode {args.episode}",
                              lap_value=127 + args.lap)
        save_with_plot(ref, ep["physics_map"])
        return
    states = [s for s in list_states() if s.endswith(".TimeTrial")] if args.all else \
        [args.state or "MarioCircuit1.TimeTrial"]
    failed = []
    for state in states:
        print(state)
        try:
            save_with_plot(*autopilot_reference(state, args.lap, args.max_seconds))
        except RuntimeError as e:
            print(f"  FAILED: {e}")
            failed.append(state)
    if failed:
        print("no reference for:", failed)


if __name__ == "__main__":
    main()
