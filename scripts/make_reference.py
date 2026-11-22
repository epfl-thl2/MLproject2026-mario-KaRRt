"""Build the reference line for a track.

    python scripts/make_reference.py --state MarioCircuit1.TimeTrial              # autopilot lap (default)
    python scripts/make_reference.py --episode data/raw/rita/.../x.npz --lap 2    # a clean human lap instead

Writes references/<Course>.npz and references/<Course>.png (map with line and detected turns).
"""
import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smk.autopilot import Autopilot
from smk.env import RAM_VARS, action, make_env, physics_map
from smk.recording import load
from smk.reference import REFERENCE_DIR, build_reference, course_key
from smk.track import road_mask

p = argparse.ArgumentParser()
p.add_argument("--state", help="start state; drive one lap with the autopilot")
p.add_argument("--episode", help="recorded episode to take the lap from")
p.add_argument("--lap", type=int, default=1, help="which lap of the episode (1 = first)")
p.add_argument("--max-seconds", type=float, default=90)
args = p.parse_args()

if args.episode:
    ep = load(args.episode)
    state, ram, phys, source = ep["meta"]["state"], ep["ram"], ep["physics_map"], f"episode {args.episode}"
else:
    state = args.state or "MarioCircuit1.TimeTrial"
    env = make_env(state=state)
    env.reset()
    *_, info = env.step(action(env))
    phys = physics_map(env)
    ap, rows = Autopilot(phys), []
    for _ in range(int(args.max_seconds * 60)):
        *_, info = env.step(action(env, *ap.buttons(info)))
        rows.append([info[k] for k in RAM_VARS])
        if info["lap_raw"] >= 127 + args.lap + 1:
            break
    env.close()
    ram, source = np.array(rows), "autopilot"

course = course_key(state)
ref = build_reference(ram, course, source, lap_value=127 + args.lap)
path = ref.save()
print(f"{path}: length {ref.length:.1f} tiles, {len(ref.turns)} turns, source: {ref.source}")
for a, b, d, g in ref.turns:
    print(f"  s {a:6.1f}-{b:6.1f}  {'right' if d > 0 else 'left '}  {np.rad2deg(g):+6.0f} deg")

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(road_mask(phys), cmap="gray")
ax.plot(ref.xy[:, 0], ref.xy[:, 1], "c-", lw=1)
for i, (a, b, d, g) in enumerate(ref.turns):
    m = ((ref.s - a) % ref.length) <= (b - a)
    ax.plot(ref.xy[m, 0], ref.xy[m, 1], ".", ms=3, color="tab:red" if d > 0 else "tab:orange")
    j = np.flatnonzero(m)[len(np.flatnonzero(m)) // 2]
    ax.annotate(f"T{i + 1} {np.rad2deg(g):+.0f}°", ref.xy[j], color="yellow", fontsize=8)
ax.plot(*ref.xy[0], "g*", ms=12)
ax.set_title(f"{course}: reference line (orange = left, red = right turns)")
fig.savefig(REFERENCE_DIR / f"{course}.png", dpi=100, bbox_inches="tight")
