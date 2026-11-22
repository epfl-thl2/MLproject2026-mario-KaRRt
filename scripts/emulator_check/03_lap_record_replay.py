"""Step 6: drive a lap with a simple ray-casting autopilot, record it, replay it, measure speed.

The autopilot only exists to exercise the pipeline without a human; it is not a model.
"""
import time

import numpy as np

from smk_env import OUT, action, make_env

TILEMAP_OFFSET = 0x12800
PHYSICS_BASE = 0xB00
DRIVABLE = {0x40, 0x10, 0x14, 0x16, 0x1A, 0x1E}  # road, jump, ?-box, boost, coin, start line
MAX_FRAMES = 60 * 120
FRAME_STRIDE = 4  # store every 4th frame -> 15 Hz

out = OUT / "lap"
out.mkdir(parents=True, exist_ok=True)


def physics_map(env):
    ram = env.unwrapped.get_ram()
    tiles = ram[TILEMAP_OFFSET:TILEMAP_OFFSET + 128 * 128].reshape(128, 128).astype(int)
    return ram[PHYSICS_BASE + tiles]


def ray_length(drivable, x, y, angle, max_len=40.0, step=0.5):
    dx, dy = np.sin(angle), -np.cos(angle)
    d = 0.0
    while d < max_len:
        tx, ty = int(x + dx * d), int(y + dy * d)
        if not (0 <= tx < 128 and 0 <= ty < 128) or not drivable[ty, tx]:
            break
        d += step
    return d


def autopilot(drivable, info):
    x, y = info["kart_x"] / 32, info["kart_y"] / 32  # tile units
    heading = info["direction"] / 256 * 2 * np.pi
    offsets = np.deg2rad(np.arange(-60, 61, 10))
    lengths = np.array([ray_length(drivable, x, y, heading + o) for o in offsets])
    best = offsets[np.argmax(lengths - 0.02 * np.abs(np.rad2deg(offsets)))]
    ahead = lengths[len(offsets) // 2]
    # ease off when the straight-ahead road is short and we are fast
    btns = [] if (ahead < 14 and info["speed"] > 600) else ["B"]
    if best < np.deg2rad(-5):
        btns.append("LEFT")
    elif best > np.deg2rad(5):
        btns.append("RIGHT")
    return btns


def run(actions=None):
    env = make_env(state="MarioCircuit1.TimeTrial")
    env.reset()
    *_, info = env.step(action(env))
    drivable = np.isin(physics_map(env), list(DRIVABLE))
    log, acts, frames = [], [], []
    start_lap = None
    for t in range(MAX_FRAMES if actions is None else len(actions)):
        a = actions[t] if actions is not None else action(env, *autopilot(drivable, info))
        obs, _, _, _, info = env.step(a)
        acts.append(a)
        log.append([info[k] for k in ("kart_x", "kart_y", "direction", "speed", "surface", "lap_raw")])
        if t % FRAME_STRIDE == 0:
            frames.append(obs[:112])  # top half = driver view
        if start_lap is None and info["lap_raw"] >= 128:
            start_lap = info["lap_raw"]
        if actions is None and start_lap is not None and info["lap_raw"] > start_lap:
            break
    env.close()
    return np.array(acts, dtype=np.uint8), np.array(log), np.array(frames), drivable


t0 = time.perf_counter()
acts, log, frames, drivable = run()
elapsed = time.perf_counter() - t0
n = len(acts)
lap_done = log[-1, 5] > log[:, 5][log[:, 5] >= 128].min() if (log[:, 5] >= 128).any() else False
off_road = np.mean(~np.isin(log[:, 4], [64]))
print(f"frames: {n} ({n/60:.1f} s game time), lap completed: {bool(lap_done)}, "
      f"frames not on road surface: {off_road:.1%}")
print(f"speed incl. autopilot: {n/elapsed:.0f} steps/s ({n/elapsed/60:.1f}x real time)")

# pure emulator speed (no autopilot)
env = make_env(state="MarioCircuit1.TimeTrial")
env.reset()
noop = action(env, "B")
t0 = time.perf_counter()
for _ in range(3000):
    env.step(noop)
pure = 3000 / (time.perf_counter() - t0)
env.close()
print(f"pure emulator speed: {pure:.0f} steps/s ({pure/60:.1f}x real time)")

# replay: same actions from the same state must give the same trajectory
_, log2, frames2, _ = run(actions=acts)
print("replay identical trajectory:", bool(np.array_equal(log, log2)),
      "| identical frames:", bool(np.array_equal(frames, frames2)))

np.savez_compressed(out / "lap_mc1.npz", actions=acts, ram=log, frames=frames, drivable=drivable,
                    ram_columns=np.array(["kart_x", "kart_y", "direction", "speed", "surface", "lap_raw"]))
print("saved", out / "lap_mc1.npz", "frames", frames.shape)
