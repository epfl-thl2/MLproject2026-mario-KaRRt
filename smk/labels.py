"""Per-frame labels for a recorded episode, computed from RAM + the track's reference line.

Units: distances in tiles (1 tile = 8 px), angles in radians, times in seconds.
Sign convention everywhere: + = right / clockwise, - = left.
See docs/03_labels.md for definitions and rationale.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from smk.env import GAME_MODE_RACE, RAM_VARS, REPO
from smk.reference import Reference, course_key
from smk.track import (POS_PER_TILE, heading_from_direction, sample, signed_road_margin_map,
                       surface_category, wrap_angle)

LABEL_DIR = REPO / "data" / "labels"
HORIZONS = (8, 16, 32)               # look-ahead distances along the line (tiles)
# Turn-class thresholds scale with the horizon (team decision, Nov 26): fixed *average curvature*,
# set by the 16-tile values 15 deg (turn) and 60 deg (sharp). -> 7.5/30 deg at 8 tiles, 30/120 at 32.
TURN_RATE = np.deg2rad(15) / 16      # rad per tile: below this average rate = straight
SHARP_RATE = np.deg2rad(60) / 16     # rad per tile: at or above = sharp
WARN_WINDOW = (1.0, 3.0)             # seconds: "turn coming" target window
PROJ_SLACK = 1.0                     # tiles per frame the line match may move beyond the kart's own step
PROJ_TELEPORT = 2.0                  # tiles in one frame (full speed ~0.35): a respawn, search the whole loop
PROJ_JUMP_MARGIN = 8.0               # tiles: otherwise take a far match only if it is this much closer
SPEED_SMOOTH = 15                    # frames
MAX_TIME = 99.0

TURN_CLASSES = ["straight", "left", "right", "sharp_left", "sharp_right"]


def turn_thresholds(horizon):
    """(turn, sharp) heading-change thresholds in radians for a look-ahead of `horizon` tiles."""
    return TURN_RATE * horizon, SHARP_RATE * horizon


def turn_class(delta, horizon=16):
    """Heading change ahead (rad) over `horizon` tiles -> class index into TURN_CLASSES."""
    delta = np.asarray(delta)
    a = np.abs(delta)
    turn_thresh, sharp_thresh = turn_thresholds(horizon)
    cls = np.zeros(delta.shape, dtype=np.int8)
    turning = a >= turn_thresh
    sharp = a >= sharp_thresh
    right = delta > 0
    cls[turning & ~right] = 1
    cls[turning & right] = 2
    cls[sharp & ~right] = 3
    cls[sharp & right] = 4
    return cls


def project_point(ref, p, prev=None, step=0.0):
    """Index of the reference point matching position p (tiles), given the previous match and
    ``step``, how far the kart moved since then (tiles).

    Continuity: the match moves along the line by at most ``step + PROJ_SLACK``. Far from the
    line (Bowser Castle's wide rooms) several line points are almost equally close, and a plain
    nearest-point search flips between them by up to 30 tiles while the kart barely moves. The
    whole loop is searched only after a teleport (respawn) or when a far point is
    PROJ_JUMP_MARGIN closer than the local match."""
    d = np.hypot(*(ref.xy - p).T)
    g = int(np.argmin(d))
    if prev is None or step > PROJ_TELEPORT:
        return g
    L = ref.length
    ds = np.abs((ref.s - ref.s[prev] + L / 2) % L - L / 2)
    local = np.flatnonzero(ds <= step + PROJ_SLACK)
    loc = int(local[np.argmin(d[local])])
    return g if d[g] < d[loc] - PROJ_JUMP_MARGIN else loc


def project(ref, xy):
    """Project positions (N, 2) onto the reference loop with temporal continuity.
    Returns arc length s (N,) in [0, L) and index of the matched line point."""
    idx_out = np.empty(len(xy), dtype=int)
    prev = None
    steps = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)]
    for t, p in enumerate(xy):
        prev = idx_out[t] = project_point(ref, p, prev, steps[t])
    return ref.s[idx_out], idx_out


def bearing_to_line(ref, s, xy, kart_heading, d):
    """Angle (rad, + = right) the kart must turn to point at the line point d tiles ahead of its
    projection. Unlike steer_needed_* (align with the line's direction), this brings a kart that
    is far off the line back to it."""
    s = np.atleast_1d(s)
    xy = np.atleast_2d(xy)
    target = np.stack([np.interp((s + d) % ref.length, ref.s, ref.xy[:, i]) for i in range(2)], axis=1)
    v = target - xy
    bearing = np.arctan2(v[:, 0], -v[:, 1])
    return wrap_angle(bearing - kart_heading)


def next_turn(ref, s):
    """For arc lengths s: distance to the start of the next turn whose start lies ahead (so
    while inside a turn, the following one), its direction (+1 right / -1 left) and total
    angle; plus whether s is currently inside any turn."""
    L = ref.length
    starts = ref.turns[:, 0] % L
    ends = ref.turns[:, 1] % L
    dist = np.full(len(s), np.inf)
    direction = np.zeros(len(s), dtype=np.int8)
    angle = np.zeros(len(s))
    inside = np.zeros(len(s), dtype=bool)
    for (a, b, sgn, ang), a_m, _b_m in zip(ref.turns, starts, ends):
        span = (b - a)
        into = (s - a_m) % L
        in_turn = into <= span
        ahead = (a_m - s) % L
        better = ahead < dist
        dist = np.where(better, ahead, dist)
        direction = np.where(better, int(sgn), direction)
        angle = np.where(better, ang, angle)
        inside |= in_turn
    return dist, direction, angle, inside


def compute_labels(episode, ref):
    """episode: dict from smk.recording.load(); ref: Reference for the episode's course."""
    ram = episode["ram"]
    col = {k: i for i, k in enumerate(RAM_VARS)}
    n = len(ram)
    racing = ram[:, col["game_mode"]] == GAME_MODE_RACE
    xy = ram[:, [col["kart_x"], col["kart_y"]]] / POS_PER_TILE
    kart_heading = heading_from_direction(ram[:, col["direction"]])

    out = {"racing": racing, "flags": episode["flags"].astype(bool)}
    s = np.full(n, np.nan)
    idx = np.zeros(n, dtype=int)
    if racing.any():
        s[racing], idx[racing] = project(ref, xy[racing])
    line_xy = ref.xy[idx]
    line_heading = ref.heading_at(np.nan_to_num(s))
    normal = np.stack([np.cos(line_heading), np.sin(line_heading)], axis=1)  # right-hand normal
    out["s"] = s
    out["lateral_offset"] = np.einsum("ij,ij->i", xy - line_xy, normal)
    out["heading_error"] = wrap_angle(kart_heading - line_heading)
    turned = (ram[:, col["turned_around"]] & 0x10) != 0
    out["wrong_way"] = (np.abs(out["heading_error"]) > np.deg2rad(120)) | turned

    for d in HORIZONS:
        future = ref.heading_at(np.nan_to_num(s) + d)
        out[f"turn_ahead_{d}"] = future - line_heading                     # track geometry ahead
        out[f"turn_class_{d}"] = turn_class(out[f"turn_ahead_{d}"], d)
        out[f"steer_needed_{d}"] = wrap_angle(future - kart_heading)       # rotate kart to line d ahead
        out[f"steer_to_line_{d}"] = bearing_to_line(ref, np.nan_to_num(s), xy, kart_heading, d)

    # speed along the ground (tiles/s), smoothed
    step = np.r_[0, np.hypot(*np.diff(xy, axis=0).T)]
    step[step > 2] = 0  # ignore respawn jumps
    speed = uniform_filter1d(step, SPEED_SMOOTH) * 60
    out["speed"] = speed

    dist, direction, angle, inside = next_turn(ref, np.nan_to_num(s))
    out["next_turn_dist"] = dist
    out["next_turn_dir"] = direction
    out["next_turn_angle"] = angle
    out["in_turn"] = inside
    ttt = np.where(speed > 0.5, dist / np.maximum(speed, 1e-6), MAX_TIME)
    out["time_to_turn"] = np.minimum(ttt, MAX_TIME)
    out["turn_warning"] = (out["time_to_turn"] >= WARN_WINDOW[0]) & (out["time_to_turn"] <= WARN_WINDOW[1])

    phys = episode["physics_map"]
    out["surface_cat"] = surface_category(ram[:, col["surface"]])
    out["road_margin"] = sample(signed_road_margin_map(phys), xy[:, 0], xy[:, 1]).astype(np.float32)

    # behaviour-cloning targets (what the player pressed)
    buttons = list(episode["meta"]["buttons"])
    act = episode["actions"].astype(np.int8)
    out["act_steer"] = act[:, buttons.index("RIGHT")] - act[:, buttons.index("LEFT")]
    out["act_accel"] = act[:, buttons.index("B")]
    out["act_brake"] = act[:, buttons.index("Y")]
    out["act_hop"] = act[:, buttons.index("L")] | act[:, buttons.index("R")]

    # frames outside a race carry no geometry labels
    for k, v in out.items():
        if k in ("racing", "flags") or not np.issubdtype(np.asarray(v).dtype, np.floating):
            continue
        out[k] = np.where(racing, v, np.nan)
    return out


def label_episode(path, out_dir=LABEL_DIR):
    from smk.recording import load
    path = Path(path)
    ep = load(path)
    course = course_key(ep["meta"]["state"])
    ref = Reference.load(course)
    labels = compute_labels(ep, ref)
    rel = path.relative_to(path.parents[2]) if len(path.parents) > 2 else Path(path.name)
    out = Path(out_dir) / rel.with_suffix(".labels.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **labels)
    meta = {
        "episode": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
        "course": course,
        "reference_source": ref.source,
        "horizons_tiles": HORIZONS,
        "turn_classes": TURN_CLASSES,
        "turn_thresholds_deg": {d: [round(float(np.rad2deg(t)), 2) for t in turn_thresholds(d)]
                                for d in HORIZONS},
        "warn_window_s": WARN_WINDOW,
        "frames": int(len(labels["s"])),
        "racing_frames": int(labels["racing"].sum()),
    }
    out.with_name(out.name.replace(".npz", ".json")).write_text(json.dumps(meta, indent=2))
    return out, labels
