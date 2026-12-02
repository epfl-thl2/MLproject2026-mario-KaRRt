"""Reference racing line per track: a smoothed closed loop built from one recorded lap.

All lengths are in tiles (1 tile = 8 px). Headings use the RAM convention: 0 = north,
clockwise positive, radians. Arc length s runs in the driving direction from the start line.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from smk.env import REPO, RAM_VARS
from smk.track import POS_PER_TILE, SURFACE_ROAD, surface_category, wrap_angle

REFERENCE_DIR = REPO / "references"
SPACING = 0.5        # tiles between resampled points
SMOOTH_SIGMA = 3.0   # tiles, Gaussian smoothing of the loop
MAX_TURN = np.deg2rad(270)  # a single "turn" larger than this is a spin (real corners: <= ~225 deg)
MAX_STEP = 2.0      # tiles per frame; larger = respawn / teleport (top speed is ~0.5 tiles/frame)

# Turn-event detection on the reference line
TURN_WINDOW = 8.0          # tiles; heading change measured over this window
TURN_RATE_MIN = np.deg2rad(10)   # min |heading change| per window to count as turning
TURN_MERGE_GAP = 4.0       # merge same-direction turn regions closer than this (tiles)
TURN_MIN_ANGLE = np.deg2rad(20)  # drop turns smaller than this in total


def course_key(state_name):
    """'MarioCircuit1.TimeTrial' -> 'MarioCircuit1'."""
    return state_name.split(".")[0]


@dataclass
class Reference:
    course: str
    course_id: int
    xy: np.ndarray        # (M, 2) tile coordinates
    s: np.ndarray         # (M,) arc length
    heading: np.ndarray   # (M,) unwrapped heading (radians)
    length: float
    turns: np.ndarray     # (K, 4): s_start, s_end, direction (+1 right / -1 left), total angle (rad)
    source: str

    def heading_at(self, s):
        """Unwrapped heading at arc length s (wraps around the loop, adding one turn per lap)."""
        s = np.asarray(s, dtype=float)
        laps = np.floor(s / self.length)
        total_turn = self.heading[-1] - self.heading[0] + (self._closing_turn())
        return np.interp(s - laps * self.length, self.s, self.heading) + laps * total_turn

    def _closing_turn(self):
        return wrap_angle(self.heading[0] - self.heading[-1])

    def save(self, path=None):
        path = Path(path or REFERENCE_DIR / f"{self.course}.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, xy=self.xy, s=self.s, heading=self.heading, turns=self.turns,
                 meta=json.dumps({"course": self.course, "course_id": self.course_id,
                                  "length": self.length, "source": self.source}))
        return path

    @classmethod
    def load(cls, course, path=None):
        d = np.load(Path(path or REFERENCE_DIR / f"{course}.npz"))
        meta = json.loads(str(d["meta"]))
        return cls(meta["course"], meta["course_id"], d["xy"], d["s"], d["heading"],
                   meta["length"], d["turns"], meta["source"])


def lap_slice(ram, lap_value=128):
    """Frames belonging to one lap (lap_raw == lap_value), as a slice."""
    lap = ram[:, RAM_VARS.index("lap_raw")]
    idx = np.flatnonzero(lap == lap_value)
    if len(idx) == 0 or not (lap > lap_value).any():
        raise ValueError(f"lap {lap_value - 127} is not complete in this episode")
    return slice(idx[0], idx[-1] + 1)


def _resample_smooth(pts):
    """Closed polyline -> uniformly spaced, Gaussian-smoothed loop."""
    loop = np.vstack([pts, pts[:1]])
    s_raw = np.r_[0, np.cumsum(np.hypot(*np.diff(loop, axis=0).T))]
    s = np.arange(0, s_raw[-1], SPACING)
    xy = np.stack([np.interp(s, s_raw, loop[:, i]) for i in range(2)], axis=1)
    sigma = SMOOTH_SIGMA / SPACING
    return np.stack([gaussian_filter1d(xy[:, i], sigma, mode="wrap") for i in range(2)], axis=1)


def _headings(xy):
    d = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    return np.arctan2(d[:, 0], -d[:, 1])


def build_reference(ram, course, source, lap_value=128, min_on_road=0.95):
    """Reference line = the smoothed driven line of one clean lap (lap_raw == lap_value).

    Raises if less than `min_on_road` of the lap's frames are on a road surface, so a
    corner-cutting or crashing lap cannot silently become the reference.
    """
    sl = lap_slice(ram, lap_value)
    lap = ram[sl]
    on_road = float((surface_category(lap[:, RAM_VARS.index("surface")]) == SURFACE_ROAD).mean())
    if on_road < min_on_road:
        raise ValueError(f"lap is only {on_road:.1%} on road (< {min_on_road:.0%}); not a clean reference")
    pts = lap[:, [RAM_VARS.index("kart_x"), RAM_VARS.index("kart_y")]] / POS_PER_TILE
    steps = np.hypot(*np.diff(pts, axis=0).T)
    if steps.max() > MAX_STEP:
        raise ValueError(f"lap has a position jump of {steps.max():.1f} tiles (Lakitu respawn?); "
                         "not a clean reference")
    keep = np.r_[True, steps > 1e-6]  # drop standing-still points
    xy = _resample_smooth(pts[keep])
    seg = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.r_[0, np.cumsum(seg)[:-1]]
    length = float(seg.sum())
    heading = np.unwrap(_headings(xy))
    course_id = int(np.bincount(lap[:, RAM_VARS.index("course")]).argmax())
    ref = Reference(course, course_id, xy, s, heading, length, np.zeros((0, 4)),
                    f"{source} (lap {lap_value - 127}, {on_road:.1%} on road)")
    ref.turns = detect_turns(ref)
    if len(ref.turns) and np.abs(ref.turns[:, 3]).max() > MAX_TURN:
        raise ValueError(f"lap contains a {np.rad2deg(np.abs(ref.turns[:, 3]).max()):.0f} deg turn "
                         "(the kart spun); not a clean reference")
    return ref


def detect_turns(ref):
    """Contiguous regions of the line where heading changes by more than TURN_RATE_MIN per TURN_WINDOW."""
    s = ref.s
    L = ref.length
    rate = ref.heading_at(s + L + TURN_WINDOW / 2) - ref.heading_at(s + L - TURN_WINDOW / 2)
    sign = np.where(np.abs(rate) > TURN_RATE_MIN, np.sign(rate), 0)
    regions = []
    i, n = 0, len(s)
    while i < n:
        if sign[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and sign[j + 1] == sign[i]:
            j += 1
        regions.append([s[i], s[j], sign[i]])
        i = j + 1
    merged = []
    for r in regions:
        if merged and merged[-1][2] == r[2] and r[0] - merged[-1][1] < TURN_MERGE_GAP:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    # merge a region crossing the start line
    if len(merged) > 1 and merged[0][2] == merged[-1][2] and \
            merged[0][0] + ref.length - merged[-1][1] < TURN_MERGE_GAP:
        merged[0][0] = merged[-1][0] - ref.length
        merged.pop()
    turns = []
    for a, b, sgn in merged:
        angle = ref.heading_at(np.array([b + ref.length]))[0] - ref.heading_at(np.array([a + ref.length]))[0]
        if abs(angle) >= TURN_MIN_ANGLE:
            turns.append([a, b, sgn, angle])
    return np.array(turns).reshape(-1, 4)
