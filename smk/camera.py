"""Real camera test: register phone footage of the screen to the emulator and align it in time.

A phone films the monitor while a run is recorded (record.py). The recording replays exactly
(smk.recording), so every phone frame can get the clean frame and the labels of the emulator frame
it shows. Two steps, both here without the emulator or OpenCV (scripts/align_camera.py does the I/O):

    screen registration  the 4 corners of the game screen in the phone image (clicked once per clip)
                         give a homography; ``ScreenWarp`` maps every phone frame to 256 x 224.
                         Nothing outside the screen is cropped further: bezel, glare and moire stay.
    time alignment       the content of the warped phone frames vs the replayed frames: a small
                         grayscale thumbnail per frame, minus the content that never changes (sky,
                         map layout), normalised per frame so the phone's auto-exposure drops out.
                         The emulator does not run at exactly 60 fps while recording (record.py is
                         paced by pygame: 1.7 % slow on the first real clip) and the phone has a
                         variable frame rate, so there is no single offset: every 1 s window of the
                         clip is matched against the whole run, and the window matches give a
                         piecewise-linear map phone time -> emulator frame. Every phone frame is then
                         checked against the emulator frames around its mapped frame.
                         ``match_frames`` gives each emulator frame its nearest phone frame.

Corner order everywhere: top-left, top-right, bottom-right, bottom-left (x, y) in phone pixels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

SCREEN_W, SCREEN_H = 256, 224                 # SNES screen, what the models read
EMU_FPS = 60
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# --------------------------------------------------------------------------- screen registration

def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with dst ~ H @ src for 4 (or more) point pairs (x, y), by the direct linear transform."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError(f"need matching (>=4, 2) point arrays, got {src.shape} and {dst.shape}")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, s, vt = np.linalg.svd(np.array(rows))
    if s[-2] < 1e-9 * s[0]:
        raise ValueError("degenerate corners (three of them on a line?)")
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_homography(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map (..., 2) points (x, y) through H."""
    p = np.asarray(points, np.float64)
    q = p @ h[:, :2].T + h[:, 2]
    return q[..., :2] / q[..., 2:3]


def screen_corners(width: int = SCREEN_W, height: int = SCREEN_H) -> np.ndarray:
    """Outer corners of the output image (pixel edges, not centres), in corner order."""
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)


def check_corners(corners) -> np.ndarray:
    """(4, 2) float array in corner order; raises if the quadrilateral is not convex and clockwise
    on screen (top-left, top-right, bottom-right, bottom-left)."""
    c = np.asarray(corners, np.float64)
    if c.shape != (4, 2):
        raise ValueError(f"expected 4 corners (x, y), got shape {c.shape}")
    edges = np.roll(c, -1, axis=0) - c
    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not (cross > 0).all():          # image y points down: clockwise on screen = positive cross
        raise ValueError("corners must be a convex quadrilateral in the order top-left, top-right, "
                         "bottom-right, bottom-left")
    return c


class ScreenWarp:
    """Warp phone frames onto the 256 x 224 screen with a fixed homography.

    Each output pixel averages ``supersample``^2 nearest-neighbour samples spread over its area
    (a box filter: the screen is usually several phone pixels per game pixel, and point sampling
    would add aliasing that the camera did not produce). Pixels that fall outside the phone image
    are black. The sampling positions are computed once, so warping a frame is one gather.
    """

    def __init__(self, corners, frame_shape: tuple[int, int], supersample: int = 1,
                 size: tuple[int, int] = (SCREEN_W, SCREEN_H)):
        self.corners = check_corners(corners)
        self.frame_shape = tuple(frame_shape[:2])
        self.size = size
        w, h = size
        s = int(supersample)
        if s < 1:
            raise ValueError("supersample must be >= 1")
        self.h = homography(screen_corners(w, h), self.corners)          # screen -> phone
        sub = (np.arange(s) + 0.5) / s
        ys = (np.arange(h)[:, None] + sub[None, :]).reshape(-1)
        xs = (np.arange(w)[:, None] + sub[None, :]).reshape(-1)
        gx, gy = np.meshgrid(xs, ys)
        src = apply_homography(self.h, np.stack([gx, gy], axis=-1))        # (h*s, w*s, 2) phone coords
        col, row = np.floor(src[..., 0]).astype(np.int64), np.floor(src[..., 1]).astype(np.int64)
        fh, fw = self.frame_shape
        self.inside = (col >= 0) & (col < fw) & (row >= 0) & (row < fh)
        self.flat = np.clip(row, 0, fh - 1) * fw + np.clip(col, 0, fw - 1)
        self.s = s

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 phone frame -> (224, 256, 3) uint8 screen."""
        if frame.shape[:2] != self.frame_shape:
            raise ValueError(f"frame shape {frame.shape[:2]} != {self.frame_shape} given at construction")
        out = frame.reshape(-1, frame.shape[-1])[self.flat]
        out[~self.inside] = 0
        if self.s == 1:
            return out
        w, h = self.size
        out = out.reshape(h, self.s, w, self.s, -1).astype(np.uint16).sum(axis=(1, 3))
        return (out // (self.s * self.s)).astype(np.uint8)


# --------------------------------------------------------------------------- time alignment

THUMB = 8                                     # thumbnail block size: 224 x 256 -> 28 x 32


def descriptors(screens: np.ndarray) -> np.ndarray:
    """(N, 224, 256, 3) or one (224, 256, 3) uint8 screen -> (N, 896) float32 grayscale thumbnails."""
    x = np.asarray(screens)
    x = x[None] if x.ndim == 3 else x
    g = x.astype(np.float32) @ LUMA
    n, h, w = g.shape
    return g.reshape(n, h // THUMB, THUMB, w // THUMB, THUMB).mean(axis=(2, 4)).reshape(n, -1)


def normalize(desc: np.ndarray) -> np.ndarray:
    """Thumbnails minus their mean over the clip (what never changes), each row scaled to unit norm:
    a dot product is then the correlation of what moves, whatever the exposure."""
    d = np.asarray(desc, np.float32)
    d = d - d.mean(axis=0)
    d = d - d.mean(axis=1, keepdims=True)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


MATCH_OK = 0.6                                # screen_match at or above which the registration looks right


def screen_match(game: np.ndarray, seen: np.ndarray, rows: int = 112) -> float:
    """How much the registered camera frame ``seen`` looks like the game frame ``game`` (both
    224 x 256 RGB): the correlation of their grayscale thumbnails over the top ``rows`` (the
    model's input). Near 1 for a good registration, near 0 when the camera sees something else."""
    a, b = (descriptors(np.asarray(x)[:rows])[0] for x in (game, seen))
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / norm) if norm > 0 else 0.0


@dataclass
class Alignment:
    """Piecewise-linear map from phone time (s) to emulator frame, through ``knots`` (window centres
    that matched), and how well every phone frame agrees with it."""
    knot_t: list
    knot_frame: list
    windows: list = field(default_factory=list)    # t, frame, score, used, for every window
    check: dict = field(default_factory=dict)      # per-frame agreement, see align()

    @property
    def rate(self) -> float:
        """Mean emulator frames per phone second / 60 (1 = the emulator ran at exactly 60 fps)."""
        t, f = self.knot_t, self.knot_frame
        return (f[-1] - f[0]) / (EMU_FPS * (t[-1] - t[0])) if len(t) > 1 else float("nan")

    def emulator_frame(self, phone_t) -> np.ndarray:
        """Emulator frame shown at phone time ``phone_t`` (NaN outside the matched part of the clip)."""
        return np.interp(phone_t, self.knot_t, self.knot_frame, left=np.nan, right=np.nan)

    def phone_time(self, emu_frame) -> np.ndarray:
        return np.interp(emu_frame, self.knot_frame, self.knot_t, left=np.nan, right=np.nan)

    def to_dict(self) -> dict:
        return {"rate": self.rate, **asdict(self)}


def _window_match(sim: np.ndarray, k: np.ndarray, rows: np.ndarray, n_emu: int) -> tuple[float, float]:
    """Best lag L (emulator frame = k + L) for the phone frames ``rows`` over the whole run, with a
    parabola through the best integer lag. Returns (lag, mean correlation at the best integer lag)."""
    lo, hi = -int(k[rows].max()), n_emu - int(k[rows].min())          # every lag with some overlap
    total, count = np.zeros(hi - lo), np.zeros(hi - lo)
    for r in rows:
        a = -lo - int(k[r])                                            # index of lag = -k[r]
        total[a:a + n_emu] += sim[r]
        count[a:a + n_emu] += 1
    full = count >= 0.8 * len(rows)                                    # most of the window inside the run
    score = np.where(full, total / np.maximum(count, 1), -np.inf)
    i = int(np.argmax(score))
    lag = float(i + lo)
    if 0 < i < len(score) - 1 and np.isfinite(score[i - 1]) and np.isfinite(score[i + 1]):
        den = score[i - 1] - 2 * score[i] + score[i + 1]
        if den < 0:
            lag += 0.5 * (score[i - 1] - score[i + 1]) / den
    return lag, float(score[i])


def align(phone_t: np.ndarray, phone_desc: np.ndarray, emu_desc: np.ndarray, window_s: float = 1.0,
          step_s: float = 0.5, min_score: float = 0.5, max_jump: float = 6.0, check_radius: int = 6,
          min_margin: float = 0.05) -> Alignment:
    """Map phone time -> emulator frame from per-frame thumbnails (``descriptors``) of the warped
    phone frames and of every replayed emulator frame (module docstring).

    Each window of ``window_s`` seconds (every ``step_s``) is matched against the whole run; windows
    whose mean correlation is below ``min_score`` (phone pointed away, a still screen) or that jump
    more than ``max_jump`` frames off their neighbours' median are not used. ``check`` reports, for
    the phone frames inside the matched part, the offset between the mapped emulator frame and the
    best-matching emulator frame within ``check_radius``: its median and 90th percentile of |offset|,
    over the frames whose best match stands out (correlation at least ``min_margin`` above the median
    of the search window). Where consecutive frames look alike (a long straight) the best match is
    ambiguous and says nothing about the alignment: on the first real clip 40 % of the frames, which
    alone pushed the 90th percentile from 1.0 to 2.0 frames. ``check["local_offset"]`` is, per phone
    frame, the median offset of the distinct matches within +-0.5 s (NaN with fewer than 5), to drop
    the stretches the map does not follow.
    Windows of 1 s every 0.5 s: on the first real clip the recorder stuttered right after the start
    (13 game frames in 0.5 s), which 2 s windows smoothed into a 3-frame error there.
    Memory: one float32 phone x emulator similarity matrix (6000 x 6000 frames = 144 MB).
    """
    from scipy.ndimage import median_filter
    phone_t = np.asarray(phone_t, np.float64)
    if len(phone_t) < 2 or np.any(np.diff(phone_t) <= 0):
        raise ValueError("timestamps must be strictly increasing (at least 2)")
    sim = normalize(phone_desc) @ normalize(emu_desc).T                  # (n_phone, n_emu)
    n_emu = sim.shape[1]
    k = np.round((phone_t - phone_t[0]) * EMU_FPS).astype(np.int64)     # 60 Hz grid of the phone clock

    windows = []
    for start in np.arange(phone_t[0], phone_t[-1] - window_s + 1e-9, step_s):
        rows = np.flatnonzero((phone_t >= start) & (phone_t < start + window_s))
        if len(rows) < 0.5 * window_s * EMU_FPS:
            continue
        lag, score = _window_match(sim, k, rows, n_emu)
        centre = start + window_s / 2
        frame = (centre - phone_t[0]) * EMU_FPS + lag
        windows.append({"t": float(centre), "frame": float(frame), "score": score, "used": score >= min_score})
    good = [w for w in windows if w["used"]]
    if len(good) >= 3:
        lags = np.array([w["frame"] - (w["t"] - phone_t[0]) * EMU_FPS for w in good])
        med = median_filter(lags, size=min(5, len(lags) | 1), mode="nearest")
        for w, lag, m in zip(good, lags, med):
            w["used"] = bool(abs(lag - m) <= max_jump)
    knot_t, knot_frame = [], []
    for w in windows:                                                    # increasing frames only
        if w["used"] and (not knot_frame or w["frame"] > knot_frame[-1]):
            knot_t.append(w["t"])
            knot_frame.append(w["frame"])
        elif w["used"]:
            w["used"] = False
    if len(knot_t) < 2:
        raise ValueError(f"only {len(knot_t)} window(s) of the clip match the run: wrong clip, wrong "
                         "corners, or the screen is not visible")
    alignment = Alignment(knot_t, knot_frame, windows)

    mapped = alignment.emulator_frame(phone_t)
    inside = np.flatnonzero(np.isfinite(mapped))
    offsets, scores = np.full(len(phone_t), np.nan), np.full(len(phone_t), np.nan)
    distinct = np.zeros(len(phone_t), bool)
    for j in inside:
        c = int(round(mapped[j]))
        a, b = max(0, c - check_radius), min(n_emu, c + check_radius + 1)
        if a < b:
            best = a + int(np.argmax(sim[j, a:b]))
            offsets[j], scores[j] = best - mapped[j], sim[j, best]
            distinct[j] = sim[j, best] - np.median(sim[j, a:b]) >= min_margin
    ok = np.isfinite(offsets) & (scores >= min_score) & distinct
    local = np.full(len(phone_t), np.nan)
    good_t, good_off = phone_t[ok], offsets[ok]
    lo, hi = np.searchsorted(good_t, phone_t - 0.5), np.searchsorted(good_t, phone_t + 0.5)
    for j in inside:
        if hi[j] - lo[j] >= 5:
            local[j] = np.median(good_off[lo[j]:hi[j]])
    alignment.check = {
        "frames": int(ok.sum()),
        "median_abs_offset": float(np.median(np.abs(offsets[ok]))) if ok.any() else float("nan"),
        "p90_abs_offset": float(np.percentile(np.abs(offsets[ok]), 90)) if ok.any() else float("nan"),
        "offsets": offsets.tolist(), "scores": scores.tolist(), "distinct": distinct.tolist(),
        "local_offset": local.tolist(),
    }
    return alignment


def match_frames(emu_idx: np.ndarray, phone_t: np.ndarray, alignment: Alignment,
                 tolerance: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Nearest phone frame for each emulator frame index. Returns (phone frame index, -1 where no
    phone frame lies within ``tolerance`` emulator frames or outside the matched part; time error in
    emulator frames)."""
    phone_t = np.asarray(phone_t, np.float64)
    want = alignment.phone_time(emu_idx)
    safe = np.where(np.isfinite(want), want, phone_t[0])
    j = np.clip(np.searchsorted(phone_t, safe), 1, len(phone_t) - 1)
    j = np.where(np.abs(phone_t[j - 1] - safe) <= np.abs(phone_t[j] - safe), j - 1, j)
    error = alignment.emulator_frame(phone_t[j]) - np.asarray(emu_idx, np.float64)
    ok = np.isfinite(want) & np.isfinite(error) & (np.abs(error) <= tolerance)
    return np.where(ok, j, -1), np.where(ok, error, np.nan)
