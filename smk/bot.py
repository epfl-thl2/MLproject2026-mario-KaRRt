"""Scripted driving for automatic data collection (scripts/autorecord.py).

A bot run is driven by Kenza's ray-casting autopilot (smk/autopilot.py). It cannot recover on its own:
off the road every ray is empty, and after a U-turn it happily follows the road the wrong way. So
whenever the kart is off the road or going the wrong way, ``LineFollower`` takes over and steers
back towards the reference line (pure pursuit on the oracle's ``steer_to_line_8``).

``Unsticker`` gets the kart free when it stops, typically nose against a wall. Run traces showed how
Super Mario Kart behaves there: a kart cannot turn at standstill and cannot reverse (the brake does
nothing at speed 0), but hop-turns (R + steer while accelerating) rotate it and get it moving.

``MistakeMaker`` makes the runs "messy" on purpose: every few seconds it overrides the driver with a
random mistake (drift to an edge, coast, turn around and drive the wrong way). Frames where a
mistake is being made are flagged exactly like holding Tab while recording: their geometry labels
are kept, but the action targets are not learned. scripts/autorecord.py flags the frames driven by
``LineFollower`` and ``Unsticker`` too: their steering is a crude placeholder, so the steering
targets come only from the autopilot and from human runs. "Clean" runs therefore mean "no
deliberate mistakes", not "always on the road".

Settings and checks shared with scripts/autorecord.py are here too, so they are unit-tested:
``autopilot_settings`` (distinct autopilot settings for consecutive seeds), ``actions_hash``
(duplicate runs) and ``line_jumps`` (runs whose labels are wrong because the line match snapped).

This module only decides which buttons to press; it needs no emulator, so it is unit-tested.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

import numpy as np

from smk import splits
from smk.reference import REFERENCE_DIR

MISTAKES = ("drift", "coast", "uturn")
# Autopilot settings varied between runs (the grid make_reference.py searches), so that clean runs
# drive different lines instead of replaying the same deterministic lap.
AUTOPILOT_VARIATION = dict(brake_distance=[14, 18, 24], brake_speed=[450, 550, 650], deadband_deg=[3, 5, 8])
MAX_LINE_JUMP = 3.0         # tiles along the reference line in one frame: more means the match snapped
MAX_KART_STEP = 2.0         # tiles in one frame: more is a respawn, where a jump along the line is real


def autopilot_settings(seed: int) -> dict:
    """Autopilot settings of the run with this seed. Consecutive seeds walk through every
    combination of ``AUTOPILOT_VARIATION`` before any repeats (27 different clean runs per track),
    in a fixed shuffled order: in product order, neighbouring seeds differ only in the dead band,
    which often does not change the lap at all."""
    combinations = list(itertools.product(*AUTOPILOT_VARIATION.values()))
    order = np.random.default_rng(0).permutation(len(combinations))
    return dict(zip(AUTOPILOT_VARIATION, combinations[order[seed % len(combinations)]], strict=True))


def actions_hash(actions: np.ndarray) -> str:
    """Fingerprint of a run's button presses: the emulator is deterministic, so two runs from the
    same start state with the same hash are the same run."""
    return hashlib.sha1(np.ascontiguousarray(actions, dtype=np.uint8).tobytes()).hexdigest()


def line_jumps(progress: np.ndarray, kart_xy: np.ndarray) -> int:
    """Frames where the position along the reference line moves by more than ``MAX_LINE_JUMP``
    tiles while the kart itself moved normally (no respawn): the line match snapped to another
    stretch of track (e.g. a parallel corridor on Bowser Castle), so the labels there are wrong.

    ``progress``: (N,) tiles along the line (NaN before the race); ``kart_xy``: (N, 2) in tiles."""
    jump = np.abs(np.diff(progress)) > MAX_LINE_JUMP                 # NaN compares False
    moved = np.hypot(*np.diff(kart_xy, axis=0).T)
    return int(np.sum(jump & (moved <= MAX_KART_STEP)))


def bot_tracks(tracks=None) -> list[str]:
    """Tracks the bot may record: train tracks (all of them by default) that have a reference.

    Validation and test tracks are refused, so they keep only human runs and their scores still
    mean "works on real play"."""
    tracks = list(tracks) if tracks else splits.tracks("train")
    refused = [t for t in tracks if splits.split_of(t) in ("val", "test")]
    if refused:
        raise ValueError(f"{refused} are validation / test tracks: they keep human runs only")
    missing = [t for t in tracks if not (REFERENCE_DIR / f"{t}.npz").exists()]
    if missing:
        raise ValueError(f"no reference line for {missing} (scripts/make_reference.py): labels need one")
    return tracks


@dataclass
class LineFollower:
    """Steers towards the reference line ``lookahead`` tiles ahead (the oracle's ``steer_to_line``).

    Always accelerates (a kart only turns while moving) and adds hop-turns above ``hop_deg`` to turn
    tighter; turns around by itself when driving the wrong way (the bearing is then ~180°)."""

    deadband_deg: float = 8.0
    hop_deg: float = 60.0
    lookahead: int = 8

    def buttons(self, labels: dict, frame: int) -> list[str]:
        bearing = np.rad2deg(labels[f"steer_to_line_{self.lookahead}"])
        btns = ["B"]
        if bearing > self.deadband_deg:
            btns.append("RIGHT")
        elif bearing < -self.deadband_deg:
            btns.append("LEFT")
        if abs(bearing) > self.hop_deg and hop_now(frame):
            btns.append("R")
        return btns


def hop_now(frame: int) -> bool:
    """R pressed 8 frames, released 8 frames: each press is a new hop."""
    return (frame // 8) % 2 == 0


class Unsticker:
    """Escape manoeuvre after ``stuck_s`` seconds below ``min_speed`` (raw RAM speed units):
    accelerate and hop-turn towards the line until the kart moves again. ``None`` when not needed."""

    def __init__(self, fps: int = 60, min_speed: int = 60, stuck_s: float = 1.0):
        self.min_speed, self.stuck = min_speed, int(stuck_s * fps)
        self.slow_since: int | None = None
        self.escapes = 0                         # number of escape manoeuvres started

    def step(self, frame: int, speed: int, bearing: float) -> list[str] | None:
        if speed >= self.min_speed:
            self.slow_since = None
            return None
        if self.slow_since is None:
            self.slow_since = frame
        stuck_for = frame - self.slow_since - self.stuck
        if stuck_for < 0:
            return None
        if stuck_for == 0:
            self.escapes += 1
        return ["B", "RIGHT" if bearing >= 0 else "LEFT"] + (["R"] if hop_now(stuck_for) else [])


def needs_recovery(labels: dict) -> bool:
    """Off the road or going the wrong way: situations the autopilot cannot handle."""
    return bool(labels["wrong_way"]) or labels["road_margin"] < 0


class MistakeMaker:
    """Random mistakes, about one every ``mean_gap_s`` seconds of racing (0 = clean runs).

    ``step`` returns ``(buttons, flag)``: ``buttons`` replaces the driver's buttons while a mistake
    is being made (``None`` = let the driver drive), ``flag`` marks the frame as "do not learn the
    action" (like Tab). A U-turn steers until the kart faces the wrong way, then keeps driving
    (the driver steers, still flagged) for a moment before the recovery starts.
    """

    def __init__(self, rng: np.random.Generator, mean_gap_s: float = 6.0, fps: int = 60,
                 kinds=MISTAKES, warmup_s: float = 3.0, max_uturn_s: float = 3.0):
        unknown = set(kinds) - set(MISTAKES)
        if unknown:
            raise ValueError(f"unknown mistakes {sorted(unknown)}, expected some of {MISTAKES}")
        self.rng, self.fps, self.kinds = rng, fps, tuple(kinds)
        self.mean_gap = mean_gap_s * fps
        self.max_uturn = int(max_uturn_s * fps)
        self.next_start = int(warmup_s * fps) + self._gap()
        self.current: dict | None = None          # {"kind", "direction", "end", "phase"}
        self.log: list[tuple[int, str]] = []      # (frame, kind) of every mistake started

    def _gap(self) -> int:
        return int(self.rng.exponential(self.mean_gap)) if self.mean_gap > 0 else -1

    def _start(self, frame: int) -> None:
        kind = self.kinds[self.rng.integers(len(self.kinds))]
        direction = "LEFT" if self.rng.random() < 0.5 else "RIGHT"
        duration = {"drift": (0.3, 0.8), "coast": (0.5, 1.5), "uturn": (1.0, 2.0)}[kind]
        length = int(self.rng.uniform(*duration) * self.fps)
        # uturn: "end" first bounds the turning phase, then the wrong-way drive (``length``)
        end = frame + (self.max_uturn if kind == "uturn" else length)
        self.current = {"kind": kind, "direction": direction, "end": end, "phase": "turn", "drive": length}
        self.log.append((frame, kind))

    def step(self, frame: int, driver_buttons: list[str], wrong_way: bool,
             can_start: bool = True) -> tuple[list[str] | None, int]:
        """``frame``: frames since the race started; ``driver_buttons``: what the autopilot would press
        (it follows the road even the wrong way, which the wrong-way drive needs); ``can_start``:
        whether a new mistake may start now (not while the kart is still recovering from one)."""
        if self.current is None:
            if self.mean_gap <= 0 or frame < self.next_start or not can_start:
                return None, 0
            self._start(frame)
        m = self.current
        if m["kind"] == "uturn" and m["phase"] == "turn" and (wrong_way or frame >= m["end"]):
            m["phase"], m["end"] = "wrong-way drive", frame + m["drive"]
        if frame >= m["end"]:
            self.current = None
            self.next_start = frame + max(self._gap(), self.fps)       # at least 1 s of recovery
            return None, 0
        if m["kind"] == "drift":
            return ["B", m["direction"]], 1
        if m["kind"] == "uturn" and m["phase"] == "turn":       # half throttle: a tighter turn, not a
            return (["B"] if frame % 2 else []) + [m["direction"]], 1   # flight across the grass
        if m["kind"] == "coast":
            return [b for b in driver_buttons if b != "B"], 1
        return list(driver_buttons), 1                                   # wrong-way drive
