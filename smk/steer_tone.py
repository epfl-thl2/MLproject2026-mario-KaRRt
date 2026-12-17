"""Continuous stereo steering tone for live play: a "parking sensor" built on the policy's beeps.

The tone cues (``GuidancePolicy(tones=True)``, Dec 2) say *that* the kart should steer, with one
short stereo beep per correction (NUDGE / BACK). For a blind player that is a sample every second
or so. The steering tone instead says *how much*, all the time:

    bearing to the line 8 tiles ahead (rad, + = right; label ``steer_to_line_8``)
    |bearing| < DEAD_ZONE              silence: on the line
    further off                        ticks in the ear of the side to steer to (that ear only, as
                                       the policy's beeps), faster (TICK_RATE) and higher (PITCH)
                                       the further off

Off the road (the game's road margin: the track's tile map) a second sound, a low hum, plays in
the ear of the side the road is on, louder the further off (RoadSound); it stops on the road,
which says "back on the road" without words.

Built as the policy's beeps (100-sample fades, as ``make_tone`` in scripts/live.py), shorter and
quieter, on a channel of its own; low and hollow on the left, high and clear on the right. The live loop keeps it quiet
while a word or a turn beep plays, when standing, and while turning back after a wrong way (the
bearing is ~180 deg there, its sign arbitrary). With it, the policy drops its own correction beeps
(``GuidancePolicy(steer_tone=True)``): the tone gives the same information continuously.
"""
from __future__ import annotations

import math

import numpy as np

DEAD_ZONE = math.radians(15)     # on the line within this: silence. A sighted driver is typically 18 deg off
FULL = math.radians(75)          # the line 8 tiles ahead (p90 42 deg; recorded race, Dec 14), so their ticks
                                 # are slow and soft; this far off (or more): fastest, highest, hardest aside
LEVELS = 6                       # steps between DEAD_ZONE and FULL, per side
TICK_RATE = (2.0, 8.0)           # ticks / s at level 1 and LEVELS
PITCH = {-1: (330.0, 440.0), 1: (880.0, 1170.0)}   # Hz at level 1 and LEVELS: left always low, right always high,
                                 # an octave or more apart, so the side is clear from the sound alone too
OVERTONES = {-1: ((1, 1.0), (3, 0.45), (5, 0.2)), 1: ((1, 1.0),)}   # (multiple, strength): a hollow "bop" left
                                 # (also makes the low tone carry on small speakers), a clear "bip" right
TICK = 0.045                     # s per tick
AMPLITUDE = 5000                 # int16 peak (the policy's beeps: 8000)
FADE = 100                       # samples, as the policy's beeps
LEAD = 0.6                       # s (--steer-tone model; with the game smk.anticipate does this instead):
                                 # ticks follow the bearing expected this far ahead (its rate of change):
                                 # turning toward the road, they stop early. In the live runs of Dec 16 the kart
                                 # kept turning ~1 s (45-75 deg) after they ended. Simulated driver reacting in
                                 # 0.5-0.65 s, in the emulator: 17 % further than with 0.3 s
HOLD_SIDE = math.radians(120)    # facing back (the road further round than this) either way round works: keep
                                 # the ear, so it does not jump from side to side at 180 deg
RATE_SMOOTHING = 0.1             # s: low-pass on that rate
TICK_DUCK = 0.5                  # tick volume while a word or a turn beep plays (not silent: how hard to turn)


def level(bearing: float, dead_zone: float = DEAD_ZONE) -> int:
    """Signed level for a bearing: 0 in the dead zone, +-1 .. +-LEVELS (+ = steer right)."""
    off = abs(bearing)
    if off < dead_zone:
        return 0
    k = min(LEVELS, 1 + int((off - dead_zone) / (FULL - dead_zone) * LEVELS))
    return k if bearing > 0 else -k


def _fraction(lv: int) -> float:
    return (abs(lv) - 1) / (LEVELS - 1)


def tick_rate(lv: int, slowest: float = TICK_RATE[0]) -> float:
    return slowest + _fraction(lv) * (TICK_RATE[1] - slowest)


def tick_samples(lv: int, rate: int) -> np.ndarray:
    """(N, 2) int16 stereo tick for level ``lv`` (!= 0) at sample rate ``rate``, in one ear only:
    the left for "steer left", the right for "steer right" (as the policy's beeps), each side with
    its own sound: a low hollow "bop" left, a high clear "bip" right (PITCH, OVERTONES)."""
    frac = _fraction(lv)
    n = round(TICK * rate)
    t = np.arange(n) / rate
    fade = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / FADE)
    side = 1 if lv > 0 else -1
    low, high = PITCH[side]
    wave = sum(a * np.sin(2 * np.pi * k * (low + frac * (high - low)) * t) for k, a in OVERTONES[side])
    wave = AMPLITUDE * wave / np.abs(wave).max() * fade
    out = np.zeros((n, 2), np.int16)
    out[:, int(lv > 0)] = wave.astype(np.int16)
    return out


class SteeringTone:
    """When to tick. Call ``update`` as often as possible (every emulator frame); it returns the
    level to play now, or None. The level is that of the bearing LEAD s ahead (bearing + its rate
    of change x LEAD), and the interval follows it at once: steering further off makes the next
    tick come sooner, already turning toward the road makes the ticks slow down and stop early."""

    def __init__(self, lead: float = LEAD, dead_zone: float = DEAD_ZONE, slowest: float = TICK_RATE[0]):
        self.lead, self.dead_zone, self.slowest = lead, dead_zone, slowest
        self._last = -math.inf
        self._prev: tuple[float, float] | None = None      # (t, bearing) at the last update
        self.rate = 0.0                                      # rad / s, smoothed
        self._side = 0                                       # side of the bearing (-1 / +1), held when facing back

    def interval(self, lv: int) -> float:
        """Seconds between ticks at a level."""
        return 1 / tick_rate(lv, self.slowest)

    def update(self, t: float, bearing: float | None, quiet: bool = False) -> int | None:
        if bearing is None:
            self._prev, self.rate, self._side = None, 0.0, 0
            return None
        if self._prev is not None and t > self._prev[0]:
            dt = t - self._prev[0]
            change = (bearing - self._prev[1] + math.pi) % (2 * math.pi) - math.pi
            self.rate += (change / dt - self.rate) * min(1.0, dt / RATE_SMOOTHING)
        self._prev = (t, bearing)
        facing_back = abs(bearing) > HOLD_SIDE
        if not self._side or not facing_back:
            self._side = 1 if bearing > 0 else -1
        if quiet:
            return None
        lv = self._side * LEVELS if facing_back else level(bearing + self.rate * self.lead, self.dead_zone)
        if lv == 0 or t - self._last < self.interval(lv):
            return None
        self._last = t
        return lv


# With smk.anticipate the turn given already counts on the player's reaction: no look-ahead here, silence
# when nearly lined up, and no slow ticks: an arrow stays down until the next tick fails to come, 0.6 s at
# 2 ticks / s, which is 60 deg of turning.
ANTICIPATING = dict(lead=0.0, dead_zone=math.radians(22), slowest=5.0)


# --- off the road: a low hum in the ear of the road's side ----------------------------------------
ROAD_ON = -1.0          # tiles (game road margin, from the tile map): further off than this -> hum...
ROAD_OFF = -0.5         # ...until back within this (no flicker on the edge)
ROAD_FULL = 10.0        # tiles off: loudest
ROAD_VOLUME = (0.25, 1.0)   # channel volume at ROAD_ON and ROAD_FULL
DUCK = 0.3              # volume factor while a word or a turn beep plays
HUM_HZ = (110.0, 165.0)     # a low fifth, far below the ticks (440-760 Hz) and the beeps
HUM_PULSE = 6.0         # Hz: a slow throb, so it reads as "rough ground", not as a note
HUM_AMPLITUDE = 6000


def hum_samples(rate: int, seconds: float = 1.0) -> np.ndarray:
    """(N, 2) int16 mono-in-both-channels hum, ``seconds`` long, a whole number of pulses so it
    loops without a click; the live loop pans it with the channel volume (left, right)."""
    n = round(seconds * rate)
    t = np.arange(n) / rate
    tone = sum(np.sin(2 * np.pi * f * t) for f in HUM_HZ) / len(HUM_HZ)
    pulse = 0.6 + 0.4 * np.sin(2 * np.pi * HUM_PULSE * t)
    wave = (HUM_AMPLITUDE * tone * pulse).astype(np.int16)
    return np.stack([wave, wave], axis=1)


class RoadSound:
    """Whether and how loud to hum. ``update`` returns (left, right) channel volumes, (0, 0) for
    silence: off the road (game road margin < ROAD_ON, until >= ROAD_OFF), in the ear of the side
    of ``bearing`` (to the line 8 tiles ahead along the track: the road you should go back to, not
    the nearest road, which can be another part of the track across a hairpin), louder further off."""

    def __init__(self):
        self.on = False

    def update(self, margin: float | None, bearing: float | None, quiet: bool = False,
               duck: bool = False) -> tuple[float, float]:
        if margin is None or bearing is None:
            self.on = False
            return 0.0, 0.0
        self.on = margin < ROAD_ON or (self.on and margin < ROAD_OFF)
        if not self.on or quiet:
            return 0.0, 0.0
        frac = min(1.0, (-margin - -ROAD_ON) / (ROAD_FULL - -ROAD_ON))
        v = (ROAD_VOLUME[0] + max(0.0, frac) * (ROAD_VOLUME[1] - ROAD_VOLUME[0])) * (DUCK if duck else 1.0)
        return (0.0, v) if bearing > 0 else (v, 0.0)
