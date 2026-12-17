"""Steering ticks that count on the player's reaction (scripts/live.py --steer-tone game).

A tick changes the steering only ~0.6 s later. Until then the player still acts on the ticks heard
before, which the kart's present direction does not show: the ticks went on too long, the arrow was let
go 0.6-0.7 s after the last one, and the kart turned ~60 deg too far, then the same the other way (live
runs, Dec 16). ``Anticipator`` remembers the ticks the player has not reacted to yet, plays the kart
forward over them (a Smith predictor), and gives the turn still needed after that.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from smk.guidance import road_turn
from smk.steer_tone import HOLD_SIDE

REACTION = 0.65                  # s from a tick to the arrow (pressed 0.53-0.61 s after a first tick, let go
                                 # 0.63-0.73 s after the last one)
HOLD = 1.25                      # an arrow stays down this many tick intervals after a tick
TURN_RATE = math.radians(105)    # rad / s with an arrow held; with TURN_LAG it explains 91 % of the kart's
TURN_LAG = 0.25                  # s  turning in 7 live runs
RATE_SMOOTHING = 0.1             # s: low-pass on the measured turning
STEP = 1 / 30                    # s: prediction step
GRID = 0.25                      # tiles: spacing of the road direction table
BEND_MIN = 0.5                   # rad: gentler turns are not "a bend" for _bend_side
BEND_SOON = 0.8                  # s before its start a bend counts already
AGAINST_BEND = math.radians(35)  # no ticks against the bend unless the kart points this far off that way now.
                                 # Watching the road (live run, Dec 16, 20:53) 52 % of the ticks in bends were
                                 # in the opposite ear: "you will turn too far". Silence says that too
LOOKAHEAD = 8.0                  # tiles: align with the road this far ahead, as steer_needed_8


class Anticipator:
    def __init__(self, ref, reaction: float = REACTION):
        self.reaction = reaction
        self.length = ref.length
        self.bends = [(float(a), float(b), int(side)) for a, b, side, angle in ref.turns if abs(angle) >= BEND_MIN]
        self.lap_turn = float(ref.heading_at(ref.length) - ref.heading_at(0.0))
        self.n = math.ceil(ref.length / GRID)
        self.table = [float(x) for x in ref.heading_at(np.arange(self.n) * ref.length / self.n)]
        self.reset()

    def reset(self):
        self.rate = 0.0                                  # rad / s the kart turns, + = right, smoothed
        self._prev: tuple[float, float] | None = None
        self._ticks: deque = deque()                     # (from, until, side) the arrow should be down

    def road(self, s: float) -> float:
        """Direction of the line at ``s`` tiles along it (rad, unwrapped over laps)."""
        laps, at = divmod(s, self.length)
        x = at / self.length * self.n
        i = int(x)
        a = self.table[min(i, self.n - 1)]
        b = self.table[i + 1] if i + 1 < self.n else self.table[0] + self.lap_turn
        return a + (b - a) * (x - i) + laps * self.lap_turn

    def _bend_side(self, s: float, speed: float) -> int:
        """Side (-1 / +1) of the bend the kart is in (its last 15 % apart) or about to enter; 0 for none,
        or between two of opposite sides."""
        sides = set()
        for start, end, side in self.bends:
            into = (s - start) % self.length
            if into < (end - start) * 0.85 or self.length - into < speed * BEND_SOON:
                sides.add(side)
        return sides.pop() if len(sides) == 1 else 0

    def ticked(self, t: float, level: int, interval: float):
        """A tick was played: the player will have that arrow down from t + reaction on."""
        start = t + self.reaction
        self._ticks.append((start, start + HOLD * interval, 1 if level > 0 else -1))

    def _arrow(self, t: float) -> int:
        for start, until, side in reversed(self._ticks):
            if start <= t:
                return side if t < until else 0
        return 0

    def turn(self, t: float, game: dict) -> float:
        """The turn needed (rad, + = right; road_turn) once the player has reacted to every tick so far."""
        s, off, speed = float(game["s"]), float(game["lateral_offset"]), float(game["speed"])
        heading = self.road(s) + float(game["heading_error"])
        if self._prev is not None and t > self._prev[0]:
            dt = t - self._prev[0]
            change = (heading - self._prev[1] + math.pi) % (2 * math.pi) - math.pi
            self.rate += (change / dt - self.rate) * min(1.0, dt / RATE_SMOOTHING)
        self._prev = (t, heading)
        while len(self._ticks) > 1 and self._ticks[1][0] < t and self._ticks[0][1] < t:
            self._ticks.popleft()
        now = road_turn(self.road(s + LOOKAHEAD) - heading, off)
        bend = self._bend_side(s, speed)
        rate = self.rate
        for k in range(round(self.reaction / STEP)):
            rate += (TURN_RATE * self._arrow(t + k * STEP) - rate) * STEP / TURN_LAG
            heading += rate * STEP
            error = heading - self.road(s)
            s += speed * math.cos(error) * STEP
            off += speed * math.sin(error) * STEP
        heading += rate * TURN_LAG                       # what it still turns after letting go
        turn = road_turn(self.road(s + LOOKAHEAD) - heading, off)
        if turn * bend < 0 and abs(turn) < HOLD_SIDE and -now * bend < AGAINST_BEND:
            return 0.0                                   # let go, do not steer against the bend
        return turn
