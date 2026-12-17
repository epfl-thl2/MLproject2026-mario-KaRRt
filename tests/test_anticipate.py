import math

import numpy as np
import pytest

from smk.anticipate import Anticipator
from smk.steer_tone import ANTICIPATING, SteeringTone


class Track:
    """Straight for 100 tiles, 90 deg right within ``bend`` tiles, straight again (not closed)."""
    length = 400.0

    def __init__(self, bend=10.0):
        self.bend = bend
        self.turns = np.array([[100, 100 + bend, 1, math.pi / 2]])

    def heading_at(self, s):
        return np.interp(s, [100, 100 + self.bend], [0, math.pi / 2])


def game(s=20.0, heading_error=0.0, offset=0.0, speed=15.0):
    return {"s": s, "heading_error": heading_error, "lateral_offset": offset, "speed": speed}


def test_straight_on_the_line_needs_no_turn():
    assert Anticipator(Track()).turn(0.0, game()) == pytest.approx(0.0, abs=1e-6)


def test_ticks_not_reacted_to_yet_count_as_turning():
    fresh, told = Anticipator(Track()), Anticipator(Track())
    off = game(heading_error=-0.9)                         # pointing left: steer right
    before = fresh.turn(1.0, off)
    for k in range(4):
        told.ticked(0.4 + k * 0.15, 3, 0.15)
    assert before > 0.8 and told.turn(1.0, off) < before - 0.4
    fresh.ticked(0.4, -3, 0.15)                            # left ticks: even more right needed afterwards
    assert fresh.turn(1.1, off) > before


def test_the_side_changes_when_the_arrow_is_due_to_be_let_go():
    a = Anticipator(Track(), reaction=0.6)
    a.ticked(0.0, 2, 0.2)
    assert [a._arrow(t) for t in (0.5, 0.7, 0.9)] == [0, 1, 0]


def test_no_ticks_against_the_bend_while_turning_well():
    def turn(error, s=110, bend=30):                       # turning right fast, in a right bend
        a = Anticipator(Track(bend))
        a.turn(0.0, game(s=s - 1, heading_error=error - 0.2))
        return a.turn(0.1, game(s=s, heading_error=error))
    assert turn(0.3) == 0.0                                # would turn too far: silence, not a left tick
    assert turn(1.4) < 0                                   # points far too much right: left ticks
    assert turn(0.3, s=60) < 0                             # on a straight: as before


def test_a_bend_is_seen_before_it_comes():
    a = Anticipator(Track(), reaction=0.65)
    assert abs(a.turn(0.0, game(s=60))) < 0.05 and a.turn(0.1, game(s=88)) > 0.5


def test_road_is_continuous_over_the_lap():
    a = Anticipator(Track())
    assert a.road(400.1) - a.road(399.9) == pytest.approx(0.0, abs=0.01)
    assert a.road(500 + 10) == pytest.approx(a.road(110) + a.lap_turn)


def test_anticipating_ticks_are_never_slow_and_stop_when_nearly_lined_up():
    tone = SteeringTone(**ANTICIPATING)
    assert tone.interval(1) == pytest.approx(0.2) and tone.interval(6) == pytest.approx(1 / 8)
    assert tone.update(0.0, math.radians(20)) is None and tone.update(0.1, math.radians(25)) == 1
