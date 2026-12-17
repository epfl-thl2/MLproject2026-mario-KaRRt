import math

import numpy as np

from smk import steer_tone as st


def test_level_dead_zone_sides_and_cap():
    assert st.level(0.0) == 0 and st.level(math.radians(12)) == 0 and st.level(-math.radians(12)) == 0
    assert st.level(math.radians(18)) == 1 and st.level(-math.radians(18)) == -1
    assert st.level(math.radians(90)) == st.LEVELS and st.level(-math.radians(170)) == -st.LEVELS
    levels = [st.level(math.radians(a)) for a in range(15, 76)]
    assert levels == sorted(levels)                      # further off -> higher level


def energy(x):
    return np.abs(x.astype(float)).sum(axis=0)


def test_tick_plays_in_the_ear_of_the_steering_side_only():
    rate = 22050
    right, left = st.tick_samples(1, rate), st.tick_samples(-st.LEVELS, rate)
    assert energy(right)[0] == 0 and energy(right)[1] > 0        # steer right: right ear only
    assert energy(left)[1] == 0 and energy(left)[0] > 0
    assert len(right) == round(st.TICK * rate) and np.abs(right).max() <= st.AMPLITUDE


def test_left_and_right_ticks_sound_different_at_every_level():
    rate = 22050

    def pitch(lv):
        wave = st.tick_samples(lv, rate)[:, int(lv > 0)].astype(float)
        return np.abs(np.fft.rfft(wave, 1 << 16)).argmax() * rate / (1 << 16)

    left, right = ([pitch(side * k) for k in range(1, st.LEVELS + 1)] for side in (-1, 1))
    assert left == sorted(left) and right == sorted(right)       # higher the further off
    assert min(right) > 1.9 * max(left)                          # never the same range


def ticks(bearing, seconds=2.0, dt=1 / 60, **kw):
    tone, out = st.SteeringTone(), []
    for k in range(int(seconds / dt)):
        lv = tone.update(k * dt, bearing, **kw)
        if lv:
            out.append(lv)
    return out


def test_ticks_faster_further_off_and_silent_on_the_line():
    assert ticks(0.0) == []
    slow, fast = ticks(math.radians(18)), ticks(-math.radians(80))
    assert set(slow) == {1} and set(fast) == {-st.LEVELS}
    assert 3 <= len(slow) <= 5 and 14 <= len(fast) <= 17     # ~2 / ~8 ticks a second
    assert ticks(1.0, quiet=True) == [] and ticks(None) == []


def test_road_sound_off_the_road_in_the_ear_of_the_road_side():
    road = st.RoadSound()
    assert road.update(3.0, 0.5) == (0.0, 0.0)                   # on the road: silent
    assert road.update(-0.8, 0.5) == (0.0, 0.0)                  # on the edge: not yet
    left, right = road.update(-2.0, 0.5)
    assert left == 0 and 0 < right < 0.5                         # the road (line ahead) is right: right ear, soft
    assert road.update(-0.8, 0.5)[1] > 0                         # still on until back within ROAD_OFF
    assert road.update(-0.2, 0.5) == (0.0, 0.0)
    far = road.update(-15.0, -0.5)
    assert far[0] == st.ROAD_VOLUME[1] and far[1] == 0           # far off, road on the left: loud, left ear
    assert road.update(-15.0, -0.5, duck=True)[0] == st.ROAD_VOLUME[1] * st.DUCK
    assert road.update(-15.0, -0.5, quiet=True) == (0.0, 0.0)
    assert road.update(None, None) == (0.0, 0.0)


def test_hum_loops_without_a_click():
    hum = st.hum_samples(22050)
    assert hum.shape == (22050, 2) and (hum[:, 0] == hum[:, 1]).all()
    assert abs(int(hum[0, 0]) - int(hum[-1, 0])) < 200          # whole pulses: the loop joins smoothly


def test_ticks_fade_early_when_already_turning_toward_the_line():
    # the line 40 deg right, closing at 90 deg/s: in 0.3 s it is 13 deg off -> silent already
    tone, dt, out = st.SteeringTone(), 1 / 60, []
    for k in range(30):
        lv = tone.update(k * dt, math.radians(40 - 90 * k * dt))
        if lv:
            out.append((k, lv))
    still = st.SteeringTone()
    right = [k for k, lv in out if lv > 0]
    assert right and max(right) < 15                                          # stops well before 40 deg is gone
    assert any(lv < 0 for k, lv in out if k < 27)       # still turning fast near the line: a little the other way
    assert still.update(0.0, math.radians(40)) > 0                            # not turning: ticks


def test_facing_back_keeps_the_ear_until_the_other_way_is_clearly_shorter():
    tone = st.SteeringTone()
    degrees = [160, 175, -175, -160, -130, -110, -90]      # turning the wrong way round, past 180
    out = [tone.update(float(k), math.radians(d)) for k, d in enumerate(degrees)]
    assert [lv > 0 for lv in out] == [True] * 5 + [False] * 2
    assert [abs(lv) for lv in out[:5]] == [st.LEVELS] * 5
