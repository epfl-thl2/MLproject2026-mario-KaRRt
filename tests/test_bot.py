"""Bot driving logic (no emulator needed)."""
import numpy as np
import pytest

from smk import bot
from smk.bot import (AUTOPILOT_VARIATION, MISTAKES, LineFollower, MistakeMaker, Unsticker, actions_hash,
                     autopilot_settings, bot_tracks, line_jumps, needs_recovery)


def labels(bearing_deg=0.0, wrong_way=False, road_margin=1.0):
    return {"steer_to_line_8": np.deg2rad(bearing_deg), "wrong_way": wrong_way, "road_margin": road_margin}


def test_line_follower_steers_towards_the_line():
    follower = LineFollower()
    assert follower.buttons(labels(30), 0) == ["B", "RIGHT"]
    assert follower.buttons(labels(-30), 0) == ["B", "LEFT"]
    assert follower.buttons(labels(2), 0) == ["B"]                            # within the dead band
    hard = [follower.buttons(labels(170), f) for f in range(32)]              # wrong way: turn around
    assert all(b[:2] == ["B", "RIGHT"] for b in hard)                        # keep moving: turn needs speed
    assert sum("R" in b for b in hard) == 16                                 # hop-turns, 8 on / 8 off
    assert "R" not in follower.buttons(labels(30), 0)                        # no hops in gentle corrections


def test_recovery_when_off_road_or_wrong_way():
    assert not needs_recovery(labels())
    assert needs_recovery(labels(road_margin=-0.5)) and needs_recovery(labels(wrong_way=True))


def run(maker, frames=6000, wrong_way=lambda f: False, driver=("B", "LEFT")):
    return [maker.step(f, list(driver), wrong_way(f)) for f in range(frames)]


def test_no_mistakes_when_disabled():
    assert all(step == (None, 0) for step in run(MistakeMaker(np.random.default_rng(0), mean_gap_s=0)))


@pytest.mark.parametrize("kind", MISTAKES)
def test_mistakes_are_flagged_and_followed_by_recovery(kind):
    maker = MistakeMaker(np.random.default_rng(1), mean_gap_s=2, kinds=(kind,), warmup_s=1)
    steps = run(maker, wrong_way=lambda f: True)              # the U-turn "succeeds" at once
    flags = np.array([flag for _, flag in steps])
    assert flags[:60].sum() == 0                              # warm-up: no mistake in the first second
    assert len(maker.log) >= 5 and {k for _, k in maker.log} == {kind}
    assert all((buttons is None) == (flag == 0) for buttons, flag in steps)   # flagged = overridden
    gaps = np.diff(np.flatnonzero(np.diff(flags) != 0))      # alternating mistake / recovery segments
    assert gaps[1::2].min() >= 60                            # at least 1 s of unflagged recovery
    first = next(b for b, flag in steps if flag)
    if kind == "drift":
        assert first[0] == "B" and first[1] in ("LEFT", "RIGHT")
    if kind == "coast":
        assert first == ["LEFT"]                              # the driver steers, no accelerator


def test_uturn_turns_until_wrong_way_then_drives_on():
    maker = MistakeMaker(np.random.default_rng(2), mean_gap_s=1, kinds=("uturn",), warmup_s=0)
    first_mistake = maker.next_start
    turned = first_mistake + 30                               # facing the wrong way 0.5 s later
    steps = run(maker, frames=first_mistake + 400, wrong_way=lambda f: f >= turned)
    turning = [b for b, _ in steps[first_mistake:turned]]
    direction = turning[0][-1]
    assert all(b[-1] == direction for b in turning)                          # hold one direction
    assert 0.4 < np.mean(["B" in b for b in turning]) < 0.6                  # at half throttle
    assert steps[turned + 10][0] == ["B", "LEFT"]            # then the driver's buttons, still flagged
    assert steps[turned + 10][1] == 1


def test_mistakes_are_reproducible():
    a = MistakeMaker(np.random.default_rng(5), mean_gap_s=3)
    b = MistakeMaker(np.random.default_rng(5), mean_gap_s=3)
    assert run(a) == run(b) and a.log == b.log


def test_bot_tracks_keep_validation_and_test_human(monkeypatch, tmp_path):
    parts = {"train": ["A", "B"], "val": ["V"], "test": ["T"]}
    monkeypatch.setattr(bot.splits, "tracks", lambda part: list(parts[part]))
    monkeypatch.setattr(bot.splits, "split_of",
                        lambda t: next((p for p, ts in parts.items() if t in ts), None))
    monkeypatch.setattr(bot, "REFERENCE_DIR", tmp_path)
    (tmp_path / "A.npz").touch()
    assert bot_tracks(["A"]) == ["A"]
    with pytest.raises(ValueError, match="validation / test"):
        bot_tracks(["A", "V"])
    with pytest.raises(ValueError, match="reference"):
        bot_tracks()                                          # B has no reference line
    with pytest.raises(ValueError):
        MistakeMaker(np.random.default_rng(0), kinds=("crash",))


def test_mistakes_wait_while_recovering():
    maker = MistakeMaker(np.random.default_rng(3), mean_gap_s=1, warmup_s=0)
    assert all(maker.step(f, ["B"], False, can_start=False) == (None, 0) for f in range(600))
    assert maker.log == []
    assert any(flag for _, flag in (maker.step(f, ["B"], False) for f in range(600, 1200)))


def test_unsticker_escapes_only_when_stopped():
    u = Unsticker(stuck_s=1.0)
    assert all(u.step(f, 500, 0.3) is None for f in range(200))              # moving: nothing to do
    stopped = [u.step(f, 0, 0.3) for f in range(200, 400)]                   # line to the right
    assert all(b is None for b in stopped[:60]) and u.escapes == 1           # waits 1 s first
    escape = stopped[60:]
    assert all(b[:2] == ["B", "RIGHT"] for b in escape)                      # hop-turn towards the line
    assert 0.4 < np.mean(["R" in b for b in escape]) < 0.6
    assert u.step(400, 500, 0.3) is None and u.slow_since is None            # moving again: reset


def test_consecutive_seeds_use_every_autopilot_setting_once():
    settings = [autopilot_settings(seed) for seed in range(100, 127)]
    assert len({tuple(s.values()) for s in settings}) == 27                  # 3 x 3 x 3, no repeat
    assert all(s[k] in AUTOPILOT_VARIATION[k] for s in settings for k in s)
    assert autopilot_settings(127) == autopilot_settings(100)                 # then the cycle repeats


def test_actions_hash_identifies_identical_runs():
    actions = np.zeros((100, 12), np.uint8)
    other = actions.copy()
    other[50, 0] = 1
    assert actions_hash(actions) == actions_hash(actions.copy()) != actions_hash(other)


def test_line_jumps_count_snaps_but_not_respawns():
    progress = np.array([np.nan, 0.0, 0.5, 1.0, 12.0, 12.5, 20.0])       # +11 and +7.5 tiles in one frame
    kart_xy = np.array([[0, 0], [0, 0], [0.5, 0], [1, 0], [1.5, 0], [2, 0], [9, 0]], float)
    assert line_jumps(progress, kart_xy) == 1                                 # the last one is a respawn
    assert line_jumps(np.arange(7.0) * 0.5, kart_xy) == 0
