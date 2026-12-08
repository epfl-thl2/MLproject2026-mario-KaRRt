"""Label generator tests. The `needs_game` ones need stable-retro, the ROM, the MarioCircuit1.TimeTrial
state and references/MarioCircuit1.npz; the others run everywhere (CI included)."""
import importlib.util

import numpy as np
import pytest

from smk.autopilot import Autopilot
from smk.env import GAME_DIR, action, make_env, physics_map
from smk.labels import PROJ_SLACK, TURN_CLASSES, compute_labels, next_turn, project, turn_class
from smk.recording import Episode, load
from smk.reference import REFERENCE_DIR, Reference

STATE = "MarioCircuit1.TimeTrial"
needs_game = pytest.mark.skipif(
    importlib.util.find_spec("stable_retro") is None
    or not (GAME_DIR / "rom.sfc").exists() or not (GAME_DIR / f"{STATE}.state").exists()
    or not (REFERENCE_DIR / "MarioCircuit1.npz").exists(),
    reason="stable-retro, ROM, start state or reference missing",
)


def test_turn_class():
    deg = np.deg2rad([0, -10, -20, 20, -70, 70])
    names = [TURN_CLASSES[c] for c in turn_class(deg)]
    assert names == ["straight", "straight", "left", "right", "sharp_left", "sharp_right"]


def test_turn_class_thresholds_scale_with_horizon():
    # 8 tiles: turn >= 7.5 deg, sharp >= 30 deg; 32 tiles: turn >= 30 deg, sharp >= 120 deg
    deg = np.deg2rad([-5, -10, 35])
    assert [TURN_CLASSES[c] for c in turn_class(deg, 8)] == ["straight", "left", "sharp_right"]
    deg = np.deg2rad([-20, 60, -130])
    assert [TURN_CLASSES[c] for c in turn_class(deg, 32)] == ["straight", "right", "sharp_left"]


@pytest.fixture(scope="module")
def autopilot_labels(tmp_path_factory):
    env = make_env(state=STATE)
    env.reset()
    ep = Episode(state=STATE, player="_test", buttons=env.unwrapped.buttons)
    a = action(env)
    obs, _, _, _, info = env.step(a)
    ep.add(env, a, info, obs)
    ap = Autopilot(physics_map(env))
    for _ in range(60 * 22):
        a = action(env, *ap.buttons(info))
        obs, _, _, _, info = env.step(a)
        ep.add(env, a, info, obs)
    env.close()
    path = ep.save(tmp_path_factory.mktemp("raw"))
    episode = load(path)
    return episode, compute_labels(episode, Reference.load("MarioCircuit1"))


@needs_game
def test_autopilot_stays_on_reference(autopilot_labels):
    _, lab = autopilot_labels
    moving = lab["racing"] & (lab["speed"] > 1)
    assert np.nanmedian(np.abs(lab["lateral_offset"][moving])) < 1.5
    assert np.rad2deg(np.nanmedian(np.abs(lab["heading_error"][moving]))) < 10
    assert not lab["wrong_way"][moving].any()


@needs_game
def test_progress_is_monotonic(autopilot_labels):
    _, lab = autopilot_labels
    ref = Reference.load("MarioCircuit1")
    s = lab["s"][lab["racing"] & (lab["speed"] > 1)]
    ds = (np.diff(s) + ref.length / 2) % ref.length - ref.length / 2
    assert np.mean(ds >= -0.5) > 0.98


@needs_game
def test_warning_precedes_each_turn(autopilot_labels):
    _, lab = autopilot_labels
    entries = np.flatnonzero(np.diff(lab["in_turn"].astype(int)) == 1) + 1
    entries = [e for e in entries if lab["racing"][e] and lab["speed"][e] > 5 and e > 300]
    assert entries, "expected the autopilot to enter at least one turn"
    for e in entries:
        assert lab["turn_warning"][max(0, e - 240):e].any(), f"no warning in the 4 s before turn at frame {e}"


def test_next_turn_wraps_around_start():
    ref = Reference("loop", 0, np.zeros((4, 2)), np.array([0, 25, 50, 75.0]), np.zeros(4), 100.0,
                    np.array([[-5.0, 10.0, -1, -1.0], [40.0, 60.0, 1, 1.0]]), "synthetic")
    dist, direction, _, inside = next_turn(ref, np.array([97.0, 2.0, 20.0, 50.0]))
    assert inside.tolist() == [True, True, False, True]
    # inside the first turn (which crosses s = 0), the next turn ahead is the right-hander at 40
    assert dist[:3].tolist() == pytest.approx([43.0, 38.0, 20.0]) and direction[:3].tolist() == [1, 1, 1]
    # inside the right-hander, the next turn ahead is the left-hander starting at 95
    assert dist[3] == pytest.approx(45.0) and direction[3] == -1


def _circle(radius=10.0, spacing=0.5):
    n = int(2 * np.pi * radius / spacing)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    return Reference("circle", 0, xy, a * radius, a, 2 * np.pi * radius, np.zeros((0, 4)), "synthetic")


def test_projection_does_not_snap_when_far_from_the_line():
    # At the centre of a circular line every line point is (almost) equally close: a nearest-point
    # match jumps around the loop although the kart barely moves (Bowser Castle's wide rooms).
    ref = _circle()
    rng = np.random.default_rng(0)
    xy = rng.normal(0, 0.3, (200, 2))                     # the kart jitters around the centre
    s, _ = project(ref, xy)
    L = ref.length
    ds = np.abs((np.diff(s) + L / 2) % L - L / 2)
    steps = np.hypot(*np.diff(xy, axis=0).T)
    assert (ds <= steps + PROJ_SLACK + 1e-9).all()


def test_projection_relocates_after_a_respawn():
    ref = _circle()
    xy = np.array([[10.0, 0.0], [10.0, 0.1], [-10.0, 0.0], [-10.0, -0.1]])   # teleport across
    s, _ = project(ref, xy)
    assert s[2] == pytest.approx(np.pi * 10, abs=0.5)


def test_frozen_split_is_disjoint_and_referenced():
    from smk import splits
    all_tracks = splits.tracks("train") + splits.tracks("val") + splits.tracks("test")
    assert len(all_tracks) == len(set(all_tracks))
    assert splits.split_of("MarioCircuit2.TimeTrial") == "test"
    for track in all_tracks:  # every split track needs a reference line for labels
        assert (REFERENCE_DIR / f"{track}.npz").exists(), track
