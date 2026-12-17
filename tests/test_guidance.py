"""Guidance policy, audio-only driver and online oracle."""
import numpy as np
import pytest

from smk.blind_driver import BlindDriver
from smk.guidance import LEFT, RIGHT, STRAIGHT, TOKENS, GuidancePolicy, Message, Perception, road_turn


def run_policy(frames, dt=1 / 15, **kw):
    pol = GuidancePolicy(**kw)
    said = []
    for i, f in enumerate(frames):
        m = pol.step(Perception(t=i * dt, **f))
        if m:
            said.append(m.token.name)
    return said


def frame(c8=STRAIGHT, c16=STRAIGHT, c32=STRAIGHT, warn=0.0, wrong=0.0, margin=5.0, **kw):
    return dict(turn_class_8=c8, turn_class_16=c16, turn_class_32=c32, warning_p=warn,
                wrong_way_p=wrong, road_margin=margin, **kw)


def test_turn_is_announced_once_then_closed():
    frames = ([frame()] * 10 + [frame(warn=1, next_turn_dir=-1)] * 30 + [frame(c32=LEFT)] * 15
              + [frame(c16=LEFT, c32=LEFT, c8=LEFT)] * 20 + [frame()] * 20)
    assert run_policy(frames) == ["LEFT_SOON", "LEFT_NOW", "STRAIGHT"]


def test_no_turn_messages_while_standing():
    assert run_policy([frame(c32=LEFT, c16=LEFT, c8=LEFT, moving=False)] * 60) == []


def test_flicker_is_ignored():
    # a one-step blip of a right turn never reaches the persistence threshold
    frames = [frame()] * 5 + [frame(c32=RIGHT)] + [frame()] * 10
    assert run_policy(frames) == []


def test_wrong_way_interrupts_and_has_priority():
    frames = [frame(c32=LEFT)] * 3 + [frame(c32=LEFT, wrong=1.0)] * 20
    said = run_policy(frames)
    assert said[0] == "LEFT_NOW" and "WRONG_WAY" in said


@pytest.mark.parametrize("tones", [False, True])
@pytest.mark.parametrize("turn", [frame(c32=LEFT), frame(warn=1.0, next_turn_dir=-1)])
def test_fewer_cues_suppresses_turns_while_wrong_way(tones, turn):
    backwards = dict(turn, wrong_way_p=1.0)
    assert run_policy([backwards] * 30, tones=tones, fewer_cues=True) == ["WRONG_WAY"]
    assert len(run_policy([backwards] * 30, tones=tones)) > 1        # default: turn cues as evaluated


def test_no_nudge_near_the_edge_without_a_heading_error():
    # on road and close to the edge, but heading along the line: nothing to correct
    assert run_policy([frame(margin=0.5, steer_side=+1, steer_angle=0.1)] * 10) == []
    assert run_policy([frame(margin=0.5, steer_side=+1, steer_angle=0.6)] * 10) == ["NUDGE_RIGHT"]


def test_off_road_uses_steer_side():
    said = run_policy([frame(margin=-3.0, steer_side=+1)] * 10)
    assert said and said[0] == "BACK_RIGHT"


def test_fewer_cues_is_opt_in_and_keeps_sharp_turns_and_recovery():
    slight_drift = frame(warn=1, next_turn_dir=-1, margin=2.0, steer_side=-1, steer_angle=-0.5)
    assert run_policy([slight_drift] * 10, fewer_cues=True) == []       # toward the turn, < 40 deg: skipped
    assert run_policy([slight_drift] * 10)[0] == "NUDGE_LEFT"            # default policy unchanged
    far_off = dict(slight_drift, steer_angle=-0.8)
    assert run_policy([far_off] * 10, fewer_cues=True) == ["NUDGE_LEFT"]
    away = dict(slight_drift, steer_side=+1, steer_angle=0.5)
    assert run_policy([away] * 10, fewer_cues=True) == ["NUDGE_RIGHT"]  # against the turn: kept
    assert run_policy([frame(c32=LEFT)] * 10, fewer_cues=True) == ["LEFT_NOW"]
    sharp = frame(warn=1, next_turn_dir=-1, next_turn_angle=-1.8)
    assert run_policy([sharp] * 10, fewer_cues=True) == ["SHARP_LEFT_SOON"]
    assert run_policy([frame(margin=-3, steer_side=1)] * 10, fewer_cues=True) == ["BACK_RIGHT"]


def test_driver_reacts_only_after_speech_and_reaction():
    drv = BlindDriver(seed=0)
    msg = Message(TOKENS["LEFT_NOW"], t=1.0, duration=0.5)
    drv.hear(msg)
    assert "LEFT" not in drv.buttons(1.4, 84)          # still speaking
    later = [drv.buttons(t, int(t * 60)) for t in np.arange(1.5, 3.0, 1 / 60)]
    assert any("LEFT" in b for b in later)
    first = next(i for i, b in enumerate(later) if "LEFT" in b) / 60 + 1.5
    assert first >= 1.5 + 0.25                          # minimum reaction time


def test_oracle_matches_offline_labels(tmp_path):
    pytest.importorskip("stable_retro")              # emulator test: skipped without stable-retro (CI)
    from smk.autopilot import Autopilot
    from smk.env import GAME_DIR, RAM_VARS, action, make_env, physics_map
    from smk.labels import HORIZONS, compute_labels
    from smk.oracle import OracleLabeler
    from smk.recording import Episode, load
    from smk.reference import REFERENCE_DIR, Reference

    state = "MarioCircuit1.TimeTrial"
    if not (GAME_DIR / "rom.sfc").exists() or not (GAME_DIR / f"{state}.state").exists() \
            or not (REFERENCE_DIR / "MarioCircuit1.npz").exists():
        pytest.skip("ROM, start state or reference missing")
    env = make_env(state=state)
    env.reset()
    ep = Episode(state=state, player="_test", buttons=env.unwrapped.buttons)
    a = action(env)
    obs, _, _, _, info = env.step(a)
    ep.add(env, a, info, obs)
    ap = Autopilot(physics_map(env))
    for _ in range(60 * 20):
        a = action(env, *ap.buttons(info))
        obs, _, _, _, info = env.step(a)
        ep.add(env, a, info, obs)
    env.close()
    episode = load(ep.save(tmp_path))
    ref = Reference.load("MarioCircuit1")
    offline = compute_labels(episode, ref)
    oracle = OracleLabeler(ref, episode["physics_map"])
    online = [oracle.update(dict(zip(RAM_VARS, row))) for row in episode["ram"]]
    racing = offline["racing"]
    exact = ["s", "road_margin", "wrong_way", "steer_to_line_8"] + [f"turn_class_{d}" for d in HORIZONS]
    for key in exact:
        got = np.array([o[key] for o in online], dtype=float)[racing]
        assert np.allclose(got, offline[key][racing].astype(float)), key
    warn = np.array([o["turn_warning"] for o in online])[racing]
    assert np.mean(warn == offline["turn_warning"][racing]) > 0.85   # trailing vs centred speed


def test_tones_replace_steering_speech_and_run_on_their_own_channel():
    pol = GuidancePolicy(tones=True)
    msgs = []
    # a spoken SOON, then a turn while it is still being spoken -> the NOW tone is not blocked
    frames = [frame(warn=1, next_turn_dir=-1)] * 3 + [frame(c32=LEFT, warn=1, next_turn_dir=-1)] * 3
    for i, f in enumerate(frames):
        m = pol.step(Perception(t=i / 15, **f))
        if m:
            msgs.append(m)
    assert [(m.token.name, m.modality) for m in msgs] == [("LEFT_SOON", "speech"), ("LEFT_NOW", "tone")]
    assert msgs[1].t < msgs[0].end and msgs[1].duration < 0.25


def test_speech_mode_unchanged_by_default():
    said = run_policy([frame(margin=-3.0, steer_side=+1)] * 4)
    assert said[0] == "BACK_RIGHT"
    pol = GuidancePolicy()
    out = [pol.step(Perception(t=i / 15, **frame(margin=-3.0, steer_side=+1))) for i in range(4)]
    assert next(o for o in out if o).modality == "speech"


def test_tone_does_not_play_over_wrong_way():
    pol = GuidancePolicy(tones=True)
    out = []
    for i in range(40):
        m = pol.step(Perception(t=i / 15, **frame(wrong=1.0, margin=0.5, steer_side=-1)))
        if m:
            out.append((round(m.t, 2), m.token.name, m.end))
    ww = next(o for o in out if o[1] == "WRONG_WAY")
    assert not any(o[1].startswith("NUDGE") and ww[0] < o[0] < ww[2] for o in out)


def test_no_straight_just_before_the_next_turn():
    """Mario Circuit 1, Dec 13: "Straight" came 0.3 s before a right turn. Now the road must stay
    straight for STRAIGHT_HOLD (0.5 s) first; the old rule (straight_hold=0) still says it."""
    left = [frame(c32=LEFT, c16=LEFT, c8=LEFT)] * 10
    gap = [frame()] * 5                                                   # 0.33 s of straight road
    right = [frame(c32=RIGHT)] * 10
    assert run_policy(left + gap + right) == ["LEFT_NOW", "RIGHT_NOW"]
    assert run_policy(left + gap + right, straight_hold=0) == ["LEFT_NOW", "STRAIGHT", "RIGHT_NOW"]
    assert run_policy(left + [frame()] * 20) == ["LEFT_NOW", "STRAIGHT"]     # a real straight


def test_with_tones_an_unannounced_turn_is_spoken():
    def said(frames, **kw):
        pol = GuidancePolicy(tones=True, **kw)
        msgs = [pol.step(Perception(t=i / 15, **f)) for i, f in enumerate(frames)]
        return [(m.token.name, m.modality) for m in msgs if m]
    announced = [frame()] * 3 + [frame(warn=1, next_turn_dir=+1)] * 20 + [frame(c32=RIGHT)] * 5
    assert said(announced) == [("RIGHT_SOON", "speech"), ("RIGHT_NOW", "tone")]
    sudden = [frame()] * 3 + [frame(c32=RIGHT)] * 5                       # no warning first
    assert said(sudden) == [("RIGHT_NOW", "speech")]
    assert said(sudden, speak_unannounced=False) == [("RIGHT_NOW", "tone")]


# --- coach mode (live play by a person) ------------------------------------------------------

def timed_policy(frames, dt=1 / 15, **kw):
    pol = GuidancePolicy(**kw)
    said = []
    for i, f in enumerate(frames):
        m = pol.step(Perception(t=i * dt, **f))
        if m:
            said.append((round(i * dt, 2), m.token.name))
    return said


def test_coach_says_when_to_stop_turning_and_closes_with_good():
    on_line = dict(steer_angle=0.0, steer_side=0)
    frames = ([frame(**on_line)] * 10 + [frame(c32=LEFT, **on_line)] * 15              # "Left!"
              + [frame(c32=LEFT, c16=LEFT, steer_angle=-0.4, steer_side=-1)] * 15       # the line swings left
              + [frame(c32=LEFT, c16=LEFT, steer_angle=-0.05, steer_side=-1)] * 15      # the kart turned
              + [frame(**on_line)] * 30)
    assert run_policy(frames, coach=True) == ["LEFT_NOW", "ENOUGH_LEFT", "GOOD"]
    assert run_policy(frames) == ["LEFT_NOW", "STRAIGHT"]


def test_coach_no_enough_while_the_kart_has_not_turned():
    frames = ([frame(steer_angle=0.0)] * 10 + [frame(c32=LEFT, steer_angle=0.0)] * 15
              + [frame(c32=LEFT, c16=LEFT, steer_angle=-0.4, steer_side=-1)] * 30)
    assert "ENOUGH_LEFT" not in run_policy(frames, coach=True)


def test_coach_reassures_after_a_quiet_stretch_on_the_line():
    frames = [frame(steer_angle=0.05, steer_side=1)] * 75                               # 5 s straight
    said = timed_policy(frames, coach=True)
    assert [n for _, n in said] == ["GOOD"] and said[0][0] >= 4.0
    assert run_policy(frames) == []


def test_coach_spaces_different_messages_and_skips_turns_while_wrong_way():
    frames = [frame(warn=1, next_turn_dir=-1)] * 3 + [frame(c32=LEFT)] * 30
    plain, coach = timed_policy(frames), timed_policy(frames, coach=True)
    assert [n for _, n in plain] == [n for _, n in coach] == ["LEFT_SOON", "LEFT_NOW"]
    assert coach == plain                                  # a turn cue may follow its own warning at once
    frames = [frame(warn=1, next_turn_dir=-1)] * 3 + [frame(steer_angle=0.6, steer_side=1)] * 30
    said = timed_policy(frames, tones=True, coach=True)      # "Left turn ahead", then off the line to the right
    assert [n for _, n in said][:2] == ["LEFT_SOON", "NUDGE_RIGHT"] and said[1][0] - said[0][0] >= 1.5
    wrong = [frame(c32=LEFT, wrong=0.9)] * 30
    assert run_policy(wrong, coach=True) == ["WRONG_WAY"]
    assert "LEFT_NOW" in run_policy(wrong)


def test_coach_spacing_lets_a_turn_cue_follow_a_beep_the_same_way():
    # live run, Dec 15: a left nudge tone held back "Left!" for 1 s, until the kart was in the turn
    off_left = dict(steer_angle=-0.6, steer_side=-1)
    frames = [frame(**off_left)] * 4 + [frame(c32=LEFT, **off_left)] * 6
    said = timed_policy(frames, tones=True, coach=True)
    assert [n for _, n in said][:2] == ["NUDGE_LEFT", "LEFT_NOW"] and said[1][0] - said[0][0] < 1.0
    off_right = dict(steer_angle=0.6, steer_side=1)
    frames = [frame(**off_left)] * 4 + [frame(**off_right)] * 30
    said = timed_policy(frames, tones=True, coach=True)
    assert [n for _, n in said] == ["NUDGE_LEFT", "NUDGE_RIGHT"] and said[1][0] - said[0][0] >= 1.5


def test_coach_guides_the_way_back_after_a_wrong_way():
    # the kart faces backwards (2.8 rad to turn right, the shorter way), the player turns right
    need = [0.0] * 5 + [2.8] * 15 + list(np.linspace(2.8, 0.2, 40)) + [0.0] * 10
    frames = [frame(wrong=1.0 if n > 2.1 else 0.0, track_heading=n, steer_angle=0.0) for n in need]
    said = timed_policy(frames, tones=True, coach=True)
    names = [n for _, n in said]
    assert names[0] == "TURN_BACK_RIGHT" and names[-1] == "BACK_ON_TRACK"
    assert set(names[1:-1]) == {"BACK_RIGHT"}                              # "keep turning" beeps, nothing else
    assert all(b - a >= 1.2 - 1e-9 for (a, _), (b, _) in zip(said[1:-1], said[2:-1]))
    assert said[-1][0] >= 4 / 3 + 40 / 15 * (2.8 - 0.5) / 2.6 - 0.2          # only once within 30 deg


def test_coach_turn_back_switches_side_when_the_player_goes_the_long_way():
    need = [-2.6] * 15 + [-3.1, 3.1, 3.0, 2.8] * 5                 # told left, wobbling around 180 deg
    frames = [frame(wrong=1.0, track_heading=n) for n in need]
    names = [n for _, n in timed_policy(frames, tones=True, coach=True)]
    assert names[0] == "TURN_BACK_LEFT" and "TURN_BACK_RIGHT" not in names
    frames += [frame(wrong=1.0, track_heading=2.0)] * 5             # turned right on: right is now the short way
    names = [n for _, n in timed_policy(frames, tones=True, coach=True)]
    assert names[0] == "TURN_BACK_LEFT" and "TURN_BACK_RIGHT" in names


def test_wrong_way_without_heading_is_unchanged():
    frames = [frame(wrong=1.0)] * 30
    assert run_policy(frames, coach=True) == run_policy(frames) == ["WRONG_WAY"]


def test_coach_skips_a_turn_cue_the_model_contradicts():
    # live run, Dec 15: "Right!" on a left turn; the 8-tile class said right, the bearing to the line
    # 8 tiles ahead said 40-80 deg left
    contradicted = [frame(c8=RIGHT, c16=RIGHT, c32=RIGHT, steer_angle=-0.7, steer_side=-1)] * 20
    assert "RIGHT_NOW" not in run_policy(contradicted, tones=True, coach=True)
    assert "RIGHT_NOW" in run_policy(contradicted, tones=True)
    # the turn further ahead (8-tile class straight): the bearing only says where the kart is now
    ahead = [frame(c32=RIGHT, steer_angle=-0.7, steer_side=-1)] * 20
    assert "RIGHT_NOW" in run_policy(ahead, tones=True, coach=True)


def test_coach_no_enough_while_the_model_still_sees_the_turn():
    # live run, Dec 16: "Left!", "Enough left." mid-turn (the kart lined up with the line ahead), "Left!" again
    turn = [frame(c32=LEFT, steer_angle=-0.1, steer_side=-1)] * 5
    steered = [frame(c8=LEFT, c16=LEFT, c32=LEFT, steer_angle=-0.5, steer_side=-1)] * 10
    lined_up = [frame(c8=LEFT, c16=LEFT, c32=LEFT, steer_angle=0.0)] * 15
    said = run_policy(turn + steered + lined_up, tones=True, coach=True)
    assert "ENOUGH_LEFT" not in said and said.count("LEFT_NOW") == 1
    over = [frame(steer_angle=0.0)] * 15
    assert "ENOUGH_LEFT" in run_policy(turn + steered + over, tones=True, coach=True)


def road(margin, bearing, moving=True, **kw):
    return frame(game_road_margin=margin, game_line_bearing=bearing, moving=moving, steer_angle=0.0, **kw)


def test_coach_guides_back_to_the_road_from_the_game():
    on = [road(3.0, 0.0)] * 15
    off = [road(-8.0, 1.2, c32=LEFT, c16=LEFT, c8=LEFT)] * 40    # the model's turn guess off the road: ignored
    aimed = [road(-6.0, 0.1)] * 10
    back = [road(2.0, 0.1)] * 15
    said = run_policy(on + off + aimed + back, tones=True, coach=True)
    assert said[0] == "ROAD_RIGHT" and "BACK_RIGHT" in said and "LEFT_NOW" not in said
    assert said.index("STRAIGHT") < said.index("BACK_ON_ROAD")
    # 1-4 tiles out (the game's road leaves out the borders, driven at speed): nothing
    assert "ROAD_RIGHT" not in run_policy(on + [road(-2.0, 1.2)] * 40, tones=True, coach=True)
    # back on the road but pointing away from it: no "On the road." yet, a beep instead
    said = run_policy(on + off + [road(2.0, -1.0)] * 30, tones=True, coach=True)
    assert "BACK_ON_ROAD" not in said and "BACK_LEFT" in said and said.count("ROAD_LEFT") == 0


def test_coach_guides_when_stuck():
    said = run_policy([road(3.0, 0.0)] * 10 + [road(3.0, -0.9, moving=False)] * 40, tones=True, coach=True)
    assert said and said[0] == "ROAD_LEFT"
    # standing at the start is not stuck
    assert run_policy([road(3.0, -0.9, moving=False)] * 60, tones=True, coach=True) == []


def test_coach_skips_a_turn_cue_against_the_game_bearing():
    # live run, Dec 16: "Hard right!" with the line ahead 70-120 deg to the left
    against = [frame(c32=RIGHT, c16=RIGHT, game_road_margin=3.0, game_line_bearing=-1.2, steer_angle=0.0)] * 20
    assert not any(n.endswith("RIGHT_NOW") for n in run_policy(against, tones=True, coach=True))
    along = [frame(c32=RIGHT, c16=RIGHT, game_road_margin=3.0, game_line_bearing=0.2, steer_angle=0.0)] * 20
    assert "RIGHT_NOW" in run_policy(along, tones=True, coach=True)


def test_steer_tone_replaces_the_correction_beeps():
    off_line = [frame(steer_angle=0.8, steer_side=1)] * 30
    off_road = [frame(margin=-2.0, steer_angle=0.8, steer_side=1)] * 30
    assert "NUDGE_RIGHT" in run_policy(off_line, tones=True) and "BACK_RIGHT" in run_policy(off_road, tones=True)
    assert run_policy(off_line + off_road, tones=True, steer_tone=True) == []
    # guiding back to the road: the ticks and the hum only
    said = run_policy([road(3.0, 0.0)] * 10 + [road(-8.0, 1.2)] * 60, tones=True, coach=True, steer_tone=True)
    assert said == []


def test_steer_tone_back_to_the_road_then_on_track():
    on, off = [road(3.0, 0.0)] * 10, [road(-8.0, 1.2)] * 20
    aimed, other_side, back = [road(-6.0, 0.1)] * 10, [road(-6.0, -1.0)] * 20, [road(2.0, 0.1)] * 20
    said = run_policy(on + off + aimed + other_side + back + [frame(c32=LEFT, game_road_margin=3.0,
                                                                     game_line_bearing=0.0, steer_angle=0.0)] * 5,
                      tones=True, coach=True, steer_tone=True)
    assert said == ["ON_TRACK"]              # nothing said on the way back


def test_road_turn_hard_toward_the_road_then_a_little_back():
    import math
    assert abs(road_turn(0.0, 3.0) - -math.atan2(3, 8)) < 1e-9      # near the line: the bearing to it
    far = road_turn(0.0, 17.0)                                      # 17 tiles right of the line
    assert abs(far - -0.79) < 1e-9                                  # 45 deg left, not 90
    # heading in at 45 deg, getting closer: the turn eases from 0 to a little right, never a swing
    turns = [road_turn(0.79, off) for off in (17, 8, 4, 2, 1, 0)]
    assert turns == sorted(turns) and turns[0] == 0 and 0 < turns[-1] <= 0.79
    assert road_turn(3.0, -10.0) < 0                                # wraps past 180 deg


def test_coach_turn_back_not_restarted_facing_along_the_track():
    # live run, Dec 16: the game's flag set while standing, facing 17 deg off: no loop of turn back / on track
    stuck = [frame(wrong=1.0, track_heading=-0.3, moving=False)] * 60
    assert run_policy(stuck, tones=True, coach=True) == []


def test_coach_enough_from_the_game_bearing():
    # live run, Dec 16: "Enough left" with the road 100 deg further left (the model's bearing)
    turn = [frame(c32=LEFT, steer_angle=0.0, game_road_margin=3.0, game_line_bearing=-0.2)] * 5
    steered = [frame(c32=LEFT, steer_angle=0.0, game_road_margin=3.0, game_line_bearing=-0.6)] * 10
    model_says_lined_up = [frame(steer_angle=0.0, game_road_margin=3.0, game_line_bearing=-1.5)] * 15
    assert "ENOUGH_LEFT" not in run_policy(turn + steered + model_says_lined_up, tones=True, coach=True)
    lined_up = [frame(steer_angle=-1.5, game_road_margin=3.0, game_line_bearing=0.0)] * 15
    assert "ENOUGH_LEFT" in run_policy(turn + steered + lined_up, tones=True, coach=True)


def test_coach_first_turn_said_at_the_start():
    standing = [frame(c8=LEFT, c16=LEFT, c32=LEFT, moving=False)] * 20
    assert run_policy(standing, tones=True, coach=True) == ["LEFT_NOW"]
    assert run_policy(standing, tones=True) == []


def test_steer_tone_says_on_track_after_a_recovery_and_now_and_then():
    good = [road(3.0, 0.0)]
    said = run_policy(good * 10 + [road(-8.0, 1.2)] * 30 + good * 45, tones=True, coach=True, steer_tone=True)
    assert said == ["ON_TRACK"]                            # back on the road: once, within 3 s
    assert run_policy(good * 60, tones=True, coach=True, steer_tone=True) == []            # 4 s: too soon
    assert run_policy(good * 15 * 20, tones=True, coach=True, steer_tone=True) == ["ON_TRACK"] * 2   # 20 s
    assert run_policy([road(3.0, 0.5)] * 300, tones=True, coach=True, steer_tone=True) == []   # ticking


def test_steer_tone_calls_a_turn_ahead_once_without_slow_down_or_left():
    on = dict(game_road_margin=3.0, steer_angle=0.0, game_line_bearing=0.0)
    ahead = frame(c16=LEFT, warn=1.0, next_turn_dir=-1, next_turn_angle=-2.0, **on)      # a sharp one
    turning, straight = frame(c32=LEFT, c16=LEFT, **{**on, "game_line_bearing": -0.9}), frame(**on)

    def said(frames):
        return run_policy(frames, tones=True, coach=True, steer_tone=True)
    assert said([ahead] * 10 + [turning] * 60) == ["LEFT_SOON"]
    assert said([ahead] * 10 + [turning] * 30 + [straight] * 20 + [ahead] * 10) == ["LEFT_SOON"] * 2   # next turn
    assert said([turning] * 20) == ["LEFT_SOON"]                                        # no warning before it
    assert said([{**ahead, "game_turn_sides": (1,)}] * 20) == []                        # the game: only a right turn
    assert said([{**ahead, "game_turn_sides": ()}] * 20) == []                          # the game: straight
    assert said([{**ahead, "game_line_bearing": 0.4}] * 20) == []                       # the ticks say right


def test_steer_tone_wrong_way_said_once_the_ticks_do_the_rest():
    back, ahead = frame(wrong=1.0, track_heading=2.8), frame(track_heading=0.1, steer_angle=0.5)
    said = run_policy([back] * 30 + [ahead] * 10 + [back] * 30, tones=True, coach=True, steer_tone=True)
    assert said == ["WRONG_WAY", "BACK_ON_TRACK"]          # no side beeps, not again within 8 s


def test_steer_tone_back_on_track_after_wrong_way():
    def at(heading, margin, wrong=0.0):
        return frame(wrong=wrong, track_heading=heading, game_road_margin=margin, game_line_bearing=heading)
    back, grass, road_ = at(2.8, 3.0, 1.0), at(0.1, -6.0), at(0.1, 3.0)

    def said(frames):
        return run_policy(frames, tones=True, coach=True, steer_tone=True)
    assert said([back] * 60 + [grass] * 30) == ["WRONG_WAY"]                           # facing ahead, still on grass
    assert said([back] * 60 + [grass] * 30 + [road_] * 30) == ["WRONG_WAY", "BACK_ON_TRACK"]   # once
    assert "BACK_ON_TRACK" not in said([grass] * 30 + [road_] * 30)                    # no wrong way before
