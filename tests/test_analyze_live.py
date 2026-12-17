"""scripts/analyze_live.py: turns of a live camera session and why one got no cue."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from smk.guidance import LEFT, RIGHT, STRAIGHT

script_path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_live.py"
spec = spec_from_file_location("analyze_live", script_path)
assert spec is not None and spec.loader is not None
analyze = module_from_spec(spec)
spec.loader.exec_module(analyze)

DT = 1 / 15


def session(turns, camera_sees, game_sees, messages, seconds=30.0):
    """A session at 15 Hz with left (-1) / right (+1) turns entered at the given times; the model
    calls each turn on the camera / game frames for the 2 s before it if listed."""
    t = np.arange(0, seconds, DT)
    in_turn = np.zeros(len(t), bool)
    direction = np.zeros(len(t), int)
    cam = np.full(len(t), STRAIGHT)
    game = np.full(len(t), STRAIGHT)
    for t0, d in turns:
        before = (t >= t0 - 2) & (t < t0)
        direction[(t >= t0 - 0.4) & (t < t0)] = d
        in_turn[(t >= t0) & (t < t0 + 1)] = True
        cls = LEFT if d < 0 else RIGHT
        if t0 in camera_sees:
            cam[before] = cls
        if t0 in game_sees:
            game[before] = cls
    s = {"t": t, "now_horizon": np.full(len(t), 32), "true_in_turn": in_turn, "true_next_turn_dir": direction,
         "true_speed": np.full(len(t), 10.0), "msg_t": np.array([m[0] for m in messages], float),
         "msg_name": np.array([m[1] for m in messages], str)}
    for h in (8, 16, 32):
        s[f"model_turn_class_{h}"] = cam
    return s, {h: game for h in (8, 16, 32)}


def test_every_turn_gets_one_cause():
    turns = [(5.0, -1), (12.0, 1), (19.0, -1), (26.0, 1)]
    s, game = session(turns, camera_sees={5.0, 19.0}, game_sees={5.0, 12.0, 19.0},
                      messages=[(4.0, "LEFT_NOW"), (25.5, "NUDGE_RIGHT")])
    outcomes = [row[2] for row in analyze.explain_turns(s, game)]
    assert outcomes == ["cued", "missed (camera)", "held back (policy)", "nudged only"]
    rows = analyze.explain_turns(s, game)
    assert abs(rows[0][3] - 1.0) < 1e-9                    # "Left!" 1 s before the turn


def test_a_cue_for_the_previous_turn_is_not_a_wrong_side_cue():
    turns = [(5.0, -1), (6.5, 1)]                          # an S-bend: left, then right 1.5 s later
    s, game = session(turns, camera_sees=set(), game_sees=set(),
                      messages=[(4.5, "LEFT_NOW"), (6.3, "RIGHT_NOW")])
    assert [row[2] for row in analyze.explain_turns(s, game)] == ["cued", "cued"]


def test_wrong_side_and_same_side_runs():
    turns = [(5.0, -1), (10.0, 1), (12.0, 1)]
    s, game = session(turns, camera_sees={12.0}, game_sees=set(),
                      messages=[(4.0, "LEFT_NOW"), (9.0, "LEFT_NOW")])
    assert [row[2] for row in analyze.explain_turns(s, game)] == ["cued", "wrong side", "same side, not repeated"]


def test_turn_events_merge_a_broken_turn():
    t = np.arange(0, 5, DT)
    in_turn = (t > 1) & (t < 2) | (t > 2.3) & (t < 3)      # one turn, briefly out of it
    events = analyze.turn_events(t, in_turn, np.full(len(t), -1), np.ones(len(t), bool))
    assert len(events) == 1 and events[0][1] == -1


def test_a_turn_entered_backwards_is_not_a_missed_turn():
    s, game = session([(5.0, -1)], camera_sees=set(), game_sees=set(), messages=[])
    s["true_wrong_way"] = np.ones(len(s["t"]))
    assert [row[2] for row in analyze.explain_turns(s, game)] == ["while going the wrong way"]


def test_steering_keys_taps_holds_and_reactions(capsys):
    key_t = [0.0, 1.0, 1.2, 2.0, 4.0, 5.0]
    held = ["B", "B+LEFT", "B", "B+RIGHT", "B", "B+LEFT"]
    presses = analyze.steering_presses(key_t, held, 6.0)
    assert presses == [(1.0, 1.2, -1), (2.0, 4.0, 1), (5.0, 6.0, -1)]                # the last one still down
    tone_t, level = np.array([0.5, 0.9, 1.5, 2.0, 2.5, 3.0]), np.array([-2, -2, 3, 3, 3, 3])
    start, stop = analyze.key_reactions(presses, tone_t, level)
    assert np.allclose(start, [0.5, 0.5]) and np.allclose(stop, [1.0])               # right: held 1 s too long
    s = {"key_t": np.array(key_t), "key_held": np.array(held), "t": np.array([0.0, 6.0]),
         "tone_t": tone_t, "tone_level": level}
    analyze.report_keys(s)
    assert "3 presses, median 1.00 s, 67% held" in capsys.readouterr().out
    analyze.report_keys({"t": np.array([0.0, 6.0])})                                 # an older session
    assert capsys.readouterr().out == ""
