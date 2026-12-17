"""What went wrong in a live camera run: which turns got no cue, and why.

    .venv/bin/python scripts/analyze_live.py runs/live_debug/session.npz
    .venv/bin/python scripts/analyze_live.py runs/live_debug/session.npz --turns     # one line per turn

Reads the session that ``scripts/live.py --camera ... --camera-debug DIR`` saves: at every model
step the game frame, the camera frame, what the model perceived from the camera, the game's true
labels (RAM oracle), and every message said. The model is run again on the game frames, so each
turn without a cue is put down to one cause:

- missed (camera): the model sees the turn on the game frames but not on the camera frames;
- missed (model): the model misses it on the game frames too;
- nudged only: no "turn now", but a correction tone or word (NUDGE / BACK) to the turn's side;
- same side, not repeated: the previous turn, less than CHAIN s before, went the same way, and the
  policy announces a run of same-side turns once (until "Straight");
- held back (policy): the model saw it from the camera, but the policy said nothing (a cooldown, a
  more urgent message, coach spacing);
- wrong side: the cue named the other direction;
- while going the wrong way: the kart entered the turn driving backwards, where no turn cue is due.

It also says whether the arrow keys were tapped or held, and how soon they followed the steering ticks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smk.guidance import TOKENS, _family  # noqa: E402

SLOW = 12.3            # tiles/s: below this the live camera mode triggers "turn now" from 16 tiles
BEFORE, AFTER = 4.0, 0.5   # s: a turn's cue or detection counts from BEFORE s before it (or from the
                           # previous turn, if later) to AFTER s into it
MERGE = 1.0            # s: turn entries closer than this, same side, are one turn
CHAIN = 3.0            # s: a same-side turn this soon after the previous one is not announced again
HOLD = 0.35            # s: an arrow down longer than this is held, not tapped
PERSIST = 2            # steps: a detection must last this long, as in the policy


def side(cls):
    """Turn class -> -1 left, +1 right, 0 straight."""
    cls = np.asarray(cls)
    return np.where(np.isin(cls, (1, 3)), -1, np.where(np.isin(cls, (2, 4)), 1, 0))


def model_on_game_frames(session, checkpoint):
    """The model's turn classes (8 / 16 / 32 tiles) on the game frames of the session."""
    from smk.inference import Predictor

    predictor = Predictor(checkpoint)
    frames, out = session["frame"], {h: [] for h in (8, 16, 32)}
    for i, game in enumerate(session["game"]):
        if i and frames[i] - frames[i - 1] > 8:           # a gap (new race): start the stack again
            predictor.reset()
        game = np.concatenate([game, np.zeros_like(game)])  # the top half is all the model reads
        p = predictor.predict(game)
        for h in out:
            out[h].append(int(np.argmax(p[f"turn_class_{h}"])))
    return {h: np.array(v) for h, v in out.items()}


def detection_quality(true_cls, pred_cls, mask):
    """Share of true turns seen as turns, called on the wrong side, and straights seen as turns."""
    t, p = side(true_cls[mask]), side(pred_cls[mask])
    turn = t != 0
    return (np.mean(p[turn] != 0) if turn.any() else np.nan,
            np.mean(p[turn] == -t[turn]) if turn.any() else np.nan,
            np.mean(p[~turn] != 0) if (~turn).any() else np.nan)


def turn_events(t, in_turn, direction, moving):
    """(time, side) of every entry into a turn while moving; an entry on the same side less than
    MERGE s after the kart came out of the previous turn is the same turn."""
    entries = np.flatnonzero(in_turn[1:] & ~in_turn[:-1] & moving[1:]) + 1
    exits = np.flatnonzero(~in_turn[1:] & in_turn[:-1]) + 1
    events, last_exit = [], -np.inf
    for i in entries:
        d = int(direction[i - 1]) or int(direction[i])
        if d and not (events and events[-1][1] == d and t[i] - last_exit < MERGE):
            events.append((float(t[i]), d))
        after = exits[exits > i]
        last_exit = t[after[0]] if len(after) else np.inf
    return events


def detected(t, pred_side, start, t0, d):
    """The model called a turn on side ``d`` for PERSIST steps in a row between ``start`` and AFTER s
    into the turn at ``t0``."""
    window = np.flatnonzero((t >= start) & (t <= t0 + AFTER))
    run = 0
    for i in window:
        run = run + 1 if pred_side[i] == d else 0
        if run >= PERSIST:
            return True
    return False


def explain_turns(s, game_cls):
    """One row per true turn: time, side, outcome, cue lead time (s, NaN without a cue)."""
    t = s["t"]
    horizon = s["now_horizon"].astype(int)
    pick = lambda by_h: np.array([by_h[h][i] for i, h in enumerate(horizon)])  # noqa: E731
    camera_side = side(pick({h: s[f"model_turn_class_{h}"] for h in (8, 16, 32)}))
    game_side = side(pick(game_cls))
    now = [(mt, TOKENS[n].direction) for mt, n in zip(s["msg_t"], s["msg_name"])
           if n in TOKENS and _family(n) == "NOW"]
    nudges = [(mt, TOKENS[n].direction) for mt, n in zip(s["msg_t"], s["msg_name"])
              if n in TOKENS and _family(n) in ("NUDGE", "BACK")]
    moving = s["true_speed"] > 2.0
    backwards = s["true_wrong_way"] > 0 if "true_wrong_way" in s else np.zeros(len(t), bool)
    rows = []
    previous, previous_side = -np.inf, 0
    for t0, d in turn_events(t, s["true_in_turn"].astype(bool), s["true_next_turn_dir"], moving):
        start = max(t0 - BEFORE, previous + AFTER)       # a cue before that belongs to the previous turn
        chained = d == previous_side and t0 - previous < CHAIN
        previous, previous_side = t0, d
        cues = [(mt, md) for mt, md in now if start <= mt <= t0 + AFTER]
        right = [mt for mt, md in cues if md == d]
        if backwards[np.searchsorted(t, t0).clip(0, len(t) - 1)]:
            outcome, lead = "while going the wrong way", np.nan
        elif right:
            outcome, lead = "cued", t0 - right[0]
        elif cues:
            outcome, lead = "wrong side", t0 - cues[0][0]
        elif any(md == d and start <= mt <= t0 + AFTER for mt, md in nudges):
            outcome, lead = "nudged only", np.nan
        elif detected(t, camera_side, start, t0, d):
            outcome, lead = ("same side, not repeated" if chained else "held back (policy)"), np.nan
        elif detected(t, game_side, start, t0, d):
            outcome, lead = "missed (camera)", np.nan
        else:
            outcome, lead = "missed (model)", np.nan
        speed = float(np.interp(t0, t, s["true_speed"]))
        rows.append((t0, d, outcome, lead, speed))
    return rows


def steering_presses(key_t, key_held, end):
    """[(start, end, side)] of every press of the left (-1) or right (+1) arrow, in order."""
    presses = []
    for name, d in (("LEFT", -1), ("RIGHT", 1)):
        since = None
        for t, held in zip(key_t, key_held):
            down = name in str(held).split("+")
            if down and since is None:
                since = t
            elif not down and since is not None:
                presses.append((float(since), float(t), d))
                since = None
        if since is not None:
            presses.append((float(since), float(end), d))
    return sorted(presses)


def key_reactions(presses, tone_t, tone_level, pause=0.7, within=1.5):
    """Seconds from the first tick on a side (after the other side, or ``pause`` s of silence) to the
    arrow on that side, and from the last tick on a side to letting that arrow go. A press already
    down at the first tick, or not down at the last one, is left out."""
    sides = np.sign(tone_level)
    start, stop = [], []
    for i, (t, d) in enumerate(zip(tone_t, sides)):
        if i == 0 or sides[i - 1] != d or t - tone_t[i - 1] > pause:
            if not any(a <= t < b for a, b, s in presses if s == d):
                start += [a - t for a, b, s in presses if s == d and t < a <= t + within][:1]
        if i == len(sides) - 1 or sides[i + 1] != d or tone_t[i + 1] - t > pause:
            stop += [b - t for a, b, s in presses if s == d and a <= t < b][:1]
    return start, stop


def report_keys(s):
    """Do the arrows tap or hold, and how soon do they follow the steering ticks (--steer-tone)?"""
    if "key_t" not in s or not len(s["key_t"]):
        return                                           # a session from before the keys were logged
    presses = steering_presses(s["key_t"], s["key_held"], s["t"][-1])
    if not presses:
        print("\nsteering keys: no left or right arrow pressed")
        return
    length = np.array([b - a for a, b, _ in presses])
    print(f"\nsteering keys: {len(presses)} presses, median {np.median(length):.2f} s, "
          f"{np.mean(length > HOLD):.0%} held longer than {HOLD} s")
    for text, seconds in zip(("first tick on a side -> arrow pressed", "last tick on a side -> arrow released"),
                             key_reactions(presses, s["tone_t"], s["tone_level"]) if "tone_t" in s else ()):
        if seconds:
            print(f"  {text}: median {np.median(seconds):.2f} s ({len(seconds)} times)")


def report(path: Path, checkpoint=None, list_turns=False):
    with np.load(path) as z:
        s = {k: z[k] for k in z.files}
    meta = json.loads(str(s.pop("meta")))
    if np.isnan(s["true_speed"]).all():
        raise SystemExit(f"{path}: no true labels (no reference line for {meta['state']})")
    t, n = s["t"], len(s["t"])
    minutes = (t[-1] - t[0]) / 60
    speed = s["true_speed"]
    slow = speed < SLOW
    racing = speed > 2.0
    print(f"{path}: {meta['state']}, {n} model steps over {minutes * 60:.0f} s, "
          f"true speed median {np.median(speed):.1f} tiles/s, slow (< {SLOW}) {np.mean(slow & racing):.0%} of the time")

    families = Counter(_family(name) for name in s["msg_name"] if name in TOKENS)
    print("messages / min: " + ", ".join(f"{k} {v / minutes:.0f}" for k, v in families.most_common()))

    game_cls = model_on_game_frames(s, checkpoint or meta["checkpoint"])
    print("\nturn detection while moving (turns seen as turns | turns on the wrong side | straights seen as turns):")
    for h in (16, 32):
        true_cls = s[f"true_turn_class_{h}"].astype(int)
        for name, mask in (("all", racing), ("slow", racing & slow)):
            if not mask.any():
                continue
            cam = detection_quality(true_cls, s[f"model_turn_class_{h}"].astype(int), mask)
            game = detection_quality(true_cls, game_cls[h], mask)
            print(f"  {h:2d} tiles, {name:4s} ({mask.sum():4d} steps): "
                  f"camera {cam[0]:.0%} | {cam[1]:.0%} | {cam[2]:.0%}    "
                  f"game frames {game[0]:.0%} | {game[1]:.0%} | {game[2]:.0%}")

    wrong = np.array([name == "WRONG_WAY" for name in s["msg_name"]])
    if wrong.any():
        at = np.searchsorted(t, s["msg_t"][wrong]).clip(0, n - 1)
        really = np.mean(s["true_wrong_way"][at] > 0)
        print(f"\nwrong-way warnings: {wrong.sum()}, really going the wrong way at {really:.0%} of them")

    report_keys(s)
    rows = explain_turns(s, game_cls)
    outcomes = Counter(r[2] for r in rows)
    print(f"\n{len(rows)} turns: " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()))
    leads = np.array([r[3] for r in rows if r[2] == "cued"])
    if len(leads):
        print(f"cue before the turn: median {np.median(leads):.1f} s (p10 {np.percentile(leads, 10):.1f}, "
              f"p90 {np.percentile(leads, 90):.1f}); a negative value is a cue after the turn started")
    if list_turns:
        print("\n  time    side   speed  outcome              cue lead")
        for t0, d, outcome, lead, v in rows:
            lead_text = "" if np.isnan(lead) else f"{lead:+.1f} s"
            print(f"  {t0:6.1f}  {'left ' if d < 0 else 'right'}  {v:5.1f}  {outcome:20s} {lead_text}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="session.npz from scripts/live.py --camera-debug")
    parser.add_argument("--checkpoint", type=Path, help="model to run on the game frames (default: the run's)")
    parser.add_argument("--turns", action="store_true", help="one line per turn")
    args = parser.parse_args()
    report(args.session, args.checkpoint, args.turns)


if __name__ == "__main__":
    main()
