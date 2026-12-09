"""Record training runs automatically: a scripted driver with deliberate mistakes (no human needed).

    python scripts/autorecord.py --runs 5
    python scripts/autorecord.py --tracks DonutPlains1 BowserCastle2 --runs 10 --laps 3 --seed 100
    python scripts/autorecord.py --runs 3 --mistakes-every 0          # clean runs only

For every track (default: every train track with a reference line; validation and test tracks
are refused), drives ``--runs`` runs headless and faster than real time, and saves them exactly
like scripts/record.py, under the player ``bot``: data/raw/bot/<Track>.TimeTrial/. Then, as for
human runs:

    python scripts/make_labels.py data/raw/bot
    python scripts/rerender.py data/raw/bot --stride 4

Driving (smk/bot.py): Kenza's autopilot (consecutive seeds use different settings, so runs differ
even without mistakes), a line follower that takes over whenever the kart is off the road or going
the wrong way, and random mistakes about every ``--mistakes-every`` seconds (drift to an edge, coast,
U-turn and drive the wrong way). Mistake, line-follower and escape frames are flagged like Tab
(geometry labels kept, action targets not learned). A run ends after ``--laps`` laps, after
``--max-seconds``, or when the kart stops making progress. It is discarded when it got stuck,
finished no lap, has a jump of the line match (wrong labels, see smk.bot.line_jumps) or repeats a
saved run exactly. Each run's seed is in its name, so a run can be reproduced.
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np

from smk.autopilot import Autopilot
from smk.bot import (LineFollower, MistakeMaker, Unsticker, actions_hash, autopilot_settings, bot_tracks,
                     line_jumps, needs_recovery)
from smk.env import GAME_MODE_RACE, RAM_VARS, make_env, physics_map
from smk.oracle import OracleLabeler
from smk.recording import DATA_DIR, Episode
from smk.reference import Reference
from smk.track import POS_PER_TILE

PLAYER = "bot"
PARTS = ("pre-race", "autopilot", "recovery", "mistake", "escape")
MAX_ATTEMPTS_PER_RUN = 3   # seeds tried per saved run before giving up on a track (stuck, jumps, duplicates)
CRUISING_SPEED = 300        # raw RAM speed: new mistakes only start above it (not while recovering)
STUCK_SECONDS = 15          # no progress along the line for this long: give up the run
START_SPEED = 0.5           # tiles/s: the race has started for the bot once the kart moves


def drive(state: str, seed: int, laps: int, max_seconds: float, mistakes_every: float) -> tuple[Episode, dict]:
    """One run. Returns the episode and a summary (laps, mistakes, frames driven by each part)."""
    env = make_env(state=state)
    obs, _ = env.reset()
    ep = Episode(state=state, player=PLAYER, buttons=env.unwrapped.buttons,
                 started=f"{dt.datetime.now():%Y%m%d-%H%M%S}-seed{seed}")
    rng = np.random.default_rng(seed)
    autopilot = follower = oracle = mistakes = None
    settings = autopilot_settings(seed)
    unsticker = Unsticker()
    race_start = best_progress_frame = None
    best_progress = -np.inf
    counts = {"autopilot": 0, "recovery": 0, "mistake": 0, "escape": 0}
    trace = {k: [] for k in ("part", "wrong_way", "road_margin", "steer_to_line_8", "progress")}
    names = env.unwrapped.buttons
    buttons, flag = [], 0           # chosen from the previous frame's RAM, stored with their frame
    stuck = False
    for frame in range(int(max_seconds * 60)):
        action = np.zeros(len(names), dtype=np.uint8)
        for name in buttons:
            action[names.index(name)] = 1
        obs, _, _, _, info = env.step(action)
        ep.add(env, action, info, obs, flag)
        buttons, flag = [], 0
        if info["game_mode"] != GAME_MODE_RACE:
            for k, v in zip(trace, (0, 0, np.nan, np.nan, np.nan)):
                trace[k].append(v)
            continue
        if oracle is None:                                   # the track is loaded once racing
            phys = physics_map(env)
            autopilot, follower = Autopilot(phys, **settings), LineFollower()
            oracle = OracleLabeler(Reference.load(state.split(".")[0]), phys)
        labels = oracle.update(info)
        if race_start is None and labels["speed"] > START_SPEED:
            race_start = frame
            mistakes = MistakeMaker(rng, mean_gap_s=mistakes_every)
        ap_buttons = autopilot.buttons(info)
        escape = unsticker.step(frame, info["speed"], labels["steer_to_line_8"]) if race_start is not None else None
        calm = not needs_recovery(labels) and info["speed"] > CRUISING_SPEED
        override, flag = (mistakes.step(frame - race_start, ap_buttons, labels["wrong_way"], can_start=calm)
                          if mistakes and escape is None else (None, 0))
        if escape is not None:
            buttons, flag, part = escape, 1, "escape"
        elif override is not None:
            buttons, part = override, "mistake"
        elif needs_recovery(labels):
            buttons, flag, part = follower.buttons(labels, frame), 1, "recovery"
        else:
            buttons, part = ap_buttons, "autopilot"
        counts[part] += 1
        for k, v in zip(trace, (PARTS.index(part), labels["wrong_way"], labels["road_margin"],
                                labels["steer_to_line_8"], oracle.progress)):
            trace[k].append(v)
        if oracle.progress > best_progress + 1.0:
            best_progress, best_progress_frame = oracle.progress, frame
        elif best_progress_frame is not None and frame - best_progress_frame > STUCK_SECONDS * 60:
            stuck = True
            break
        if info["lap_raw"] - 128 >= laps:
            break
    env.close()
    ram = np.array(ep.ram)
    kart_xy = ram[:, [RAM_VARS.index("kart_x"), RAM_VARS.index("kart_y")]] / POS_PER_TILE
    summary = {**ep.summary(), "stuck": stuck, "line_jumps": line_jumps(np.array(trace["progress"]), kart_xy),
               "mistakes": len(mistakes.log) if mistakes else 0,
               "escapes": unsticker.escapes, "autopilot_settings": settings,
               **{f"{k}_frames": v for k, v in counts.items()},
               "trace": {k: np.array(v) for k, v in trace.items()},
               "mistake_log": np.array(mistakes.log if mistakes else [], dtype=object)}
    return ep, summary


def saved_hashes(state: str) -> set[str]:
    """Action hashes of the bot runs already saved for this start state."""
    folder = DATA_DIR / PLAYER / state
    return {actions_hash(np.load(meta.with_suffix(".npz"))["actions"]) for meta in sorted(folder.glob("*.json"))}


def discard_reason(s: dict, run_hash: str, known: set[str]) -> str | None:
    """Why a finished run is not saved, or None to save it."""
    if s["stuck"]:
        return "stuck"
    if s["laps_completed"] == 0:
        return "no lap"
    if s["line_jumps"]:
        return f"{s['line_jumps']} line-match jumps (wrong labels)"
    if run_hash in known:
        return "duplicate of a saved run"
    return None


def save_debug(debug_dir: Path, ep: Episode, s: dict) -> Path:
    """Per-frame RAM and what the bot was doing, for diagnosing a run (never under data/raw)."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"{ep.state}-{ep.started}.npz"
    np.savez(path, ram=np.array(ep.ram), actions=np.stack(ep.actions), flags=np.array(ep.flags),
             mistake_frames=np.array([f for f, _ in s["mistake_log"]], dtype=int),
             mistake_kinds=np.array([k for _, k in s["mistake_log"]], dtype=str), **s["trace"])
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", nargs="+", help="train tracks (default: every train track with a reference)")
    p.add_argument("--runs", type=int, default=5,
                   help=f"runs to save per track (at most {MAX_ATTEMPTS_PER_RUN} seeds tried per run)")
    p.add_argument("--laps", type=int, default=3, help="laps per run")
    p.add_argument("--mistakes-every", type=float, default=6.0,
                   help="mean seconds between deliberate mistakes (0 = clean runs)")
    p.add_argument("--max-seconds", type=float, default=300, help="time limit per run (game time)")
    p.add_argument("--seed", type=int, default=0, help="seed of the first run; every later run uses the next seed")
    p.add_argument("--debug-dir", type=Path,
                   help="also save every run's trace (RAM + what the bot did) here, e.g. runs/bot-debug")
    args = p.parse_args()
    try:
        tracks = bot_tracks(args.tracks)
    except ValueError as err:
        p.error(str(err))

    seed = args.seed
    for track in tracks:
        state = f"{track}.TimeTrial"
        known = saved_hashes(state)
        saved = attempts = 0
        while saved < args.runs and attempts < MAX_ATTEMPTS_PER_RUN * args.runs:
            attempts += 1
            start = time.perf_counter()
            ep, s = drive(state, seed, args.laps, args.max_seconds, args.mistakes_every)
            took = time.perf_counter() - start
            if args.debug_dir:
                save_debug(args.debug_dir, ep, s)
            run_hash = actions_hash(np.stack(ep.actions))
            reason = discard_reason(s, run_hash, known)
            if reason:
                print(f"{state} seed {seed}: discarded ({reason}, {s['seconds']} s game time, "
                      f"{s['escapes']} escapes)")
            else:
                known.add(run_hash)
                saved += 1
                path = ep.save()
                print(f"{state} seed {seed}: {path.name} | {s['laps_completed']} laps, {s['seconds']} s game "
                      f"in {took:.0f} s | on road {s['on_road_fraction']:.0%} | {s['mistakes']} mistakes, "
                      f"flagged {s['flagged_frames'] / max(s['frames'], 1):.0%}, "
                      f"recovery {s['recovery_frames'] / max(s['race_frames'], 1):.0%}, {s['escapes']} escapes")
            seed += 1
        print(f"{state}: saved {saved} / {args.runs} runs in {attempts} attempts")


if __name__ == "__main__":
    main()
