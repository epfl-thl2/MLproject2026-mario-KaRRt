"""Closed-loop evaluation of guidance with the audio-only driver.

    python scripts/closed_loop.py                                   # train + val tracks, all conditions
    python scripts/closed_loop.py --tracks MarioCircuit1 --conditions oracle --seeds 0
    python scripts/closed_loop.py --final                           # also the frozen test tracks
    python scripts/closed_loop.py --conditions oracle model model_tones --model checkpoints/<run>/model.pt

Conditions:
    none       driver holds the accelerator, never steers (floor)
    oracle     guidance policy fed by RAM labels (perfect perception) -> audio-only driver (speech)
    tones      same, steering tokens (NOW / NUDGE / BACK) as stereo tones; same reaction time
    tones_fast tones, with a faster reaction to tones (sensitivity check)
    tones_h16  tones, NOW triggered from the 16-tile horizon instead of 32 (tones arrive sooner)
    model      guidance from an exported vision model (--model) on the rendered frames, speech.
               Same policy, rate (every 4th frame) and driver as oracle; `moving` from frame
               differences, not RAM. Without a steering head (steer_to_line_8) it gives no
               NUDGE / BACK corrections.
    model_tones  same, with tones
    autopilot  sighted RAM autopilot (ceiling, not a guidance condition)

For the model conditions each run also records how often the model's perception agrees with the
oracle's on the guidance steps once the race has started, on the steps where each output is
defined as in training (smk.training.evaluate):
    turn_class_32       kart within DEFAULT_MAX_OFFSET (10 tiles) of the line (the `geo` mask)
    wrong_way, moving   every step
    steer_side          steering head only; not driving the wrong way (the bearing is then ~180 deg
                        and its sign arbitrary), line > 5 deg to one side (as side_acc)
    steer_side_guided   same, on the steps where the guidance uses the side: off road or
                        > 25 deg off the line (as side_acc_guided)
The model's perception is calibrated (smk.inference: steer angle x --steer-scale, wrong way from
--wrong-way-threshold; recorded with each run), so the wrong_way agreement is that of the
calibrated decision. --steer-scale 1 --wrong-way-threshold 0.5 gives the raw model.

Writes runs/closed_loop/results.jsonl (or --out; one line per run) and prints a summary table.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from smk import splits
from smk.autopilot import Autopilot
from smk.blind_driver import TONE_REACTION_FAST, BlindDriver, NoGuidanceDriver
from smk.dataset import DEFAULT_MAX_OFFSET
from smk.env import GAME_MODE_RACE, REPO, action, make_env, physics_map
from smk.guidance import GuidancePolicy
from smk.inference import STEER_SCALE, WRONG_WAY_THRESHOLD, Predictor
from smk.oracle import OracleLabeler
from smk.reference import Reference
from smk.track import SURFACE_ROAD, surface_category
from smk.training import SIDE_DEADBAND, guidance_uses_side

OUT = REPO / "runs" / "closed_loop"
MODEL = ("model", "model_tones")
GUIDED = ("oracle", "tones", "tones_fast", "tones_h16") + MODEL
TONES = ("tones", "tones_fast", "tones_h16", "model_tones")
POLICY_EVERY = 4   # frames: guidance runs at 15 Hz, like the vision model will


AGREEMENT = ("turn_class_32", "wrong_way", "moving", "steer_side", "steer_side_guided")


def agreement(model_p, oracle_p, lateral_offset):
    """Per-step agreement of the model's perception with the oracle's; None where an output is not
    defined (masked in training), see the module docstring."""
    out = dict.fromkeys(AGREEMENT)
    if abs(lateral_offset) <= DEFAULT_MAX_OFFSET:
        out["turn_class_32"] = model_p.turn_class_32 == oracle_p.turn_class_32
    out["wrong_way"] = (model_p.wrong_way_p > 0.5) == (oracle_p.wrong_way_p > 0.5)
    out["moving"] = model_p.moving == oracle_p.moving
    if model_p.steer_angle is not None and oracle_p.wrong_way_p <= 0.5:
        same_side = model_p.steer_side == oracle_p.steer_side
        if abs(oracle_p.steer_angle) > SIDE_DEADBAND:
            out["steer_side"] = same_side
        if oracle_p.steer_side and guidance_uses_side(oracle_p.steer_angle, oracle_p.road_margin):
            out["steer_side_guided"] = same_side
    return out


def run_episode(track, condition, seed, seconds, predictor=None, trace=None):
    """One episode; returns its result row. ``trace``: a dict that receives the physics map, the
    kart position (tiles) at every racing frame and every message with its position (figures)."""
    if condition in MODEL and predictor is None:
        raise ValueError(f"condition {condition!r} needs an exported model (--model)")
    env = make_env(state=f"{track}.TimeTrial")
    env.reset()
    obs, _, _, _, info = env.step(action(env))
    phys = physics_map(env)
    ref = Reference.load(track)
    oracle = OracleLabeler(ref, phys)
    guided = condition in GUIDED
    policy = GuidancePolicy(tones=condition in TONES,
                            now_horizon=16 if condition == "tones_h16" else 32) if guided else None
    if condition == "tones_fast":
        driver = BlindDriver(seed, tone_reaction=TONE_REACTION_FAST)
    elif guided:
        driver = BlindDriver(seed)
    elif condition == "none":
        driver = NoGuidanceDriver()
    else:
        driver = Autopilot(phys)
    n_frames = int(seconds * 60)
    started, lap_frames, laps = None, [], 0
    off_road = wrong = moving = 0
    offsets = []
    lap_start = None
    agree = {k: [] for k in AGREEMENT}
    if predictor is not None:
        predictor.reset()
    for f in range(n_frames):
        t = f / 60
        lab = oracle.update(info)
        if trace is not None and info["game_mode"] == GAME_MODE_RACE:
            trace.setdefault("xy", []).append((t, *oracle.prev_xy, bool(lab["wrong_way"])))
        if policy is not None and f % POLICY_EVERY == 0:
            p = OracleLabeler.perception(lab, t)
            if condition in MODEL:
                oracle_p, p = p, predictor.perception(obs, t)       # moving from frame differences
                if info["game_mode"] == GAME_MODE_RACE and started is not None:
                    for k, v in agreement(p, oracle_p, lab["lateral_offset"]).items():
                        if v is not None:
                            agree[k].append(v)
            msg = policy.step(p)
            if msg:
                driver.hear(msg)
                if trace is not None:
                    trace.setdefault("messages", []).append((t, *oracle.prev_xy, msg.token.name, msg.modality))
        btns = driver.buttons(info) if condition == "autopilot" else driver.buttons(t, f)
        obs, _, _, _, info = env.step(action(env, *btns))
        if info["game_mode"] != GAME_MODE_RACE:
            continue
        if started is None and lab["speed"] > 0.5:
            started = f
        if started is not None:
            moving += 1
            off_road += surface_category(info["surface"]) != SURFACE_ROAD
            wrong += lab["wrong_way"]
            offsets.append(abs(lab["lateral_offset"]))
        lap = info["lap_raw"] - 128
        if lap >= 0 and lap_start is None:
            lap_start = f
        if lap > laps and lap_start is not None:
            laps = lap
            lap_frames.append(f - lap_start)
            lap_start = f
    if trace is not None:
        trace["physics_map"] = phys
    env.close()
    minutes = max(moving, 1) / 3600
    msgs = policy.log if policy else []
    row = {
        "track": track, "condition": condition, "seed": seed, "seconds": seconds,
        "laps_completed": laps,
        "progress_laps": round(oracle.progress / ref.length, 3),
        "first_lap_s": round(lap_frames[0] / 60, 2) if lap_frames else None,
        "off_road_frac": round(off_road / max(moving, 1), 3),
        "wrong_way_frac": round(wrong / max(moving, 1), 3),
        "mean_abs_offset": round(float(np.mean(offsets)), 2) if offsets else None,
        "messages_per_min": round(len(msgs) / minutes, 1),
        "spoken_per_min": round(sum(m.modality == "speech" for m in msgs) / minutes, 1),
        "tokens": dict(Counter(m.token.name for m in msgs)),
    }
    if condition in MODEL:
        row["agreement"] = {k: round(float(np.mean(v)), 3) if v else None for k, v in agree.items()}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="*")
    p.add_argument("--conditions", nargs="*", default=["none", "oracle", "autopilot"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--final", action="store_true", help="allow the frozen test tracks")
    p.add_argument("--out", type=Path, help="results file (default runs/closed_loop/results.jsonl); "
                   "give each parallel run its own file")
    p.add_argument("--model", help="exported model file (scripts/export_model.py), for the model conditions")
    p.add_argument("--steer-scale", type=float, default=STEER_SCALE,
                   help="model steer angle x this for the guidance (1 = raw; smk/inference.py)")
    p.add_argument("--wrong-way-threshold", type=float, default=WRONG_WAY_THRESHOLD,
                   help="model wrong-way probability that counts as wrong way (0.5 = raw)")
    args = p.parse_args()
    unknown = set(args.conditions) - set(GUIDED) - {"none", "autopilot"}
    if unknown:
        raise SystemExit(f"unknown conditions: {sorted(unknown)}")
    predictor = None
    if set(args.conditions) & set(MODEL):
        if not args.model:
            raise SystemExit("the model conditions need --model <exported model.pt>")
        predictor = Predictor(args.model, steer_scale=args.steer_scale,
                              wrong_way_threshold=args.wrong_way_threshold)
    tracks = args.tracks or splits.tracks("train") + splits.tracks("val")
    for tr in tracks:
        if splits.split_of(tr) == "test" and not args.final:
            raise SystemExit(f"{tr} is a frozen test track; pass --final only for the final evaluation")
    out = args.out or OUT / "results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, "a", buffering=1) as fh:          # line-buffered: whole lines only
        for tr in tracks:
            for cond in args.conditions:
                for seed in (args.seeds if cond in GUIDED else [0]):
                    t0 = time.time()
                    r = run_episode(tr, cond, seed, args.seconds,
                                    predictor if cond in MODEL else None)
                    r["split"] = splits.split_of(tr)
                    if cond in MODEL:
                        r["model"] = str(args.model)
                        r["calibration"] = {"steer_scale": args.steer_scale,
                                            "wrong_way_threshold": args.wrong_way_threshold}
                    fh.write(json.dumps(r) + "\n")
                    rows.append(r)
                    print(f"{tr:14s} {cond:10s} seed {seed}  laps {r['laps_completed']}  "
                          f"progress {r['progress_laps']:5.2f}  off-road {r['off_road_frac']:.0%}  "
                          f"wrong-way {r['wrong_way_frac']:.0%}  msgs/min {r['messages_per_min']:5.1f}  "
                          f"({time.time() - t0:.0f}s)"
                          + (f"  agree turn32 {r['agreement']['turn_class_32']}" if cond in MODEL else ""))


if __name__ == "__main__":
    main()
