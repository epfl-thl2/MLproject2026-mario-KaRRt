"""Create Time Trial start states (Mario, timer at 00"00) for every course available in a new game.

    python scripts/make_start_states.py                 # all 15 courses (Mushroom, Flower, Star cups)
    python scripts/make_start_states.py DonutPlains1    # only some

Navigates the menus with scripted button presses from power-on, saves
integration/SuperMarioKart-Snes-v0/<Course>.TimeTrial.state and a screenshot in
runs/start_states/. The Special Cup is locked in a new game, so it is not included.
"""
import argparse
import gzip
import json

from PIL import Image

from smk.env import GAME_DIR, GAME_MODE_RACE, REPO, action, make_env

CUPS = [
    ["MarioCircuit1", "DonutPlains1", "GhostValley1", "BowserCastle1", "MarioCircuit2"],
    ["ChocoIsland1", "GhostValley2", "DonutPlains2", "BowserCastle2", "MarioCircuit3"],
    ["KoopaBeach1", "ChocoIsland2", "VanillaLake1", "BowserCastle3", "MarioCircuit4"],
]
# power-on -> title -> 1P -> Time Trial -> OK -> Mario -> OK -> course select (cursor on course list)
TO_COURSE_SELECT = ("WAIT:700 START:4 WAIT:90 B:4 WAIT:90 DOWN:4 WAIT:30 B:4 WAIT:60 B:4 WAIT:180 "
                    "B:4 WAIT:90 B:4 WAIT:180")
RACE_LOAD_WAIT = 200   # frames after confirming: race shown, timer still at 00"00


def sequence(cup, course):
    seq = TO_COURSE_SELECT
    if cup:
        seq += " LEFT:4 WAIT:30" + " DOWN:4 WAIT:30" * cup + " B:4 WAIT:60"
    seq += " DOWN:4 WAIT:30" * course + " B:4 WAIT:60 B:4" + f" WAIT:{RACE_LOAD_WAIT}"
    return seq


def run(seq):
    env = make_env(state="none")
    env.reset()
    noop = action(env)
    obs, info = None, {}
    for tok in seq.split():
        name, n = tok.split(":")
        a = noop if name == "WAIT" else action(env, *name.split("+"))
        for _ in range(int(n)):
            obs, _, _, _, info = env.step(a)
        if name != "WAIT":
            for _ in range(20):  # release between presses
                obs, _, _, _, info = env.step(noop)
    state = env.unwrapped.em.get_state()
    env.close()
    return obs, info, state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("courses", nargs="*")
    args = p.parse_args()
    shots = REPO / "runs" / "start_states"
    shots.mkdir(parents=True, exist_ok=True)
    seen = {}
    report = {}
    for cup, names in enumerate(CUPS):
        for course, name in enumerate(names):
            if args.courses and name not in args.courses:
                continue
            obs, info, state = run(sequence(cup, course))
            ok = info.get("game_mode") == GAME_MODE_RACE and info.get("speed") == 0
            Image.fromarray(obs).save(shots / f"{name}.png")
            if not ok:
                print(f"FAILED {name}: {info}")
                continue
            if info["course"] in seen:
                print(f"FAILED {name}: same course id {info['course']} as {seen[info['course']]}")
                continue
            seen[info["course"]] = name
            with gzip.open(GAME_DIR / f"{name}.TimeTrial.state", "wb") as f:
                f.write(state)
            report[name] = {"course_id": int(info["course"]), "start_x": int(info["kart_x"]),
                            "start_y": int(info["kart_y"]), "direction": int(info["direction"])}
            print(f"saved {name}.TimeTrial  (course id {info['course']})")
    (shots / "start_states.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
