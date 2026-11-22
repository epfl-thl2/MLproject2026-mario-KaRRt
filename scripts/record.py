"""Play Super Mario Kart with the keyboard and record the session.

    python scripts/record.py --player kenza                         # Mario Circuit 1 time trial
    python scripts/record.py --player rita --state <name>           # any saved start state
    python scripts/record.py --state none --no-record               # boot from power-on, use F5 to save new start states
    python scripts/record.py --list-states

Controls (SNES button in brackets)
    Arrow keys      D-pad
    X               accelerate  [B]
    Z               brake       [Y]
    S               use item    [A]
    A               [X]
    Q / W           hop / drift [L] / [R]
    Enter           [START]
    Right Shift     [SELECT]

    Tab (hold)      flag frames as "do not learn" (e.g. while driving into a bad spot to record a recovery)
    P               pause / resume
    Backspace       save this episode and restart from the start state
    Delete          discard this episode and restart from the start state
    F5              save the current emulator state as a new start state (name typed in the terminal)
    Esc             save this episode and quit

Episodes are written to data/raw/<player>/<state>/<timestamp>.npz (+ .json); see smk/recording.py.
"""
import argparse
import gzip
import sys

import numpy as np
import pygame

from smk.env import GAME_DIR, list_states, make_env
from smk.recording import Episode

KEYMAP = {
    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN", pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
    pygame.K_x: "B", pygame.K_z: "Y", pygame.K_s: "A", pygame.K_a: "X",
    pygame.K_q: "L", pygame.K_w: "R", pygame.K_RETURN: "START", pygame.K_RSHIFT: "SELECT",
}
SCALE = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--player", default="anon", help="your name (used in the output folder)")
    p.add_argument("--state", default="MarioCircuit1.TimeTrial", help="start state name, or 'none'")
    p.add_argument("--no-record", action="store_true", help="play without saving episodes")
    p.add_argument("--list-states", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None, help="auto-quit (for testing)")
    return p.parse_args()


def save_state(env):
    name = input("\nName for the new start state (e.g. DonutPlains1.TimeTrial), empty to cancel: ").strip()
    if name:
        path = GAME_DIR / f"{name}.state"
        with gzip.open(path, "wb") as f:
            f.write(env.unwrapped.em.get_state())
        print(f"saved {path}")


def finish(ep, record, keep=True):
    if record and keep and len(ep) > 0:
        path = ep.save()
        print(f"saved episode {path.name}: {ep.summary()}")
    elif record and not keep:
        print(f"discarded episode ({len(ep)} frames)")


def main():
    args = parse_args()
    if args.list_states:
        print("\n".join(list_states()) or "(no states yet)")
        return
    if args.state.lower() != "none" and args.state not in list_states():
        sys.exit(f"unknown state {args.state!r}; available: {list_states()}")

    env = make_env(state=args.state)
    buttons = env.unwrapped.buttons
    pygame.init()
    screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
    pygame.display.set_caption(f"SMK recorder - {args.state} - {args.player}")
    font = pygame.font.SysFont("menlo", 18)
    clock = pygame.time.Clock()

    def new_episode():
        obs, _ = env.reset()
        return Episode(state=args.state, player=args.player, buttons=buttons), obs

    ep, obs = new_episode()
    record = not args.no_record
    paused = False
    running = True
    total_frames = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_BACKSPACE:
                    finish(ep, record)
                    ep, obs = new_episode()
                elif event.key == pygame.K_DELETE:
                    finish(ep, record, keep=False)
                    ep, obs = new_episode()
                elif event.key == pygame.K_F5:
                    save_state(env)

        keys = pygame.key.get_pressed()
        flag = int(keys[pygame.K_TAB])
        if not paused:
            act = np.zeros(len(buttons), dtype=np.uint8)
            for key, name in KEYMAP.items():
                if keys[key]:
                    act[buttons.index(name)] = 1
            obs, _, _, _, info = env.step(act)
            if record:
                ep.add(env, act, info, obs, flag)
            total_frames += 1

        surf = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
        screen.blit(pygame.transform.scale(surf, screen.get_size()), (0, 0))
        status = ("PAUSED " if paused else "") + (f"REC {len(ep) / 60:6.1f}s" if record else "PLAY")
        if flag:
            status += "  FLAG"
        screen.blit(font.render(status, True, (255, 40, 40) if record else (255, 255, 255), (0, 0, 0)), (6, 6))
        pygame.display.flip()
        clock.tick(60)
        if args.max_seconds and total_frames >= args.max_seconds * 60:
            running = False

    finish(ep, record)
    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
