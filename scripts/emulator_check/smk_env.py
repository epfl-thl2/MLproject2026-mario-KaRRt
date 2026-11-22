"""Shared helpers for the Super Mario Kart stable-retro integration."""
from pathlib import Path

import stable_retro as retro

REPO = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = REPO / "integration"
GAME = "SuperMarioKart-Snes-v0"
OUT = REPO / "runs" / "emulator_check"

retro.data.Integrations.add_custom_path(str(INTEGRATION_DIR))


def make_env(state=retro.State.NONE, render_mode=None):
    return retro.make(
        GAME,
        state=state,
        inttype=retro.data.Integrations.ALL,
        use_restricted_actions=retro.Actions.ALL,
        render_mode=render_mode,
    )


def action(env, *pressed):
    """Build a MultiBinary action vector from button names, e.g. action(env, 'B', 'LEFT')."""
    buttons = env.unwrapped.buttons
    a = [0] * len(buttons)
    for name in pressed:
        a[buttons.index(name)] = 1
    return a
