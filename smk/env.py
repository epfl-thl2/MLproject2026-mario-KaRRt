"""Super Mario Kart (SNES) environment helpers on top of stable-retro.

stable-retro is imported only when an emulator is made (`make_env`), so the constants here, and
the modules that only need them (labels, reference, dataset), work without it, e.g. in CI.
"""
from functools import cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
INTEGRATION_DIR = REPO / "integration"
GAME = "SuperMarioKart-Snes-v0"
GAME_DIR = INTEGRATION_DIR / GAME

# Order of RAM variables stored in recordings (names from integration data.json).
RAM_VARS = ["kart_x", "kart_y", "direction", "speed", "surface", "lap_raw",
            "course", "game_mode", "turned_around", "item_box"]

# Track tilemap location inside stable-retro's get_ram() buffer (BizHawk/MariFlow: WRAM 0x10000).
TILEMAP_OFFSET = 0x12800
PHYSICS_BASE = 0xB00
GAME_MODE_RACE = 28
TOP_HALF_ROWS = 112  # driver view; rows 112-223 are the course map



@cache
def _retro():
    """Import stable-retro and register our integration folder (once)."""
    import stable_retro as retro

    retro.data.Integrations.add_custom_path(str(INTEGRATION_DIR))
    return retro


def make_env(state="none", render_mode=None):
    """state: name of a .state file in the integration folder, or 'none' to boot from power-on."""
    retro = _retro()
    if isinstance(state, str) and state.lower() == "none":
        state = retro.State.NONE
    return retro.make(
        GAME,
        state=state,
        inttype=retro.data.Integrations.ALL,
        use_restricted_actions=retro.Actions.ALL,
        render_mode=render_mode,
    )


def action(env, *pressed):
    """MultiBinary action vector from button names, e.g. action(env, 'B', 'LEFT')."""
    buttons = env.unwrapped.buttons
    a = [0] * len(buttons)
    for name in pressed:
        a[buttons.index(name)] = 1
    return a


def physics_map(env):
    """128x128 array of per-tile physics codes (64 road, 84 grass/dirt, 128 wall, ...)."""
    ram = env.unwrapped.get_ram()
    tiles = ram[TILEMAP_OFFSET:TILEMAP_OFFSET + 128 * 128].reshape(128, 128).astype(int)
    return ram[PHYSICS_BASE + tiles].astype(np.uint8)


def list_states():
    return sorted(p.name[: -len(".state")] for p in GAME_DIR.glob("*.state"))


def rom_sha():
    return (GAME_DIR / "rom.sha").read_text().strip()
