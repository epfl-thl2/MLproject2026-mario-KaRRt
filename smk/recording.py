"""Gameplay recording: actions + RAM per frame, frames re-rendered on demand.

The emulator is deterministic (verified in docs/02_emulator_check.md), so an episode is fully
described by (start state, per-frame actions). We store those plus the RAM variables for labels,
and periodic frame hashes so re-rendering can be checked. Frames are NOT stored: use
`rerender()` to regenerate them at any stride / crop. This keeps a 1-minute episode < 1 MB.

Episode file layout (``.npz``):
    actions        (N, 12) uint8   buttons pressed on frame t (order: env.unwrapped.buttons)
    ram            (N, len(RAM_VARS)) int32  RAM variables *after* frame t
    flags          (N,) uint8      1 = "do not learn from this frame" (e.g. setting up a recovery)
    hash_frames    (K,) int32      frame indices whose observation was hashed
    hashes         (K,) str        sha1[:16] of the full observation at those frames
    physics_map    (128, 128) uint8 track tile physics (zeros if never in a race)
plus a sidecar ``.json`` with metadata.
"""
import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from smk.env import GAME_MODE_RACE, RAM_VARS, REPO, make_env, physics_map, rom_sha
from smk.track import SURFACE_ROAD, surface_category

DATA_DIR = REPO / "data" / "raw"
HASH_EVERY = 60
STABLE_RETRO_COMMIT = "817bb84ca394d82ac2cc5b490fa9f707c1f822b2"


def frame_hash(obs):
    return hashlib.sha1(obs.tobytes()).hexdigest()[:16]


@dataclass
class Episode:
    state: str
    player: str
    buttons: list
    actions: list = field(default_factory=list)
    ram: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    hash_frames: list = field(default_factory=list)
    hashes: list = field(default_factory=list)
    physics: np.ndarray = None
    started: str = field(default_factory=lambda: dt.datetime.now().strftime("%Y%m%d-%H%M%S"))

    def add(self, env, act, info, obs, flag=0):
        t = len(self.actions)
        self.actions.append(np.asarray(act, dtype=np.uint8))
        self.ram.append([int(info[k]) for k in RAM_VARS])
        self.flags.append(int(flag))
        if t % HASH_EVERY == 0:
            self.hash_frames.append(t)
            self.hashes.append(frame_hash(obs))
        if info["game_mode"] == GAME_MODE_RACE and (self.physics is None or t % 600 == 0):
            self.physics = physics_map(env)

    def __len__(self):
        return len(self.actions)

    def summary(self):
        if not self.ram:
            return {"frames": 0}
        ram = np.array(self.ram)
        lap = ram[:, RAM_VARS.index("lap_raw")]
        race = ram[:, RAM_VARS.index("game_mode")] == GAME_MODE_RACE
        surface = ram[race, RAM_VARS.index("surface")]
        return {
            "frames": len(self),
            "seconds": round(len(self) / 60, 1),
            "laps_completed": int(max(0, lap.max() - 128)) if (lap >= 128).any() else 0,
            "race_frames": int(race.sum()),
            "on_road_fraction": round(float((surface_category(surface) == SURFACE_ROAD).mean()), 3)
            if race.any() else None,
            "flagged_frames": int(np.sum(self.flags)),
        }

    def save(self, out_dir=DATA_DIR):
        out = Path(out_dir) / self.player / self.state
        out.mkdir(parents=True, exist_ok=True)
        stem = out / f"{self.started}"
        np.savez_compressed(
            f"{stem}.npz",
            actions=np.stack(self.actions),
            ram=np.array(self.ram, dtype=np.int32),
            flags=np.array(self.flags, dtype=np.uint8),
            hash_frames=np.array(self.hash_frames, dtype=np.int32),
            hashes=np.array(self.hashes),
            physics_map=self.physics if self.physics is not None else np.zeros((128, 128), np.uint8),
        )
        meta = {
            "state": self.state,
            "player": self.player,
            "started": self.started,
            "buttons": self.buttons,
            "ram_vars": RAM_VARS,
            "fps": 60,
            "rom_sha1": rom_sha(),
            "stable_retro_commit": STABLE_RETRO_COMMIT,
            **self.summary(),
        }
        Path(f"{stem}.json").write_text(json.dumps(meta, indent=2))
        return Path(f"{stem}.npz")


def load(path):
    path = Path(path)
    data = dict(np.load(path))
    data["meta"] = json.loads(path.with_suffix(".json").read_text())
    return data


def replay(path, verify=True):
    """Replay an episode's actions from its start state, yielding (t, observation after frame t).

    With verify=True, raises RuntimeError if a stored frame hash does not match (the replay
    diverged). Frames are yielded one at a time, so a long run at 60 Hz never sits in memory.
    """
    ep = load(path)
    env = make_env(state=ep["meta"]["state"])
    try:
        env.reset()
        hashes = dict(zip(ep["hash_frames"].tolist(), ep["hashes"].tolist()))
        for t, act in enumerate(ep["actions"]):
            obs, *_ = env.step(act)
            if verify and t in hashes and frame_hash(obs) != hashes[t]:
                raise RuntimeError(f"replay diverged at frame {t} of {path}")
            yield t, obs
    finally:
        env.close()


def rerender(path, stride=4, crop_top=True, verify=True):
    """Replay an episode's actions from its start state and return (frame_indices, frames).

    frames[i] is the observation after frame frame_indices[i]. With verify=True, raises if any
    stored frame hash does not match (i.e. the replay diverged).
    """
    idx, frames = [], []
    for t, obs in replay(path, verify):
        if t % stride == 0:
            idx.append(t)
            frames.append(obs[:112] if crop_top else obs)
    return np.array(idx), np.stack(frames)
