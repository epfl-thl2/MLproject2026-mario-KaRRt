"""Training data: re-rendered frames paired with their RAM-derived labels.

Each recorded run contributes two files:

    data/raw/<player>/<state>/<run>.frames_s<stride>.npz   frames, every <stride>-th frame (rerender.py)
    data/labels/<player>/<state>/<run>.labels.npz          labels for every 60 Hz frame (make_labels.py)

The frames file stores ``frame_idx`` (the 60 Hz index of each frame), which selects the matching
label row, so frames and labels are aligned exactly.

Per-frame masks (True = use the frame for that group of targets):

    valid  racing frame. Only valid frames are samples (earlier frames can still appear in a stack).
    geo    geometry targets (turn_ahead_*, turn_class_*, turn_warning): kart within ``max_offset``
           tiles of the reference line. Far from the line "the turn ahead" is ambiguous
           (docs/03_labels.md, section 4); steer_needed_*, road_margin and wrong_way stay valid.
           steer_to_line_8 is valid off the line too (bringing the kart back is its purpose), but not
           while driving the wrong way: the line ahead is then behind the kart, the bearing ~180 deg
           and its sign arbitrary (the guidance says WRONG_WAY there instead).
    bc     behaviour-cloning targets (act_*): not Tab-flagged and, optionally, on a lap with at least
           ``min_lap_on_road`` of its frames on road.

Tab-flagged frames are kept for the geometry targets: their labels are correct and they are the
off-course situations the copilot must handle. They are only excluded from behaviour cloning.

By default the HUD band at the top of the frame (lap counter + race timer) is blacked out, so a
model cannot read its position in the lap from the timer, and the stationary countdown frames at
the start of a run are not used as samples.

Masked targets are set to ``IGNORE`` (class targets, = PyTorch's default ``ignore_index``) or NaN
(float targets). See docs/04_dataset.md.

This module deliberately does not import the emulator (smk.env), so training can run on a machine
without stable-retro (e.g. a GPU cluster) once frames and labels have been generated.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from smk.track import SURFACE_ROAD

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "raw"
LABEL_DIR = REPO / "data" / "labels"

# Must match smk.labels (checked against each run's .labels.json when loading).
HORIZONS = (8, 16, 32)
TURN_CLASSES = ["straight", "left", "right", "sharp_left", "sharp_right"]
STEER_CLASSES = ["left", "none", "right"]       # act_steer -1 / 0 / +1 -> 0 / 1 / 2

IGNORE = -100                                   # torch.nn.CrossEntropyLoss default ignore_index
DEFAULT_STRIDE = 4                              # 60 Hz / 4 = 15 Hz
BOT_PLAYER = "bot"                              # data/raw/bot/: autopilot runs, training only
DEFAULT_FACTOR = 2                              # 112 x 256 -> 56 x 128
DEFAULT_MAX_OFFSET = 10.0                       # tiles
HUD_ROWS = 24          # full-resolution rows 0-23: lap counter + timer (rows 4-22, columns 146-240).
                       # The whole band is blacked out, not just the box, so mirroring does not move it.
START_SPEED = 0.5      # tiles/s: samples start once the kart first exceeds this speed


def _mirror_permutation(names):
    """Index permutation swapping every 'left' class with its 'right' counterpart."""
    swap = {n: n.replace("left", "@").replace("right", "left").replace("@", "right") for n in names}
    return np.array([names.index(swap[n]) for n in names])


MIRROR_TURN = _mirror_permutation(TURN_CLASSES)    # [0, 2, 1, 4, 3]
MIRROR_STEER = _mirror_permutation(STEER_CLASSES)  # [2, 1, 0]
CLASS_TARGETS = {f"turn_class_{d}": MIRROR_TURN for d in HORIZONS} | {"act_steer": MIRROR_STEER}
SIGNED_TARGETS = ({f"turn_ahead_{d}" for d in HORIZONS} | {f"steer_needed_{d}" for d in HORIZONS}
                  | {"steer_to_line_8"})

# Per-frame label values kept in Run.info for analysis and for the guidance / audio side (not training
# targets, not mirrored). next_turn_*: the next turn whose start is ahead (direction -1 left / +1 right,
# total angle in rad, distance along the line in tiles); in_turn: inside a turn event (docs/03_labels.md).
INFO_KEYS = ("s", "lateral_offset", "heading_error", "speed", "time_to_turn", "next_turn_dist",
             "next_turn_dir", "next_turn_angle", "in_turn", "surface_cat", "flags")


@dataclass
class RunFiles:
    """Paths of one recorded run."""
    name: str
    player: str
    state: str
    meta: Path
    episode: Path
    frames: Path
    labels: Path

    @property
    def track(self) -> str:
        return self.state.split(".")[0]


@dataclass
class Run:
    """One run aligned at the frame rate of the re-rendered frames.

    ``frames`` is (N, H, W, 3) uint8; every array in ``targets`` and ``info`` has length N.
    """
    name: str
    player: str
    track: str
    frames: np.ndarray
    frame_idx: np.ndarray
    valid: np.ndarray
    targets: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.valid.sum())


# --------------------------------------------------------------------------- discovery

def find_runs(raw_dir: Path = RAW_DIR, label_dir: Path = LABEL_DIR, stride: int = DEFAULT_STRIDE,
              players=None, tracks=None) -> list[RunFiles]:
    """Runs under ``raw_dir`` that have both re-rendered frames and labels, sorted by path."""
    raw_dir, label_dir = Path(raw_dir), Path(label_dir)
    found, missing = [], []
    for meta in sorted(raw_dir.glob("*/*/*.json")):
        player, state = meta.parent.relative_to(raw_dir).parts
        files = RunFiles(
            name=meta.stem, player=player, state=state, meta=meta,
            episode=meta.with_suffix(".npz"),
            frames=meta.with_name(f"{meta.stem}.frames_s{stride}.npz"),
            labels=label_dir / player / state / f"{meta.stem}.labels.npz",
        )
        if (players and player not in players) or (tracks and files.track not in tracks):
            continue
        (found if files.frames.exists() and files.labels.exists() else missing).append(files)
    if missing:
        log.warning("skipping %d run(s) without frames or labels (run make_labels.py / rerender.py): %s",
                    len(missing), [m.name for m in missing])
    return found


# --------------------------------------------------------------------------- loading

def downsample(frames: np.ndarray, factor: int, chunk: int = 256) -> np.ndarray:
    """Average-pool (N, H, W, C) uint8 frames by an integer factor (cropping the remainder)."""
    if factor == 1:
        return frames
    n, h, w, c = frames.shape
    h2, w2 = h // factor, w // factor
    out = np.empty((n, h2, w2, c), np.uint8)
    for a in range(0, n, chunk):   # chunked to bound the uint16 temporary
        block = frames[a:a + chunk, :h2 * factor, :w2 * factor].astype(np.uint16)
        block = block.reshape(len(block), h2, factor, w2, factor, c).sum(axis=(2, 4))
        out[a:a + chunk] = block // (factor * factor)
    return out


def black_out_hud(frames: np.ndarray, rows: int = HUD_ROWS) -> np.ndarray:
    """Set the top ``rows`` rows of full-resolution (N, H, W, C) frames to black, in place.

    Returns ``frames`` for convenience.
    """
    frames[:, :rows] = 0
    return frames


def _check_label_meta(files: RunFiles) -> None:
    meta_path = files.labels.with_suffix(".json")
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    if tuple(meta.get("horizons_tiles", HORIZONS)) != HORIZONS or \
            meta.get("turn_classes", TURN_CLASSES) != TURN_CLASSES:
        raise ValueError(f"{files.labels}: horizons/classes differ from smk.dataset; regenerate labels "
                         "or update HORIZONS/TURN_CLASSES")


def _clean_lap_mask(files: RunFiles, racing60: np.ndarray, on_road60: np.ndarray,
                    min_on_road: float) -> np.ndarray:
    """60 Hz bool: frame lies on a lap with at least ``min_on_road`` of its racing frames on road."""
    ram_vars = json.loads(files.meta.read_text())["ram_vars"]
    lap = np.load(files.episode)["ram"][:, ram_vars.index("lap_raw")]
    ok = np.zeros(len(lap), bool)
    for value in np.unique(lap[racing60]):
        on_lap = racing60 & (lap == value)
        ok[on_lap] = on_road60[on_lap].mean() >= min_on_road
    return ok


def load_run(files: RunFiles, factor: int = DEFAULT_FACTOR, max_offset: float = DEFAULT_MAX_OFFSET,
             min_lap_on_road: float | None = None, mask_hud: bool = True,
             drop_start_idle: bool = True) -> Run:
    """Load one run: frames downsampled by ``factor`` and targets at the frame times.

    ``mask_hud=True`` blacks out the HUD band (lap counter + timer) before downsampling.
    ``drop_start_idle=True`` removes the frames before the kart first moves (countdown) from the
    samples; they can still appear as older frames in a stack.
    """
    _check_label_meta(files)
    with np.load(files.frames) as fz:
        idx = fz["frame_idx"].astype(np.int64)
        frames = fz["frames"]                     # freshly loaded array: safe to modify in place
        if mask_hud:
            black_out_hud(frames)
        frames = downsample(frames, factor)
    with np.load(files.labels) as lz:
        lab60 = {k: lz[k] for k in lz.files}
    at = {k: v[idx] for k, v in lab60.items()}

    valid = at["racing"].astype(bool)
    if drop_start_idle:
        moving = np.flatnonzero(valid & (np.nan_to_num(at["speed"]) > START_SPEED))
        valid[:moving[0] if len(moving) else len(valid)] = False
    offset = np.abs(np.nan_to_num(at["lateral_offset"], nan=np.inf))
    geo = valid & (offset <= max_offset)
    bc = valid & ~at["flags"].astype(bool)
    if min_lap_on_road is not None:
        on_road60 = lab60["surface_cat"] == SURFACE_ROAD
        bc &= _clean_lap_mask(files, lab60["racing"].astype(bool), on_road60, min_lap_on_road)[idx]

    def masked(key, mask, dtype=np.float32):
        return np.where(mask, at[key], np.nan).astype(dtype)

    targets = {}
    for d in HORIZONS:
        targets[f"turn_class_{d}"] = np.where(geo, at[f"turn_class_{d}"], IGNORE).astype(np.int64)
        targets[f"turn_ahead_{d}"] = masked(f"turn_ahead_{d}", geo)
        targets[f"steer_needed_{d}"] = masked(f"steer_needed_{d}", valid)
    targets["turn_warning"] = masked("turn_warning", geo)
    targets["wrong_way"] = masked("wrong_way", valid)
    targets["road_margin"] = masked("road_margin", valid)
    targets["steer_to_line_8"] = masked("steer_to_line_8", valid & ~at["wrong_way"].astype(bool))
    targets["act_steer"] = np.where(bc, at["act_steer"].astype(np.int64) + 1, IGNORE)
    targets["act_accel"] = masked("act_accel", bc)
    targets["act_brake"] = masked("act_brake", bc)

    info = {k: at[k] for k in INFO_KEYS}
    info.update(geo=geo, bc=bc)
    return Run(files.name, files.player, files.track, frames, idx, valid, targets, info)


def load_runs(files: list[RunFiles] | None = None, **kwargs) -> list[Run]:
    """Load several runs (all runs found under data/ by default); kwargs go to ``load_run``."""
    return [load_run(f, **kwargs) for f in (find_runs() if files is None else files)]


# --------------------------------------------------------------------------- splits

def split_by_run(runs: list[Run], val_fraction: float = 0.2, seed: int = 0,
                 val_names=None) -> tuple[list[Run], list[Run]]:
    """Split whole runs into (train, val). Never split individual frames: neighbours are near-copies.

    With ``val_names`` the validation runs are exactly those names (unknown names raise), so the
    validation set can be chosen to contain the hard scenarios; otherwise ``val_fraction`` of the
    runs is drawn at random with ``seed``.
    """
    if len(runs) < 2:
        raise ValueError("need at least 2 runs to split")
    names = [r.name for r in runs]
    if val_names is not None:
        unknown = sorted(set(val_names) - set(names))
        if unknown:
            raise ValueError(f"unknown validation runs: {unknown}")
        val_ids = {i for i, n in enumerate(names) if n in set(val_names)}
        if not val_ids or len(val_ids) == len(runs):
            raise ValueError("val_names must select at least one run and leave at least one for training")
    else:
        order = np.random.default_rng(seed).permutation(len(runs))
        n_val = min(len(runs) - 1, max(1, round(val_fraction * len(runs))))
        val_ids = set(order[:n_val].tolist())
    return ([r for i, r in enumerate(runs) if i not in val_ids],
            [r for i, r in enumerate(runs) if i in val_ids])


def split_by_track(runs: list[Run], test_tracks) -> tuple[list[Run], list[Run]]:
    """Leave-tracks-out: runs on ``test_tracks`` go to the second list."""
    test_tracks = set(test_tracks)
    return [r for r in runs if r.track not in test_tracks], [r for r in runs if r.track in test_tracks]


def cap_runs_per_track(runs: list[Run], max_runs: int, seed: int = 0) -> list[Run]:
    """About ``max_runs`` runs per track, in the original order. Every human run is kept; bot runs
    (``BOT_PLAYER``) fill the track up to ``max_runs`` (a random subset drawn with ``seed``), so a
    track with ``max_runs`` human runs or more keeps them all and no bot run. Used on the training
    runs so one heavily recorded track does not dominate, without replacing scarce human driving
    by scripted runs; validation runs are never capped."""
    if max_runs < 1:
        raise ValueError("max_runs must be >= 1")
    rng = np.random.default_rng(seed)
    keep = set()
    for track in sorted({r.track for r in runs}):
        human = [i for i, r in enumerate(runs) if r.track == track and r.player != BOT_PLAYER]
        bot = [i for i, r in enumerate(runs) if r.track == track and r.player == BOT_PLAYER]
        room = max(0, max_runs - len(human))
        keep.update(human)
        keep.update(bot if len(bot) <= room else rng.choice(bot, room, replace=False).tolist())
    return [r for i, r in enumerate(runs) if i in keep]


def split_by_track_lists(runs: list[Run], train_tracks, val_tracks) -> tuple[list[Run], list[Run]]:
    """(train, val) runs of the given tracks, e.g. the frozen split of ``smk.splits``.

    Runs on any other track (test tracks, tracks outside the split) are left out of both lists.
    """
    train_tracks, val_tracks = set(train_tracks), set(val_tracks)
    if train_tracks & val_tracks:
        raise ValueError(f"tracks in both train and val: {sorted(train_tracks & val_tracks)}")
    return [r for r in runs if r.track in train_tracks], [r for r in runs if r.track in val_tracks]


# --------------------------------------------------------------------------- statistics

def track_frame_weights(runs: list[Run]) -> list[float]:
    """Weight of each valid frame of each run so that every track has the same total weight:
    1 / (valid frames on the run's track). This is the distribution ``--balance-tracks`` samples."""
    frames_per_track = Counter()
    for r in runs:
        frames_per_track[r.track] += len(r)
    return [1.0 / max(frames_per_track[r.track], 1) for r in runs]


def class_counts(runs: list[Run], key: str = "turn_class_16", mirror: bool = False,
                 balance_tracks: bool = False) -> np.ndarray:
    """Counts per class of a class target over valid frames; ``mirror`` = expected counts under
    mirror augmentation with p = 0.5; ``balance_tracks`` = counts under track-balanced sampling
    (every track weighs the same, see ``track_frame_weights``)."""
    perm = CLASS_TARGETS[key]
    run_weights = track_frame_weights(runs) if balance_tracks else [1.0] * len(runs)
    y = np.concatenate([r.targets[key][r.valid] for r in runs])
    w = np.concatenate([np.full(len(r), weight) for r, weight in zip(runs, run_weights)])
    keep = y != IGNORE
    counts = np.bincount(y[keep], weights=w[keep], minlength=len(perm)).astype(float)
    return 0.5 * (counts + counts[perm]) if mirror else counts


def class_weights(runs: list[Run], key: str = "turn_class_16", mirror: bool = False,
                  balance_tracks: bool = False) -> np.ndarray:
    """Inverse-frequency class weights with mean 1 over present classes (absent classes get 0)."""
    counts = class_counts(runs, key, mirror, balance_tracks)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    return weights / weights[counts > 0].mean()


def summary(runs: list[Run], title: str = "dataset") -> str:
    n = sum(len(r) for r in runs)

    def pct(k):
        return k / max(n, 1)

    geo = sum(int(r.info["geo"][r.valid].sum()) for r in runs)
    bc = sum(int(r.info["bc"][r.valid].sum()) for r in runs)
    flagged = sum(int(r.info["flags"][r.valid].sum()) for r in runs)
    counts = class_counts(runs)
    classes = ", ".join(f"{c} {int(k)} ({k / counts.sum():.1%})"
                        for c, k in zip(TURN_CLASSES, counts, strict=True))
    return (f"{title}: {len(runs)} runs, {n} samples, tracks {sorted({r.track for r in runs})}\n"
            f"  geometry usable {geo} ({pct(geo):.1%}) | behaviour cloning usable {bc} ({pct(bc):.1%})"
            f" | Tab-flagged {flagged}\n"
            f"  turn_class_16: {classes}")


# --------------------------------------------------------------------------- augmentation

def mirror_sample(frames: np.ndarray, targets: dict) -> tuple[np.ndarray, dict]:
    """Flip a (S, H, W, C) frame stack left-right and adapt the targets (classes swapped, signed
    angles negated). Applying it twice gives back the input."""
    out = dict(targets)
    for key, perm in CLASS_TARGETS.items():
        if key in out and out[key] != IGNORE:
            out[key] = perm[out[key]]
    for key in SIGNED_TARGETS & out.keys():
        out[key] = -out[key]
    return frames[:, :, ::-1], out


# --------------------------------------------------------------------------- PyTorch wrapper

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:            # statistics and loading work without torch
    torch, Dataset = None, object


class SMKDataset(Dataset):
    """PyTorch dataset over the valid frames of a list of runs.

    Item ``k`` is ``(x, y)``: ``x`` a float tensor (n_stack * 3, H, W) in [0, 1] (oldest frame
    first, consecutive frames of the same run, the first frame repeated at the run start) and
    ``y`` a dict of 0-d tensors named as in ``Run.targets``. ``mirror_p``: probability of a
    left-right flip (targets adapted); ``camera_p``: probability of the synthetic camera
    degradation of ``smk.augment`` (training only).
    """

    def __init__(self, runs: list[Run], n_stack: int = 1, mirror_p: float = 0.0, camera_p: float = 0.0):
        if torch is None:
            raise ImportError("SMKDataset needs PyTorch (see requirements.txt)")
        if n_stack < 1 or not 0.0 <= mirror_p <= 1.0 or not 0.0 <= camera_p <= 1.0:
            raise ValueError("n_stack must be >= 1, mirror_p and camera_p in [0, 1]")
        self.runs, self.n_stack, self.mirror_p, self.camera_p = runs, n_stack, mirror_p, camera_p
        self.index = np.array([(ri, i) for ri, run in enumerate(runs) for i in np.flatnonzero(run.valid)],
                              dtype=np.int64).reshape(-1, 2)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        ri, i = self.index[k]
        run = self.runs[ri]
        frames = run.frames[np.clip(np.arange(i - self.n_stack + 1, i + 1), 0, None)]
        y = {name: values[i] for name, values in run.targets.items()}
        # torch RNG (not numpy) so DataLoader workers draw independent flips
        if self.mirror_p > 0 and torch.rand(()) < self.mirror_p:
            frames, y = mirror_sample(frames, y)
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div_(255.0)
        if self.camera_p > 0 and torch.rand(()) < self.camera_p:
            from smk.augment import camera_degrade     # needs torchvision, only when used
            x = camera_degrade(x)
        x = x.reshape(-1, *x.shape[2:])
        return x, {name: torch.as_tensor(v) for name, v in y.items()}
