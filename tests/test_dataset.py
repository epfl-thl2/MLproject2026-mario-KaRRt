"""Dataset loader tests on small synthetic runs (no ROM or recorded data needed)."""
import json

import numpy as np
import pytest

from smk.dataset import (HORIZONS, HUD_ROWS, IGNORE, MIRROR_TURN, TURN_CLASSES, Run, black_out_hud,
                         cap_runs_per_track, class_counts, class_weights, downsample, find_runs, load_run,
                         mirror_sample,
                         split_by_run, split_by_track, split_by_track_lists)
from smk.track import SURFACE_ROAD

N60, STRIDE, H, W = 400, 4, HUD_ROWS + 8, 16
START = 100          # 60 Hz frame where the kart starts moving (racing starts at 40)
RAM_VARS = ["kart_x", "kart_y", "direction", "speed", "surface", "lap_raw",
            "course", "game_mode", "turned_around", "item_box"]


def make_run(raw, labels, name, player="p", state="Track.TimeTrial", seed=0):
    """Write one synthetic run: 40 pre-race frames, a countdown until START, then 2 laps (the
    second one off road)."""
    rng = np.random.default_rng(seed)
    folder_raw, folder_lab = raw / player / state, labels / player / state
    folder_raw.mkdir(parents=True, exist_ok=True)
    folder_lab.mkdir(parents=True, exist_ok=True)

    racing = np.arange(N60) >= 40
    lap = np.where(racing, np.where(np.arange(N60) < 220, 128, 129), 127)
    ram = np.zeros((N60, len(RAM_VARS)), np.int32)
    ram[:, RAM_VARS.index("lap_raw")] = lap
    np.savez(folder_raw / f"{name}.npz", ram=ram)
    (folder_raw / f"{name}.json").write_text(json.dumps({"ram_vars": RAM_VARS}))

    idx = np.arange(0, N60, STRIDE)
    frames = np.zeros((len(idx), H, W, 3), np.uint8)
    frames[:, :, :W // 2] = 255                                  # bright left half, for mirroring
    frames[:, :HUD_ROWS, :, 2] = 77                              # "HUD" band, should be blacked out
    frames[:, -1, 0, 0] = idx % 256                              # tag each frame with its 60 Hz index
    np.savez(folder_raw / f"{name}.frames_s{STRIDE}.npz", frame_idx=idx, frames=frames)

    lab = {
        "racing": racing,
        "flags": (np.arange(N60) % 10) == 0,
        "lateral_offset": np.where(np.arange(N60) % 7 == 0, 20.0, 1.0),   # every 7th frame far off line
        "surface_cat": np.where(lap == 129, 1, SURFACE_ROAD).astype(np.int8),
        "turn_warning": rng.random(N60) < 0.3,
        "wrong_way": (np.arange(N60) % 13) == 0,
        "road_margin": rng.random(N60).astype(np.float32),
        "act_steer": rng.integers(-1, 2, N60).astype(np.int8),
        "act_accel": np.ones(N60, np.int8),
        "act_brake": np.zeros(N60, np.int8),
        "speed": np.where(np.arange(N60) < START, 0.0, 5.0),
        "next_turn_dist": np.linspace(30, 0, N60),
        "next_turn_dir": np.where(np.arange(N60) % 2 == 0, -1, 1).astype(np.int8),
        "next_turn_angle": np.full(N60, 0.8),
        "in_turn": (np.arange(N60) % 5) == 0,
        **{k: rng.random(N60) for k in ("s", "heading_error", "time_to_turn")},
    }
    for d in HORIZONS:
        lab[f"turn_class_{d}"] = (np.arange(N60) % len(TURN_CLASSES)).astype(np.int8)
        lab[f"turn_ahead_{d}"] = np.linspace(-1, 1, N60)
        lab[f"steer_needed_{d}"] = np.linspace(-1, 1, N60)
        lab[f"steer_to_line_{d}"] = np.linspace(-1, 1, N60)
    lab = {k: np.where(racing, v, np.nan) if np.issubdtype(np.asarray(v).dtype, np.floating) else v
           for k, v in lab.items()}
    np.savez(folder_lab / f"{name}.labels.npz", **lab)


@pytest.fixture
def data(tmp_path):
    raw, labels = tmp_path / "raw", tmp_path / "labels"
    for i, (name, state) in enumerate([("r1", "A.TimeTrial"), ("r2", "A.TimeTrial"), ("r3", "B.TimeTrial")]):
        make_run(raw, labels, name, state=state, seed=i)
    return raw, labels


def runs_of(data, **kwargs):
    return [load_run(f, factor=1, **kwargs) for f in find_runs(*data, stride=STRIDE)]


def runs_of_classes(classes):
    y = np.array(classes, np.int64)
    return [Run("x", "p", "A", np.zeros((len(y), 1, 1, 3), np.uint8), np.arange(len(y)),
                np.ones(len(y), bool), {"turn_class_16": y})]


def test_find_runs_skips_incomplete(data):
    raw, labels = data
    (raw / "p" / "A.TimeTrial" / "r2.frames_s4.npz").unlink()
    assert [f.name for f in find_runs(raw, labels, stride=STRIDE)] == ["r1", "r3"]


def test_frames_aligned_with_labels(data):
    run = runs_of(data)[0]
    assert np.array_equal(run.frames[:, -1, 0, 0], run.frame_idx % 256)
    np.testing.assert_array_equal(run.targets["turn_class_16"][run.info["geo"]],
                                  (run.frame_idx % len(TURN_CLASSES))[run.info["geo"]])


def test_info_exposes_next_turn_and_in_turn(data):
    run = runs_of(data)[0]
    assert {"next_turn_dist", "next_turn_dir", "next_turn_angle", "in_turn", "time_to_turn"} <= set(run.info)
    assert np.array_equal(run.info["next_turn_dir"], np.where(run.frame_idx % 2 == 0, -1, 1))
    assert np.array_equal(run.info["in_turn"], (run.frame_idx % 5) == 0)


def test_masks(data):
    run = runs_of(data)[0]
    assert not run.valid[run.frame_idx < START].any()                    # pre-race + countdown dropped
    far = run.valid & (np.abs(run.info["lateral_offset"]) > 10)
    assert far.any() and (run.targets["turn_class_16"][far] == IGNORE).all()
    assert np.isnan(run.targets["turn_ahead_16"][far]).all()
    assert not np.isnan(run.targets["steer_needed_16"][far]).any()      # still valid off the line
    wrong_way = run.valid & ((run.frame_idx % 13) == 0)
    assert np.isnan(run.targets["steer_to_line_8"][wrong_way]).all()     # bearing ~180 deg: sign arbitrary
    assert not np.isnan(run.targets["steer_to_line_8"][run.valid & ~wrong_way]).any()   # off the line too
    flagged = run.valid & run.info["flags"].astype(bool)
    assert (run.targets["act_steer"][flagged] == IGNORE).all()
    assert (run.targets["turn_class_16"][flagged & run.info["geo"]] != IGNORE).all()  # geometry kept


def test_clean_lap_filter_only_affects_behaviour_cloning(data):
    run = runs_of(data, min_lap_on_road=0.9)[0]
    second_lap = run.valid & (run.frame_idx >= 220)
    assert (run.targets["act_steer"][second_lap] == IGNORE).all()
    assert (run.targets["turn_class_16"][second_lap & run.info["geo"]] != IGNORE).all()


def test_mirror_swaps_classes_and_signs_and_is_involutive():
    frames = np.arange(2 * 2 * 3 * 3).reshape(2, 2, 3, 3).astype(np.uint8)
    y = {"turn_class_16": np.int64(1), "turn_class_8": np.int64(IGNORE), "act_steer": np.int64(0),
         "turn_ahead_16": np.float32(0.5), "road_margin": np.float32(2.0), "steer_to_line_8": np.float32(0.3)}
    fm, ym = mirror_sample(frames, y)
    assert TURN_CLASSES[ym["turn_class_16"]] == "right" and ym["turn_class_8"] == IGNORE
    assert ym["act_steer"] == 2 and ym["turn_ahead_16"] == -0.5 and ym["road_margin"] == 2.0
    assert ym["steer_to_line_8"] == np.float32(-0.3)
    assert np.array_equal(fm, frames[:, :, ::-1])
    f2, y2 = mirror_sample(fm, ym)
    assert np.array_equal(f2, frames) and y2 == y
    assert list(MIRROR_TURN[MIRROR_TURN]) == list(range(len(TURN_CLASSES)))


def test_hud_band_blacked_out_by_default(data):
    run = runs_of(data)[0]
    assert (run.frames[:, :HUD_ROWS] == 0).all() and (run.frames[:, HUD_ROWS:-1, :W // 2] == 255).all()
    unmasked = runs_of(data, mask_hud=False)[0]
    assert (unmasked.frames[:, :HUD_ROWS, :, 2] == 77).all()


def test_black_out_hud_only_touches_top_rows():
    frames = np.full((2, HUD_ROWS + 4, 3, 3), 9, np.uint8)
    out = black_out_hud(frames)
    assert out is frames and (frames[:, :HUD_ROWS] == 0).all() and (frames[:, HUD_ROWS:] == 9).all()


def test_drop_start_idle(data):
    run = runs_of(data)[0]
    assert run.frame_idx[run.valid].min() == START
    kept = runs_of(data, drop_start_idle=False)[0]
    assert kept.frame_idx[kept.valid].min() == 40


def test_split_by_explicit_names(data):
    runs = runs_of(data)
    train, val = split_by_run(runs, val_names=["r3"])
    assert [r.name for r in val] == ["r3"] and [r.name for r in train] == ["r1", "r2"]
    with pytest.raises(ValueError, match="unknown"):
        split_by_run(runs, val_names=["r3", "typo"])
    with pytest.raises(ValueError):
        split_by_run(runs, val_names=["r1", "r2", "r3"])


def test_splits_keep_runs_whole(data):
    runs = runs_of(data)
    train, val = split_by_run(runs, val_fraction=0.34, seed=1)
    assert len(train) + len(val) == len(runs) and not {r.name for r in train} & {r.name for r in val}
    train, test = split_by_track(runs, ["B"])
    assert {r.track for r in train} == {"A"} and {r.track for r in test} == {"B"}


def test_split_by_track_lists_drops_other_tracks(data):
    raw, labels = data
    make_run(raw, labels, "r4", state="C.TimeTrial", seed=4)       # e.g. a test track
    runs = runs_of(data)
    train, val = split_by_track_lists(runs, ["A"], ["B"])
    assert [r.name for r in train] == ["r1", "r2"] and [r.name for r in val] == ["r3"]
    with pytest.raises(ValueError, match="both"):
        split_by_track_lists(runs, ["A", "B"], ["B"])


def test_class_weights():
    runs = runs_of_classes([0] * 6 + [1] * 3 + [2] * 1)
    assert np.allclose(class_counts(runs), [6, 3, 1, 0, 0])
    assert np.allclose(class_counts(runs, mirror=True), [6, 2, 2, 0, 0])
    w = class_weights(runs)
    assert w[0] < w[1] < w[2] and w[3] == w[4] == 0 and np.isclose(w[:3].mean(), 1)


def test_downsample_averages_blocks():
    frames = np.zeros((1, 4, 4, 3), np.uint8)
    frames[0, :2, :2] = 200
    out = downsample(frames, 2)
    assert out.shape == (1, 2, 2, 3) and out[0, 0, 0, 0] == 200 and out[0, 1, 1, 0] == 0


def test_torch_dataset(data):
    torch = pytest.importorskip("torch")
    from smk.dataset import SMKDataset
    runs = runs_of(data)
    ds = SMKDataset(runs, n_stack=4, mirror_p=0.5)
    assert len(ds) == sum(len(r) for r in runs)
    x, y = ds[0]
    assert x.shape == (12, H, W) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    batch_x, batch_y = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))
    assert batch_x.shape == (8, 12, H, W) and batch_y["turn_class_16"].dtype == torch.int64


def test_cap_runs_per_track():
    def run(name, track, player="bot"):
        return Run(name, player, track, np.zeros((1, 1, 1, 3), np.uint8), np.arange(1), np.ones(1, bool))
    runs = ([run(f"A{i}", "A") for i in range(5)] + [run(f"B{i}", "B") for i in range(2)]
            + [run("Ch0", "C", "rita"), *[run(f"C{i}", "C") for i in range(4)]]
            + [run(f"Dh{i}", "D", "kenza") for i in range(4)] + [run("D0", "D")])
    capped = cap_runs_per_track(runs, 3, seed=0)

    def names(track):
        return [r.name for r in capped if r.track == track]
    assert len(names("A")) == 3 and names("B") == ["B0", "B1"]
    assert "Ch0" in names("C") and len(names("C")) == 3              # human kept, bots fill up to 3
    assert names("D") == ["Dh0", "Dh1", "Dh2", "Dh3"]                 # more humans than the cap: all, no bot
    assert [r.name for r in capped] == [r.name for r in runs if r in capped]          # original order kept
    assert [r.name for r in cap_runs_per_track(runs, 3, seed=0)] == [r.name for r in capped]
    with pytest.raises(ValueError):
        cap_runs_per_track(runs, 0)
