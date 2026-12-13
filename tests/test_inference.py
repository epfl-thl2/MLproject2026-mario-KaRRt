"""Export and live-inference tests (random weights, no recordings needed)."""
from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smk.dataset import HUD_ROWS  # noqa: E402
from smk.guidance import Perception  # noqa: E402
from smk.inference import (  # noqa: E402
    MOVING_DIFF, STEER_SCALE, WRONG_WAY_THRESHOLD, Predictor, calibrate_wrong_way, export, preprocess)
from smk.models import HEADS, Head, build_model, head_layout  # noqa: E402
from smk.training import TrainConfig  # noqa: E402


def screen(value=200, seed=None):
    if seed is None:
        return np.full((224, 256, 3), value, np.uint8)
    return np.random.default_rng(seed).integers(0, 256, (224, 256, 3), dtype=np.uint8)


STEER = Head("steer_to_line_8", "regression")
WITHOUT_STEER = tuple(h for h in HEADS if h.name != STEER.name)


def save_checkpoint(tmp_path, heads=HEADS, with_layout=True, **cfg_kwargs):
    """A training checkpoint; ``with_layout=False`` writes the format saved before Dec 8 (no head layout)."""
    torch.manual_seed(0)
    cfg = TrainConfig(width=8, hidden=16, **cfg_kwargs)
    model = build_model(cfg, pretrained=False, heads=heads).eval()
    path = tmp_path / "best.pt"
    ckpt = {"model": model.state_dict(), "config": asdict(cfg), "epoch": 3}
    torch.save(ckpt | ({"heads": head_layout(heads)} if with_layout else {}), path)
    return path, model


def test_preprocess_matches_training_input():
    x = preprocess(screen())
    assert x.shape == (56, 128, 3) and x.dtype == np.uint8
    assert (x[:HUD_ROWS // 2] == 0).all() and (x[HUD_ROWS // 2:] == 200).all()
    assert np.array_equal(preprocess(screen()[:112]), x)              # already cropped top half
    with pytest.raises(ValueError):
        preprocess(np.zeros((100, 256, 3), np.uint8))


@pytest.mark.parametrize("model,n_stack", [("cnn", 4), ("gru", 2)])
def test_exported_predictor_matches_the_model(tmp_path, model, n_stack):
    ckpt, net = save_checkpoint(tmp_path, model=model, n_stack=n_stack)
    path = export(ckpt, tmp_path / "model.pt", {"turn_class_16": {"macro_f1": 0.5}})
    predictor = Predictor(path)
    frames = [screen(seed=i) for i in range(3)]
    for f in frames:
        out = predictor.predict(f)
    # expected: the last n_stack frames (the first one repeated at the start), oldest first
    history = ([frames[0]] * n_stack + frames)[-n_stack:]
    x = torch.from_numpy(np.stack([preprocess(f) for f in history])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        expected = net(x.reshape(1, -1, 56, 128))
    assert np.allclose(out["turn_class_16"], torch.softmax(expected["turn_class_16"][0], -1).numpy(), atol=1e-5)
    assert out["turn_warning"] == pytest.approx(float(torch.sigmoid(expected["turn_warning"][0])), abs=1e-5)
    assert {h.name for h in HEADS} == set(out) and np.isclose(out["act_steer"].sum(), 1)


def test_perception_and_reset(tmp_path):
    ckpt, _ = save_checkpoint(tmp_path, model="cnn", n_stack=2)
    predictor = Predictor(export(ckpt, tmp_path / "model.pt"))
    p = predictor.perception(screen(seed=0), t=1.5, moving=False)
    assert isinstance(p, Perception) and p.t == 1.5 and not p.moving
    assert 0 <= p.turn_class_16 < 5 and 0 <= p.warning_p <= 1 and 0 <= p.wrong_way_p <= 1
    predictor.reset()
    assert len(predictor.frames) == 0


def test_export_rejects_the_constant_baseline_and_plain_checkpoints(tmp_path):
    torch.save({"model": {}, "config": asdict(TrainConfig(model="constant")), "epoch": 0}, tmp_path / "m0.pt")
    with pytest.raises(ValueError, match="constant"):
        export(tmp_path / "m0.pt", tmp_path / "out.pt")
    ckpt, _ = save_checkpoint(tmp_path, model="cnn")
    with pytest.raises(ValueError, match="export"):
        Predictor(ckpt)


def test_exported_heads_come_from_the_checkpoint(tmp_path):
    """Models load whatever HEADS holds today: the heads come from the checkpoint's layout, or from
    its weights for checkpoints saved before the layout was stored. The steering head fills
    steer_angle / steer_side."""
    ckpt, _ = save_checkpoint(tmp_path, heads=(*WITHOUT_STEER, STEER), model="cnn")
    p = Predictor(export(ckpt, tmp_path / "model.pt")).perception(screen(seed=0), t=0.0)
    assert p.steer_angle is not None and p.steer_side == int(np.sign(p.steer_angle))
    ckpt, _ = save_checkpoint(tmp_path, heads=WITHOUT_STEER, with_layout=False, model="cnn")
    p = Predictor(export(ckpt, tmp_path / "model.pt")).perception(screen(seed=0), t=0.0)
    assert p.steer_angle is None and p.steer_side == 0


def test_wrong_way_calibration_moves_the_threshold_to_one_half():
    for thr in (0.5, 0.7, WRONG_WAY_THRESHOLD):
        ps = np.linspace(0, 1, 201)
        q = np.array([calibrate_wrong_way(p, thr) for p in ps])
        assert q[0] == 0 and q[-1] == 1 and np.all(np.diff(q) > 0)            # monotone onto [0, 1]
        assert np.array_equal(q > 0.5, ps > thr)                               # same decisions
    assert calibrate_wrong_way(0.3, 0.5) == 0.3                                # 0.5 = raw
    with pytest.raises(ValueError):
        calibrate_wrong_way(0.3, 1.0)


def test_perception_is_calibrated_and_predict_stays_raw(tmp_path):
    """steer_angle = raw x steer_scale (same side); wrong_way_p remapped; scale 1 / 0.5 = raw."""
    ckpt, _ = save_checkpoint(tmp_path, heads=(*WITHOUT_STEER, STEER), model="cnn")
    path = export(ckpt, tmp_path / "model.pt")
    raw = Predictor(path, steer_scale=1, wrong_way_threshold=0.5)
    out = raw.predict(screen(seed=0))
    raw.reset()
    p_raw = raw.perception(screen(seed=0), t=0.0)
    assert p_raw.steer_angle == pytest.approx(out["steer_to_line_8"])
    assert p_raw.wrong_way_p == pytest.approx(out["wrong_way"])
    p = Predictor(path).perception(screen(seed=0), t=0.0)                       # defaults
    assert p.steer_angle == pytest.approx(STEER_SCALE * p_raw.steer_angle) and p.steer_side == p_raw.steer_side
    assert p.wrong_way_p == pytest.approx(calibrate_wrong_way(out["wrong_way"], WRONG_WAY_THRESHOLD))


def test_predictor_uses_the_pooling_factor_stored_in_the_file(tmp_path):
    ckpt, net = save_checkpoint(tmp_path, model="cnn", n_stack=1)
    predictor = Predictor(export(ckpt, tmp_path / "model.pt", factor=1))
    frame = screen(seed=0)
    out = predictor.predict(frame)
    x = torch.from_numpy(preprocess(frame, factor=1)).permute(2, 0, 1)[None].float() / 255
    assert x.shape[-2:] == (112, 256)
    with torch.no_grad():
        expected = torch.softmax(net(x)["turn_class_16"][0], -1).numpy()
    assert np.allclose(out["turn_class_16"], expected, atol=1e-5)


def test_moving_comes_from_frame_differences(tmp_path):
    ckpt, _ = save_checkpoint(tmp_path, model="cnn", n_stack=2)
    predictor = Predictor(export(ckpt, tmp_path / "model.pt"))
    assert not predictor.perception(screen(100), t=0).moving            # first frame: nothing to compare
    assert not predictor.perception(screen(100), t=0.1).moving          # static screen (countdown)
    small = screen(100)
    small[112:] = 200                                                   # the course map is not model input
    assert not predictor.perception(small, t=0.2).moving
    assert predictor.motion == 0
    assert predictor.perception(screen(100 + 2 * int(MOVING_DIFF) + 2), t=0.3).moving
    assert not predictor.perception(screen(0), t=0.4, moving=False).moving   # the caller can override
    predictor.reset()
    assert predictor.motion is None and not predictor.perception(screen(0), t=0).moving
