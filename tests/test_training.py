"""Model and training tests on small synthetic runs (no ROM or recordings needed)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smk.dataset import IGNORE, Run, class_weights  # noqa: E402
from smk.models import (HEADS, MAIN_HEAD, ConstantBaseline, Head, PretrainedEncoder, RecurrentCNN,  # noqa: E402
                        SmallCNN, build_model, count_parameters)
from smk.training import (MAX_POS_WEIGHT, TrainConfig, binary_metrics, class_metrics, evaluate,  # noqa: E402
                          fit, load_split, make_balancing, masked_loss, positive_weight, seed_everything,
                          guidance_uses_side, side_accuracy, total_loss, track_balanced_sampler)

H, W = 16, 32


def make_runs(n_runs=3, n=64, seed=0):
    """Runs whose turn class is readable from the image (frame brightness = class)."""
    rng = np.random.default_rng(seed)
    runs = []
    for k in range(n_runs):
        cls = rng.integers(0, 5, n)
        frames = np.repeat((cls * 50)[:, None, None, None], H * W * 3, axis=1).reshape(n, H, W, 3)
        frames = frames.astype(np.uint8)
        targets = {}
        for d in (8, 16, 32):
            targets[f"turn_class_{d}"] = cls.astype(np.int64)
            targets[f"turn_ahead_{d}"] = (cls - 2).astype(np.float32) * 0.3
        targets["turn_warning"] = (cls > 0).astype(np.float32)
        targets["wrong_way"] = np.zeros(n, np.float32)
        targets["road_margin"] = np.ones(n, np.float32)
        targets["steer_to_line_8"] = (cls - 2).astype(np.float32) * 0.2
        targets["act_steer"] = np.where(cls == 1, 0, np.where(cls == 2, 2, 1)).astype(np.int64)
        runs.append(Run(f"run{k}", "p", "A", frames, np.arange(n), np.ones(n, bool), targets))
    return runs


# ---------------------------------------------------------------- metrics

def test_class_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 0])
    m = class_metrics(y_true, y_pred, n_classes=3)
    assert m["confusion"] == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3)    # F1 per class: 2/3, 0.8, 0


def test_class_metrics_reports_every_class_but_averages_present_ones():
    m = class_metrics(np.array([0, 0, 1]), np.array([0, 0, 2]), n_classes=5)
    assert len(m["f1"]) == len(m["support"]) == 5 and np.array(m["confusion"]).shape == (5, 5)
    assert m["macro_f1"] == pytest.approx((1.0 + 0.0) / 2)            # classes 0 and 1 only


def test_macro_f1_penalises_majority_predictor():
    y_true = np.array([0] * 8 + [1, 2])
    m = class_metrics(y_true, np.zeros_like(y_true), n_classes=3)
    assert m["accuracy"] == pytest.approx(0.8) and m["macro_f1"] < 0.35


def test_binary_metrics():
    m = binary_metrics(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(0.5)


# ---------------------------------------------------------------- losses

def test_masked_loss_skips_ignored_and_nan():
    head = Head("c", "class", 3)
    logits = torch.randn(4, 3)
    assert masked_loss(head, logits, torch.full((4,), IGNORE)) is None
    target = torch.tensor([0, IGNORE, 2, IGNORE])
    expected = torch.nn.functional.cross_entropy(logits[[0, 2]], target[[0, 2]])
    assert torch.allclose(masked_loss(head, logits, target), expected)

    reg = Head("r", "regression")
    pred, t = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, float("nan"), 5.0])
    assert torch.allclose(masked_loss(reg, pred, t),
                          torch.nn.functional.smooth_l1_loss(pred[[0, 2]], t[[0, 2]]))


def test_binary_loss_uses_pos_weight():
    head = Head("b", "binary")
    logits, target = torch.tensor([0.3, -1.0, 2.0]), torch.tensor([1.0, 0.0, float("nan")])
    pos_weight = torch.tensor(4.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[:2], target[:2],
                                                                    pos_weight=pos_weight)
    assert torch.allclose(masked_loss(head, logits, target, pos_weight), expected)


def test_positive_weight_and_balancing():
    runs = make_runs()
    for r in runs:
        r.targets["wrong_way"][:] = 0.0
        r.targets["wrong_way"][:4] = 1.0                       # 4 positives out of 64 per run
    assert positive_weight(runs, "wrong_way") == pytest.approx(15.0)
    runs[0].targets["wrong_way"][:] = 0.0
    runs[1].targets["wrong_way"][:] = 0.0
    runs[2].targets["wrong_way"][:] = 0.0
    runs[2].targets["wrong_way"][0] = 1.0                       # 1 / 192: capped
    assert positive_weight(runs, "wrong_way") == MAX_POS_WEIGHT
    balancing = make_balancing(runs, device="cpu")
    assert set(balancing) == {h.name for h in HEADS if h.balanced}
    assert balancing[MAIN_HEAD].shape == (5,) and balancing["wrong_way"].ndim == 0


def test_balancing_follows_track_balanced_sampling():
    """3 runs of class 0 / no wrong way on track A, 1 run of class 1 / all wrong way on track B:
    with the tracks balanced, both classes (and both wrong-way values) weigh the same."""
    runs = make_runs(n_runs=4)
    runs[3].track = "B"
    for r in runs:
        r.targets[MAIN_HEAD][:] = int(r.track == "B")
        r.targets["wrong_way"][:] = float(r.track == "B")
    assert positive_weight(runs, "wrong_way") == pytest.approx(3.0)               # 192 negatives / 64
    assert positive_weight(runs, "wrong_way", balance_tracks=True) == pytest.approx(1.0)
    assert class_weights(runs, MAIN_HEAD)[1] == pytest.approx(3 * class_weights(runs, MAIN_HEAD)[0])
    balanced = class_weights(runs, MAIN_HEAD, balance_tracks=True)
    assert balanced[0] == pytest.approx(balanced[1])
    assert make_balancing(runs, device="cpu", balance_tracks=True)["wrong_way"] == pytest.approx(1.0)


def test_total_loss_weights_heads():
    heads = (Head("a", "regression", weight=1.0), Head("b", "regression", weight=0.5))
    out = {"a": torch.tensor([1.0]), "b": torch.tensor([1.0])}
    tgt = {"a": torch.tensor([0.0]), "b": torch.tensor([float("nan")])}
    total, parts = total_loss(out, tgt, heads)
    assert set(parts) == {"a"} and float(total) == pytest.approx(0.5)   # smooth L1(1) = 0.5


# ---------------------------------------------------------------- models

@pytest.mark.parametrize("n_stack", [1, 4])
def test_small_cnn_output_shapes(n_stack):
    model = SmallCNN(n_stack=n_stack)
    out = model(torch.zeros(2, 3 * n_stack, 56, 128))
    for h in HEADS:
        assert out[h.name].shape == ((2, h.n_classes) if h.kind == "class" else (2,))


def assert_head_shapes(out, batch):
    for h in HEADS:
        assert out[h.name].shape == ((batch, h.n_classes) if h.kind == "class" else (batch,))


def test_recurrent_cnn_output_shapes_and_order():
    model = RecurrentCNN(n_stack=3, width=8, hidden=16).eval()
    x = torch.rand(2, 9, 56, 128)
    assert_head_shapes(model(x), 2)
    reversed_frames = x.reshape(2, 3, 3, 56, 128).flip(1).reshape(2, 9, 56, 128)
    assert not torch.allclose(model(x)[MAIN_HEAD], model(reversed_frames)[MAIN_HEAD])   # order matters


@pytest.mark.parametrize("encoder", ["resnet18", "mobilenet_v3_small"])
def test_pretrained_encoder_is_frozen(encoder):
    pytest.importorskip("torchvision")
    model = PretrainedEncoder(encoder, n_stack=2, hidden=16, pretrained=False)
    assert_head_shapes(model(torch.rand(2, 6, 56, 128)), 2)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    trained = (model.reduce, model.mlp, model.head)
    assert count_parameters(model) == sum(p.numel() for m in trained for p in m.parameters())
    model.train()
    assert model.mlp.training and not model.encoder.training     # BatchNorm statistics stay fixed


def test_pretrained_encoder_keeps_batchnorm_statistics_from_construction():
    """A forward pass before any train() / eval() call must not update the frozen statistics."""
    pytest.importorskip("torchvision")
    model = PretrainedEncoder("resnet18", hidden=16, pretrained=False)
    norms = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    before = [m.running_mean.clone() for m in norms]
    model(torch.rand(2, 3, 56, 128))
    assert all(torch.equal(m.running_mean, b) for m, b in zip(norms, before))


def test_pretrained_encoder_sees_where_things_are():
    """Global pooling would make a left-right flip invisible to the heads; the spatial grid does not."""
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    model = PretrainedEncoder("resnet18", hidden=16, pretrained=False).eval()
    x = torch.zeros(1, 3, 56, 128)
    x[..., :32] = 1.0                                             # bright block on the left
    assert not torch.allclose(model(x)[MAIN_HEAD], model(x.flip(-1))[MAIN_HEAD])


@pytest.mark.parametrize("name,n_stack", [("cnn", 4), ("gru", 3), ("pretrained", 1)])
def test_build_model(name, n_stack):
    if name == "pretrained":
        pytest.importorskip("torchvision")
    cfg = TrainConfig(model=name, n_stack=n_stack, width=8, hidden=16)
    model = build_model(cfg, pretrained=False)
    assert_head_shapes(model(torch.rand(1, 3 * n_stack, 56, 128)), 1)
    with pytest.raises(ValueError, match="training runs"):
        build_model(TrainConfig(model="constant"))


def test_constant_baseline_predicts_majority():
    runs = make_runs()
    model = ConstantBaseline(runs)
    out = model(torch.zeros(3, 3, H, W))
    majority = np.bincount(np.concatenate([r.targets[MAIN_HEAD] for r in runs])).argmax()
    assert (out[MAIN_HEAD].argmax(-1) == int(majority)).all()
    assert not any(p.requires_grad for p in model.parameters())


# ---------------------------------------------------------------- training

def test_small_cnn_learns_a_readable_label():
    seed_everything(0)
    runs = make_runs(n_runs=1, n=64)
    from smk.dataset import SMKDataset
    loader = torch.utils.data.DataLoader(SMKDataset(runs), batch_size=64)
    model = SmallCNN(width=8, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(60):
        for x, y in loader:
            loss, _ = total_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    metrics = evaluate(model, loader, torch.device("cpu"))
    assert metrics[MAIN_HEAD]["accuracy"] > 0.9
    assert {"mae", "mae_deg", "side_acc", "side_acc_guided"} <= set(metrics["steer_to_line_8"])


def test_fit_writes_outputs(tmp_path):
    runs = make_runs()
    cfg = TrainConfig(epochs=2, batch_size=16, width=8, device="cpu", val_runs=["run2"])
    val = fit(SmallCNN(width=8), runs[:2], runs[2:], cfg, tmp_path / "out", tmp_path / "ckpt")
    assert {"macro_f1", "confusion"} <= set(val[MAIN_HEAD])
    assert (tmp_path / "ckpt" / "best.pt").exists()
    lines = (tmp_path / "out" / "metrics.jsonl").read_text().splitlines()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert len(lines) == 2 and summary["val_runs"] == ["run2"]


def test_fit_gru_with_camera_augmentation(tmp_path):
    pytest.importorskip("torchvision")
    runs = make_runs()
    cfg = TrainConfig(model="gru", n_stack=2, epochs=1, batch_size=16, width=8, hidden=16, camera_p=1.0,
                      device="cpu")
    val = fit(build_model(cfg), runs[:2], runs[2:], cfg, tmp_path / "out", tmp_path / "ckpt")
    assert 0.0 <= val[MAIN_HEAD]["macro_f1"] <= 1.0
    saved = json.loads((tmp_path / "out" / "config.json").read_text())
    assert saved["model"] == "gru" and saved["camera_p"] == 1.0


def test_fit_constant_baseline(tmp_path):
    runs = make_runs()
    cfg = TrainConfig(model="constant", device="cpu")
    val = fit(ConstantBaseline(runs[:2]), runs[:2], runs[2:], cfg, tmp_path / "out", tmp_path / "ckpt")
    assert 0.0 <= val[MAIN_HEAD]["macro_f1"] <= 1.0


def test_code_version_outside_git(tmp_path):
    from smk.training import code_version
    assert code_version(tmp_path) == {"commit": None, "dirty": None}


# ---------------------------------------------------------------- splits

@pytest.fixture
def three_tracks(monkeypatch):
    """Runs on train tracks A, B, val track C and test track T, without files on disk."""
    import smk.training as training
    runs = [Run(f"run_{t}{i}", "p", t, np.zeros((4, 1, 1, 3), np.uint8), np.arange(4), np.ones(4, bool))
            for t in "ABCT" for i in range(1 + 2 * (t == "A"))]                 # 3 runs on A, 1 elsewhere
    for name, player, track in (("bot_A", "bot", "A"), ("bot_C", "bot", "C"), ("q_C", "q", "C")):
        runs.append(Run(name, player, track, np.zeros((4, 1, 1, 3), np.uint8), np.arange(4), np.ones(4, bool)))
    parts = {"train": ["A", "B"], "val": ["C"], "test": ["T"]}
    files = [SimpleNamespace(run=r, player=r.player, track=r.track) for r in runs]
    monkeypatch.setattr(training.splits, "tracks", lambda part: list(parts[part]))
    monkeypatch.setattr(training, "find_runs", lambda tracks=None, players=None: [
        f for f in files if (not tracks or f.track in tracks) and (not players or f.player in players)])
    monkeypatch.setattr(training, "load_runs", lambda found: [f.run for f in found])


def tracks_of(runs):
    return sorted({r.track for r in runs})


def test_load_split_uses_the_frozen_tracks(three_tracks):
    train, val = load_split(TrainConfig())
    assert tracks_of(train) == ["A", "B"] and tracks_of(val) == ["C"]


def test_load_split_holds_out_one_track(three_tracks):
    train, val = load_split(TrainConfig(holdout_track="A"))
    assert tracks_of(train) == ["B", "C"] and tracks_of(val) == ["A"]          # the val track trains here
    with pytest.raises(ValueError, match="test tracks"):
        load_split(TrainConfig(holdout_track="T"))
    with pytest.raises(ValueError, match="split"):
        load_split(TrainConfig(holdout_track="A", split="runs"))


def test_load_split_caps_training_runs_only(three_tracks):
    assert len(load_split(TrainConfig(players=["p"]))[0]) == 4                # A has 3 runs, B 1
    train, val = load_split(TrainConfig(max_runs_per_track=1))               # human runs are never capped
    assert len(train) == 4 and tracks_of(train) == ["A", "B"] and tracks_of(val) == ["C"]
    train, val = load_split(TrainConfig(max_runs_per_track=1, holdout_track="B"))
    assert tracks_of(train) == ["A", "C"] and tracks_of(val) == ["B"]


def test_track_balanced_sampler_equalises_tracks():
    from smk.dataset import SMKDataset
    big, small = (Run(name, "p", track, np.zeros((n, 2, 2, 3), np.uint8), np.arange(n), np.ones(n, bool),
                      {"turn_class_16": np.zeros(n, np.int64)}) for name, track, n in (("a", "A", 90), ("b", "B", 10)))
    dataset = SMKDataset([big, small])
    torch.manual_seed(0)
    drawn = list(track_balanced_sampler(dataset))
    share_b = np.mean([dataset.runs[dataset.index[i, 0]].track == "B" for i in drawn])
    assert len(drawn) == 100 and 0.35 < share_b < 0.65                       # 10 % of the frames, ~50 % of draws


def test_fit_with_track_balancing(tmp_path):
    runs = make_runs()
    runs[1].track = "B"
    cfg = TrainConfig(epochs=1, batch_size=16, width=8, device="cpu", balance_tracks=True)
    val = fit(SmallCNN(width=8), runs[:2], runs[2:], cfg, tmp_path / "out", tmp_path / "ckpt")
    assert 0.0 <= val[MAIN_HEAD]["macro_f1"] <= 1.0


def test_load_split_trains_on_a_subset_of_the_train_tracks(three_tracks):
    train, val = load_split(TrainConfig(train_tracks=["B"]))
    assert tracks_of(train) == ["B"] and tracks_of(val) == ["C"]               # validation unchanged
    with pytest.raises(ValueError, match="not train tracks"):
        load_split(TrainConfig(train_tracks=["C"]))                            # the val track
    with pytest.raises(ValueError, match="combined"):
        load_split(TrainConfig(train_tracks=["B"], holdout_track="A"))


def test_train_tracks_are_listed_once_and_each_keeps_a_training_run(three_tracks):
    with pytest.raises(ValueError, match="more than once"):
        load_split(TrainConfig(train_tracks=["A", "A"]))                       # would be labelled -t2
    with pytest.raises(ValueError, match=r"no training runs on \['B'\]"):
        load_split(TrainConfig(train_tracks=["A", "B"], players=["bot"]))      # the bot has no run on B
    train, _ = load_split(TrainConfig(train_tracks=["A"], players=["bot"]))
    assert tracks_of(train) == ["A"]
    with pytest.raises(ValueError, match=r"no training runs on \['B'\]"):
        load_split(TrainConfig(train_tracks=["A", "B"], split="runs", val_runs=["run_B0"]))  # B's only run validates


def test_players_select_the_training_runs_only(three_tracks):
    train, val = load_split(TrainConfig())
    assert "bot" in {r.player for r in train} and {r.player for r in val} == {"p", "q"}   # never the bot
    train_p, val_p = load_split(TrainConfig(players=["p"]))
    assert {r.player for r in train_p} == {"p"}
    assert [r.name for r in val_p] == [r.name for r in val]                 # same validation runs
    _, val_holdout = load_split(TrainConfig(holdout_track="A", players=["p", "bot"]))
    assert {r.player for r in val_holdout} == {"p"}


def test_load_checkpoint_rebuilds_the_saved_heads(tmp_path):
    """A checkpoint loads with the heads it was trained with, whatever HEADS holds today: from its
    stored layout, or from its weights for checkpoints saved before the layout was stored."""
    from smk.training import load_checkpoint
    runs = make_runs()
    heads = tuple(h for h in HEADS if h.name != "road_margin")              # e.g. trained before a head existed
    cfg = TrainConfig(epochs=1, batch_size=16, width=8, device="cpu")
    fit(SmallCNN(width=8, heads=heads), runs[:2], runs[2:], cfg, tmp_path / "out", tmp_path / "ckpt", heads=heads)
    model, loaded_cfg, loaded = load_checkpoint(tmp_path / "ckpt" / "best.pt")
    assert [h.name for h in loaded] == [h.name for h in heads] and not model.training and loaded_cfg.width == 8
    old = torch.load(tmp_path / "ckpt" / "best.pt", weights_only=True)
    del old["heads"]                                                       # format saved before Dec 8
    torch.save(old, tmp_path / "old.pt")
    assert [h.name for h in load_checkpoint(tmp_path / "old.pt")[2]] == [h.name for h in heads]


def test_side_accuracy_ignores_bearings_inside_the_deadband():
    true = np.deg2rad([-30.0, -10.0, 2.0, 20.0, 40.0])
    pred = np.deg2rad([-25.0, 5.0, -3.0, 10.0, -1.0])
    assert side_accuracy(pred, true) == pytest.approx(2 / 4)                 # the 2 deg frame is not counted
    assert np.isnan(side_accuracy(pred[:1], np.zeros(1)))


def test_guided_side_frames_match_the_guidance_rules():
    # NUDGE: > 25 deg off the line; BACK: off road (no "near the edge" rule, see smk.guidance)
    bearing = np.deg2rad([2.0, 30.0, -10.0, 10.0, np.nan, np.nan])
    road_margin = np.array([3.0, 3.0, 0.5, -1.0, 0.2, -0.5])
    assert list(guidance_uses_side(bearing, road_margin)) == [False, True, False, True, False, True]
