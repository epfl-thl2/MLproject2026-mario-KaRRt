"""Synthetic camera degradation tests."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from smk.augment import EFFECTS, camera_degrade  # noqa: E402
from smk.dataset import Run, SMKDataset  # noqa: E402


def stack(n=3, h=56, w=128):
    torch.manual_seed(0)
    frame = torch.rand(1, 3, h, w)
    return frame.repeat(n, 1, 1, 1)


@pytest.mark.parametrize("effect", EFFECTS)
def test_each_effect_keeps_shape_and_range_and_changes_the_image(effect):
    x = stack()
    torch.manual_seed(1)
    y = camera_degrade(x, p_effect=1.0, effects=(effect,))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert not torch.allclose(y, x)


def test_same_degradation_for_every_frame_of_a_stack():
    y = camera_degrade(stack(), p_effect=1.0, effects=("perspective", "blur", "moire", "glare"))
    assert torch.allclose(y[0], y[1]) and torch.allclose(y[1], y[2])


def test_no_effect_is_identity_and_bad_input_raises():
    x = stack()
    assert torch.equal(camera_degrade(x, p_effect=0.0), x)
    with pytest.raises(ValueError):
        camera_degrade(x, effects=("fog",))
    with pytest.raises(ValueError):
        camera_degrade(x[0])


def test_dataset_applies_camera_degradation_to_inputs_only():
    n = 8
    frames = np.full((n, 16, 32, 3), 128, np.uint8)
    targets = {"turn_class_16": np.arange(n) % 5}
    run = Run("r", "p", "A", frames, np.arange(n), np.ones(n, bool), targets)
    clean, degraded = SMKDataset([run], n_stack=2), SMKDataset([run], n_stack=2, camera_p=1.0)
    torch.manual_seed(0)
    x, y = degraded[3]
    assert x.shape == clean[3][0].shape and int(y["turn_class_16"]) == 3
    assert not torch.allclose(x, clean[3][0])
