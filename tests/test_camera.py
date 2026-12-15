"""Real camera registration and time alignment (smk/camera.py) on synthetic signals."""
import numpy as np
import pytest

from smk.camera import (EMU_FPS, SCREEN_H, SCREEN_W, Alignment, ScreenWarp, align, apply_homography,
                        check_corners, descriptors, homography, match_frames, normalize, screen_corners,
                        screen_match)

CORNERS = np.array([[110.0, 60.0], [650.0, 80.0], [640.0, 540.0], [100.0, 520.0]])


def test_homography_maps_the_corners_and_back():
    h = homography(screen_corners(), CORNERS)
    assert np.allclose(apply_homography(h, screen_corners()), CORNERS)
    back = homography(CORNERS, screen_corners())
    assert np.allclose(apply_homography(back, CORNERS), screen_corners(), atol=1e-6)


def test_corners_must_be_in_order():
    check_corners(CORNERS)
    with pytest.raises(ValueError):
        check_corners(CORNERS[[1, 0, 2, 3]])         # top-left and top-right swapped
    with pytest.raises(ValueError):
        check_corners(CORNERS[:3])


def test_warp_recovers_a_screen_filmed_at_an_integer_scale():
    rng = np.random.default_rng(0)
    screen = rng.integers(0, 256, (SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
    phone = np.zeros((600, 900, 3), np.uint8)
    phone[50:50 + 2 * SCREEN_H, 70:70 + 2 * SCREEN_W] = screen.repeat(2, 0).repeat(2, 1)
    corners = [[70, 50], [70 + 2 * SCREEN_W, 50], [70 + 2 * SCREEN_W, 50 + 2 * SCREEN_H], [70, 50 + 2 * SCREEN_H]]
    for s in (1, 2):
        assert np.array_equal(ScreenWarp(corners, phone.shape, supersample=s)(phone), screen)


def test_warp_is_black_outside_the_phone_image():
    phone = np.full((100, 100, 3), 255, np.uint8)
    out = ScreenWarp([[-50, 0], [99, 0], [99, 99], [-50, 99]], phone.shape)(phone)
    assert (out[:, :40] == 0).all() and (out[:, -40:] == 255).all()


def emulator_thumbnails(n, seed=0):
    """Thumbnails of a fake run: a fixed background plus content that drifts smoothly over time."""
    rng = np.random.default_rng(seed)
    moving = np.cumsum(rng.normal(0, 1, (n, 896)), axis=0)
    moving -= np.stack([np.convolve(c, np.ones(90) / 90, mode="same") for c in moving.T], axis=1)
    return (100 + 50 * rng.random(896) + 3 * moving).astype(np.float32)


def emulator_clock(n_emu):
    """Emulator frame shown at each phone time: 1.7 % slower than 60 fps, with a 0.3 s freeze at 30 s."""
    def frame(t):
        e = (t - 3.0) * EMU_FPS * 0.983                      # phone started 3 s before the run
        return np.where(t > 30, np.maximum(e - 18, (30 - 3.0) * EMU_FPS * 0.983), e)
    return frame


def test_align_follows_a_slow_emulator_and_a_freeze_through_auto_exposure():
    rng = np.random.default_rng(1)
    emu = emulator_thumbnails(70 * EMU_FPS)
    t = np.cumsum(rng.uniform(0.0160, 0.0174, 70 * 60)) + 7.0       # variable frame rate, t0 != 0
    frame = emulator_clock(len(emu))(t)
    shown = np.clip(np.floor(frame), 0, len(emu) - 1).astype(int)
    gain = np.linspace(0.6, 1.1, len(t))[:, None]                     # auto-exposure drifting
    phone = emu[shown] * gain + 20 + rng.normal(0, 2, (len(t), emu.shape[1]))
    phone[frame < 0] = rng.normal(40, 2, ((frame < 0).sum(), emu.shape[1]))   # before the run
    a = align(t, phone, emu)
    assert a.rate == pytest.approx(0.983, abs=0.01)
    inside = np.isfinite(a.emulator_frame(t)) & (frame > 30)
    err = np.abs(a.emulator_frame(t)[inside] - frame[inside])
    assert np.median(err) < 1.0 and np.percentile(err, 90) < 2.5
    assert a.check["median_abs_offset"] <= 1.0


def test_align_refuses_a_clip_of_something_else():
    emu = emulator_thumbnails(20 * EMU_FPS, seed=0)
    other = emulator_thumbnails(20 * EMU_FPS, seed=5)
    with pytest.raises(ValueError, match="match the run"):
        align(np.arange(len(other)) / EMU_FPS, other, emu)


def test_match_frames_picks_the_nearest_phone_frame_within_tolerance():
    t = np.array([0.0, 1, 2, 3, 5]) / EMU_FPS
    a = Alignment(knot_t=[0.0, 1.0], knot_frame=[10.0, 70.0])
    j, err = match_frames(np.array([10, 11, 13, 14, 15, 9, 200]), t, a, tolerance=0.6)
    assert j.tolist() == [0, 1, 3, -1, 4, -1, -1]          # 9 and 200 are outside the matched part
    assert err[:3].tolist() == [0, 0, 0]


def test_descriptors_and_normalize_ignore_exposure():
    rng = np.random.default_rng(0)
    screens = rng.integers(0, 200, (3, SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
    d = descriptors(screens)
    assert d.shape == (3, 28 * 32) and descriptors(screens[0]).shape == (1, 28 * 32)
    brighter = d * 1.3 + 10
    assert np.allclose(normalize(d) @ normalize(brighter).T, normalize(d) @ normalize(d).T, atol=1e-4)


def test_screen_match_accepts_the_game_through_exposure_and_rejects_something_else():
    rng = np.random.default_rng(0)
    game = rng.integers(0, 256, (SCREEN_H, SCREEN_W, 3), dtype=np.uint8).repeat(8, 0)[:SCREEN_H]
    filmed = np.clip(game * 0.6 + 30 + rng.normal(0, 10, game.shape), 0, 255).astype(np.uint8)
    other = rng.integers(0, 256, game.shape, dtype=np.uint8).repeat(8, 1)[:, :SCREEN_W]
    assert screen_match(game, filmed) > 0.9
    assert abs(screen_match(game, other)) < 0.3
    assert screen_match(game, np.zeros_like(game)) == 0.0
