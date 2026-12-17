import numpy as np
import pygame
import pytest

from smk import camera_ui
from smk.camera_ui import CameraSetup, SetupCancelled


class StillCamera:
    """A camera whose picture is the game, pasted at a known place in a grey image."""

    def __init__(self, obs, box=(200, 100, 512, 448)):
        self.frame = np.full((720, 1280, 3), 90, np.uint8)
        x, y, w, h = box
        big = obs.repeat(2, axis=0).repeat(2, axis=1)
        self.frame[y:y + h, x:x + w] = big
        self.corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
        self.frames = 0
        self.frozen_for = 0.0

    def read(self, timeout=10.0):
        self.frames += 1
        return self.frame.copy(), 0.0


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    yield pygame.display.set_mode((768, 672))
    pygame.quit()


def game():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (224, 256, 3)).repeat(1, axis=0).astype(np.uint8)


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=tuple(int(v) for v in pos), button=1)


def tick(ui, n=1):
    for _ in range(n):
        ui.update()
        ui.draw()


def snap(ui):
    for _ in range(50):
        tick(ui)
        if ui.step != "snap":
            return
    raise AssertionError("the photo never settled")


def test_full_flow_with_retake_undo_and_wrong_order(screen):
    obs = game()
    cam = StillCamera(obs)
    ui = CameraSetup(screen, obs, cam, settle=(0.0, 1.0, 0.0))
    tick(ui)
    assert ui.step == "hello"
    ui.handle(key(pygame.K_RETURN))
    snap(ui)
    assert ui.step == "review"
    ui.handle(key(pygame.K_r))                       # retake
    assert ui.step == "snap" and ui.still is None
    snap(ui)
    ui.handle(key(pygame.K_RETURN))
    assert ui.step == "corners"
    tick(ui)

    scale, rect = ui._still_rect()

    def to_window(p):
        return rect.x + p[0] * scale, rect.y + p[1] * scale

    ui.handle(click(to_window(cam.corners[0])))
    ui.handle(click(to_window(cam.corners[3])))       # a wrong one: undo it
    ui.handle(key(pygame.K_BACKSPACE))
    assert len(ui.points) == 1
    ui.handle(click(to_window(cam.corners[2])))       # wrong order: start again
    ui.handle(click(to_window(cam.corners[1])))
    ui.handle(click(to_window(cam.corners[3])))
    assert ui.step == "corners" and ui.points == [] and "Oops" in ui.note
    for c in cam.corners:
        ui.handle(click(to_window(c)))
    assert ui.step == "check"
    tick(ui, 3)
    assert ui.score > camera_ui.MATCH_OK
    ui.handle(key(pygame.K_RETURN))
    assert ui.step == "done"
    np.testing.assert_allclose(ui.result.corners, cam.corners, atol=1.5 / scale)
    assert ui.result.corners_arg.startswith("--camera-corners ")


def test_known_corners_go_straight_to_the_check_and_esc_cancels(screen):
    obs = game()
    cam = StillCamera(obs)
    ui = CameraSetup(screen, obs, cam, corners=cam.corners)
    assert ui.step == "check"
    tick(ui)
    ui.handle(key(pygame.K_c))                        # no photo yet: fixing the corners retakes it
    assert ui.step == "snap"
    with pytest.raises(SetupCancelled):
        ui.handle(key(pygame.K_ESCAPE))
