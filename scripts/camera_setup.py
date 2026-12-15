"""Try the friendly camera setup screen (smk/camera_ui.py) on its own, without racing.

    .venv/bin/python scripts/camera_setup.py --camera "<iPhone name> Camera"   # a real camera
    .venv/bin/python scripts/camera_setup.py --fake                            # no phone needed

--fake films the window itself, tilted on a grey desk, so the whole flow (photo, retake,
corners, live check) can be tried and styled on a laptop alone. At the end the corners are
printed as --camera-corners for scripts/live.py.
"""
import argparse

import numpy as np
import pygame

from smk.camera import apply_homography, homography
from smk.camera_ui import SetupCancelled, setup_camera
from smk.controls import SCALE


class FakeCamera:
    """Pretends to be smk.webcam.CameraStream: films the pygame window in perspective."""

    def __init__(self, screen, size=(1280, 720), seed=0):
        self.screen, self.size = screen, size
        w, h = size
        win_w, win_h = screen.get_size()
        quad = np.array([[0.27, 0.15], [0.76, 0.18], [0.74, 0.88], [0.25, 0.83]]) * [w, h]  # window in the image
        to_window = homography(quad, [[0, 0], [win_w, 0], [win_w, win_h], [0, win_h]])
        gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        src = apply_homography(to_window, np.stack([gx, gy], -1))
        self.inside = (src[..., 0] >= 0) & (src[..., 0] < win_w) & (src[..., 1] >= 0) & (src[..., 1] < win_h)
        self.sx = src[..., 0][self.inside].astype(np.int64)
        self.sy = src[..., 1][self.inside].astype(np.int64)
        desk = 70 + 30 * np.linspace(0, 1, h)[:, None] + 10 * np.linspace(0, 1, w)[None, :]
        self.desk = np.repeat(desk[..., None], 3, axis=2).astype(np.uint8)
        self.rng = np.random.default_rng(seed)
        self.frames = 0
        self.frozen_for = 0.0

    def read(self, timeout=10.0):
        window = pygame.surfarray.array3d(self.screen)               # (win_w, win_h, 3)
        frame = self.desk.copy()
        frame[self.inside] = (window[self.sx, self.sy] * 0.85 + 20).astype(np.uint8)   # a bit washed out
        frame = np.clip(frame.astype(np.int16) + self.rng.integers(-4, 5, frame.shape), 0, 255).astype(np.uint8)
        self.frames += 1
        return frame, 0.0

    def close(self):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", help="camera name or index (scripts/live.py --camera list), or a video file")
    src.add_argument("--fake", action="store_true", help="a pretend camera filming this window")
    p.add_argument("--state", default="MarioCircuit1.TimeTrial", help="game state whose first frame is shown")
    p.add_argument("--camera-size", default="1280x720", metavar="WxH")
    args = p.parse_args()

    from smk.env import make_env
    env = make_env(state=args.state)
    obs, _ = env.reset()
    env.close()

    pygame.display.init()
    screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
    pygame.display.set_caption("SMK copilot | camera setup")
    if args.fake:
        stream = FakeCamera(screen)
    else:
        from smk.webcam import CameraStream
        stream = CameraStream(args.camera, tuple(int(v) for v in args.camera_size.lower().split("x")))
    try:
        result = setup_camera(screen, obs, stream)
        print(f"match {result.score:.2f}")
        print(result.corners_arg)
    except SetupCancelled:
        print("setup cancelled")
    finally:
        stream.close()
        pygame.quit()


if __name__ == "__main__":
    main()
