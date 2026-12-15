"""smk/webcam.py: the camera command, and the stream on a generated clip standing in for a camera."""
import shutil
import subprocess

import numpy as np
import pytest

from smk.webcam import CameraStream, camera_command


def test_camera_command_for_a_camera_and_for_a_file(tmp_path):
    cmd = camera_command("rihab Camera", (1280, 720), 30)
    assert cmd[cmd.index("-f") + 1] == "avfoundation" and "rihab Camera:none" in cmd
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    cmd = camera_command(str(clip), (640, 480))
    assert "-re" in cmd and str(clip) in cmd and "avfoundation" not in cmd
    assert cmd[cmd.index("-vf") + 1] == "scale=640:480"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_stream_returns_the_newest_frame_and_reports_the_end(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=1",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    with CameraStream(str(clip), (160, 120)) as cam:
        frame, age = cam.read(timeout=10)
        assert frame.shape == (120, 160, 3) and frame.dtype == np.uint8 and 0 <= age < 1
        cam._thread.join(timeout=10)                     # the 1 s clip ends
        assert cam.frames >= 25
        with pytest.raises(RuntimeError, match="ended"):
            for _ in range(30):                          # the last frame grows older than 1 s
                cam.read()
                __import__("time").sleep(0.1)
