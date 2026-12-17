"""Live camera frames for the copilot: an iPhone as a webcam (Continuity Camera) or any camera.

    from smk.webcam import CameraStream, list_cameras
    print(list_cameras())                                   # e.g. ['FaceTime HD Camera', 'rihab Camera', ...]
    with CameraStream("rihab Camera") as cam:               # name or index, as list_cameras() gives it
        frame, age = cam.read()                             # newest (720, 1280, 3) uint8 frame, its age in s

ffmpeg reads the camera (macOS AVFoundation) in a background thread that keeps only the newest
frame, so the copilot never works on a backlog: a frame is at most one camera period old when
read, plus the camera's own latency. A video file can stand in for the camera (played at its
real speed), to test the live loop on a recorded clip without a camera.

macOS asks once for camera access for the app that runs this (Terminal, iTerm, VS Code...); if it
was refused, ffmpeg gets no frame and ``read`` times out: allow it in System Settings → Privacy &
Security → Camera. The iPhone must be near the Mac, on the same Apple ID, locked, in landscape and
still (a stand or a tripod).
"""
from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from time import perf_counter

import numpy as np

DEFAULT_SIZE = (1280, 720)          # supported by the iPhone (Continuity Camera) and the Mac cameras
DEFAULT_FPS = 30


def list_cameras() -> list[str]:
    """Names of the AVFoundation video devices (screens included), in ffmpeg's index order."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    video = out.split("video devices:")[-1].split("audio devices:")[0]
    return re.findall(r"\[\d+\] (.+)", video)


def camera_command(source: str, size=DEFAULT_SIZE, fps: int = DEFAULT_FPS) -> list[str]:
    """ffmpeg command writing rgb24 frames of ``size`` to stdout: a camera name / index, or a file."""
    w, h = size
    if Path(source).is_file():
        src = ["-re", "-i", source]                    # a recorded clip, played in real time
    else:
        src = ["-f", "avfoundation", "-pixel_format", "uyvy422", "-framerate", str(fps),
               "-video_size", f"{w}x{h}", "-i", f"{source}:none"]
    return ["ffmpeg", "-hide_banner", "-v", "error", *src, "-map", "0:v:0", "-vf", f"scale={w}:{h}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]


class CameraStream:
    """Newest frame of a live camera (or a clip), read in a background thread."""

    def __init__(self, source: str, size=DEFAULT_SIZE, fps: int = DEFAULT_FPS):
        self.size = tuple(size)
        self.command = camera_command(str(source), size, fps)
        self.proc = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._time = 0.0
        self.frames = 0                               # frames received
        self._changed = perf_counter()                # when the picture last changed (a frozen feed repeats it)
        self._new = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        w, h = self.size
        n = w * h * 3
        while True:
            buf = self.proc.stdout.read(n)
            if len(buf) < n:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            now = perf_counter()
            same = self._frame is not None and np.array_equal(frame[::8, ::8], self._frame[::8, ::8])
            with self._lock:
                self._frame, self._time = frame, now
                self.frames += 1
                if not same:
                    self._changed = now
            self._new.set()
        self._new.set()                               # wake a waiting read() at the end of the stream

    def read(self, timeout: float = 10.0) -> tuple[np.ndarray, float]:
        """Newest frame and its age (s). Waits for the first frame; raises if none comes or the
        stream ended."""
        if self._frame is None and not self._new.wait(timeout):
            raise TimeoutError(f"no frame from the camera after {timeout:.0f} s (camera access refused in "
                               "System Settings > Privacy & Security > Camera? iPhone not nearby or unlocked?)")
        with self._lock:
            frame, t = self._frame, self._time
        if frame is None or not self._thread.is_alive() and perf_counter() - t > 1.0:
            raise RuntimeError("the camera stream ended: " + self.error())
        return frame, perf_counter() - t

    @property
    def frozen_for(self) -> float:
        """Seconds the camera has been sending the very same picture. A live camera never does (sensor
        noise); an iPhone feed that stalls repeats its last image (seen at 1920x1080, Dec 15)."""
        return perf_counter() - self._changed if self.frames > 1 else 0.0

    def error(self) -> str:
        if self.proc.poll() is None:
            return ""
        return self.proc.stderr.read().decode(errors="replace").strip()[-500:]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> CameraStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
