"""Drive a saved Time Trial with live spoken guidance.

    python scripts/live.py
    python scripts/live.py --checkpoint checkpoints/my-run/model.pt
    python scripts/live.py --checkpoint checkpoints/my-run/model.pt --camera "rihab Camera"

Uses the recorder's driving controls (X to accelerate, arrows to steer, Esc to quit).

--camera: the model reads what a camera filming the screen sees, instead of the emulator frames
(an iPhone as a webcam: Continuity Camera, on a stand, in landscape, facing the monitor).
``--camera list`` lists the cameras. At the start the window shows the game, then a still of the
camera: click the 4 corners of the game screen (top-left, top-right, bottom-right, bottom-left;
Backspace undoes a click; Space shows the game again and takes a new still, if the still came
before the camera showed the game). The still is taken once the camera picture has settled
(SETTLE_*). The corners are printed so ``--camera-corners`` can skip the clicks
next time. A live check follows (Enter starts, R clicks the corners again). Then do not move
the phone or the window. Race events (GO, laps, finish), the kart's speed and "wrong way" (with
the way back to the track, for --coach) still come from the game itself; every turn and steering
cue comes from the camera. The speed says when the kart is stuck (no turn cues then) and when
to say "turn now": about NOW_LEAD s before the turn at any speed, instead of at 32 tiles (several
seconds early when driving slowly). A video file can stand in for the camera (played in real
time). Needs --checkpoint (the turns come from the model).
"""
import argparse
import json
from dataclasses import replace
from datetime import datetime
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import pygame

from smk.camera import MATCH_OK, ScreenWarp, check_corners, screen_match
from smk.anticipate import REACTION, Anticipator
from smk.controls import KEYMAP, SCALE
from smk.dataset import DEFAULT_STRIDE
from smk.env import GAME_MODE_RACE, action, list_states, make_env, physics_map
from smk.guidance import (MIN_GAP, RIGHT, SHARP_RIGHT, STRAIGHT, TONE_SPEC, GuidancePolicy, Message, road_turn,
                          speech_duration)
from smk.oracle import OracleLabeler
from smk.reference import Reference
from smk.steer_tone import (ANTICIPATING, LEVELS as TONE_LEVELS, TICK_DUCK, RoadSound, SteeringTone, hum_samples,
                            tick_samples)
from smk.speech import AUDIO_RATE, COUNTDOWN, FINISH, GO, LAP_CUES, load_speech, speech_command
from smk.track import POS_PER_TILE

FPS = 60
# Camera mode reads the kart's speed from the game (the frames do not give it: their change vs
# speed correlates at 0.05 on the first phone clip). Used to tell moving from stuck, and to fire
# "turn now" about NOW_LEAD s before the turn at any speed, not at a fixed 32 tiles, which is
# ~1.5 s at racing speed but several seconds when a blind player drives slowly.
SPEED_WINDOW = 15            # frames averaged, as the labels' speed (smk.labels.SPEED_SMOOTH)
MOVING_SPEED = 2.0           # tiles/s, as the oracle's ``moving``
NOW_LEAD = 1.3               # s: speech + reaction (smk.guidance: NOW from 32 tiles at full speed)
START_PHASE_OFFSET = 0x3A
COUNTDOWN_PHASE, GO_PHASE = 4, 6
RACE_TIMER_OFFSET = 0x146    # 16 bits, counts frames up to 0 at GO (checked on 4 tracks, Dec 16)
FIRST_LAP = 128
TIME_TRIAL_FINISHED_LAP = FIRST_LAP + len(LAP_CUES) + 1
# White pixels in the native 6 x 11 HUD numerals, packed leftmost pixel first.
TIMER_DIGITS = {rows: str(digit) for digit, rows in enumerate((
    (30, 63, 51, 51, 51, 51, 51, 51, 51, 63, 30),
    (12, 14, 14, 12, 12, 12, 12, 12, 12, 30, 30),
    (30, 63, 51, 48, 56, 28, 14, 7, 35, 63, 63),
    (30, 63, 51, 48, 60, 28, 48, 48, 51, 63, 30),
    (24, 28, 30, 27, 27, 27, 27, 63, 63, 24, 24),
    (63, 63, 3, 3, 31, 63, 48, 48, 51, 63, 30),
    (30, 63, 51, 3, 31, 63, 51, 51, 51, 63, 30),
    (63, 63, 51, 48, 24, 24, 24, 12, 12, 12, 12),
    (30, 63, 51, 51, 63, 30, 51, 51, 51, 63, 30),
    (30, 63, 51, 51, 63, 62, 48, 48, 51, 63, 30),
))}
TIMER_COLUMNS = (177, 185, 201, 209, 225, 233)
TIMER_WEIGHTS = 1 << np.arange(6)


def read_hud_time(obs):
    """Read the native Time Trial HUD as (minutes, seconds, hundredths)."""
    digits = []
    for x in TIMER_COLUMNS:
        white = np.all(obs[8:19, x:x + 6] >= 240, axis=2)
        digit = TIMER_DIGITS.get(tuple(white @ TIMER_WEIGHTS))
        if digit is None:
            return None
        digits.append(digit)
    minutes, seconds, hundredths = (int(digits[i] + digits[i + 1]) for i in (0, 2, 4))
    return (minutes, seconds, hundredths) if seconds < 60 else None


def load_predictor(path):
    """Exported model for live frames; Predictor detects movement from frame differences."""
    import torch
    from smk.inference import Predictor

    torch.set_num_threads(1)
    return Predictor(path)


CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")


class KartSpeed:
    """The kart's speed along the ground (tiles/s) from the game's position, averaged over the
    last SPEED_WINDOW frames like the labels' ``speed``; a respawn jump counts as 0."""

    def __init__(self):
        self.steps = deque(maxlen=SPEED_WINDOW)
        self.xy = None

    def update(self, info) -> float:
        xy = np.array([info["kart_x"], info["kart_y"]], float) / POS_PER_TILE
        if self.xy is not None:
            step = float(np.hypot(*(xy - self.xy)))
            self.steps.append(step if step <= 2 else 0.0)
        self.xy = xy
        return self.speed

    @property
    def speed(self) -> float:
        return float(np.mean(self.steps)) * FPS if self.steps else 0.0


def now_horizon(speed: float) -> int:
    """Horizon (tiles) whose turn class triggers "turn now": 16 tiles when the kart covers no more
    than that in NOW_LEAD s, else 32 (racing speed, as in the evaluated policy). Not 8: on the first
    phone clip the 8-tile head noticed 75 % of turns and put 13 % on the wrong side (16 tiles: 81 %,
    7 %; 32 tiles: 87 %, 6 %), and caught 25 % of sharp lefts (91 % on clean frames)."""
    return 16 if speed * NOW_LEAD <= 16 else 32


def parse_size(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from None
    return w, h


def parse_corners(values):
    try:
        return check_corners([[float(v) for v in c.split(",")] for c in values])
    except ValueError as err:
        raise ValueError(f"--camera-corners: {err}") from err


def pick_corners(screen, frame):
    """Show a camera still in the window; return the 4 clicked corners of the game screen, in
    camera pixels (Backspace undoes a click, Esc or closing the window cancels), or None when Space
    (or Backspace with no click to undo) asks for a new picture."""
    win_w, win_h = screen.get_size()
    h, w = frame.shape[:2]
    scale = min(win_w / w, win_h / h)
    size = (round(w * scale), round(h * scale))
    off = ((win_w - size[0]) // 2, (win_h - size[1]) // 2)
    image = pygame.transform.smoothscale(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), size)
    points, note = [], ""
    while True:
        if len(points) == 4:
            try:
                return check_corners([((x - off[0]) / scale, (y - off[1]) / scale) for x, y in points])
            except ValueError:
                points, note = [], "not in order, start again: "
        pygame.display.set_caption(f"{note}click the {CORNER_NAMES[len(points)]} corner of the game screen "
                                   "(Backspace: undo, Space: new picture, Esc: quit)")
        screen.fill((0, 0, 0))
        screen.blit(image, off)
        for point in points:
            pygame.draw.circle(screen, (255, 40, 40), point, 4)
        if len(points) > 1:
            pygame.draw.lines(screen, (255, 40, 40), False, points, 2)
        pygame.display.flip()
        event = pygame.event.wait()
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            raise ValueError("corner selection cancelled")
        if event.type == pygame.KEYDOWN and (event.key == pygame.K_SPACE
                                             or event.key == pygame.K_BACKSPACE and not points):
            return None                                  # a new picture
        if event.type == pygame.KEYDOWN and event.key == pygame.K_BACKSPACE and points:
            points.pop()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            x, y = event.pos
            if off[0] <= x < off[0] + size[0] and off[1] <= y < off[1] + size[1]:
                points.append((x, y))
                note = ""


SETTLE_MIN, SETTLE_MAX = 1.5, 8.0   # s: the game is shown at least / at most this long before the corner picture
SETTLE_STEADY = 1.0                 # s: ... and until the camera image has not changed for this long
SETTLE_DIFF = 3.0                   # mean |change| (0-255) of a 1/16 grayscale thumbnail that counts as no change
SETTLE_DARK = 12.0                  # mean brightness (0-255) below which the camera is not showing anything yet
                                    # (the iPhone sends black frames while it starts, longer at 1920x1080)
SETTLE_DARK_MAX = 20.0              # s: a camera still black after this long is an error
FROZEN_MAX = 3.0                    # s: a camera repeating the very same picture this long is frozen
FROZEN_HINT = ("the camera keeps sending the very same picture (the iPhone feed is frozen). Try "
               "--camera-size 1280x720, and check the iPhone is unlocked, on its stand, and not showing "
               "'paused' on its screen")


def thumbnail(frame):
    """Grayscale mean of 16 x 16 blocks: camera noise averages out, a change of scene does not."""
    h, w = (np.array(frame.shape[:2]) // 16) * 16
    g = frame[:h, :w].astype(np.float32).mean(axis=2)
    return g.reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3))


def show_game(screen, obs, stream, min_wait=SETTLE_MIN, max_wait=SETTLE_MAX, steady=SETTLE_STEADY):
    """Show the game in the whole window until the camera films it: at least ``min_wait`` s, then
    until the camera image is steady for ``steady`` s (the camera's latency, and its exposure and
    focus adjusting to the game; slower at 1920x1080), at most ``max_wait`` s. A black picture (the
    camera still starting) never counts as steady: waits up to SETTLE_DARK_MAX s for a picture, then
    raises. Returns the newest camera frame, taken after the game was shown."""
    surf = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
    screen.blit(pygame.transform.scale(surf, screen.get_size()), (0, 0))
    pygame.display.set_caption("Showing the game to the camera, waiting for its picture to settle...")
    pygame.display.flip()
    shown = perf_counter()
    previous, steady_since, dark = None, None, True
    while True:
        pygame.event.pump()
        frame, age = stream.read()
        now = perf_counter()
        if getattr(stream, "frozen_for", 0.0) > FROZEN_MAX and now - shown > FROZEN_MAX:
            raise RuntimeError(FROZEN_HINT)
        if now - age > shown:                             # a frame filmed after the game was shown
            small = thumbnail(frame)
            dark = small.mean() < SETTLE_DARK
            if dark:
                steady_since = None
                if now - shown >= SETTLE_DARK_MAX:
                    raise RuntimeError(f"the camera picture is still black after {SETTLE_DARK_MAX:.0f} s: is the "
                                       "phone's camera covered or facing away? With --camera-size 1920x1080, try "
                                       "1280x720")
            elif previous is not None and np.abs(small - previous).mean() < SETTLE_DIFF:
                steady_since = now if steady_since is None else steady_since
            else:
                steady_since = None
            previous = small
        waited = now - shown
        if dark:
            if waited >= 3.0:
                pygame.display.set_caption(f"Waiting for the camera to show a picture... ({waited:.0f} s)")
        elif waited >= max_wait or (waited >= min_wait and steady_since is not None
                                    and now - steady_since >= steady):
            return frame
        sleep(0.1)


def preview_camera(screen, stream, warp, obs):
    """Live check of the registration before the race. The top half of the window keeps showing
    the game (the part the camera must film, the model's input); the bottom half shows what the
    model gets from the camera, live, with a border that turns green when it matches the game
    (smk.camera.screen_match). Returns True on Enter (start), False on R (click the corners
    again); Esc or closing the window cancels."""
    win_w, win_h = screen.get_size()
    half = win_h // 2
    game = pygame.transform.scale(pygame.surfarray.make_surface(obs[:112].swapaxes(0, 1)), (win_w, half))
    score = None
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                raise ValueError("camera check cancelled")
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                print(f"camera check: match {score:.2f} (good above {MATCH_OK})", flush=True)
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                return False
        seen = warp(stream.read()[0])
        now = screen_match(obs, seen)
        score = now if score is None else 0.8 * score + 0.2 * now        # steadier to read
        ok = score >= MATCH_OK
        screen.blit(game, (0, 0))
        view = pygame.surfarray.make_surface(seen[:112].swapaxes(0, 1))
        screen.blit(pygame.transform.scale(view, (win_w, win_h - half)), (0, half))
        pygame.draw.rect(screen, (40, 200, 40) if ok else (230, 40, 40), (0, half, win_w, win_h - half), 4)
        verdict = "looks right" if ok else "does NOT look like the game"
        pygame.display.set_caption(f"Camera check: match {score:.2f}, {verdict} | bottom: what the model sees | "
                                   "Enter: start, R: click the corners again, Esc: quit")
        pygame.display.flip()
        sleep(1 / 30)


def open_camera(args, screen, obs):
    """Start the camera, show the game for a moment so the camera films it, register the game
    screen in the camera image, then check the registration live (unless --no-camera-preview).
    Returns (stream, ScreenWarp)."""
    from smk.webcam import CameraStream

    stream = CameraStream(args.camera, args.camera_size)
    if getattr(args, "camera_wizard", False):
        from smk.camera_ui import setup_camera
        try:
            result = setup_camera(screen, obs, stream,
                                  corners=parse_corners(args.camera_corners) if args.camera_corners else None)
        except BaseException:
            stream.close()
            raise
        print(f"camera corners: {result.corners_arg} (match {result.score:.2f})", flush=True)
        return stream, result.warp
    try:
        frame, _ = stream.read()                         # waits for the camera
        corners = parse_corners(args.camera_corners) if args.camera_corners else None
        while True:
            stills = 0
            while corners is None:                       # Space in the picker: show the game, new picture
                frame = show_game(screen, obs, stream)
                stills += 1
                print(f"camera picture {stills}: {frame.shape[1]}x{frame.shape[0]}, mean brightness "
                      f"{frame.mean():.0f} / 255 (max {frame.max()}), {stream.frames} frames received", flush=True)
                if args.camera_debug:
                    path = args.camera_debug / f"corner_picture_{stills}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pygame.image.save(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), str(path))
                    print(f"camera debug: {path}", flush=True)
                corners = pick_corners(screen, frame)
            print("camera corners: --camera-corners " + " ".join(f"{x:.0f},{y:.0f}" for x, y in corners), flush=True)
            width = np.linalg.norm(corners[1] - corners[0])
            warp = ScreenWarp(corners, frame.shape, supersample=int(np.clip(round(width / 256), 1, 4)))
            print(f"camera: game screen {width:.0f} px wide in a {frame.shape[1]}x{frame.shape[0]} image", flush=True)
            if args.no_camera_preview or preview_camera(screen, stream, warp, obs):
                return stream, warp
            corners = None
    except BaseException:
        stream.close()
        raise


def save_camera_debug(path, steps, note=""):
    """Save what the model saw: one row per recent model step, the emulator frame on the left and
    the registered camera frame on the right (top halves, the model's input)."""
    rows = [np.concatenate([emu[:112], np.full((112, 4, 3), 255, np.uint8), cam[:112]], axis=1)
            for emu, cam in steps]
    image = np.concatenate(rows, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(pygame.surfarray.make_surface(image.swapaxes(0, 1)), str(path))
    print(f"camera debug: {path} {note}", flush=True)


class SessionLog:
    """--camera-debug: every model step of the race (game and camera frames, top halves; what the
    model perceived; the game's true labels from the RAM oracle) and every message, saved as
    session.npz for scripts/analyze_live.py."""
    PERCEPTION = ("turn_class_8", "turn_class_16", "turn_class_32", "warning_p", "wrong_way_p",
                  "road_margin", "steer_angle", "moving")
    TRUTH = ("turn_class_8", "turn_class_16", "turn_class_32", "wrong_way", "heading_error", "steer_to_line_8",
             "steer_needed_8", "lateral_offset",
             "road_margin", "speed", "next_turn_dist", "next_turn_dir", "next_turn_angle", "in_turn", "time_to_turn",
             "turn_warning", "s")

    def __init__(self, state, checkpoint, corners, **settings):
        self.meta = {**settings, "state": state, "checkpoint": str(checkpoint),
                     "corners": None if corners is None else np.asarray(corners).tolist()}
        self.rows = defaultdict(list)
        self.ticks = []                                  # (t, level) of the steering tone
        self.keys = []                                   # (t, game buttons held, e.g. "B+LEFT") when they change
        self.hum = []                                    # (t, volume, + right / - left) when the off-road hum changes

    def press(self, t, pressed):
        """The game buttons held at this emulator frame (smk.controls.KEYMAP, no other key)."""
        held = "+".join(sorted(pressed))
        if not self.keys or self.keys[-1][1] != held:
            self.keys.append((t, held))

    def step(self, t, frame, game, seen, perception, truth, now_horizon):
        r = self.rows
        r["t"].append(t)
        r["frame"].append(frame)
        r["game"].append(game[:112].copy())
        r["camera"].append(seen[:112].copy())
        r["now_horizon"].append(now_horizon)
        for name in self.PERCEPTION:
            value = getattr(perception, name)
            r["model_" + name].append(np.nan if value is None else value)
        for name in self.TRUTH:
            r["true_" + name].append(np.nan if truth is None else truth[name])

    def save(self, path, messages):
        if not self.rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():                                # keep the previous run: session_<its time>.npz
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
            path.rename(path.with_name(f"{path.stem}_{stamp}{path.suffix}"))
        arrays = {k: np.asarray(v) for k, v in self.rows.items()}
        np.savez_compressed(path, **arrays, meta=json.dumps(self.meta),
                            msg_t=np.array([m.t for m in messages], float),
                            msg_name=np.array([m.token.name for m in messages], str),
                            msg_modality=np.array([m.modality for m in messages], str),
                            msg_duration=np.array([m.duration for m in messages], float),
                            tone_t=np.array([x[0] for x in self.ticks], float),
                            tone_level=np.array([x[1] for x in self.ticks], int),
                            key_t=np.array([x[0] for x in self.keys], float),
                            key_held=np.array([x[1] for x in self.keys], str),
                            hum_t=np.array([x[0] for x in self.hum], float),
                            hum_volume=np.array([x[1] for x in self.hum], float))
        print(f"camera debug: {path} ({len(self.rows['t'])} model steps, {len(messages)} messages); "
              f"analyze with scripts/analyze_live.py {path}", flush=True)


def make_tone(pan, frequency, beeps, duration):
    samples = np.zeros((round(duration * AUDIO_RATE), 2), dtype=np.int16)
    slot = len(samples) // beeps
    length = slot if beeps == 1 else round(slot * 0.75)
    t = np.arange(length) / AUDIO_RATE
    fade = np.minimum(1, np.minimum(np.arange(length), np.arange(length)[::-1]) / 100)
    wave = (8000 * np.sin(2 * np.pi * frequency * t) * fade).astype(np.int16)
    for i in range(beeps):
        samples[i * slot:i * slot + length, int(pan > 0)] = wave
    return pygame.mixer.Sound(buffer=samples.tobytes())


def synthesize_time(text, piper_model):
    # The total is only known after the race, so synthesize this clip on demand.
    with TemporaryDirectory() as temp:
        path = Path(temp) / "finish.wav"
        try:
            subprocess.run(speech_command(text, path, piper_model), check=True, timeout=10)
            return path.read_bytes()
        except (OSError, subprocess.SubprocessError):
            return None


def countdown_cue(ram):
    """The countdown word to say at this frame of the start phase ("Three!" 3 s before GO, then "Two!",
    "One!"), or None."""
    left = -int.from_bytes(bytes(int(b) for b in ram[RACE_TIMER_OFFSET:RACE_TIMER_OFFSET + 2]), "little") % 0x10000
    return COUNTDOWN[3 - left // FPS] if left % FPS == 0 and 1 <= left // FPS <= 3 else None


def game_turn(game):
    """The turn (rad, + = right) back to the line and along the road, from the game's labels
    (smk.guidance.road_turn): steering ticks, off-road hum side, the way back to the road."""
    return road_turn(float(game["steer_needed_8"]), float(game["lateral_offset"]))


TURN_SOON = 4.0         # s: a game turn starting within this counts as "ahead" for the spoken calls


def game_turn_sides(game):
    """Sides (-1 left, +1 right) of the game's turns here, within 32 tiles or TURN_SOON s ahead: checks
    the model's "turn ahead" calls (13 of 86 matched no turn in the live runs of Dec 16)."""
    classes = [int(game[f"turn_class_{d}"]) for d in (8, 16, 32)]
    sides = {1 if c in (RIGHT, SHARP_RIGHT) else -1 for c in classes if c != STRAIGHT}
    if float(game["next_turn_dist"]) < TURN_SOON * max(float(game["speed"]), MOVING_SPEED):
        sides.add(int(game["next_turn_dir"]))
    return tuple(sorted(sides))


CALL_AHEAD = 2.0        # s before a turn "left / right turn ahead" is said: ~0.9 s of speech, then the reaction
CALL_ANGLE = np.deg2rad(30)     # turns gentler than this are not called


def game_turn_ahead(game):
    """(side, angle) of the game's next turn when it is time to call it, else (0, 0.0). From the map, as
    the model gave no call at about half the turns (live runs, Dec 16)."""
    dist, angle = float(game["next_turn_dist"]), float(game["next_turn_angle"])
    if 0 < dist < CALL_AHEAD * max(float(game["speed"]), MOVING_SPEED) and abs(angle) >= CALL_ANGLE:
        return int(game["next_turn_dir"]), angle
    return 0, 0.0


def game_wrong_way(game, speed):
    """The game's wrong way: facing back (> 120 deg), or its RAM "turned around" flag while moving and
    facing more than 90 deg off. The flag alone was wrong in the live runs of Dec 16: standing, it stays
    set (a stuck kart got "Wrong way!" then "Back on track" every 0.8 s for 95 s), and it came on with
    the kart 3-65 deg off the road's direction."""
    off = abs(float(game["heading_error"]))
    return off > np.deg2rad(120) or (bool(game["wrong_way"]) and speed > MOVING_SPEED and off > np.deg2rad(90))


def audio_busy(speech_process):
    """A word (channel 0, or a ``say`` process) or a turn beep (channel 1) is playing."""
    return (pygame.mixer.get_init() is not None
            and (pygame.mixer.Channel(0).get_busy() or pygame.mixer.Channel(1).get_busy())) \
        or (speech_process is not None and speech_process.poll() is None)


def road_hum_volume(road, policy, game, speech_process):
    """--steer-tone, off the road: (left, right) volume of the hum (smk.steer_tone.RoadSound), from
    the game's road margin (the track's tile map) and bearing; (0, 0) when not racing (``game``
    None), on the road, or going the wrong way (the ticks give the turn back). Lower while
    a word or a turn beep plays."""
    if game is None:
        return road.update(None, None)
    backwards = policy.turning_back or abs(float(game["heading_error"])) > np.deg2rad(120)
    return road.update(float(game["road_margin"]), game_turn(game), quiet=backwards, duck=audio_busy(speech_process))


def steer_tone_tick(source, tone, policy, t, game, model_bearing, model_backwards, speed, speech_process,
                    anticipator=None):
    """--steer-tone: (level of the steering tick to play now or None, ducked). The turn from
    ``source`` ("game": back to the line and along the road, game_turn; "model": its steer_to_line_8
    head), from the game while guiding back to the road or turning back (the model only guesses there).
    Quiet before the kart first moves; later it keeps ticking, stuck or facing the wrong way: always
    toward the road. (A side fixed at the start of the turn back, from the heading alone, was often
    the longer way round: 107 ticks in 3 live runs, Dec 16.) The model's bearing is quiet when it sees the wrong
    way. While a word or a turn beep plays it ticks softer (``ducked``), so the player hears how hard to
    turn meanwhile. With ``anticipator`` (smk.anticipate) the game's turn is the one still needed once the
    player has reacted to the ticks already played."""
    use_game = game is not None and (source == "game" or policy.guiding_to_road or policy.turning_back)
    if use_game:
        bearing = game_turn(game) if anticipator is None else anticipator.turn(t, game)
    else:
        bearing = model_bearing
    if speed is None:
        speed = float(game["speed"]) if game is not None else MOVING_SPEED + 1    # model only: assume moving
    backwards = not use_game and (model_backwards if game is None
                                  else abs(float(game["heading_error"])) > np.deg2rad(120))
    waiting = speed <= MOVING_SPEED and not policy.started
    tick = tone.update(t, bearing, quiet=waiting or backwards)
    if tick and anticipator is not None:
        anticipator.ticked(t, tick, tone.interval(tick))
    return tick, audio_busy(speech_process)


def save_demo(path, video, cues, frames):
    audio = np.zeros((round(frames * AUDIO_RATE / FPS), 2), dtype=np.int32)
    for track in cues.values():
        # Reproduce interruptions within each playback channel and mix the two channels.
        for i, (frame, pcm) in enumerate(track):
            next_frame = track[i + 1][0] if i + 1 < len(track) else frames
            start = round(frame * AUDIO_RATE / FPS)
            samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)
            length = min(len(samples), round(next_frame * AUDIO_RATE / FPS) - start)
            audio[start:start + length] += samples[:length]
    audio = audio.clip(-32768, 32767).astype("<i2")
    audio_path = video.with_suffix(".pcm")
    audio.tofile(audio_path)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "256x224",
        "-framerate", str(FPS), "-i", str(video),
        "-f", "s16le", "-ar", str(AUDIO_RATE), "-ac", "2", "-i", str(audio_path),
        "-vf", "scale=768:672:flags=neighbor", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(path),
    ], check=True)
    print(f"Saved demo to {path}")


def run(args):
    if args.demo and args.demo.exists():
        raise FileExistsError(args.demo)
    if args.camera and not args.checkpoint:
        raise ValueError("--camera needs --checkpoint: the oracle reads the game's RAM, not the camera")
    predictor = load_predictor(args.checkpoint) if args.checkpoint else None
    ref = None if predictor else Reference.load(args.state.removesuffix(".TimeTrial"))
    env = make_env(state=args.state)
    speech_process = None
    time_worker = None
    demo_dir = demo_stream = None
    camera = warp = policy = None
    frozen_warned = False
    debug_steps = deque(maxlen=4)                 # (emulator frame, camera frame) at the last model steps
    debug_log = []                                # (t, wrong_way_p) at every model step
    # camera mode: the game's labels (RAM oracle on the track's reference line) give "wrong way" and the
    # way back to the track; the camera frames give the turns. --camera-debug logs them as true labels.
    session = truth = truth_ref = None
    if args.camera:
        try:
            truth_ref = Reference.load(args.state.removesuffix(".TimeTrial"))
        except FileNotFoundError:
            print(f"camera: no reference line for {args.state}: wrong way from the model, "
                  "no turn-back guidance",
                  flush=True)
    try:
        sounds, tones, ticks, hum = {}, {}, {}, None
        if not args.mute:
            pygame.mixer.init(frequency=AUDIO_RATE, size=-16, channels=2, buffer=256, allowedchanges=0)
            if args.voice_dir is not None and not args.voice_dir.is_dir():
                raise ValueError(f"--voice-dir {args.voice_dir} is not a folder")
            sounds = load_speech(args.piper_model, args.tones, args.voice_dir)
            if args.tones:
                tones = {name: make_tone(*spec) for name, spec in TONE_SPEC.items()}
            if args.steer_tone:
                ticks = {lv: pygame.mixer.Sound(buffer=tick_samples(lv, AUDIO_RATE).tobytes())
                         for lv in range(-TONE_LEVELS, TONE_LEVELS + 1) if lv}
                hum = pygame.mixer.Sound(buffer=hum_samples(AUDIO_RATE).tobytes())
        if args.demo:
            if not sounds and not args.mute:
                raise ValueError("demo audio requires working speech clips; try --piper-model")
            args.demo.parent.mkdir(parents=True, exist_ok=True)
            demo_dir = TemporaryDirectory()
            demo_video = Path(demo_dir.name) / "frames.rgb"
            demo_stream = demo_video.open("wb")
        demo_cues = defaultdict(list)
        pygame.display.init()
        screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
        pygame.display.set_caption(f"SMK voice copilot | {args.state}")
        obs, _ = env.reset()
        if args.camera:
            camera, warp = open_camera(args, screen, obs)
            kart_speed = KartSpeed()
            if args.camera_debug:
                save_camera_debug(args.camera_debug / "registration.png", [(obs, warp(camera.read()[0]))])
                session = SessionLog(args.state, args.checkpoint, warp.corners,
                                     reaction=args.reaction if args.steer_tone == "game" else None)
            pygame.display.set_caption(f"SMK voice copilot | {args.state} | camera")
        oracle = None
        policy = GuidancePolicy(tones=args.tones, enable_fun=False, fewer_cues=args.fewer_cues,
                                coach=args.coach, steer_tone=bool(args.steer_tone))
        anticipating = args.steer_tone == "game"
        steer_tone = SteeringTone(**(ANTICIPATING if anticipating else {})) if args.steer_tone else None
        anticipator = None
        racing = False
        road_sound, hum_volume = RoadSound(), (0.0, 0.0)
        game_now = None                                  # the game's labels this frame (oracle or camera truth)
        model_bearing, model_backwards = None, False     # the model's, at its last step
        previous_phase = None
        go_frame = None
        finish_frame = None
        completed_laps = 0
        pending_lap = None
        time_text = None
        time_clip = None
        timings = defaultdict(list)
        frames = 0
        started = next_frame = perf_counter()

        try:
            while not any(event.type == pygame.QUIT or
                          (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
                          for event in pygame.event.get()):
                begin = perf_counter()
                keys = pygame.key.get_pressed()
                pressed = [name for key, name in KEYMAP.items() if keys[key]]
                obs, _, _, _, info = env.step(action(env, *pressed))
                if camera:
                    speed = kart_speed.update(info)
                timings["emulator"].append(perf_counter() - begin)

                message = None
                racing = False
                phase = int(env.unwrapped.get_ram()[START_PHASE_OFFSET])
                t = perf_counter() - started
                if info["game_mode"] == GAME_MODE_RACE and phase == COUNTDOWN_PHASE:
                    time_text = time_clip = None
                    count = countdown_cue(env.unwrapped.get_ram())
                    if count is not None:
                        message = Message(count, t, speech_duration(count))
                if (info["game_mode"] == GAME_MODE_RACE
                        and previous_phase == COUNTDOWN_PHASE and phase == GO_PHASE):
                    go_frame = frames
                    finish_frame = None
                    completed_laps = 0
                    pending_lap = None
                    oracle = truth = anticipator = None
                    if predictor:
                        predictor.reset()
                    policy = GuidancePolicy(tones=args.tones, enable_fun=False, fewer_cues=args.fewer_cues,
                                            coach=args.coach, steer_tone=bool(args.steer_tone), log=policy.log)
                    message = Message(GO, t, speech_duration(GO))
                if info["game_mode"] == GAME_MODE_RACE and finish_frame is None:
                    lap = info["lap_raw"] - FIRST_LAP
                    if go_frame is not None and info["lap_raw"] == TIME_TRIAL_FINISHED_LAP:
                        finish_frame = frames
                        pending_lap = None
                        message = Message(FINISH, t, speech_duration(FINISH))
                    elif go_frame is not None and completed_laps < lap <= len(LAP_CUES):
                        completed_laps = lap
                        pending_lap = LAP_CUES[lap - 1]
                    if message:
                        policy.speaking = message
                        policy.log.append(message)
                previous_phase = phase

                if (info["game_mode"] == GAME_MODE_RACE and phase == GO_PHASE
                        and go_frame is not None and finish_frame is None and message is None):
                    racing = True
                    if session is not None:
                        session.press(t, pressed)
                    begin = perf_counter()
                    if ref is not None:
                        if oracle is None:
                            oracle = OracleLabeler(ref, physics_map(env))
                        labels = oracle.update(info)
                        timings["oracle update"].append(perf_counter() - begin)
                    if truth_ref is not None:
                        if truth is None:
                            truth = OracleLabeler(truth_ref, physics_map(env))
                        true_labels = truth.update(info)
                    game_now = true_labels if truth is not None else (labels if ref is not None else None)
                    if anticipator is None and game_now is not None:
                        anticipator = Anticipator(truth_ref if truth is not None else ref, args.reaction / 1000)
                    if frames % DEFAULT_STRIDE == 0:
                        begin = perf_counter()
                        t = begin - started
                        if camera:
                            seen, age = camera.read()
                            if camera.frozen_for > FROZEN_MAX and not frozen_warned:
                                print(f"camera warning at {t:.0f} s: {FROZEN_HINT}", flush=True)
                                frozen_warned = True
                            seen = warp(seen)
                            timings["camera frame age"].append(age)
                            timings["camera read + warp"].append(perf_counter() - begin)
                        else:
                            seen = obs
                        model_start = perf_counter()
                        if camera:                       # speed from the game (KartSpeed)
                            policy.now_horizon = now_horizon(speed)
                            perception = predictor.perception(seen, t, moving=speed > MOVING_SPEED)
                            guided = perception if truth is None else replace(   # wrong way from the game
                                perception, wrong_way_p=float(game_wrong_way(true_labels, speed)),
                                track_heading=-float(true_labels["heading_error"]),
                                game_road_margin=float(true_labels["road_margin"]),     # off the road / stuck:
                                game_line_bearing=game_turn(true_labels),               # the way back (coach)
                                game_turn_sides=game_turn_sides(true_labels),
                                game_turn_ahead=game_turn_ahead(true_labels) if anticipating else None)
                        else:
                            perception = predictor.perception(seen, t) if predictor else oracle.perception(labels, t)
                            guided = perception
                        predicted = perf_counter()
                        model_bearing, model_backwards = perception.steer_angle, guided.wrong_way_p > 0.5
                        message = policy.step(guided)
                        issued = perf_counter()
                        timings["model" if predictor else "oracle adapter"].append(predicted - model_start)
                        timings["guidance"].append(issued - predicted)
                        if camera and args.camera_debug:
                            debug_steps.append((obs, seen))
                            session.step(t, frames, obs, seen, perception, true_labels if truth else None,
                                         policy.now_horizon)
                            debug_log.append((t, perception.wrong_way_p))
                            if message and message.token.name == "WRONG_WAY":
                                save_camera_debug(args.camera_debug / f"wrong_way_{t:06.1f}s.png", list(debug_steps),
                                                  f"(wrong-way p {perception.wrong_way_p:.2f}, 0.5 = model's 0.9)")
                        if (message is None and pending_lap and guided.wrong_way_p <= 0.5 and
                                (policy.speaking is None or t >= policy.speaking.end + MIN_GAP)):
                            message = Message(pending_lap, t, speech_duration(pending_lap))
                            policy.speaking = message
                            policy.log.append(message)
                            pending_lap = None
                if message and not args.mute:
                    issued = perf_counter()
                    channel = 1 if message.modality == "tone" else 0
                    name = message.token.name
                    sound = tones.get(name) if channel else sounds.get(name)
                    if message.token.name in ("FINISH", "WRONG_WAY"):
                        pygame.mixer.Channel(1).stop()
                        if demo_stream:
                            demo_cues[1].append((frames, b""))
                    if channel == 0 and speech_process is not None and speech_process.poll() is None:
                        speech_process.terminate()
                    if sound is not None:
                        pygame.mixer.Channel(channel).play(sound)
                        message.duration = sound.get_length()
                        if demo_stream:
                            demo_cues[channel].append((frames, sound.get_raw()))
                    elif channel == 0:
                        pygame.mixer.Channel(0).stop()
                        if demo_stream:
                            demo_cues[0].append((frames, b""))
                        speech_process = subprocess.Popen(["say", message.token.text])
                    timings["message to audio dispatch"].append(perf_counter() - issued)
                if steer_tone is not None and racing:
                    tick, ducked = steer_tone_tick(args.steer_tone, steer_tone, policy, t, game_now, model_bearing,
                                                   model_backwards, speed if camera else None, speech_process,
                                                   anticipator if anticipating else None)
                    if tick:
                        if ticks:
                            pygame.mixer.Channel(2).play(ticks[tick])
                            pygame.mixer.Channel(2).set_volume(TICK_DUCK if ducked else 1.0)
                            if demo_stream:
                                demo_cues[2].append((frames, ticks[tick].get_raw()))
                        if session is not None:
                            session.ticks.append((t, tick))
                if steer_tone is not None:                      # off the road: the hum, every frame
                    volume = road_hum_volume(road_sound, policy, game_now if racing else None, speech_process)
                    if volume != hum_volume:
                        if hum is not None:
                            channel = pygame.mixer.Channel(3)
                            if volume == (0.0, 0.0):
                                channel.stop()
                            else:
                                if not channel.get_busy():
                                    channel.play(hum, loops=-1)
                                channel.set_volume(*volume)
                        if session is not None:
                            session.hum.append((t, volume[1] - volume[0]))
                        hum_volume = volume

                if finish_frame is not None and frames == finish_frame + 12:
                    # The HUD clock can tick once more after the fifth lap counter advances.
                    result = read_hud_time(obs)
                    if result is None:
                        print("Could not read the finish time from the HUD.", flush=True)
                    else:
                        minutes, seconds, hundredths = result
                        print(f"Time Trial finished in {minutes:02}:{seconds:02}.{hundredths:02}.", flush=True)
                        unit = "minute" if minutes == 1 else "minutes"
                        minutes_text = f"{minutes} {unit}, " if minutes else ""
                        fraction = " ".join(f"{hundredths:02}")
                        if args.voice_dir is None:       # else it would be the only line not in that voice
                            time_text = f"Your time was {minutes_text}{seconds} point {fraction} seconds."
                        if time_text and not args.mute and sounds:
                            if time_worker is None:
                                time_worker = ThreadPoolExecutor(max_workers=1)
                            time_clip = time_worker.submit(synthesize_time, time_text, args.piper_model)

                if (time_text and not args.mute
                        and (time_clip is None or time_clip.done())
                        and not pygame.mixer.Channel(0).get_busy()
                        and (speech_process is None or speech_process.poll() is not None)):
                    wav = time_clip.result() if time_clip is not None else None
                    if wav:
                        try:
                            sound = pygame.mixer.Sound(file=BytesIO(wav))
                            if any(sound.get_raw()):
                                pygame.mixer.Channel(0).play(sound)
                                if demo_stream:
                                    demo_cues[0].append((frames, sound.get_raw()))
                                time_text = None
                        except pygame.error:
                            pass
                    if time_text and not demo_stream and args.piper_model is None:
                        speech_process = subprocess.Popen(["say", time_text])
                    time_text = None

                begin = perf_counter()
                surf = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
                screen.blit(pygame.transform.scale(surf, screen.get_size()), (0, 0))
                pygame.display.flip()
                timings["render"].append(perf_counter() - begin)
                if demo_stream:
                    demo_stream.write(obs.tobytes())
                frames += 1
                next_frame = max(next_frame + 1 / FPS, perf_counter())
                sleep(max(0, next_frame - perf_counter()))
                if args.max_seconds is not None and perf_counter() - started >= args.max_seconds:
                    break
        finally:
            elapsed = perf_counter() - started
            print(f"{frames} frames in {elapsed:.2f} s ({frames / elapsed:.1f} fps), "
                  f"{len(policy.log)} guidance messages")
            for stage, durations in timings.items():
                p50, p95 = np.percentile(durations, [50, 95]) * 1000
                print(f"{stage:26} {len(durations):5} samples  p50 {p50:6.2f} ms  p95 {p95:6.2f} ms")
        if demo_stream and frames:
            demo_stream.close()
            save_demo(args.demo, demo_video, demo_cues, frames)
    finally:
        if time_worker:
            time_worker.shutdown(wait=False)
        if demo_stream:
            demo_stream.close()
        if demo_dir:
            demo_dir.cleanup()
        if speech_process is not None and speech_process.poll() is None:
            speech_process.terminate()
            speech_process.wait()
        if camera:
            camera.close()
        if session is not None and policy is not None:
            session.save(args.camera_debug / "session.npz", policy.log)
        if debug_log:
            np.savetxt(args.camera_debug / "wrong_way.csv", np.array(debug_log), fmt="%.3f", delimiter=",",
                       header="t,wrong_way_p (calibrated: 0.5 = model 0.9)", comments="")
        env.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default="MarioCircuit1.TimeTrial", choices=list_states())
    parser.add_argument("--checkpoint", type=Path,
                        help="exported model.pt; defaults to RAM oracle")
    parser.add_argument("--piper-model", type=Path, help="Piper .onnx voice with adjacent .onnx.json")
    parser.add_argument("--voice-dir", type=Path,
                        help="folder of recorded cue clips named after the cues (scripts/voice_lines.py); "
                             "cues without a clip are synthesized")
    parser.add_argument("--demo", type=Path, help="save gameplay and speech as an MP4 (requires ffmpeg)")
    parser.add_argument("--tones", action="store_true", help="use stereo tones for immediate steering cues")
    parser.add_argument("--fewer-cues", action="store_true",
                        help="skip gentle advance warnings and nudges toward the next turn (not the evaluated policy)")
    parser.add_argument("--coach", action="store_true",
                        help="for a person playing blind: say when to stop turning (\"Enough left/right\"), "
                             "\"Good, straight\" after a quiet stretch on the line, one kind of message at a "
                             "time and no turn cues while going the wrong way (needs a steering head)")
    parser.add_argument("--mute", action="store_true", help="run guidance without opening an audio device")
    parser.add_argument("--max-seconds", type=float, help="automatically exit after this many seconds")
    parser.add_argument("--camera", metavar="CAMERA",
                        help="the model reads this camera (name or index, 'list' to list them, or a video file) "
                             "instead of the emulator frames")
    parser.add_argument("--camera-corners", nargs=4, metavar="X,Y",
                        help="game screen corners in the camera image (top-left, top-right, bottom-right, "
                             "bottom-left), as printed by an earlier run; clicked if omitted")
    parser.add_argument("--camera-size", type=parse_size, default=(1280, 720), metavar="WxH",
                        help="camera resolution (the iPhone offers 640x480, 1280x720, 1920x1080, 1920x1440)")
    parser.add_argument("--camera-wizard", action="store_true",
                        help="set the camera up with the step-by-step setup screen (smk/camera_ui.py): "
                             "photo with retake, corners with a magnifier, live match meter")
    parser.add_argument("--no-camera-preview", action="store_true",
                        help="start the race right after the corners, without the live camera check")
    parser.add_argument("--camera-debug", type=Path, metavar="DIR",
                        help="save what the model sees from the camera: registration.png, one image per "
                             "wrong-way warning (last 4 model inputs, emulator | camera) and wrong_way.csv")
    parser.add_argument("--steer-tone", nargs="?", const="game", choices=("game", "model"),
                        help="continuous stereo steering tone (smk/steer_tone.py): ticks from the side to "
                             "steer to, faster and higher the further off the line, silent on it; replaces "
                             "the correction beeps and, with --coach, most steering words. "
                             "Bearing from the game (default; with --camera, or "
                             "without --checkpoint) or from the model's steer_to_line_8 head")
    parser.add_argument("--reaction", type=float, default=1000 * REACTION, metavar="MS",
                        help="--steer-tone game: your time from a tick to the key (default %(default).0f); the ticks "
                             "count on it, and on the ticks you have not reacted to yet (smk/anticipate.py)")
    args = parser.parse_args()
    if not 0 <= args.reaction <= 1000:
        parser.error("--reaction must be between 0 and 1000 ms")
    if args.steer_tone == "game" and args.checkpoint and not args.camera:
        parser.error("--steer-tone game needs --camera or no --checkpoint (the game's labels); "
                     "use --steer-tone model")
    if args.steer_tone == "model" and not args.checkpoint:
        parser.error("--steer-tone model needs --checkpoint")
    if args.camera_debug and not args.camera:
        parser.error("--camera-debug needs --camera")
    if args.camera == "list":
        from smk.webcam import list_cameras
        print("\n".join(f"[{i}] {name}" for i, name in enumerate(list_cameras())))
        return
    try:
        run(args)
    except (OSError, ValueError, ImportError, TimeoutError, RuntimeError, pygame.error,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"live copilot: {exc}\n")


if __name__ == "__main__":
    main()
