"""A friendly, step-by-step camera setup screen for the live copilot (pygame).

    from smk.camera_ui import CameraSetup
    result = CameraSetup(screen, obs, stream).run()      # stream: smk.webcam.CameraStream (or a fake)
    result.corners, result.warp                          # (4, 2) camera pixels, smk.camera.ScreenWarp

It does what ``scripts/live.py`` does at the start of a camera run (show the game to the camera,
take a still, click the 4 corners of the game screen, check live that the registration matches),
but every step says on screen what to do, with big buttons (each also has a key) and a little
camera mascot, "Snappy", whose face says how it is going:

    1 Hello     live view of the camera and a short checklist (stand, landscape, Center Stage off)
    2 Photo     the game fills the window while the camera picture settles, then the still is shown:
                "Retake" (R) or "Looks good!" (Enter)
    3 Corners   click the 4 corners in order; a mini screen shows which corner is next and a
                magnifier around the mouse helps hit it exactly. Undo (Backspace), Retake (Space)
    4 Check     the top half of the window is the game, exactly as in the photo (the part the
                model reads); the bottom half shows what the copilot sees from the camera and a
                match meter. "Start!" (Enter), "Fix corners" (C), "Retake photo" (R)

Esc or closing the window cancels (``SetupCancelled``, a ValueError, as live.py expects).

Scaffold: the steps, layout and state machine are here; the look (colours, wording, mascot) is
meant to be tweaked. ``handle(event)`` / ``update()`` / ``draw()`` are separate so tests can drive it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter, sleep

import numpy as np
import pygame

from smk.camera import MATCH_OK, ScreenWarp, check_corners, screen_match

# --------------------------------------------------------------------------- look

CREAM = (255, 247, 235)
INK = (62, 52, 77)
SOFT_INK = (130, 118, 145)
PINK = (255, 143, 171)
MINT = (110, 212, 165)
SKY = (128, 186, 255)
BUTTER = (255, 212, 100)
LILAC = (190, 160, 255)
WHITE = (255, 255, 255)
SHADOW = (0, 0, 0, 40)
CORNER_COLORS = (PINK, BUTTER, MINT, SKY)
CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")
STEPS = ("Hello", "Photo", "Corners", "Check")
FONT_NAMES = "sfprorounded,arialroundedmtbold,helveticaneue,helvetica,arial"

# Waiting for the camera picture to settle (as scripts/live.py's show_game)
SETTLE_MIN, SETTLE_MAX, SETTLE_STEADY = 1.5, 8.0, 1.0   # s
SETTLE_DIFF = 3.0                    # mean |change| of a 1/16 grayscale thumbnail that counts as steady
SETTLE_DARK = 12.0                   # mean brightness below which the camera shows nothing yet
SETTLE_DARK_MAX = 20.0               # s: still black after this long -> ask the user to check the phone
FROZEN_MAX = 3.0                     # s: the very same picture this long -> the feed is frozen
LOUPE_RADIUS, LOUPE_ZOOM = 64, 4


class SetupCancelled(ValueError):
    """Esc or the window closed during the camera setup."""


@dataclass
class Result:
    corners: np.ndarray               # (4, 2) camera pixels: top-left, top-right, bottom-right, bottom-left
    warp: ScreenWarp
    score: float                      # last match score of the live check (NaN if skipped)

    @property
    def corners_arg(self) -> str:
        """The corners as live.py's --camera-corners, to skip the setup next time."""
        return "--camera-corners " + " ".join(f"{x:.0f},{y:.0f}" for x, y in self.corners)


_fonts: dict = {}


def font(size: int, bold: bool = True) -> pygame.font.Font:
    if not pygame.font.get_init():
        pygame.font.init()
        _fonts.clear()                                     # fonts from before a pygame.quit() are dead
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont(FONT_NAMES, size, bold=bold)
    return _fonts[key]


def text(screen, msg, pos, size=22, color=INK, anchor="topleft", bold=True) -> pygame.Rect:
    surf = font(size, bold).render(msg, True, color)
    rect = surf.get_rect(**{anchor: pos})
    screen.blit(surf, rect)
    return rect


def card(screen, rect, color=WHITE, radius=18, shadow=True) -> None:
    rect = pygame.Rect(rect)
    if shadow:
        s = pygame.Surface((rect.w + 8, rect.h + 8), pygame.SRCALPHA)
        pygame.draw.rect(s, SHADOW, (4, 6, rect.w, rect.h), border_radius=radius)
        screen.blit(s, (rect.x - 4, rect.y - 4))
    pygame.draw.rect(screen, color, rect, border_radius=radius)


def to_surface(frame: np.ndarray) -> pygame.Surface:
    return pygame.surfarray.make_surface(np.ascontiguousarray(frame.swapaxes(0, 1)))


def fit(size, box) -> tuple[float, pygame.Rect]:
    """Scale and rect that fit an image of ``size`` (w, h) centred in ``box``."""
    box = pygame.Rect(box)
    scale = min(box.w / size[0], box.h / size[1])
    rect = pygame.Rect(0, 0, round(size[0] * scale), round(size[1] * scale))
    rect.center = box.center
    return scale, rect


def draw_mascot(screen, center, size, mood="happy", t=0.0) -> None:
    """Snappy, a little camera. mood: happy, wait, worried, wow."""
    cx, cy = center
    bob = math.sin(t * 3) * size * 0.04
    cy += bob
    w, h = size, size * 0.72
    body = pygame.Rect(0, 0, w, h)
    body.center = (cx, cy)
    bump = pygame.Rect(0, 0, w * 0.34, h * 0.24)
    bump.midbottom = (cx - w * 0.18, body.top + h * 0.08)
    color = {"worried": LILAC, "wow": BUTTER}.get(mood, PINK)
    pygame.draw.rect(screen, color, bump, border_radius=int(h * 0.1))
    pygame.draw.rect(screen, color, body, border_radius=int(h * 0.28))
    pygame.draw.circle(screen, WHITE, (body.right - w * 0.15, body.top + h * 0.2), w * 0.05)   # flash
    lens = (cx, cy + h * 0.06)
    pygame.draw.circle(screen, WHITE, lens, h * 0.34)
    pygame.draw.circle(screen, INK, lens, h * 0.26)
    # face inside the lens
    blink = (t % 3.2) < 0.12 and mood != "wow"
    eye_dx, eye_y = h * 0.1, lens[1] - h * 0.05
    for side in (-1, 1):
        ex = lens[0] + side * eye_dx
        if blink:
            pygame.draw.line(screen, WHITE, (ex - h * 0.04, eye_y), (ex + h * 0.04, eye_y), 2)
        else:
            r = h * (0.07 if mood == "wow" else 0.055)
            pygame.draw.circle(screen, WHITE, (ex, eye_y), r)
    mouth = pygame.Rect(0, 0, h * 0.16, h * 0.1)
    mouth.center = (lens[0], lens[1] + h * 0.09)
    if mood == "worried":
        pygame.draw.arc(screen, WHITE, mouth.move(0, h * 0.04), 0.3, math.pi - 0.3, 2)
    elif mood == "wow":
        pygame.draw.circle(screen, WHITE, mouth.center, h * 0.04)
    elif mood == "wait":
        pygame.draw.line(screen, WHITE, mouth.midleft, mouth.midright, 2)
    else:
        pygame.draw.arc(screen, WHITE, mouth, math.pi + 0.3, 2 * math.pi - 0.3, 2)
    for side in (-1, 1):                                   # blush
        pygame.draw.circle(screen, (255, 120, 150), (lens[0] + side * h * 0.17, lens[1] + h * 0.07), h * 0.03)


class Button:
    def __init__(self, label, keys, hint, color, action):
        self.label, self.keys, self.hint, self.color, self.action = label, keys, hint, color, action
        self.rect = pygame.Rect(0, 0, 0, 0)

    def size(self) -> tuple[int, int]:
        w = font(22).size(self.label)[0] + font(14).size(self.hint)[0] + 54
        return w, 52

    def draw(self, screen, mouse, pulse=False, t=0.0) -> None:
        hover = self.rect.collidepoint(mouse)
        lift = -3 if hover else 0
        if pulse:
            glow = self.rect.inflate(10 + 6 * math.sin(t * 5), 10 + 6 * math.sin(t * 5))
            s = pygame.Surface(glow.size, pygame.SRCALPHA)
            pygame.draw.rect(s, (*self.color, 90), s.get_rect(), border_radius=30)
            screen.blit(s, glow)
        card(screen, self.rect.move(0, lift), self.color, radius=26)
        r = text(screen, self.label, (self.rect.x + 20, self.rect.centery + lift), 22, INK, "midleft")
        hint = font(14).render(self.hint, True, INK)
        pill = hint.get_rect(midleft=(r.right + 10, r.centery)).inflate(12, 6)
        pygame.draw.rect(screen, WHITE, pill, border_radius=10)
        screen.blit(hint, hint.get_rect(center=pill.center))


def layout_buttons(buttons, area: pygame.Rect, gap=16) -> None:
    """Right-align the buttons in a row, centred vertically in ``area``."""
    x = area.right
    for b in reversed(buttons):
        w, h = b.size()
        x -= w
        b.rect = pygame.Rect(x, area.centery - h // 2, w, h)
        x -= gap


def thumbnail(frame: np.ndarray) -> np.ndarray:
    h, w = (np.array(frame.shape[:2]) // 16) * 16
    g = frame[:h, :w].astype(np.float32).mean(axis=2)
    return g.reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3))


class Settler:
    """Waits, without blocking, for the camera picture to settle after the game is shown."""

    def __init__(self, stream, now, min_wait=SETTLE_MIN, max_wait=SETTLE_MAX, steady=SETTLE_STEADY):
        self.stream, self.shown = stream, now
        self.min_wait, self.max_wait, self.steady = min_wait, max_wait, steady
        self.previous = self.steady_since = None
        self.dark = True

    def poll(self, now) -> tuple[str, np.ndarray | None, float]:
        """(status, still or None, progress 0..1). status: waiting, settling, ready, dark, frozen."""
        frame, age = self.stream.read()
        waited = now - self.shown
        if getattr(self.stream, "frozen_for", 0.0) > FROZEN_MAX and waited > FROZEN_MAX:
            return "frozen", None, 0.0
        if now - age > self.shown:                           # filmed after the game was shown
            small = thumbnail(frame)
            self.dark = small.mean() < SETTLE_DARK
            if self.dark:
                self.steady_since = None
            elif self.previous is not None and np.abs(small - self.previous).mean() < SETTLE_DIFF:
                self.steady_since = now if self.steady_since is None else self.steady_since
            else:
                self.steady_since = None
            self.previous = small
        if self.dark:
            return ("dark" if waited >= SETTLE_DARK_MAX else "waiting"), None, 0.0
        held = 0.0 if self.steady_since is None else now - self.steady_since
        progress = min(1.0, min(waited / self.min_wait, held / self.steady)) if self.steady > 0 else 1.0
        if waited >= self.max_wait or (waited >= self.min_wait and held >= self.steady):
            return "ready", frame, 1.0
        return "settling", None, max(progress, min(1.0, waited / self.max_wait))


# --------------------------------------------------------------------------- the setup screen

class CameraSetup:
    """The setup as a state machine: hello -> snap -> review -> corners -> check -> done."""

    def __init__(self, screen, obs, stream, corners=None, settle=(SETTLE_MIN, SETTLE_MAX, SETTLE_STEADY),
                 clock=perf_counter):
        self.screen, self.obs, self.stream, self.clock = screen, obs, stream, clock
        self.settle = settle
        self.t0 = clock()
        self.mouse = (0, 0)
        self.still: np.ndarray | None = None
        self.still_surf = None
        self.points: list[tuple[float, float]] = []          # clicked corners, camera pixels
        self.note = ""                                       # a short message (oops, tips)
        self.note_until = 0.0
        self.warp: ScreenWarp | None = None
        self.score = float("nan")
        self.live = None                                     # newest camera frame (hello / check)
        self.result: Result | None = None
        self.settler = None
        self.snap_status, self.snap_progress = "waiting", 0.0
        w, h = screen.get_size()
        self.game_full = pygame.transform.scale(to_surface(obs), (w, h))
        self.game_top = pygame.transform.scale(to_surface(obs[:112]), (w, h // 2))
        if corners is not None:                              # known corners: straight to the check
            frame, _ = stream.read()
            self._use_corners(check_corners(corners), frame.shape)
        else:
            self.go("hello")

    # ---- flow
    @property
    def t(self) -> float:
        return self.clock() - self.t0

    def go(self, step: str) -> None:
        self.step = step
        self.note = ""
        if step == "snap":
            self.settler = Settler(self.stream, self.clock(), *self.settle)
            self.snap_status, self.snap_progress = "waiting", 0.0
        elif step == "corners":
            self.points = []
        self.buttons = self._buttons()

    def say(self, msg: str, seconds: float = 3.0) -> None:
        self.note, self.note_until = msg, self.t + seconds

    def retake(self) -> None:
        self.still = self.still_surf = None
        self.go("snap")

    def undo(self) -> None:
        if self.points:
            self.points.pop()
        else:
            self.go("review")

    def finish(self) -> None:
        self.result = Result(self.warp.corners, self.warp, self.score)
        self.step = "done"

    def _use_corners(self, corners, frame_shape) -> None:
        width = np.linalg.norm(corners[1] - corners[0])
        self.warp = ScreenWarp(corners, frame_shape, supersample=int(np.clip(round(width / 256), 1, 4)))
        self.score = float("nan")
        self.go("check")

    def _buttons(self) -> list[Button]:
        K = pygame
        return {
            "hello": [Button("I'm ready!", (K.K_RETURN, K.K_KP_ENTER), "Enter", MINT, lambda: self.go("snap"))],
            "snap": [Button("Try again", (K.K_r,), "R", BUTTER, self.retake)],
            "review": [Button("Retake", (K.K_r, K.K_SPACE), "R", PINK, self.retake),
                       Button("Looks good!", (K.K_RETURN, K.K_KP_ENTER), "Enter", MINT, lambda: self.go("corners"))],
            "corners": [Button("Undo", (K.K_BACKSPACE,), "⌫", BUTTER, self.undo),
                        Button("Retake photo", (K.K_SPACE,), "Space", PINK, self.retake)],
            "check": [Button("Retake photo", (K.K_r,), "R", PINK, self.retake),
                      Button("Fix corners", (K.K_c,), "C", BUTTER,
                             lambda: self.go("corners") if self.still is not None else self.retake()),
                      Button("Start!", (K.K_RETURN, K.K_KP_ENTER), "Enter", MINT, self.finish)],
        }.get(self.step, [])

    # ---- events
    def handle(self, event) -> None:
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            raise SetupCancelled("camera setup cancelled")
        if event.type == pygame.MOUSEMOTION:
            self.mouse = event.pos
        if event.type == pygame.KEYDOWN:
            for b in self.buttons:
                if event.key in b.keys:
                    b.action()
                    return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for b in self.buttons:
                if b.rect.collidepoint(event.pos):
                    b.action()
                    return
            if self.step == "corners":
                self._click_corner(event.pos)

    def _click_corner(self, pos) -> None:
        scale, rect = self._still_rect()
        if not rect.collidepoint(pos):
            return
        self.points.append(((pos[0] - rect.x) / scale, (pos[1] - rect.y) / scale))
        if len(self.points) == 4:
            try:
                corners = check_corners(self.points)
            except ValueError:
                self.points = []
                self.say("Oops! Go clockwise from the top-left corner. Let's try again :)", 4)
                return
            self._use_corners(corners, self.still.shape)

    # ---- per-frame work
    def update(self) -> None:
        if self.step == "hello":
            self.live = self.stream.read()[0]
        elif self.step == "snap":
            status, still, progress = self.settler.poll(self.clock())
            self.snap_status, self.snap_progress = status, progress
            if status == "ready":
                self.still = still
                self.still_surf = to_surface(still)
                self.go("review")
        elif self.step == "check":
            self.live = self.warp(self.stream.read()[0])
            now = screen_match(self.obs, self.live)
            self.score = now if math.isnan(self.score) else 0.8 * self.score + 0.2 * now

    def run(self, fps: int = 30) -> Result:
        while self.step != "done":
            for event in pygame.event.get():
                self.handle(event)
            if self.step == "done":
                break
            self.update()
            self.draw()
            pygame.display.flip()
            sleep(1 / fps)
        return self.result

    # ---- drawing
    def draw(self) -> None:
        getattr(self, f"_draw_{self.step}")()
        if self.note and self.t < self.note_until:
            w, h = self.screen.get_size()
            surf = font(19).render(self.note, True, INK)
            box = surf.get_rect(midbottom=(w // 2, h - 84)).inflate(28, 16)
            card(self.screen, box, BUTTER, radius=16)
            self.screen.blit(surf, surf.get_rect(center=box.center))

    def _header(self, title, subtitle="") -> pygame.Rect:
        w, _ = self.screen.get_size()
        self.screen.fill(CREAM)
        index = {"hello": 0, "snap": 1, "review": 1, "corners": 2, "check": 3}[self.step]
        x = 24
        for i, name in enumerate(STEPS):                     # progress pills
            done, here = i < index, i == index
            label = font(14).render(("✓ " if done else f"{i + 1} ") + name, True, INK if here or done else SOFT_INK)
            pill = label.get_rect(topleft=(x, 14)).inflate(18, 8)
            pill.topleft = (x, 12)
            pygame.draw.rect(self.screen, MINT if done else (PINK if here else WHITE), pill, border_radius=14)
            self.screen.blit(label, label.get_rect(center=pill.center))
            x = pill.right + 8
        text(self.screen, title, (24, 50), 30)
        if subtitle:
            text(self.screen, subtitle, (24, 88), 18, SOFT_INK, bold=False)
        return pygame.Rect(0, 0, w, 120)

    def _footer(self, pulse=None) -> pygame.Rect:
        w, h = self.screen.get_size()
        area = pygame.Rect(24, h - 76, w - 48, 64)
        layout_buttons(self.buttons, area)
        for b in self.buttons:
            b.draw(self.screen, self.mouse, pulse=b is pulse, t=self.t)
        return area

    def _draw_hello(self) -> None:
        w, h = self.screen.get_size()
        self._header("Hi! Let's set up your camera", "Snappy will help the copilot see the game.")
        draw_mascot(self.screen, (w - 90, 70), 90, "happy", self.t)
        view = pygame.Rect(24, 130, w * 0.55, h - 130 - 96)
        card(self.screen, view.inflate(12, 12))
        if self.live is not None:
            _, rect = fit(self.live.shape[1::-1], view)
            self.screen.blit(pygame.transform.smoothscale(to_surface(self.live), rect.size), rect)
        text(self.screen, "live camera", (view.x + 12, view.bottom - 30), 14, WHITE)
        x, y = view.right + 28, view.y + 4
        text(self.screen, "Quick checklist", (x, y), 22)
        tips = [("Phone on its stand,", "sideways (landscape)"),
                ("Pointing at this screen,", "the whole window visible"),
                ("Center Stage off", "(Video Effects, menu bar)"),
                ("Don't move the phone", "once we've started!")]
        for i, (a, b) in enumerate(tips):
            cy = y + 52 + i * 62
            pygame.draw.circle(self.screen, CORNER_COLORS[i], (x + 12, cy + 12), 12)
            text(self.screen, str(i + 1), (x + 12, cy + 12), 16, INK, "center")
            text(self.screen, a, (x + 34, cy), 17)
            text(self.screen, b, (x + 34, cy + 22), 15, SOFT_INK, bold=False)
        self._footer(pulse=self.buttons[0])

    def _draw_snap(self) -> None:
        w, h = self.screen.get_size()
        self.screen.blit(self.game_full, (0, 0))             # what the camera must film
        status = self.snap_status
        msg, sub, mood = {
            "waiting": ("Waking up the camera...", "Is the phone unlocked and close by?", "wait"),
            "settling": ("Hold still... taking a photo!", "Showing the game to the camera", "wow"),
            "dark": ("The picture is all black", "Is the lens covered or facing away? Then: Try again", "worried"),
            "frozen": ("The camera picture is frozen", "Check the phone isn't paused, then: Try again", "worried"),
        }.get(status, ("", "", "happy"))
        pill = pygame.Rect(0, 0, min(w - 40, 560), 92)
        pill.midbottom = (w // 2, h - 16)
        card(self.screen, pill, CREAM, radius=30)
        draw_mascot(self.screen, (pill.x + 52, pill.centery), 62, mood, self.t)
        text(self.screen, msg, (pill.x + 100, pill.y + 16), 21)
        text(self.screen, sub, (pill.x + 100, pill.y + 44), 15, SOFT_INK, bold=False)
        if status in ("settling", "waiting"):
            bar = pygame.Rect(pill.x + 100, pill.bottom - 18, pill.w - 130, 8)
            pygame.draw.rect(self.screen, WHITE, bar, border_radius=4)
            fill = bar.copy()
            fill.w = max(8, round(bar.w * self.snap_progress))
            pygame.draw.rect(self.screen, PINK, fill, border_radius=4)
            for b in self.buttons:
                b.rect = pygame.Rect(0, 0, 0, 0)            # no button while it works
        else:
            area = pygame.Rect(pill.right - 170, pill.y - 70, 160, 60)
            layout_buttons(self.buttons, area)
            for b in self.buttons:
                b.draw(self.screen, self.mouse, t=self.t)

    def _still_rect(self) -> tuple[float, pygame.Rect]:
        w, h = self.screen.get_size()
        return fit(self.still.shape[1::-1], pygame.Rect(24, 124, w - 48, h - 124 - 92))

    def _draw_review(self) -> None:
        self._header("Here's what your camera sees!", "Can you see the whole game in the photo?")
        draw_mascot(self.screen, (self.screen.get_width() - 90, 70), 90, "happy", self.t)
        _, rect = self._still_rect()
        card(self.screen, rect.inflate(12, 12))
        self.screen.blit(pygame.transform.smoothscale(self.still_surf, rect.size), rect)
        self._footer(pulse=self.buttons[-1])

    def _draw_corners(self) -> None:
        n = len(self.points)
        name = CORNER_NAMES[min(n, 3)]
        self._header(f"Click the {name.upper()} corner",f"Corner {n + 1} of 4  •  "
                     "the edge of the game picture, not the monitor")
        w, _ = self.screen.get_size()
        self._draw_corner_guide(pygame.Rect(w - 140, 42, 112, 72), n)
        scale, rect = self._still_rect()
        card(self.screen, rect.inflate(12, 12))
        self.screen.blit(pygame.transform.smoothscale(self.still_surf, rect.size), rect)
        pts = [(rect.x + x * scale, rect.y + y * scale) for x, y in self.points]
        if self.mouse and rect.collidepoint(self.mouse) and pts:
            pygame.draw.aaline(self.screen, CORNER_COLORS[n % 4], pts[-1], self.mouse)
            if n == 3:
                pygame.draw.aaline(self.screen, CORNER_COLORS[0], self.mouse, pts[0])
        if len(pts) > 1:
            pygame.draw.lines(self.screen, WHITE, False, pts, 3)
        for i, p in enumerate(pts):
            pygame.draw.circle(self.screen, WHITE, p, 11)
            pygame.draw.circle(self.screen, CORNER_COLORS[i], p, 8)
            text(self.screen, str(i + 1), p, 12, INK, "center")
        if rect.collidepoint(self.mouse):
            self._draw_loupe(rect, scale, CORNER_COLORS[n % 4])
        self._footer()

    def _draw_corner_guide(self, box: pygame.Rect, n: int) -> None:
        """A mini screen with the 4 corners: done ones ticked, the next one pulsing."""
        pygame.draw.rect(self.screen, INK, box, border_radius=8)
        pygame.draw.rect(self.screen, SKY, box.inflate(-10, -10), border_radius=4)
        spots = [box.topleft, box.topright, box.bottomright, box.bottomleft]
        for i, p in enumerate(spots):
            if i < n:
                pygame.draw.circle(self.screen, MINT, p, 9)
                text(self.screen, "✓", p, 12, INK, "center")
            elif i == n:
                r = 9 + 3 * math.sin(self.t * 6)
                pygame.draw.circle(self.screen, CORNER_COLORS[i], p, r)
                text(self.screen, str(i + 1), p, 12, INK, "center")
            else:
                pygame.draw.circle(self.screen, WHITE, p, 7)

    def _draw_loupe(self, rect: pygame.Rect, scale: float, color) -> None:
        """A round magnifier next to the mouse, on the full-resolution still."""
        mx, my = self.mouse
        cx, cy = (mx - rect.x) / scale, (my - rect.y) / scale        # camera pixels
        half = LOUPE_RADIUS / LOUPE_ZOOM
        src = pygame.Rect(round(cx - half), round(cy - half), round(2 * half), round(2 * half))
        crop = pygame.Surface(src.size)
        crop.fill(INK)
        crop.blit(self.still_surf, (0, 0), src)
        zoom = pygame.transform.scale(crop, (2 * LOUPE_RADIUS, 2 * LOUPE_RADIUS))
        mask = pygame.Surface(zoom.get_size(), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (LOUPE_RADIUS, LOUPE_RADIUS), LOUPE_RADIUS)
        zoom = zoom.convert_alpha()
        zoom.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        w, h = self.screen.get_size()
        lx = mx + 30 if mx + 30 + 2 * LOUPE_RADIUS < w else mx - 30 - 2 * LOUPE_RADIUS
        ly = min(max(my - LOUPE_RADIUS, 0), h - 2 * LOUPE_RADIUS)
        self.screen.blit(zoom, (lx, ly))
        c = (lx + LOUPE_RADIUS, ly + LOUPE_RADIUS)
        pygame.draw.circle(self.screen, WHITE, c, LOUPE_RADIUS, 4)
        pygame.draw.circle(self.screen, color, c, LOUPE_RADIUS + 2, 2)
        pygame.draw.line(self.screen, color, (c[0] - 10, c[1]), (c[0] + 10, c[1]), 2)
        pygame.draw.line(self.screen, color, (c[0], c[1] - 10), (c[0], c[1] + 10), 2)

    def _draw_check(self) -> None:
        w, h = self.screen.get_size()
        half = h // 2
        self.screen.fill(CREAM)
        self.screen.blit(self.game_top, (0, 0))              # exactly as in the photo: the camera films it
        ok = not math.isnan(self.score) and self.score >= MATCH_OK
        panel = pygame.Rect(0, half, w, h - half)
        pygame.draw.rect(self.screen, CREAM, panel)
        pygame.draw.line(self.screen, MINT if ok else PINK, (0, half), (w, half), 4)
        view_box = pygame.Rect(20, half + 34, w * 0.5, panel.h - 34 - 92)
        text(self.screen, "What the copilot sees", (view_box.x, half + 10), 16, SOFT_INK)
        if self.live is not None:
            _, rect = fit((256, 112), view_box)
            card(self.screen, rect.inflate(10, 10), MINT if ok else PINK, radius=12)
            self.screen.blit(pygame.transform.scale(to_surface(self.live[:112]), rect.size), rect)
        x = view_box.right + 30
        draw_mascot(self.screen, (x + 40, half + 66), 72, "happy" if ok else "worried", self.t)
        text(self.screen, "Perfect match!" if ok else "Hmm, not quite...", (x + 92, half + 36), 22)
        text(self.screen, "Press Start when ready" if ok else "Fix the corners or retake", (x + 92, half + 64),
             15, SOFT_INK, bold=False)
        meter = pygame.Rect(x, half + 116, w - x - 24, 18)
        pygame.draw.rect(self.screen, WHITE, meter, border_radius=9)
        level = 0.0 if math.isnan(self.score) else float(np.clip(self.score, 0, 1))
        fill = meter.copy()
        fill.w = max(18, round(meter.w * level))
        pygame.draw.rect(self.screen, MINT if ok else PINK, fill, border_radius=9)
        tick = meter.x + round(meter.w * MATCH_OK)
        pygame.draw.line(self.screen, INK, (tick, meter.y - 4), (tick, meter.bottom + 4), 2)
        text(self.screen, f"match {level:.0%}", (meter.x, meter.bottom + 6), 13, SOFT_INK, bold=False)
        self._footer(pulse=self.buttons[-1] if ok else None)


def setup_camera(screen, obs, stream, corners=None, **kw) -> Result:
    """Run the setup screen in ``screen`` (already open) and return the registration."""
    return CameraSetup(screen, obs, stream, corners=corners, **kw).run()
