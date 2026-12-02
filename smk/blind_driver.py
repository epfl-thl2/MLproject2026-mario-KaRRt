"""Audio-only driver: a scripted stand-in for a blind player that acts ONLY on spoken tokens.

It never sees the screen or RAM. It hears each message when the speech ends, reacts after a
random human reaction delay, and follows a simple, explicit interpretation of each token.
The point is not to model a real person precisely, but to have an objective, repeatable way to
ask: does this guidance alone get you round the track? (docs/07_guidance.md)
"""
import numpy as np

from smk.guidance import Message

REACTION_MEAN, REACTION_SD, REACTION_MIN = 0.55, 0.12, 0.25   # seconds (auditory choice reaction)
# Reaction to a lateralised tone (left ear -> steer left). Default: same as speech (conservative,
# isolates the effect of shorter audio). A faster value is a sensitivity check, not a measurement.
TONE_REACTION_FAST = (0.40, 0.10)
TURN_HOLD = {False: 1.6, True: 2.6}       # max seconds a turn is held without "Straight"
GENTLE_DUTY = 0.75                         # fraction of frames steering in a gentle turn
NUDGE_TIME, BACK_TIME, UTURN_TIME, SLOW_TIME = 0.2, 0.35, 1.3, 0.6


class BlindDriver:
    def __init__(self, seed=0, fps=60, throttle=1.0, tone_reaction=(REACTION_MEAN, REACTION_SD)):
        """throttle: fraction of frames with the accelerator held (a cautious player drives slower).
        tone_reaction: (mean, sd) reaction delay to tone cues."""
        self.rng = np.random.default_rng(seed)
        self.tone_reaction = tone_reaction
        self.throttle = throttle
        self.fps = fps
        self.pending = []       # (t_act, Message)
        self.turn = None        # (direction, sharp, t_start)
        self.override = None    # (kind, direction, until)
        self.slow_until = -1.0
        self.heard = 0

    def hear(self, msg: Message):
        mean, sd = self.tone_reaction if msg.modality == "tone" else (REACTION_MEAN, REACTION_SD)
        delay = max(REACTION_MIN, self.rng.normal(mean, sd))
        self.pending.append((msg.end + delay, msg))

    def _apply(self, msg, t):
        tok = msg.token
        name = tok.name
        self.heard += 1
        if name.endswith("_NOW"):
            self.turn = (tok.direction, tok.sharp, t)
        elif name.endswith("_SOON"):
            if tok.sharp:
                self.slow_until = t + SLOW_TIME
        elif name == "STRAIGHT":
            self.turn = None
        elif name.startswith("NUDGE"):
            self.override = ("steer", tok.direction, t + NUDGE_TIME)
        elif name.startswith("BACK"):
            self.override = ("steer", tok.direction, t + BACK_TIME)
        elif name == "WRONG_WAY":
            self.turn = None
            self.override = ("steer", +1, t + UTURN_TIME)

    def buttons(self, t, frame):
        """Buttons to press at time t (frame index for duty cycles)."""
        due = [m for m in self.pending if m[0] <= t]
        self.pending = [m for m in self.pending if m[0] > t]
        for _, msg in sorted(due, key=lambda m: m[0]):
            self._apply(msg, t)
        cruise = (frame % 20) < 20 * self.throttle
        btns = [] if (t < self.slow_until or not cruise) else ["B"]
        if self.override and t < self.override[2]:
            btns.append("RIGHT" if self.override[1] > 0 else "LEFT")
            return btns
        self.override = None
        if self.turn:
            direction, sharp, t0 = self.turn
            if t - t0 > TURN_HOLD[sharp]:
                self.turn = None
            else:
                if sharp or (frame // 4) % 4 < 4 * GENTLE_DUTY:
                    btns.append("RIGHT" if direction > 0 else "LEFT")
                if sharp and (frame // 8) % 2:
                    btns = [b for b in btns if b != "B"]        # feather the throttle in hairpins
        return btns


class NoGuidanceDriver:
    """Baseline: holds the accelerator and never steers."""

    def hear(self, msg):
        pass

    def buttons(self, t, frame):
        return ["B"]
