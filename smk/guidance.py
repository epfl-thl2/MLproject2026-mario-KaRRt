"""Guidance layer: per-frame perception -> spoken messages.

This module is the interface between the vision model (Rita), the live loop / TTS (Rihab) and
the evaluation (Kenza). See docs/07_guidance.md.

    model or oracle  --Perception-->  GuidancePolicy  --Message(token)-->  TTS / audio-only driver

* ``Perception`` is what the policy needs each step (~15 Hz). The vision model fills it from its
  heads; ``smk.oracle.OracleLabeler`` fills it from RAM (perfect perception, upper bound).
* ``Message`` carries a **token** from a fixed vocabulary (``TOKENS``) with a priority. TTS only
  sees tokens (``Message.text`` is the default English phrasing); the audio-only driver acts on
  tokens. So the same policy drives the live demo and the closed-loop evaluation.

The policy is deliberately rule-based and explicit: its job is *when* to say *what*
(priorities, persistence, cooldowns, no contradictions), not perception.
"""
from __future__ import annotations

from dataclasses import dataclass, field

STRAIGHT, LEFT, RIGHT, SHARP_LEFT, SHARP_RIGHT = range(5)   # = smk.labels.TURN_CLASSES order


@dataclass
class Perception:
    """What the guidance policy needs at time ``t`` (seconds).

    turn_class_*     class indices (STRAIGHT, LEFT, RIGHT, SHARP_LEFT, SHARP_RIGHT) at 8 / 16 / 32 tiles
    warning_p        probability that a turn starts in 1-3 s (model: sigmoid of the turn_warning head)
    wrong_way_p      probability of driving the wrong way
    road_margin      tiles to the nearest non-road tile (> 0 on road, < 0 off road)
    steer_side       which way to steer to get back to the line: -1 left, +1 right, 0 unknown
                     (sign of the bearing to the line 8 tiles ahead, label ``steer_to_line_8``)
    next_turn_dir    direction of the next turn (-1 / +1, 0 unknown; label ``next_turn_dir``)
    next_turn_angle  its total angle in radians (0 unknown; label ``next_turn_angle``)
    steer_angle      bearing to the line 8 tiles ahead, radians (+ = right; label ``steer_to_line_8``;
                     None if the model has no such head -> no heading corrections)
    moving           kart is moving (no turn instructions while standing, e.g. the countdown);
                     oracle: speed > 2 tiles/s; live loop: e.g. from frame differences
    """
    t: float
    turn_class_8: int
    turn_class_16: int
    turn_class_32: int
    warning_p: float
    wrong_way_p: float
    road_margin: float
    steer_side: int = 0
    next_turn_dir: int = 0
    next_turn_angle: float = 0.0
    moving: bool = True
    steer_angle: float | None = None
    track_heading: float | None = None   # turn (rad, + = right) that points the kart along the track, from the
                                         # game (live camera mode); with coach, guides the way back after a wrong way


@dataclass(frozen=True)
class Token:
    name: str
    priority: int      # 0 = most urgent
    text: str
    direction: int = 0  # -1 left, +1 right, 0 none
    sharp: bool = False


def _tokens():
    t = [
        Token("WRONG_WAY", 0, "Wrong way! Turn around."),
        Token("BACK_LEFT", 1, "Back left!", -1),
        Token("BACK_RIGHT", 1, "Back right!", +1),
        Token("NUDGE_LEFT", 1, "Bit left.", -1),
        Token("NUDGE_RIGHT", 1, "Bit right.", +1),
        Token("LEFT_NOW", 2, "Left!", -1),
        Token("RIGHT_NOW", 2, "Right!", +1),
        Token("SHARP_LEFT_NOW", 2, "Hard left!", -1, True),
        Token("SHARP_RIGHT_NOW", 2, "Hard right!", +1, True),
        Token("LEFT_SOON", 3, "Left turn ahead.", -1),
        Token("RIGHT_SOON", 3, "Right turn ahead.", +1),
        Token("SHARP_LEFT_SOON", 3, "Sharp left ahead, slow down.", -1, True),
        Token("SHARP_RIGHT_SOON", 3, "Sharp right ahead, slow down.", +1, True),
        Token("STRAIGHT", 3, "Straight."),
        Token("NICE", 4, "Nice turn!"),
        # coach mode only (GuidancePolicy(coach=True)): the end of a turn and reassurance
        Token("ENOUGH_LEFT", 2, "Enough left."),
        Token("ENOUGH_RIGHT", 2, "Enough right."),
        Token("GOOD", 4, "Good, straight."),
        # coach mode with the game's heading (Perception.track_heading): the way back after a wrong way
        Token("TURN_BACK_LEFT", 0, "Wrong way! Turn left.", -1),
        Token("TURN_BACK_RIGHT", 0, "Wrong way! Turn right.", +1),
        Token("BACK_ON_TRACK", 0, "Stop! Back on track."),
    ]
    return {x.name: x for x in t}


TOKENS = _tokens()

# --- timing parameters (seconds) -------------------------------------------------------------
WORD_TIME, SPEECH_OVERHEAD = 0.32, 0.15   # speech duration estimate: words * WORD_TIME + overhead
MIN_GAP = 0.25            # silence between two messages
TONE_GAP = 0.1            # silence between two tones
PERSIST = 2               # a condition must hold for this many consecutive steps (anti-flicker)
WRONG_WAY_PERSIST = 0.6   # seconds of wrong_way_p > 0.5 before warning
CORRECT_ANGLE = 0.44      # rad (25 deg): heading this far off the line -> corrective nudge
FEWER_CUES_ANGLE = 0.70   # rad (40 deg): with fewer_cues, below this a nudge toward the next turn is skipped
CONTRADICTION_WINDOW = 0.5  # no opposite-direction turn message within this time
COOLDOWN = {"WRONG_WAY": 3.0, "BACK": 1.5, "NUDGE": 0.9, "NOW": 1.2, "SOON": 3.0,
            "STRAIGHT": 2.0, "NICE": 8.0, "ENOUGH": 1.5, "GOOD": 3.0,
            "TURN_BACK": 0.0, "BACK_ON_TRACK": 0.0}
SOON_MEMORY = 6.0         # a SOON is not repeated for the same direction within this time
SHARP_NEXT_TURN = 1.57    # rad: an upcoming turn of >= 90 deg is announced as sharp
NICE_EVERY = 3            # praise every n-th clean turn
# --- coach mode (live play by a person; not the evaluated policy) ------------------------------
# A blind player asked to know when to stop turning, to hear that things are fine, and not to get
# several conflicting cues in a second. Needs the model's steer_to_line_8 (``steer_angle``).
ENOUGH_ARM = 0.35         # rad (20 deg): after "turn now", the line ahead swings this far to the turn side...
ENOUGH_ANGLE = 0.12       # rad (7 deg): ...then back within this (or past it): "Enough left/right"
GOOD_AFTER = 4.0          # seconds without any message before "Good, straight" on a straight, on the line
                          # (or CALM_GAP after a correction or "Enough", once the kart is on the line and
                          # the road has been straight for STRAIGHT_HOLD)
GOOD_ANGLE = 0.2          # rad: "on the line" for GOOD
CALM_GAP = 1.0            # seconds between two messages of different kinds (wrong way excepted), except a
                          # turn cue after a beep or after a message the same way: beeps held back "Left!" until
                          # the kart was in the turn (live runs, Dec 15)
CALM_CONTRADICTION = 1.5  # no opposite-direction turn message within this time
VETO_ANGLE = 0.44         # rad (25 deg): see GuidancePolicy._contradicted
ON_TRACK_ANGLE = 0.5      # rad (30 deg): turning back, facing the track within this -> "Stop! Back on track"
KEEP_TURNING_EVERY = 1.2  # s: while turning back, a beep (BACK_LEFT / BACK_RIGHT) to the turning side
SWITCH_SIDE = 2.09        # rad (120 deg): turning back, once the other side needs less than this -> switch
                          # (not at 180 deg, where a few degrees either way would flip the instruction)
STRAIGHT_HOLD = 0.5       # seconds the road must stay straight (16 and 32 tiles) before "Straight":
                          # without it "Straight" could come 0.3 s before the next turn (Dec 13)


def speech_duration(token: Token) -> float:
    return len(token.text.split()) * WORD_TIME + SPEECH_OVERHEAD


# --- stereo tone cues (docs/07_guidance.md, section 7) ----------------------------------------
# With ``GuidancePolicy(tones=True)`` the steering tokens are rendered as short stereo-panned
# tones instead of speech; anticipation, wrong-way and fun stay spoken. Tones and speech use two
# separate audio channels (a tone can play over speech). Spec for the audio stage, per token:
# (pan -1 left / +1 right, frequency Hz, beeps, seconds total).
TONE_FAMILIES = ("NOW", "NUDGE", "BACK")
TONE_SPEC = {
    "NUDGE_LEFT": (-1, 660, 1, 0.08), "NUDGE_RIGHT": (+1, 660, 1, 0.08),
    "BACK_LEFT": (-1, 440, 2, 0.15), "BACK_RIGHT": (+1, 440, 2, 0.15),
    "LEFT_NOW": (-1, 880, 1, 0.12), "RIGHT_NOW": (+1, 880, 1, 0.12),
    "SHARP_LEFT_NOW": (-1, 880, 2, 0.20), "SHARP_RIGHT_NOW": (+1, 880, 2, 0.20),
}


def is_tone(name: str) -> bool:
    return _family(name) in TONE_FAMILIES


def _family(name):
    for fam in ("WRONG_WAY", "TURN_BACK", "BACK_ON_TRACK", "BACK", "NUDGE", "NOW", "SOON", "STRAIGHT", "NICE",
                "ENOUGH", "GOOD"):
        if fam in name:
            return fam
    return name


@dataclass
class Message:
    token: Token
    t: float              # when speech starts
    duration: float
    modality: str = "speech"   # "speech" or "tone"

    @property
    def end(self):
        return self.t + self.duration


@dataclass
class GuidancePolicy:
    """Stateful rule-based policy. Call ``step(perception)`` at a fixed rate; it returns the
    message to start speaking now (or None). Higher-priority messages interrupt lower ones."""
    enable_fun: bool = True
    tones: bool = False                                  # steering tokens as stereo tones
    now_horizon: int = 32                                # tiles: horizon that triggers NOW (8/16/32)
    speaking: Message | None = None
    toning: Message | None = None                        # tone channel (only used if tones)
    _last_said: dict = field(default_factory=dict)       # token family/name -> time
    _streak: dict = field(default_factory=dict)          # candidate token -> consecutive steps
    _wrong_since: float | None = None
    _last_dir: tuple = (0, -1e9)                        # (direction, time) of last directional turn msg
    _now_dir: int = 0                                   # direction of the announced current turn
    _turn_clean: bool = True
    _clean_turns: int = 0
    _soon_said_for: tuple = (0, -1e9)                   # (direction, time) of the pending SOON
    _pending_nice: bool = False
    log: list = field(default_factory=list)
    fewer_cues: bool = False                             # live-demo option: fewer nudges, no gentle SOON
    straight_hold: float = STRAIGHT_HOLD                 # 0 = the rule before Dec 13
    speak_unannounced: bool = True                       # tones: speak a NOW whose turn had no SOON
    _straight_since: float | None = None
    coach: bool = False                                  # live: "Enough left/right", "Good, straight", calmer
    _enough_armed: bool = False                          # the kart had to turn since the last NOW
    _last_msg: tuple = ("", -1e9, 0)                    # (family, time, side) of the last message, any channel
    _first_t: float | None = None                        # time of the first step (coach)
    _turn_back: int = 0                                  # coach + track_heading: side of the turn back, 0 = none
    _keep_turning_t: float = -1e9

    # ---- candidate messages from the current perception, most urgent first ------------------
    # Timing: "NOW" must reach the player ~1.3 s before the turn (speech + reaction), i.e. ~25
    # tiles ahead at full speed, so it is triggered from the 32-tile horizon. "SOON" comes from
    # the 1-3 s warning. Each turn is announced once; "STRAIGHT" closes it.
    def _candidates(self, p: Perception):
        out = []
        backwards = p.wrong_way_p > 0.5
        if backwards:
            self._wrong_since = p.t if self._wrong_since is None else self._wrong_since
            if p.t - self._wrong_since >= WRONG_WAY_PERSIST:
                out.append("WRONG_WAY")
            if self.fewer_cues or self.coach:
                # turn messages would contradict the U-turn. Not the default: in the closed loop
                # (Dec 9, 11 tracks x 3 seeds) it cost 0.09 laps with speech, 0.06 with tones
                return out
        else:
            self._wrong_since = None
        c32, c16 = getattr(p, f"turn_class_{self.now_horizon}"), p.turn_class_16
        straight = c32 == STRAIGHT and c16 == STRAIGHT
        self._straight_since = (p.t if self._straight_since is None else self._straight_since) if straight else None
        # No "near the edge" nudge: the oracle's road margin is a distance between tile centres,
        # >= 1 on road, so a "< 1 tile from the edge" rule never fired for it (only for a model's
        # continuous margin). Making it fire (1.25 / 1.5) cost 0.05 laps in the closed loop (Dec 9).
        angle = abs(p.steer_angle) if p.moving and p.steer_angle is not None else 0.0
        needs_nudge = angle > CORRECT_ANGLE
        if self.fewer_cues and needs_nudge and angle <= FEWER_CUES_ANGLE:
            # moderately off the line: skip a nudge toward an upcoming turn, the turn cue covers it
            upcoming = p.next_turn_dir or (0 if c32 == STRAIGHT else (1 if c32 in (RIGHT, SHARP_RIGHT) else -1))
            needs_nudge = p.steer_side != upcoming
        if backwards:
            pass        # facing backwards: the bearing to the line ahead is ~180 deg, its sign arbitrary
        elif p.road_margin < 0 and p.steer_side:
            out.append("BACK_RIGHT" if p.steer_side > 0 else "BACK_LEFT")
        elif p.steer_side and needs_nudge:
            out.append("NUDGE_RIGHT" if p.steer_side > 0 else "NUDGE_LEFT")
        if not p.moving:
            pass
        elif c32 != STRAIGHT:
            direction = +1 if c32 in (RIGHT, SHARP_RIGHT) else -1
            if direction != self._now_dir and not self._contradicted(p, direction):
                sharp = c32 in (SHARP_LEFT, SHARP_RIGHT) or c16 in (SHARP_LEFT, SHARP_RIGHT) or \
                    (p.next_turn_dir == direction and abs(p.next_turn_angle) >= SHARP_NEXT_TURN
                     and p.warning_p > 0.5)
                out.append(("SHARP_" if sharp else "") + ("RIGHT" if direction > 0 else "LEFT") + "_NOW")
        elif self._now_dir and c16 == STRAIGHT:
            if p.t - self._straight_since >= self.straight_hold - 1e-9:   # nothing else until then
                out.append("STRAIGHT")
        elif p.warning_p > 0.5:
            direction = p.next_turn_dir or (0 if c16 == STRAIGHT else (+1 if c16 in (RIGHT, SHARP_RIGHT) else -1))
            if direction:
                sharp = (abs(p.next_turn_angle) >= SHARP_NEXT_TURN
                         or (self.fewer_cues and c16 in (SHARP_LEFT, SHARP_RIGHT)))
                if sharp or not self.fewer_cues:
                    out.append(("SHARP_" if sharp else "") + ("RIGHT" if direction > 0 else "LEFT") + "_SOON")
        if self.coach:
            if "STRAIGHT" in out and p.steer_angle is not None and angle < GOOD_ANGLE:
                out[out.index("STRAIGHT")] = "GOOD"      # the turn is over and the kart is on the line
            out += self._coach_candidates(p, straight, angle)
        return sorted(out, key=lambda n: TOKENS[n].priority)

    def _contradicted(self, p: Perception, direction: int) -> bool:
        """Coach mode: a turn cue the model contradicts itself on: its 8-tile class names that side,
        but its bearing to the line 8 tiles ahead points the other way by more than VETO_ANGLE. A turn
        within 8 tiles puts the line 8 tiles ahead on its side, so one of the two heads is wrong; in the
        live runs (Dec 15) it was the class: "Right!" twice on left turns."""
        c8 = p.turn_class_8
        side8 = 0 if c8 == STRAIGHT else (1 if c8 in (RIGHT, SHARP_RIGHT) else -1)
        return (self.coach and p.steer_angle is not None and side8 == direction
                and p.steer_angle * direction < -VETO_ANGLE)

    def _coach_candidates(self, p: Perception, straight: bool, angle: float):
        """"Enough left/right" once the kart points back at the line after a turn it had to steer
        into (which ends the turn); "Good, straight" on a straight, on the line, after "Enough", a
        correction or GOOD_AFTER s of silence."""
        out = []
        if self._first_t is None:
            self._first_t = p.t                          # a quiet stretch starts with the race at the earliest
        if p.steer_angle is None or not p.moving:
            return out
        d = self._now_dir
        if d and not self._enough_armed and p.steer_angle * d > ENOUGH_ARM:
            self._enough_armed = True
        elif d and self._enough_armed and p.steer_angle * d < ENOUGH_ANGLE:
            out.append("ENOUGH_RIGHT" if d > 0 else "ENOUGH_LEFT")
        last_fam, last_t, _ = self._last_msg
        last_t = max(last_t, self._first_t)
        quiet = p.t - last_t >= (CALM_GAP if last_fam in ("NUDGE", "BACK", "ENOUGH") else GOOD_AFTER)
        held = straight and p.t - self._straight_since >= self.straight_hold - 1e-9
        if held and not d and p.road_margin >= 0 and angle < GOOD_ANGLE and quiet:
            out.append("GOOD")
        return out

    def _as_tone(self, tok, t):
        """With tones, steering tokens are tones, except (``speak_unannounced``) a turn-now cue
        whose turn got no spoken warning: it is spoken, so every turn is said at least once (e.g.
        a right turn right after a left one, too close for a SOON: only a beep before Dec 13)."""
        if not (self.tones and is_tone(tok.name)):
            return False
        if self.speak_unannounced and _family(tok.name) == "NOW":
            soon_dir, soon_t = self._soon_said_for
            return soon_dir == tok.direction and t - soon_t < SOON_MEMORY
        return True

    def _allowed(self, name, t):
        tok = TOKENS[name]
        fam = _family(name)
        if t - self._last_said.get(name, -1e9) < COOLDOWN[fam]:
            return False
        soon_dir, soon_t = self._soon_said_for
        if fam == "SOON" and soon_dir == tok.direction and t - soon_t < SOON_MEMORY:
            return False                                 # already announced this turn
        last_dir, last_t = self._last_dir
        window = CALM_CONTRADICTION if self.coach else CONTRADICTION_WINDOW
        if tok.priority >= 2 and tok.direction and last_dir and tok.direction != last_dir \
                and t - last_t < window:
            return False
        if self.coach and fam != "WRONG_WAY":
            last_fam, last_msg_t, last_side = self._last_msg
            # a turn cue is never held back by a correction beep (a 0.1 s tone), nor by a message the same way
            agrees = fam == "NOW" and (tok.direction == last_side or last_fam in ("NUDGE", "BACK"))
            if fam != last_fam and not agrees and t - last_msg_t < CALM_GAP:
                return False                             # one kind of message at a time
            if fam in ("NUDGE", "BACK") and last_side == -tok.direction and t - last_msg_t < CALM_CONTRADICTION:
                return False                             # no left beep then right beep; a turn cue still goes
        return True

    def _turning_back(self, p: Perception):
        """Coach mode with the game's heading: after a wrong way (WRONG_WAY_PERSIST s of wrong_way_p
        > 0.5), say which way to turn ("Wrong way! Turn left.", the shorter way round), beep that side
        every KEEP_TURNING_EVERY s while turning, and "Stop! Back on track." once the kart faces the
        track within ON_TRACK_ANGLE. Returns (handled, message): while handled, no other cue is given."""
        need = p.track_heading                            # + = turn right to face along the track
        if not self._turn_back:
            if p.wrong_way_p > 0.5:
                self._wrong_since = p.t if self._wrong_since is None else self._wrong_since
                if p.t - self._wrong_since >= WRONG_WAY_PERSIST:
                    self._turn_back = 1 if need >= 0 else -1
                    return True, self._say(TOKENS["TURN_BACK_RIGHT" if self._turn_back > 0 else "TURN_BACK_LEFT"], p.t)
                return False, None
            self._wrong_since = None
            return False, None
        if abs(need) < ON_TRACK_ANGLE:
            self._turn_back, self._wrong_since, self._now_dir = 0, None, 0
            self._streak = {}
            return True, self._say(TOKENS["BACK_ON_TRACK"], p.t)
        if need * self._turn_back < 0 and abs(need) < SWITCH_SIDE:   # went the long way: the other side is shorter
            self._turn_back = -self._turn_back
            return True, self._say(TOKENS["TURN_BACK_RIGHT" if self._turn_back > 0 else "TURN_BACK_LEFT"], p.t)
        busy = self.speaking is not None and p.t < self.speaking.end + MIN_GAP
        if not busy and p.t - self._keep_turning_t >= KEEP_TURNING_EVERY:
            self._keep_turning_t = p.t
            return True, self._say(TOKENS["BACK_RIGHT" if self._turn_back > 0 else "BACK_LEFT"], p.t)
        return True, None

    def step(self, p: Perception) -> Message | None:
        if self.coach and p.track_heading is not None:
            handled, message = self._turning_back(p)
            if handled:
                return message
        cands = self._candidates(p)
        if self._now_dir:
            self._turn_clean &= p.road_margin >= 0
        self._streak = {n: self._streak.get(n, 0) + 1 for n in cands}   # persistence counters
        busy = self.speaking is not None and p.t < self.speaking.end + MIN_GAP
        for name in cands:
            if self._streak[name] < PERSIST or not self._allowed(name, p.t):
                continue
            tok = TOKENS[name]
            if self._as_tone(tok, p.t):
                if busy and tok.priority > self.speaking.token.priority:
                    continue                              # never over a more urgent spoken message
                if self.toning is None or p.t >= self.toning.end + TONE_GAP \
                        or tok.priority < self.toning.token.priority:
                    return self._say(tok, p.t)
                continue
            if busy and tok.priority >= self.speaking.token.priority:
                continue                                  # wait; only more urgent interrupts
            return self._say(tok, p.t)
        if not busy and not (self.fewer_cues and p.wrong_way_p > 0.5) and self.enable_fun and self._pending_nice:
            self._pending_nice = False
            if p.t - self._last_said.get("NICE", -1e9) >= COOLDOWN["NICE"]:
                return self._say(TOKENS["NICE"], p.t)
        return None

    def _say(self, tok, t):
        if self._as_tone(tok, t):
            msg = Message(tok, t, TONE_SPEC[tok.name][3], "tone")
            self.toning = msg
        else:
            msg = Message(tok, t, speech_duration(tok))
            self.speaking = msg
        self._last_said[tok.name] = t
        fam = _family(tok.name)
        self._last_msg = (fam, t, tok.direction)
        if fam == "TURN_BACK":
            self._keep_turning_t = t
        if fam == "ENOUGH":
            self._enough_armed = False
            self._now_dir = 0                            # the turn is over: a next turn, same side too, is announced
        if tok.direction and tok.priority >= 2:
            self._last_dir = (tok.direction, t)
        if fam == "SOON":
            self._soon_said_for = (tok.direction, t)
        if fam == "NOW":
            self._soon_said_for = (0, -1e9)
            self._enough_armed = False
            if not self._now_dir:
                self._turn_clean = True
            self._now_dir = tok.direction
        if fam in ("STRAIGHT", "GOOD"):
            self._now_dir = 0
            if self._turn_clean:
                self._clean_turns += 1
                self._pending_nice = self._clean_turns % NICE_EVERY == 0
        self.log.append(msg)
        return msg
