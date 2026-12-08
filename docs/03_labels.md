# Label generator

*Implements §4 of the [technical assessment](01_technical_assessment.md#4-label-design-for-anticipation). Code: `smk/reference.py`, `smk/labels.py`, `scripts/make_reference.py`, `scripts/make_labels.py`. Tests: `tests/test_labels.py`.*

Labels are computed **from RAM only** (privileged information). The model will only see pixels, so these labels are the "teacher" and do not depend on who was driving.

```bash
.venv/bin/python scripts/make_reference.py --state MarioCircuit1.TimeTrial   # once per track -> references/
.venv/bin/python scripts/make_labels.py data/raw --plot                      # -> data/labels/ (+ QA figures)
.venv/bin/python -m pytest tests
```

## 1. Reference line (one per track)

![Mario Circuit 1 reference](../references/MarioCircuit1.png)

- **Source:** one lap driven by the RAM autopilot (`smk/autopilot.py`, settings tuned to stay on road: 99.8 % of the lap on road surfaces). A clean human lap can be used instead (`--episode … --lap N`).
- **Quality gate:** a lap with < 95 % of frames on road is rejected, so a corner-cutting or crashing lap cannot become the reference.
- **Processing:** resampled every 0.5 tiles, Gaussian-smoothed (σ = 3 tiles) as a closed loop. Arc length `s` starts at the start line and increases in the driving direction.
- **It is a driving line, not the geometric centre of the road** — it takes the inside of corners. An attempt to centre it on the road failed at hairpins (the point order folds back on itself), so it was dropped.
- **Turn events:** regions where the line's heading changes by > 10° over an 8-tile window, same-direction regions < 4 tiles apart merged, turns < 20° in total dropped. Mario Circuit 1 → 7 turns (5 left, 2 right; from a gentle 23° bend to a 145° hairpin).
- Reference files are small and deterministic, so they are committed in `references/`.
- **More quality gates** (added with the other tracks): a lap with a position jump > 2 tiles in one frame (Lakitu respawn) or a single "turn" > 270° (the kart spun) is rejected. Total turning is *not* used as a check: tracks that cross themselves (Mario Circuit 2, Ghost Valley 2, Bowser Castle 2) have a total of 0°, not ±360°.

### Tracks

Start states for all 15 courses available in a new game (Mushroom, Flower and Star cups; the Special Cup is locked) are created by `scripts/make_start_states.py` (Time Trial, Mario, timer at 00"00; each verified by RAM course id and a screenshot). `scripts/make_reference.py --all` then drives each with the autopilot, searching a small grid of autopilot settings when the defaults fail.

| Track | RAM id | Length (tiles) | Turns | Reference lap |
|---|---|---|---|---|
| Mario Circuit 1 | 7 | 346 | 7 (5 L / 2 R) | autopilot, 99.8 % on road |
| Donut Plains 1 | 19 | 475 | 12 (4 L / 8 R) | autopilot, 99.0 % |
| Ghost Valley 1 | 16 | 388 | 8 (6 L / 2 R) | autopilot, 99.9 % |
| Mario Circuit 2 | 15 | 453 | 12 (8 L / 4 R) | autopilot, 97.9 % |
| Choco Island 1 | 18 | 353 | 7 (6 L / 1 R) | autopilot, 100 % |
| Ghost Valley 2 | 1 | 421 | 10 (5 L / 5 R) | autopilot, 96.2 % |
| Bowser Castle 2 | 3 | 659 | 18 (8 L / 10 R) | autopilot, 98.9 % |
| Vanilla Lake 1 | 12 | 318 | 12 (4 L / 8 R) | autopilot, 99.4 % |
| Bowser Castle 1 | 17 | 543 | 10 | Kenza's lap (run 20261202-150343, lap 2), 99.3 % |
| Bowser Castle 3 | 9 | 537 | 10 | Kenza's lap (run 20261202-153934, lap 2), 99.7 % |
| Choco Island 2, Donut Plains 2, Koopa Beach 1, Mario Circuit 3, Mario Circuit 4 | 10, 2, 13, 0, 14 | – | – | **no clean autopilot lap** (stuck, < 95 % on road, or spins): needs a clean human lap, `make_reference.py --episode <run> --lap N` |

Mario Circuit 2's road map shows a gap where the line crosses it; the kart is on road / jump / boost surfaces there (checked), so it is a crossing, not a shortcut.

## 2. Per-frame labels

Units: tiles (1 tile = 8 px; the kart is ~1 tile wide), radians, seconds. Sign: **+ = right / clockwise, − = left**. Geometry labels are `NaN` outside a race (menus).

| Label | Definition | Use |
|---|---|---|
| `s` | Arc length of the kart's projection onto the reference line | progress; split/analysis |
| `lateral_offset` | Signed distance to the line (+ = kart is right of the line) | "drifting left/right" |
| `heading_error` | Kart heading − line heading, wrapped to ±π | misalignment, spins |
| `wrong_way` | \|heading_error\| > 120° or RAM turned-around bit | "wrong way!" |
| `turn_ahead_{8,16,32}` | Line heading at `s + d` − line heading at `s` | **main target**: what the track does ahead |
| `turn_class_{8,16,32}` | `turn_ahead` → straight / left / right / sharp left / sharp right. Thresholds scale with the horizon (team decision Nov 26): turn / sharp = 7.5° / 30° at 8 tiles, 15° / 60° at 16, 30° / 120° at 32 | classification head |
| `steer_needed_{8,16,32}` | Line heading at `s + d` − **kart** heading | align with the line's direction |
| `steer_to_line_{8,16,32}` | Bearing from the kart to the line point `d` tiles ahead − kart heading | get back **to** the line (used by the guidance policy; added Dec 2) |
| `next_turn_dist`, `next_turn_dir`, `next_turn_angle` | Distance along the line to the start of the next turn **whose start is ahead** (while inside a turn: the following one), its direction and total angle | anticipation |
| `in_turn` | Currently inside a turn event | |
| `speed` | Ground speed from RAM positions (tiles/s, 15-frame average) | |
| `time_to_turn` | `next_turn_dist / speed` (capped at 99 s; 99 when stopped) | |
| `turn_warning` | `1 s ≤ time_to_turn ≤ 3 s` | **event target**: "turn coming", fired in time to react |
| `surface_cat` | Road / off-road / hazard, from the RAM surface byte | |
| `road_margin` | Distance to the nearest non-road tile (> 0 on road, < 0 off road) | "approaching the edge" |
| `act_steer`, `act_accel`, `act_brake`, `act_hop` | Player's buttons (steer −1/0/+1) | behaviour-cloning head |
| `racing`, `flags` | In a race; player's "do not learn" flag (Tab) | masks |

**Projection with continuity.** Each frame is matched to the nearest line point that is at most the kart's own movement + 1 tile along the line from the previous match. The whole loop is searched only after a teleport (> 2 tiles in one frame: respawn) or when a point elsewhere is ≥ 8 tiles closer. Until Dec 6 the window was ±30 tiles around the previous match: far from the line (Bowser Castle's wide rooms, karts far off road) several line points are almost equally close, and the match snapped forward or back by up to 30 tiles while the kart barely moved (1–13 times per human Bowser Castle run, also in the closed loop and the bot). Re-labelling changed < 1 % of frames on Kenza's Bowser Castle runs (`turn_class_16` 0.9 % on Bowser Castle 1, 0.04 % on Bowser Castle 3). Progress `s` is monotonic for > 98 % of moving frames on a clean lap (tested). Limit: on the inside of a tight turn the match moves along the line faster than the kart (by R / r for a kart at radius r from the turn's centre, R the line's radius), so at full speed (~0.35 tiles/frame) it keeps up only while r > ~R/4 and otherwise lags until the 8-tile catch-up. On Kenza's 13 runs (Mario Circuit 1, Bowser Castle 1 and 3; 134k frames) it trails the nearest line point by > 0.5 tiles on 6 frames, 3 tiles at most, so the slack stays constant.

**Why "next turn whose start is ahead".** The first version reported the turn you are *in* as the next turn. On back-to-back turns (Mario Circuit 1 has a left followed 4 tiles later by a right) the second turn then never received a warning — caught by the tests. Copilot-wise, "after this left, a right" is exactly what should be said.

## 3. Checks

**Automated** (`tests/test_labels.py`, on a fresh autopilot run): median \|offset\| < 1.5 tiles and \|heading error\| < 10° on a clean lap; no wrong-way frames; progress monotonic; a `turn_warning` in the 4 s before every turn entry; turn classes and wrap-around at the start line on synthetic cases.

**Visual** (`make_labels.py --plot`): example on Kenza's first (messy) run —

- offset and heading error ≈ 0 while following the line, large during the loops in the infield (heading error flips ±π while spinning);
- the 1–3 s warning windows sit just before turns;
- turn class 16 tiles ahead: 35 % straight, 39 % left, 13 % right, 13 % sharp (Mario Circuit 1 is mostly left-handed — class imbalance to keep in mind, and a reason to add tracks or mirror-augment).

## 4. Known limitations / next steps

- Labels refer to the **nearest** point on the line. Far off the line (\|offset\| ≳ 10 tiles, e.g. on the grass infield) "the turn ahead" is ambiguous; `steer_needed_*` and `road_margin` are the meaningful labels there.
- `turn_warning` is true for ~28 % of racing frames on this short, twisty track. Deciding *what to say* and *when* (cool-downs, priorities) belongs to the guidance layer, not the labels.
- Distance horizons (8/16/32 tiles) and thresholds (15°/60°, 1–3 s window) are first guesses in `smk/labels.py`; revisit once we measure human reaction and TTS latency.
- **Perception→action lag analysis** (§4.5 of the assessment) needs more human data; the BC targets are stored unshifted so the lag can be chosen at training time.
- 10 of 15 tracks have a reference (table above); the other 5 need one clean human lap each. Some tracks have pits/jumps (Lakitu respawns): projection handles jumps via the far-match rule, but this is untested on recorded data.
