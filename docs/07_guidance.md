# Guidance layer, oracle and audio-only driver

*Code: `smk/guidance.py` (interface + policy), `smk/oracle.py` (live RAM perception), `smk/blind_driver.py` (audio-only driver), `scripts/closed_loop.py` (evaluation). Tests: `tests/test_guidance.py`. Split: `configs/splits.json`.*

```
 vision model (Rita)  ─┐
                       ├─ Perception ─▶ GuidancePolicy ─ Message(token) ─▶ TTS / audio cues (Rihab)
 RAM oracle (Kenza)   ─┘   (~15 Hz)       (rules)                       └▶ audio-only driver (Kenza)
```

See the [live copilot guide](08_live_copilot.md) for keyboard play, speech playback, and demo capture.

## 1. Interface (agreed Nov 26)

### `Perception` — what the policy consumes (one per step, ~15 Hz)

| Field | Meaning | Vision model source | Oracle source |
|---|---|---|---|
| `t` | time (s) | live loop clock | frame / 60 |
| `turn_class_8/16/32` | 0 straight, 1 left, 2 right, 3 sharp left, 4 sharp right | `turn_class_*` heads (argmax) | RAM labels |
| `warning_p` | P(turn starts in 1–3 s) | sigmoid(`turn_warning`) | 0/1 label |
| `wrong_way_p` | P(wrong way) | sigmoid(`wrong_way`) | 0/1 label |
| `road_margin` | tiles to the road edge (< 0 off road) | `road_margin` head | RAM labels |
| `steer_side`, `steer_angle` | which way / how far (rad, + right) to turn to point at the line 8 tiles ahead | `steer_to_line_8` head (regression, since Dec 8) | `steer_to_line_8` |
| `next_turn_dir`, `next_turn_angle` | direction / total angle of the next turn | **optional new heads** (`next_turn_dir` class, `next_turn_angle` regression); 0 = unknown | labels |
| `moving` | kart is moving (no turn messages during the countdown) | `Predictor`: mean change between consecutive model inputs > 2.0 (`MOVING_DIFF`) | speed > 2 tiles/s |

All new fields have neutral defaults, so a model without those heads still works (no corrections, `SOON` direction from `turn_class_16`). The labels `steer_to_line_{8,16,32}` are now produced by `make_labels.py`.

### `Message` / tokens — what TTS and the driver receive

| Priority | Tokens | Default phrase | Trigger |
|---|---|---|---|
| 0 | `WRONG_WAY` | "Wrong way! Turn around." | wrong-way for ≥ 0.6 s |
| 1 | `BACK_LEFT/RIGHT` | "Back left!" | off road; side from `steer_side` |
| 1 | `NUDGE_LEFT/RIGHT` | "Bit left." | heading > 25° off the line (on road, moving) |
| 2 | `LEFT/RIGHT_NOW`, `SHARP_*_NOW` | "Left!", "Hard left!" | turn in the **32-tile** horizon (≈ 1.3 s ahead at full speed), once per turn |
| 3 | `LEFT/RIGHT_SOON`, `SHARP_*_SOON` | "Sharp left ahead, slow down." | 1–3 s warning, once per turn |
| 3 | `STRAIGHT` | "Straight." | announced turn no longer in the 16-tile horizon |
| 4 | `NICE` | "Nice turn!" | every 3rd turn completed on road (fun) |

TTS should key on `message.token.name` (phrases and voices are free to change). `message.duration` is the policy's speech-length estimate (0.32 s / word + 0.15 s); **Rihab: please replace it with measured TTS durations.**

**Policy rules:** a candidate must persist for 2 steps (anti-flicker); per-family cooldowns; one message at a time, only a more urgent one interrupts; no opposite-direction turn message within 0.5 s; each turn is announced once (`SOON` then `NOW`), closed by `STRAIGHT`; **no `NUDGE` / `BACK` while driving the wrong way** (added Dec 2: facing backwards, the bearing to the line ahead is ~180° and its sign arbitrary, so corrections contradicted the U-turn).

**Fewer cues** (`GuidancePolicy(fewer_cues=True)`, `live.py --fewer-cues`, off by default and not yet evaluated in the closed loop): no ordinary `SOON` (sharp ones stay), and a `NUDGE` toward the upcoming turn only when the heading is > 40° off the line (`FEWER_CUES_ANGLE`) instead of 25°; and nothing but `WRONG_WAY` while `wrong_way_p > 0.5` (no turn cues or praise during a U-turn, which cost 0.09 laps with speech in the closed loop on Dec 9, so it is not the default).

**Tone mode** (`GuidancePolicy(tones=True)`, section 7): `NOW`, `NUDGE` and `BACK` are rendered as short stereo tones on a second audio channel (`message.modality == "tone"`); the rest stays spoken. A tone may play over speech, except over a more urgent message (`WRONG_WAY`). Tone spec per token for the audio stage: `smk.guidance.TONE_SPEC` (pan, frequency, beeps, duration 0.08–0.2 s).

## 2. Oracle perception

`OracleLabeler.update(info)` computes the labels of `smk.labels` **causally, one frame at a time** from RAM, so it runs inside the emulator loop. Checked against the offline labels on an autopilot lap (test): projection, turn classes, road margin, wrong way and `steer_to_line_8` identical; `turn_warning` agrees on > 85 % of frames (speed is a trailing average live, a centred one offline).

## 3. Audio-only driver

A scripted stand-in for a blind player that **only hears tokens** — no screen, no RAM:

- hears a message when its speech ends, acts after a reaction delay ~ N(0.55 s, 0.12 s), ≥ 0.25 s;
- holds the accelerator; `*_NOW` → steers that way (75 % duty for gentle, 100 % + throttle feathering for sharp) until `STRAIGHT` or 1.6 s / 2.6 s; `SHARP_*_SOON` → lifts off 0.6 s; `NUDGE` → 0.2 s steer; `BACK` → 0.35 s steer; `WRONG_WAY` → 1.3 s right turn.

It is a deliberately simple, explicit model — the point is a repeatable, objective test of the guidance, not a faithful human model.

## 4. Closed-loop protocol

`python scripts/closed_loop.py` — each train + val track, 90 s from the Time Trial start, conditions:

- **none**: hold accelerator, never steer (floor);
- **oracle**: policy on RAM perception → audio-only driver (3 seeds = 3 reaction-time draws);
- **tones**, **tones_fast**, **tones_h16**: oracle with stereo tone cues (section 7);
- **autopilot**: sighted RAM autopilot (rough ceiling; note it cannot recover once off road).
- **model**, **model_tones**: the same policy, driver and rate on an exported vision model's predictions (`--model checkpoints/<run>/model.pt`, `smk.inference.Predictor` on the rendered screen every 4th frame), with speech / tones. `moving` comes from frame differences, not RAM. A model without the `steer_to_line_8` head gives no `NUDGE` / `BACK` corrections, and no model predicts `next_turn_dir` / `next_turn_angle` (the `SOON` direction comes from `turn_class_16`). Each run also records how often the model's perception agrees with the oracle's on the guidance steps once the race has started, on the steps where each output is defined as in training: turn class at 32 tiles (kart within 10 tiles of the line), wrong way and moving (every step), and, with a steering head and not driving the wrong way, the steer side (line > 5° to one side, as `side_acc`) and the steer side where the guidance uses it (off road or > 25° off the line, as `side_acc_guided`).

`moving` from frames (Dec 8): on 7 train / val tracks, 60 s of oracle-guided driving, a threshold of 2.0 on the mean absolute change of the (56 × 128, HUD-masked) model input agrees with "speed > 2 tiles/s" on 88–99 % of steps, and misses < 6 % of moving steps. Most disagreements are the kart turning while slow or stuck on a wall: the view rotates, so the screen changes. The threshold of 1.0 first used in the live loop fires during the countdown on Bowser Castle (the lava animation changes the screen by ~1.1).

Test tracks are refused unless `--final`. Metrics: progress along the line (laps, signed, unwrapped), laps completed, off-road and wrong-way fraction of moving time, messages per minute, token mix.

## 5. First results (oracle perception, speech; re-run Dec 6)

| Track | Split | No guidance | Oracle guidance (3 seeds) | Off-road | Wrong way | Msgs/min | Sighted autopilot |
|---|---|---|---|---|---|---|---|
| Mario Circuit 1 | train | 0.07 | 0.61 ± 0.16 (0/3 finish a lap) | 90 % | 23 % | 45 | 2.57 |
| Donut Plains 1 | train | 0.14 | 0.79 ± 0.43 (0/3) | 79 % | 23 % | 44 | 1.91 |
| Ghost Valley 1 | train | 1.45 | 1.38 ± 0.07 (3/3) | 10 % | 3 % | 42 | 4.09 |
| Choco Island 1 | train | 0.17 | 0.87 ± 0.37 (1/3) | 84 % | 29 % | 49 | 5.11 |
| Bowser Castle 2 | train | 0.22 | 0.69 ± 0.04 (0/3) | 4 % | 0 % | 54 | 0.59 |
| Ghost Valley 2 | val | 1.13 | 1.34 ± 0.21 (3/3) | 10 % | 13 % | 45 | 2.52 |
| Bowser Castle 1 | train | 0.14 | 0.80 ± 0.06 (0/3) | 5 % | 7 % | 56 | 1.84 |
| Bowser Castle 3 | train | 0.05 | 0.93 ± 0.09 (1/3) | 5 % | 0 % | 55 | 1.21 |

*Progress in laps along the reference line in 90 s (negative = net backwards). Mean ± std over seeds. Oracle numbers are with the wrong-way rule of section 1 (re-run Dec 2); before it, the mean over the 8 tracks was 0.77 laps instead of 0.88 — Choco Island 1 improved most (−0.23 → 0.90), Mario Circuit 1 got worse (0.72 → 0.41, high seed variance before). Re-run Dec 6 after the projection fix (docs/03_labels.md): the match onto the line no longer snaps by up to 30 tiles when the kart is far from it; mean 0.88 → 0.92 laps, Mario Circuit 1 0.41 → 0.61, other tracks within seed noise.*

**What this shows**

1. **Guidance helps on open tracks** (Mario Circuit 1: 0.07 → 0.61 laps; Donut Plains 1: 0.14 → 0.79; Choco Island 1: 0.17 → 0.87), but the driver is still off road most of the time and rarely completes a lap.
2. **On Ghost Valley it adds little**: the walls steer a kart that just holds the accelerator (no guidance already completes a lap). Bowser Castle is walled too, but guidance still helps there (point 5).
3. **Latency mattered during development.** Speech + reaction ≈ 1.3 s ≈ 26 tiles at full speed — longer than many turns. Moving `NOW` from the 8- to the 32-tile horizon, shortening phrases ("Left!") and adding heading corrections each helped. Lowering throttle by pulsing the accelerator made things worse (the kart barely moves). But cutting the audio to ~0.1 s tones did **not** improve progress further (section 7): with the current driver model, latency is no longer the limiting factor.
4. **The copilot talks too much**: ~50 messages/min, **62–92 % of them corrections** (`NUDGE` / `BACK`, depending on the track). Fine for a simulated driver, too much for a person.
5. **Bowser Castle 1 and 3** (references from Kenza's laps, run Dec 2): guidance helps clearly (0.14 → 0.80 and 0.05 → 0.93 laps), as on Bowser Castle 2 (0.22 → 0.69): the Bowser Castle walls do not steer the kart around its corners. But the driver still does not finish a lap in 90 s except once; for comparison Kenza drives these tracks at ~25–35 s per lap (~3 laps in 90 s). The message mix is even more correction-heavy (84–92 % `NUDGE` / `BACK`), and on Bowser Castle 1 the driver sometimes turns the wrong way for a while (7 % of moving time).

**Caveats:** one simulated driver model; 3 seeds; 90 s; the autopilot ceiling itself fails on Bowser Castle 2. These are development numbers on train/val tracks, not final results.

## 6. Next steps

- **Stereo tone cues**: tested, section 7 — same driving, 4× less speech. Recommended for the live demo; whether they actually help a person can only be judged with people.
- **Driver model**: the remaining gap to a human (Kenza: ~3 laps in 90 s on Bowser Castle) is now on the driver side (fixed-duration turn holds, always-right U-turn). Worth one improvement before the model condition, e.g. a U-turn toward the line and turns held until `STRAIGHT` with corrections.
- **Model condition**: in `closed_loop.py` since Dec 8 (section 4); results and the calibration of the model's outputs in section 8.
- **Requests**: Rita — `steer_to_line_8` head (+ optionally `next_turn_dir` / `next_turn_angle`); Rihab — `moving` flag from frames, measured TTS durations, tone cues from `TONE_SPEC` (tones on their own channel, mixed over speech).
- Fewer messages: tune cooldowns/thresholds against messages/min, with lap completion as the constraint.

## 7. Stereo tone cues (Dec 2, re-run Dec 6)

**Question.** Does replacing spoken steering instructions by short stereo tones (left ear = steer left) help, as proposed in section 6?

**Setup.** Same oracle perception, policy rules and driver; only the audio changes. `NOW` / `NUDGE` / `BACK` become tones of 0.08–0.2 s on a second channel instead of 0.5–0.8 s of speech; `SOON`, `WRONG_WAY`, `STRAIGHT`, `NICE` stay spoken. 8 train + val tracks × 3 seeds, 90 s each. Conditions (`closed_loop.py --conditions …`):

- `oracle` — all speech (section 5);
- `tones` — tones, **same reaction delay** as speech, N(0.55, 0.12) s: isolates the effect of shorter audio (conservative);
- `tones_fast` — tones with a faster reaction, N(0.40, 0.10) s: a sensitivity check for a left/right tone being easier to react to than a word. Assumed, not measured;
- `tones_h16` — tones, `NOW` triggered from the 16-tile horizon instead of 32 (tones arrive ~0.6 s sooner, so the 32-tile trigger may be too early).

**Results** (progress in laps in 90 s, mean over 3 seeds):

| Track | Speech | Tones | Tones, fast reaction | Tones, `NOW` at 16 tiles |
|---|---|---|---|---|
| Mario Circuit 1 | 0.61 | 1.05 | 0.75 | 0.74 |
| Donut Plains 1 | 0.79 | 0.78 | 0.62 | 0.90 |
| Ghost Valley 1 | 1.38 | 1.72 | 1.65 | 1.71 |
| Choco Island 1 | 0.87 | 0.65 | 0.66 | 0.06 |
| Bowser Castle 1 | 0.80 | 0.81 | 0.62 | 0.80 |
| Bowser Castle 2 | 0.69 | 0.84 | 0.63 | 0.84 |
| Bowser Castle 3 | 0.93 | 1.04 | 0.94 | 1.03 |
| Ghost Valley 2 (val) | 1.34 | 1.31 | 1.26 | 1.26 |
| **Mean** | **0.92** | **1.02** | **0.89** | **0.92** |
| Runs finishing a lap | 8 / 24 | 11 / 24 | 8 / 24 | 7 / 24 |
| Spoken messages / min | 42–56 | 9–17 | 8–13 | 11–19 |
| All cues / min | 42–56 | 50–74 | 50–70 | 59–83 |

**Findings**

1. **No measurable effect on driving.** Mean progress 0.92 (speech) vs 1.02 (tones), inside the seed-to-seed spread (std up to 0.4 laps per track); track by track it goes both ways, and the fast-reaction variant (0.89) does not follow the same direction. A faster tone reaction or a later `NOW` trigger does not change that. So in this simulator latency is not what limits the driver any more — the driver's crude execution is (still 80–90 % off road on open tracks, fixed-length turn holds).
2. **4× less talking.** Spoken messages drop from ~49 to ~11 per minute at the same driving quality. This addresses finding 4 of section 5 ("the copilot talks too much") and is the main argument for tones in the live demo.
3. **More cues overall** (50–74 vs 42–56 per minute): corrections are no longer slowed down by speech, so the driver receives more of them. The extra wrong-way time with tones reported on Dec 2 (Bowser Castle 2: 0 % → 20 %) was mostly the line match snapping (fixed Dec 6): now 0 % → 2 %, and 12 % (speech) vs 13 % (tones) wrong-way time on average.
4. **The first tone run exposed a policy bug.** Tones played over "Wrong way! Turn around." and the contradicting `NUDGE` cancelled the U-turn (13 wrong-way warnings vs 3 on Bowser Castle 1). Two fixes: tones never play over a more urgent spoken message, and no corrections while driving the wrong way (both modes; section 1). All numbers above are after the fixes.

**Caveats.** The driver model treats a tone exactly like the corresponding word; real players may confuse or miss tones, or need training. Reaction times are assumptions. 3 seeds per track is small. This is a test of the guidance *logic* with faster cues, not evidence about blind players.

## 8. Model guidance and its calibration (Dec 12)

**Question.** How much of the oracle's benefit survives with the vision model's perception, and why is some lost?

**Setup.** `m2-final` (10 train tracks, seed 0, best epoch on Ghost Valley 2), conditions of section 4 on the 11 train / val tracks, 90 s, seeds 0–2. The Dec 3 model without the steering head as an ablation.

**Raw model** (no calibration):

| Condition | Progress (laps) | Wrong-way time | `WRONG_WAY` / min | `NUDGE` / min |
|---|---|---|---|---|
| none | 0.34 | 17 % | 0 | 0 |
| oracle, speech | 0.80 | 19 % | 4.1 | 18.6 |
| oracle, tones | 0.88 | 19 % | 4.0 | 21.8 |
| `m2-final`, speech | 0.40 ± 0.07 | 38 % | 10.4 | 3.9 |
| `m2-final`, tones | 0.39 | 41 % | 10.9 | 5.7 |
| `m2-cam-final`, speech | 0.32 | 42 % | 13.1 | 4.8 |
| Dec 3 model, no steering head | 0.42 | 40 % | 8.3 | 0 |

**Why.** Step by step against the oracle (5 tracks × 2 seeds, not driving the wrong way):

- The steering angle shrinks towards zero: mean |angle| 13° vs 66°, slope 0.10. Where the oracle is > 25° off the line the model says > 25° on only 18 % of steps, though on the right side on 79 %. So `NUDGE` almost never fires, and the steering head adds nothing in the loop (the Dec 3 model without it does as well).
- Wrong way: the model says wrong way on 36 % of the steps where the oracle does not. Off road is detected (82 % of off-road steps).
- Turning off `WRONG_WAY` alone gives +0.08 ± 0.06 laps; a stricter threshold alone (0.9) +0.07 ± 0.04.

**Calibration.** Both outputs keep their ranking but not their scale, so `Predictor.perception` rescales them for the policy (`smk/inference.py`, `predict()` stays raw): `steer_angle` × 3 (a nudge from ~8° of predicted angle) and `wrong_way_p` remapped so that a model probability of 0.9 is the policy's 0.5. Chosen among 4 settings on seeds 0–2 (paired change vs raw: × 2 +0.00, × 3 +0.05, × 5 +0.02, × 3 with wrong way at 0.9 +0.19 ± 0.06); the two together work, each alone barely does. Confirmed on **new seeds 3–5**:

| Condition (seeds 3–5) | Progress (laps) | Paired change vs raw | Tracks better | Wrong-way time | `NUDGE` / min | `WRONG_WAY` / min | Messages / min |
|---|---|---|---|---|---|---|---|
| oracle, speech | 0.77 | | | 21 % | 19.0 | 4.4 | 46 |
| oracle, tones | 0.86 | | | 16 % | 21.7 | 3.5 | 59 |
| `m2-final` raw, speech | 0.40 | | | 42 % | 4.2 | 11.1 | 44 |
| **`m2-final` calibrated, speech** | **0.52 ± 0.07** | **+0.12 ± 0.05** | 8 / 11 | 30 % | 20.2 | 5.1 | 53 |
| `m2-final` raw, tones | 0.41 | | | 40 % | 4.7 | 11.1 | 51 |
| `m2-final` calibrated, tones | 0.49 | +0.08 ± 0.07 | 8 / 11 | 35 % | 23.1 | 5.9 | 75 |

**Findings.** With speech, the calibration closes about a third of the gap to the oracle (0.40 → 0.52, oracle 0.77); with tones the gain is within noise and the cues reach 75 / min. It is not uniform: Mario Circuit 1 and 3 and Donut Plains 2 do not improve. The remaining gap is perception (turn class at 32 tiles agrees with the oracle on 42 % of steps, wrong way still 1.5× the oracle's time).

**Caveats.** The calibration was chosen in the closed loop on the train / val tracks (the model was trained on 10 of them), so these numbers are optimistic; the test tracks, run once at the freeze with this calibration fixed, are the unbiased result. `closed_loop.py --steer-scale 1 --wrong-way-threshold 0.5` reproduces the raw model; every run records its calibration.

## 9. Turn cues: no early "Straight", spoken unannounced turns (Dec 13)

**Problem** (live test with Mario's voice and tones, Mario Circuit 1): the voice never said "right", and speech and tones felt out of sync. A replay showed why. The track's only real right turn (92°) follows a left turn and a 23° kink, so the road ahead is never straight for 32 tiles before it: no `SOON` warning fires, and the turn is announced only by its `NOW` cue, a tone with `--tones`. And "Straight" came 0.3 s before that right turn, as soon as the left turn ended.

**Change** (`smk/guidance.py`):
- `STRAIGHT` only once the road has been straight at 16 and 32 tiles for `STRAIGHT_HOLD` = 0.5 s (`straight_hold=0` gives the old rule).
- With tones, a `NOW` cue whose turn got no spoken warning is spoken instead of a tone (`speak_unannounced`), so every turn is said at least once. With `--tones` the live loop now also loads the `*_NOW` voice clips.

**Closed loop** (11 train / val tracks, 90 s; oracle seeds 0–2, `m2-final` with its calibration seeds 3–5; paired with the same runs under the old rules):

| Guidance | Old rules | New rules | Paired change | Tracks better |
|---|---|---|---|---|
| oracle, speech | 0.80 | 0.75 | −0.05 ± 0.05 | 4 / 11 |
| oracle, tones | 0.88 | 0.83 | −0.05 ± 0.04 | 5 / 11 |
| `m2-final`, speech | 0.52 | 0.54 | +0.02 ± 0.04 | 6 / 11 |
| `m2-final`, tones | 0.49 | **0.62** | **+0.14 ± 0.07** | 8 / 11 |

The model's turn classes flicker, so under the old rule it said "Straight" 7.7 times a minute with tones, often between two parts of one turn; with the hold, 3.0. With the oracle's exact classes the hold only makes the driver keep turning a little longer (−0.05, within noise). Kept because the model-guided copilot is the system we evaluate and demo. Spoken messages with tones go from 12–16 to 14–24 per minute. Both changes were measured together, once, not tuned.
