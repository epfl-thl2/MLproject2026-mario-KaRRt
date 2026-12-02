# Guidance layer, oracle and audio-only driver

*Code: `smk/guidance.py` (interface + policy), `smk/oracle.py` (live RAM perception), `smk/blind_driver.py` (audio-only driver), `scripts/closed_loop.py` (evaluation). Tests: `tests/test_guidance.py`. Split: `configs/splits.json`.*

```
 vision model (Rita)  ─┐
                       ├─ Perception ─▶ GuidancePolicy ─ Message(token) ─▶ TTS / audio cues (Rihab)
 RAM oracle (Kenza)   ─┘   (~15 Hz)       (rules)                       └▶ audio-only driver (Kenza)
```

## 1. Interface (agreed Nov 26)

### `Perception` — what the policy consumes (one per step, ~15 Hz)

| Field | Meaning | Vision model source | Oracle source |
|---|---|---|---|
| `t` | time (s) | live loop clock | frame / 60 |
| `turn_class_8/16/32` | 0 straight, 1 left, 2 right, 3 sharp left, 4 sharp right | `turn_class_*` heads (argmax) | RAM labels |
| `warning_p` | P(turn starts in 1–3 s) | sigmoid(`turn_warning`) | 0/1 label |
| `wrong_way_p` | P(wrong way) | sigmoid(`wrong_way`) | 0/1 label |
| `road_margin` | tiles to the road edge (< 0 off road) | `road_margin` head | RAM labels |
| `steer_side`, `steer_angle` | which way / how far (rad, + right) to turn to point at the line 8 tiles ahead | **new head needed: `steer_to_line_8`** (regression) | `steer_to_line_8` |
| `next_turn_dir`, `next_turn_angle` | direction / total angle of the next turn | **optional new heads** (`next_turn_dir` class, `next_turn_angle` regression); 0 = unknown | labels |
| `moving` | kart is moving (no turn messages during the countdown) | **live loop**: e.g. frame difference | speed > 2 tiles/s |

All new fields have neutral defaults, so a model without those heads still works (no corrections, `SOON` direction from `turn_class_16`). The labels `steer_to_line_{8,16,32}` are now produced by `make_labels.py`.

### `Message` / tokens — what TTS and the driver receive

| Priority | Tokens | Default phrase | Trigger |
|---|---|---|---|
| 0 | `WRONG_WAY` | "Wrong way! Turn around." | wrong-way for ≥ 0.6 s |
| 1 | `BACK_LEFT/RIGHT` | "Back left!" | off road; side from `steer_side` |
| 1 | `NUDGE_LEFT/RIGHT` | "Bit left." | < 1 tile from the edge, **or heading > 25° off the line** |
| 2 | `LEFT/RIGHT_NOW`, `SHARP_*_NOW` | "Left!", "Hard left!" | turn in the **32-tile** horizon (≈ 1.3 s ahead at full speed), once per turn |
| 3 | `LEFT/RIGHT_SOON`, `SHARP_*_SOON` | "Sharp left ahead, slow down." | 1–3 s warning, once per turn |
| 3 | `STRAIGHT` | "Straight." | announced turn no longer in the 16-tile horizon |
| 4 | `NICE` | "Nice turn!" | every 3rd turn completed on road (fun) |

TTS should key on `message.token.name` (phrases and voices are free to change). `message.duration` is the policy's speech-length estimate (0.32 s / word + 0.15 s); **Rihab: please replace it with measured TTS durations.**

**Policy rules:** a candidate must persist for 2 steps (anti-flicker); per-family cooldowns; one message at a time, only a more urgent one interrupts; no opposite-direction turn message within 0.5 s; each turn is announced once (`SOON` then `NOW`), closed by `STRAIGHT`.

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
- **autopilot**: sighted RAM autopilot (rough ceiling; note it cannot recover once off road).
- *model*: policy on the vision model's predictions — to add once a model is exported.

Test tracks are refused unless `--final`. Metrics: progress along the line (laps, signed, unwrapped), laps completed, off-road and wrong-way fraction of moving time, messages per minute, token mix.

## 5. First results (Dec 2, oracle perception)

| Track | Split | No guidance | Oracle guidance (3 seeds) | Off-road | Wrong way | Msgs/min | Sighted autopilot |
|---|---|---|---|---|---|---|---|
| Mario Circuit 1 | train | 0.07 | 0.72 ± 0.40 (1/3 finish a lap) | 91 % | 7 % | 49 | 2.57 |
| Donut Plains 1 | train | 0.14 | 0.63 ± 0.48 (0/3) | 80 % | 28 % | 51 | 1.91 |
| Ghost Valley 1 | train | 1.45 | 1.39 ± 0.06 (3/3) | 10 % | 5 % | 44 | 4.09 |
| Choco Island 1 | train | 0.17 | −0.23 ± 0.44 (0/3) | 79 % | 33 % | 53 | 5.11 |
| Bowser Castle 2 | train | 0.22 | 0.69 ± 0.04 (0/3) | 4 % | 0 % | 54 | 0.59 |
| Ghost Valley 2 | val | 1.14 | 1.39 ± 0.12 (3/3) | 11 % | 5 % | 46 | 2.52 |
| Bowser Castle 1 *(added Dec 2)* | train | 0.14 | 0.63 ± 0.10 (0/3) | 4 % | 10 % | 58 | 1.84 |
| Bowser Castle 3 *(added Dec 2)* | train | 0.05 | 0.93 ± 0.09 (1/3) | 5 % | 0 % | 54 | 1.21 |

*Progress in laps along the reference line in 90 s (negative = net backwards). Mean ± std over seeds.*

**What this shows**

1. **Guidance helps on open tracks** (Mario Circuit 1: 0.07 → 0.72 laps; Donut Plains 1: 0.14 → 0.63), but the driver is still off road most of the time and rarely completes a lap.
2. **On Ghost Valley it adds little**: the walls steer a kart that just holds the accelerator (no guidance already completes a lap). Bowser Castle is walled too, but guidance still helps there (point 5).
3. **Latency is the bottleneck.** Speech + reaction ≈ 1.3 s ≈ 26 tiles at full speed — longer than many turns. Moving `NOW` from the 8- to the 32-tile horizon, shortening phrases ("Left!") and adding heading corrections each helped (Mario Circuit 1 progress 0.38 → 0.72 during development), but a speech-only copilot cannot steer a full-speed kart. Lowering throttle by pulsing the accelerator made things worse (the kart barely moves).
4. **The copilot talks too much**: ~50 messages/min, **78 % of them corrections** (`NUDGE` / `BACK`). Fine for a simulated driver, too much for a person.
5. **Bowser Castle 1 and 3** (references from Kenza's laps, run Dec 2): guidance helps clearly (0.14 → 0.63 and 0.05 → 0.93 laps), as on Bowser Castle 2 (0.22 → 0.69): the Bowser Castle walls do not steer the kart around its corners. But the driver still does not finish a lap in 90 s except once; for comparison Kenza drives these tracks at ~25–35 s per lap (~3 laps in 90 s). The message mix is even more correction-heavy (85–88 % `NUDGE` / `BACK`), and on Bowser Castle 1 two of the three seeds turn the wrong way for a while (10 % of moving time).

**Caveats:** one simulated driver model; 3 seeds; 90 s; the autopilot ceiling itself fails on Bowser Castle 2. These are development numbers on train/val tracks, not final results.

## 6. Next steps

- **Low-latency audio cues for steering** (proposal): keep speech for anticipation (`SOON`, `WRONG_WAY`, fun) but replace `NOW` / `NUDGE` / `BACK` with short **stereo-panned tones** (left ear = steer left, pitch/rate = urgency) — ~0.1 s instead of 0.5–0.8 s of speech. Standard in audio games for blind players. Rihab's TTS stage would output tones for these tokens; the driver model then reacts after the reaction delay only. Expected to be the biggest win; easy to test in the closed loop.
- **Model condition**: plug Rita's exported model into `closed_loop.py` (Perception from model heads) → oracle vs model gap = cost of imperfect perception.
- **Requests**: Rita — `steer_to_line_8` head (+ optionally `next_turn_dir` / `next_turn_angle`); Rihab — `moving` flag from frames, measured TTS durations, tone cues.
- Fewer messages: tune cooldowns/thresholds against messages/min, with lap completion as the constraint.
