# Plan: Thu Nov 26 – Thu Dec 3

*Status: proposal for the team sync on Nov 26. Roadmap: [assessment §6](01_technical_assessment.md#6-roadmap-nov-20--dec-17). Deadline Dec 17; experiment freeze Dec 13; report writing from Dec 8.*

## Where we are

| Roadmap item | Planned | Status |
|---|---|---|
| Emulator check, integration, recorder, label generator | Week 1 | ✅ Done ([02](02_emulator_check.md), [03](03_labels.md)) |
| Start states / references for more tracks | Week 1 | ✅ 15 start states, 8 references (7 tracks need a human lap) |
| Run/track splits, baselines M0 / M1 / M2 | Week 2 | ✅ Done early (Rita, PRs #1 and #2) — macro-F1 0.81 on Mario Circuit 1 |
| Recordings on several tracks | Weeks 1–2 | ❌ Mario Circuit 1 only — **the bottleneck** |
| GRU, frozen pretrained encoder | Week 2 | ⏳ |
| Guidance layer, TTS, live loop, latency | Week 3 | ⏳ |
| Audio-only driver evaluation | Week 3 | ⏳ |
| Camera set + augmentation | Week 3 | ⏳ |

The ML side is ahead; data and the product side are behind. This week's two goals:

1. **Multi-track data** — without it there is no held-out-track result, the main claim of the report.
2. **A first end-to-end loop** (model → guidance → speech, live on the emulator) — the guidance layer and the audio-only driver are what make this a copilot rather than a classifier.

**Target for Thu Dec 3:** a live demo speaking instructions on the emulator, first held-out-track results, first closed-loop numbers.

## Decisions for the team sync (today)

1. **Merge Rita's PRs** (#1, then #2) so everyone builds on the same code.
2. **Freeze the test tracks** before running more experiments, so we cannot tune on them by accident. Proposal:
   - Train: Mario Circuit 1, Donut Plains 1, Ghost Valley 1, Choco Island 1, Bowser Castle 2 (+ Bowser Castle 1 and 3, added Dec 2 once their references existed)
   - Validation: Ghost Valley 2
   - **Test (untouched until the end): Mario Circuit 2, Vanilla Lake 1** — one familiar theme, one unseen theme (ice)
   - Three players also allow a leave-one-player-out check.
3. **Sharp-turn thresholds per horizon** (Rita's question): scale with the horizon — turn / sharp = 7.5° / 30° at 8 tiles, 15° / 60° at 16, 30° / 120° at 32 — or keep 3 classes at 8 tiles. Decide before relabelling the new data.
4. **Model ↔ guidance interface** — the one thing two people build against in parallel:
   - the model outputs, per frame: turn class and angle per horizon, warning probability, road margin, wrong-way probability;
   - the guidance layer outputs **message tokens** with a priority (`TURN_LEFT_SOON`, `SHARP_RIGHT_NOW`, `EDGE_LEFT`, `WRONG_WAY`, `NICE`, …);
   - TTS only sees tokens; the live demo and the audio-only driver consume the same tokens.
5. **Recording quota** (below), so data collection is a fixed amount of work.
6. **Where recordings are shared** (they are not in git): agree on a shared drive and folder layout (`data/raw/<player>/<state>/`).

## Tasks

### Everyone — Fri Nov 27 to Sun Nov 29: data collection (~1–1.5 h each)

- Pull `main`, run `python scripts/make_start_states.py` once.
- On each of the 8 tracks with a reference: **2 clean runs** (3 laps) + **1 messy run** (Tab for recoveries).
- **Clean laps for the 7 tracks without a reference**, split across the team (one good lap per track is enough; the quality checks reject a bad one):

| Who | Tracks |
|---|---|
| Kenza | Bowser Castle 1, Bowser Castle 3 |
| Rita | Choco Island 2, Donut Plains 2, Koopa Beach 1 |
| Rihab | Mario Circuit 3, Mario Circuit 4 |

- Result: ~24 runs per person, ~70 in total, all three players on every track.

### Kenza — labels, evaluation, guidance logic

- [x] Relabel with the threshold decision *(done Dec 2)*
- [ ] References for the 7 remaining tracks from clean human laps (`make_reference.py --episode … --lap N`) — waiting for recordings
- [x] Split protocol (train / val / test tracks, players) as a small config read by everyone's scripts. *(Fri)*
- [x] **Oracle guidance**: the guidance policy fed with RAM labels instead of model outputs — first version of the guidance layer and the upper bound for every comparison. *(Mon–Tue)*
- [x] **Audio-only driver**: a scripted driver that only receives message tokens, with simulated reaction delay. First numbers: no guidance vs oracle guidance (lap completion, lap time, off-road time, messages / minute). *(Tue–Thu)* → [results](07_guidance.md#5-first-results-dec-2-oracle-perception)
- [ ] Report outline with one section per person. *(Thu)*

### Rita — models

- [ ] **Train on all tracks; first held-out-track results** with the frozen split — the most important result of the week. *(Mon–Tue, once data is in)*
- [ ] **GRU on top of the CNN** and a **frozen pretrained encoder** (ResNet-18 / MobileNetV3) — the remaining comparisons from the plan. *(Tue–Thu)*
- [ ] Export the best model with inference latency measured on the M3; hand over to Rihab. *(Wed)*
- [ ] If time allows: synthetic camera-degradation augmentation (perspective warp, blur, moiré, glare) for the camera robustness test.

### Rihab — live system

- [ ] **Live loop**: emulator at 60 fps; every few frames run the model → guidance → speech; time each stage. *(Fri–Mon)*
- [ ] **TTS**: macOS `say` first, then compare Piper for latency and voice; measure the delay from message to first audible sound. *(Mon–Tue)*
- [ ] Plug in Rita's model and Kenza's guidance policy; record a demo video of a live lap with spoken guidance. *(Wed–Thu)*
- [ ] Plan next week's camera capture: iPhone on a tripod filming the monitor while the emulator logs RAM, synced with a flash frame.

*To confirm at the sync: Rihab's starting point and availability (the live loop depends on it).*

### Optional, for spare time

- **Noisy autopilot**: inject random steering mistakes into the autopilot to generate lots of automatically labelled recovery data. Extra training data, not a replacement for human recordings.

## Checkpoints

| When | What |
|---|---|
| Thu Nov 26 | Team sync on the decisions above; Rita's PRs merged |
| Sun Nov 29, evening | All recordings on the shared drive |
| Tue Dec 1 | First held-out-track results; live loop speaking with oracle guidance |
| Thu Dec 3 | Demo with the real model, closed-loop numbers, report outline. **Professor meeting**: show the demo; ask the open questions (RL optional? access to blind testers? live camera demo required?) |

## Risks

- **Live loop owner's availability / starting point** — unknown until the sync.
- **TTS latency**: if message → sound exceeds ~0.5 s, the 1–3 s warning window must move earlier.
- **Generalisation** may be much weaker on held-out tracks than the single-track 0.81 — a valid result, but better known by Dec 1 than Dec 12.
- **Camera work** is squeezed into Dec 4–10: keep it small (one track, one phone, synthetic set + a short real clip).
