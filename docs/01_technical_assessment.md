# Accessible Mario Kart Copilot — Technical Assessment & Plan

*EPFL ML Project 2 · status: draft for team discussion · last updated 2026-11-20*

**Goal:** a real-time audio copilot that helps blind players play Super Mario Kart — first from direct emulator capture, then from a phone camera pointed at a screen.

**Recommendation in one line:** use **Super Mario Kart (SNES)** through **stable-retro** (writing our own game integration), and train a vision model to predict **upcoming track geometry at multiple look-ahead horizons**, with labels computed automatically from emulator RAM. Controller actions are an auxiliary output, not the main target. A separate guidance layer turns predictions into speech.

Legend: **[F]** = confirmed from documentation / repositories · **[A]** = our assumption or inference, to be verified.

---

## Contents

1. [Prior work](#1-prior-work)
2. [Emulator options](#2-emulator-options)
3. [Key decisions](#3-key-decisions)
4. [Label design for anticipation](#4-label-design-for-anticipation)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [Roadmap](#6-roadmap-nov-20--dec-17)
7. [Team roles](#7-team-roles)
8. [What makes this an ML project](#8-what-makes-this-an-ml-project)
9. [Deprioritised](#9-deprioritised)
10. [Open questions for the professor](#10-open-questions-for-the-professor)
11. [Appendix A — Emulator go/no-go check](#appendix-a--emulator-gono-go-check)
12. [Sources](#sources)

---

## 1. Prior work

### MariFlow (SethBling — Super Mario Kart, SNES)

| Aspect | Details |
|---|---|
| Stack | **[F]** Python 3.5, TensorFlow 1.3, CUDA 8, BizHawk 1.12.2, Windows (Visual C++ runtime). Distributed as `MariFlow.zip`. |
| Data capture | **[F]** `Capture.lua` runs inside BizHawk; writes `.txt` files. Input settings ("screen size, tilt shift", extra nodes) live in a `cfg` dict and are written to each file's header. |
| Recovery data | **[F]** Holding L/R marks frames as *seen but zero-weighted* — used to drive into bad situations and record recoveries. |
| Model | **[F]** Multi-layer RNN, backprop through time over sequences, optional previous-buttons input, MSE or cross-entropy loss, best-validation checkpointing. |
| Mixed control | **[F]** Capture can hand control back and forth between human and network at random intervals (effectively DAgger). |
| Inputs | **[F — `Lua/SMKScreen.lua`]** The input is **not screen pixels**. It is a 15×15 tilted, top-down grid built from RAM: the 128×128 track tilemap (`0x10000`), per-tile physics (`0xB00 + tile`) and kart positions, plus extra inputs. **MariFlow's model therefore cannot transfer to camera input.** |
| Availability | **[F]** We have a local copy of the original release (`../MariFlow`, GPL-3.0, kept outside this repo): Python + Lua source, **~560 MB of human demonstrations** (`data/Tilted*.txt`, grid inputs + buttons, no frames), and a `sample_model` checkpoint (TF1). [NeuroKart](https://github.com/nikhildhawan117/NeuroKart) is a public adaptation. |
| RAM map | **[F — `SMKScreen.lua`, still to re-verify under stable-retro]** kart X `0x88`, Y `0x8C`, direction `0x102B`, speed `0x10EA` (player 2: `0x8A`/`0x8E`/`0x112B`/`0x11EA`), track tilemap `0x10000` (128×128), tile physics table `0xB00`. |
| **Verdict** | **Very useful as a RAM/geometry reference** — it gives us the memory map and the track tilemap needed for our labels. Its demonstrations have no pixels, so they cannot train a vision model directly, but can serve as a non-visual baseline. The TF1 code is a design reference only. |

### TensorKart (Kevin Hughes — Mario Kart 64, N64)

| Aspect | Details |
|---|---|
| Stack | **[F]** `apt-get install mupen64plus` + custom input plugin → **[A]** Linux-oriented. [gym-mupen64plus](https://github.com/kevinhughes27/gym-mupen64plus) requires **Python 2.7** and XVFB. |
| Outputs | **[F]** joystick x, joystick y, A, B, RB. |
| Data | **[F]** Trained on 8 races across 3 tracks, ~1 h on GPU. **No dataset or weights download in the README.** |
| Lesson | Similar screenshots ↔ different actions. This is a property of the **labels** (human steering is noisy, multi-modal and lagged), not only missing temporal context. Motivates our label design (§4). |
| **Verdict** | Conceptual reference only. |

---

## 2. Emulator options

Constraint: primary dev machine is a MacBook Pro M3 Pro (Apple Silicon).

| Option | macOS status | Python control | RAM access | Verdict |
|---|---|---|---|---|
| **stable-retro** (libretro Snes9x core) | **[F]** Python 3.11–3.14; native Apple Silicon build documented. **[F]** Snes9x has had ARM64 endianness/graphics bugs; a community fork routes SNES through Rosetta. | Gym API, step-by-step, headless, save states | Yes, via `data.json` | **Primary** |
| BizHawk | **[F]** Not supported on macOS; needs Windows, Linux, or an x86 VM. | Lua + sockets | Excellent | Fallback on a Windows/Linux machine |
| mupen64plus (N64) | Fragile; input plugin + gym wrapper are Linux / Python 2 | Poor | Hard | Rejected |

**[F — checked the repo tree]** Current stable-retro ships **no Super Mario Kart integration** (only 9 SNES games, all experimental). We must write one: `data.json` (RAM addresses for position, heading, speed, lap), `scenario.json`, and a start save state. ≈1 day, starting from MariFlow's RAM addresses (§1) and community maps (Data Crystal, TASVideos); **[A]** they must still be checked under stable-retro.

We must use a ROM we legally own.

---

## 3. Key decisions

### Q1 — SNES or N64? → **Super Mario Kart (SNES)**

- Mode-7 pseudo-3D: the track is a 2D map + known projection, and track/kart state lives in RAM → we can compute **exact future geometry** for labels.
- Cheap to emulate, runs on Mac, MariFlow precedent.
- N64 adds 3D rendering, a fragile Linux toolchain, and no advantage for guidance.
- **[A]** The 1-player screen is split (driver view on top, map/rear view below) → crop to the top half. To verify on day 1.

### Q2 — Emulator? → **stable-retro on macOS**, gated by a go/no-go check

See [Appendix A](#appendix-a--emulator-gono-go-check). Fallbacks: stable-retro on Linux (EPFL cluster / teammate machine) for training + data generation; Windows + BizHawk only as last resort.

### Q3 — Reuse? → **RAM map and ideas yes, pixel data no**

No **pixel** dataset is available. MariFlow's ~560 MB of demonstrations and sample model use RAM-built grid inputs, not frames — usable as a non-visual baseline only. Reuse: MariFlow's RAM addresses and tilemap reading (for labels), recovery weighting and mixed control, TensorKart's action layout. Own data is cheap: **[A]** ~1 min/lap → ~900 frames at 15 fps; 3 people × 3 h of time trials ≈ 160k labelled frames.

### Q4 — First baseline architecture

Small CNN on the cropped top half (~128×64). Three variants, in order:

1. single frame
2. 4-frame stack (encodes speed and rotation)
3. CNN encoder → GRU (temporal memory)

Compared against a **frozen pretrained encoder** (MobileNetV3 / ResNet-18 / DINOv2-small) with a trained head. All train in minutes–hours on M3 (PyTorch MPS) or a cluster GPU.

### Q5 — What to predict? → **Intermediate navigation representation (multi-head)**

| Head | Target | Role |
|---|---|---|
| Main | Signed heading change of the racing line at look-ahead distances d ∈ {near, mid, far} + turn class per horizon: straight / left / right / sharp-left / sharp-right | Drives guidance |
| Secondary | Lateral offset from racing line, edge proximity, off-track / wall-contact flags | "You're drifting off" warnings |
| Auxiliary | Human steer / accelerate / brake (behaviour cloning) | Reported, not relied on |

Why: navigation labels are **deterministic and noise-free** (avoids TensorKart's ambiguity), **speed-independent**, aligned with what a blind player needs, and a small output space (matches the "start with left/right" advice).

Three label types, kept distinct:

1. **Observed actions** — what the player did (BC head).
2. **Recommended state / actions** — derived from the expert racing line (main head).
3. **Audio guidance** — what to say and when (output of the guidance layer, not directly learned).

---

## 4. Label design for anticipation

**Privileged-label distillation:** RAM is the teacher at training time; the model only ever sees pixels.

1. **Racing line.** For each track, take the best expert lap's (x, y) trajectory from RAM. Compute curvature κ(s) as a function of arc length s.
2. **Projection.** For any frame from any driver, project the kart onto the racing line → s₀. Labels: heading change / curvature at s₀ + d for each d. A *turn-onset* event is where |κ| crosses a threshold.
3. **Time conversion.** Divide distance by current speed → report *time-to-turn*.
4. **Required lead time.** speech latency (~0.3–0.5 s) + utterance length (~0.6 s) + human reaction (~0.3–1 s) ⇒ guidance must fire **≈1.5–2.5 s ahead** **[A — literature ranges, to cite]**. "Turn within the next 1–3 s" is an explicit classification target.
5. **Behaviour-cloning lag.** Estimate the human perception→action delay k by cross-correlating steering with the curvature label; train BC on a<sub>t+k</sub>. Small, reportable analysis (addresses the "image delayed vs action" point from meeting 2).

---

## 5. Evaluation protocol

### Splits (no leakage)
- Split by **whole race / session**, never by frame.
- Main generalisation test: **leave-tracks-out** (e.g. train on Mushroom Cup + 2 Flower Cup tracks, test on the rest).

### Offline metrics
- Turn-class macro-F1 per horizon
- MAE of predicted heading change
- Event-level precision / recall with a tolerance window
- Warning lead-time distribution
- Inference latency

### Closed-loop: the "audio-only driver" (key idea)
A scripted driver in the emulator that receives **only the spoken instruction tokens**, with simulated reaction delay. Answers objectively, without participants, *whether the guidance alone gets you round the track.*

- Metrics: lap completion, lap time, off-track time, instructions/minute (verbosity), missed critical instructions.
- Conditions: no guidance · RAM-oracle guidance (upper bound) · pixel-model guidance.

### Human pilot (optional)
Blindfolded sighted volunteers, with vs without guidance, a few laps each, light consent form. Blind / low-vision participants only if the professor can arrange it.

### Camera domain shift
- (a) Synthetic degradation set: perspective warp, blur, moiré, glare, colour shift.
- (b) **Real iPhone set, labelled for free:** emulator on a monitor with RAM logging, film with a phone, sync via a flash frame.
- Report the performance drop and how much augmentation recovers.

---

## 6. Roadmap (Nov 20 → Dec 17)

Experiment freeze **Dec 13**; report writing starts **Dec 8**.

| Week | Deliverables |
|---|---|
| **Nov 20–26** | Emulator go/no-go · SMK integration (verified RAM addresses) · keyboard recorder (frame + action + RAM at 60 Hz, stored at 15 Hz) · label generator · first data on 3 tracks |
| **Nov 27–Dec 3** | Bulk data collection (time trials first, no opponents; then GP) · deliberate recovery clips · split protocol fixed · baselines: single frame, frame stack, +GRU, frozen pretrained encoder |
| **Dec 4–10** | Guidance layer (priorities, cooldowns, hysteresis, keep-most-urgent) · TTS (macOS `say` / Piper) · live loop with latency logging · audio-only driver evaluation · camera set + augmentation |
| **Dec 11–17** | Ablations · camera results · optional human pilot · report + code cleanup · fun commentary / LLM voice only if everything else is done |

---

## 7. Team roles

Everyone plays to collect data.

| Who | Area | Responsibilities |
|---|---|---|
| Teammate 3 | Infrastructure | Emulator integration, RAM map, recorder, live loop, TTS, latency measurements |
| Rita | Vision models | Baselines, pretrained encoders, temporal models, augmentation, camera domain shift |
| Kenza | Labels & evaluation | Racing-line / anticipation labels, split protocol, guidance policy, audio-only driver, metrics; optional LLM commentary or DAgger/RL refinement |

---

## 8. What makes this an ML project

Research question: ***Can an egocentric vision model predict upcoming navigation demands early enough to guide a human, and how robust is it to camera domain shift?***

Contributions:

1. Privileged-label distillation (RAM teacher → pixel student)
2. Accuracy vs anticipation-horizon study
3. Ablations: single-frame vs temporal, scratch vs pretrained encoder
4. Generalisation to unseen tracks
5. Human perception→action lag analysis
6. Emulator → camera domain shift and augmentation
7. Closed-loop evaluation of guidance via the audio-only driver

---

## 9. Deprioritised

- **Reinforcement learning** — the RAM racing line already provides "recommended action" labels (the role the professor saw for RL). RL needs reward integration → stretch goal. *Discuss with the professor.*
- **Vision-language models in the steering loop** — too slow (~1 s/call); fine for occasional commentary.
- **Native iPhone app** — stretch. A small CNN converts easily to CoreML, but phone video + speech is mostly engineering.

---

## 10. Open questions for the professor

1. Is predicting navigation geometry (rather than controller actions) acceptable as the main ML target, with RL optional?
2. Can the lab provide access to blind or low-vision testers?
3. Is a live camera demo required, or is a camera-robustness study sufficient?

---

## Appendix A — Emulator go/no-go check

**Purpose:** before investing in anything else, prove that the one fragile dependency — running SNES Super Mario Kart under Python on Apple Silicon with RAM access — works. Time-box: **1–2 days, one person.** Everything is throwaway except the integration files and recorder skeleton.

| # | Step | Pass criterion |
|---|---|---|
| 1 | **Install** stable-retro in a fresh Python 3.11/3.12 venv (native arm64; `platform.machine() == "arm64"`). Run a bundled game. | Env steps without crashing |
| 2 | **Import ROM** (`stable_retro.import` on our legally owned SMK ROM). Note the ROM SHA-1. | ROM recognised (or integration skeleton created for it) |
| 3 | **Render check.** Step ~600 frames with no input, save PNGs. Compare against a reference screenshot / video of the title screen and a race start. | Correct colours, no garbled Mode-7 graphics. If corrupted → retry via Rosetta x86_64 Python or the `stable-retro-apple-silicon` fork |
| 4 | **Create integration.** Use the integration UI or a script to make a save state at the start of a Time Trial (e.g. Mario Circuit 1, 50cc). | `env.reset()` lands on the start line reproducibly |
| 5 | **Find RAM addresses.** Starting from MariFlow's addresses (§1), confirm by experiment: kart X, Y, heading, speed, lap/checkpoint, (surface type). Drive straight → X/Y change monotonically; turn → heading changes; stop → speed 0. Write them into `data.json`. | All core variables verified and readable via `info` |
| 6 | **Control + speed.** Map keyboard → SNES buttons in a small pygame loop; drive a full lap by hand at 60 fps. Measure headless steps/sec. | Playable at 60 fps; headless ≥ several hundred fps |
| 7 | **Recorder skeleton.** Log `(frame, buttons, RAM vars, timestamp)` for one lap to disk (e.g. `.npz`/Parquet + PNG/MP4). Replay the action log from the save state. | Replay reproduces the trajectory (determinism) |
| 8 | **Label sanity.** Plot the lap's (x, y) trajectory from RAM and heading-change vs distance. | Plot visibly matches the track shape |

**Decision:**
- **GO** if steps 1–7 pass natively or via Rosetta → stable-retro on Mac is the platform.
- **PARTIAL** if rendering only works on Linux → collect/play on Linux (cluster, VM, or teammate machine), develop models on Mac.
- **NO-GO** if Snes9x under stable-retro can't run SMK anywhere → BizHawk + Lua on a Windows/Linux machine, streaming frames/RAM to Python over a socket (MariFlow-style).

**Output of the check:** a short note in `docs/` with the outcome, verified RAM addresses, measured fps, the integration folder, and the recorder script.

---

## Sources

- MariFlow Manual (SethBling, PDF) · [MariFlow video](https://www.youtube.com/watch?v=Ipi40cb_RsI)
- [NeuroKart](https://github.com/nikhildhawan117/NeuroKart)
- [TensorKart](https://github.com/kevinhughes27/TensorKart) · [gym-mupen64plus](https://github.com/kevinhughes27/gym-mupen64plus) · [mupen64plus-input-bot](https://github.com/kevinhughes27/mupen64plus-input-bot) · [blog post](https://www.kevinhughes.ca/blog/tensor-kart)
- [stable-retro](https://github.com/Farama-Foundation/stable-retro) · [macOS installation](https://stable-retro.farama.org/main/macos_installation/) · [stable-retro-apple-silicon](https://pypi.org/project/stable-retro-apple-silicon/)
- [BizHawk](https://github.com/TASEmulators/BizHawk) · [BizHawk on TASVideos](https://tasvideos.org/HomePages/YoshiRulz/BizHawk) · [BizHawk Lua functions](https://tasvideos.org/Bizhawk/LuaFunctions)
- [Xbox Accessibility Guidelines 106](https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/106)
