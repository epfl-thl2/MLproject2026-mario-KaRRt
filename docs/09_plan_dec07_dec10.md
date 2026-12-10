# Plan: Mon Dec 7 – Thu Dec 10

*Status: proposal, Dec 7. Previous plan: [06](06_plan_nov26_dec03.md). Experiment freeze **Sun Dec 13**; report and code due **Thu Dec 17**.*

Thursday's meeting is our last chance to get the professor's input before the freeze, so we bring results, not plans. Four things to show:

1. **The model in the loop.** Closed-loop progress with oracle vs model perception (the cost of imperfect perception), and a demo video of a live lap guided by the model.
2. **An honest generalisation number.** Leave-one-track-out cross-validation, scored on the last epoch, on the 10 training tracks.
3. **A real camera number.** The same frames, clean vs filmed with a phone, for models trained with and without camera augmentation. Today's camera result uses our own synthetic degradations, so it cannot tell whether they look like a real camera (#8 review).
4. **The report outline**, with every table and figure assigned to a person.

## Where we are

| Item | Status |
|---|---|
| Pipeline: recording, labels, dataset, M0–M4, export, live copilot, bot recorder, CI | ✅ Built, in 9 PRs (+ Kenza's #14), reviewed, merging Tue |
| Held-out-track result | ⏳ Ghost Valley 2: F1@16 0.38 vs 0.78 on a seen track (1 seed). Cross-validation not reported yet |
| Closed loop | ✅ Oracle only: no guidance 0.42 → speech 0.92 → tones 1.02 laps in 90 s (8 tracks, 3 seeds) |
| Model in the closed loop and live | ❌ Blocked: the model has no steering head, so it gives no `NUDGE` / `BACK` corrections |
| Camera robustness | ⏳ Synthetic only: `camera_degrade` (#8), tested with the same degradations used in training. ❌ No real phone footage yet |
| Data | ✅ BC1 + BC3 runs on the drive; 34 bot runs. ✅ Dec 8: DP2, MC3, MC4 have references and are training tracks (#20): **10 training tracks**. ❌ CI2 and KB1 have no reference (no lap ≥ 95 % on road) |

## Critical path

```
Tue  merge all PRs ─► relabel + rerender ─► Rita: steering head ─► Wed 18:00 export ─┬─► Kenza: closed loop, model condition
                                           Kenza: model condition in closed_loop.py ┘└─► Rihab: demo lap with the model
```

Everything for Thursday hangs on the **steering head** (`steer_to_line_8`). If it is not exported by **Wed 18:00**, we use the fallbacks at the end.

The **real camera experiment** is off the critical path: it needs only models that exist today (the current M2 exports with and without `--camera-p`) and Rihab's capture, so it can start Tuesday.

## Real camera experiment

**Question:** how much do the models lose on frames filmed by a phone, and does training with `camera_degrade` recover it?

1. **Capture (Tue).** Phone on a tripod (or a stack of books) in front of the monitor, slightly off-axis as a player would hold it, **60 fps, exposure and focus locked**, room lights as in a normal session. While the phone films, drive with `record.py` as usual: **1 lap each on Mario Circuit 1 and Ghost Valley 2** (one seen track, one held-out). Never the test tracks. Optional: a second take with different lighting or angle.
2. **Clean frames.** `rerender.py` on the two recordings gives the exact clean frames and labels for every emulator frame (deterministic replay).
3. **Screen registration.** Click the 4 corners of the game screen once per clip; warp every phone frame to 256×224 with that homography. Do not crop more than the screen: the bezel and glare are part of the test.
4. **Time alignment.** Mean brightness per frame (or the mean absolute frame difference) of the phone clip vs the rerendered clip: cross-correlate to find the offset, and use the phone timestamps (variable frame rate) to map each phone frame to the nearest emulator frame. Check it visually on 3 points of the lap (start, middle, finish line). Target: off by ≤ 2 emulator frames.
5. **Dataset.** Write the aligned phone frames as a normal run in the `frames_s4` format, under a `phone` player, with the labels of the rerendered run. The models then read it like any other run.
6. **Evaluation.** Add `--runs` to `scripts/evaluate_camera.py` so it can take explicit runs. Paired comparison on the **same frames**: clean vs phone vs synthetic `camera_degrade` of the clean frames, for M2 trained **without** and **with** `--camera-p` (and Rita's new export if it is ready). Report F1@16 for turns and wrong way, and MAE for `road_margin` (and `steer_to_line_8` when it exists).

**What it tells us:**

| Result | Meaning |
|---|---|
| Phone ≈ clean | The camera is not the problem; augmentation is optional |
| Phone ≪ clean, augmentation closes the gap | `camera_degrade` is realistic enough: keep it, report it |
| Phone ≪ clean, augmentation does not help | Our degradations miss something real: compare phone vs synthetic frames side by side to see what |

**Stretch, only if everything above is done:** a live lap where the copilot reads the phone (or a webcam) instead of the emulator frames. Not needed for Thursday.

## Tuesday Dec 8: merge day

**Merge order** (each PR after the fixes from its review):

1. **#10** (CI) first, so the PRs after it are checked.
2. The stack **#4 → #5 → #7 → #8 → #9 → #11**. After each merge, retarget the next PR to `main` (GitHub does it when the merged branch is deleted) and wait for CI.
3. **#13** (bot), then **#12** (live copilot). Their README lists conflict on one line: keep both.
4. **#14** (Kenza's projection fix) last.

**Right after the merges** (Rita, on the machine that trains):

- `make_labels.py data/raw`: all players and the bot (the labels change after #14).
- `rerender.py` on the BC1 and BC3 runs from the drive (they have no frames yet).
- Everyone pulls `main`.

**Training tracks (updated Dec 8, #20):** Rita made references for Donut Plains 2, Mario Circuit 3 and Mario Circuit 4 from human laps, so they are now **training tracks (7 → 10)**. Validation (Ghost Valley 2) and test (Mario Circuit 2, Vanilla Lake 1) are unchanged, and the change is logged in `configs/splits.json`. Choco Island 2 and Koopa Beach 1 stay out (no lap reached 95 % on road) and are listed as future work. Human runs on them before today's recordings: Donut Plains 2 (3), Mario Circuit 3 and 4 (1 each), so they carry little weight unless the bot or today's sessions add runs. **No more split changes after this one.**

## Tasks

### Rita: models (critical path)

- [x] **Tue:** merges, relabel, rerender (above).
- [x] **Tue–Wed:** add the `steer_to_line_8` head (regression, + = right), trained like `road_margin`. `Predictor.perception()` fills `steer_side = sign(steer_to_line_8)` and `steer_angle = steer_to_line_8`, and builds the model from the heads stored in the file (#7 review).
- [x] **Tue:** put the two current M2 exports, trained without and with `--camera-p` (#8), on the drive for the camera experiment (re-export them if needed, 5 min). *Done Dec 10 (late).*
- [x] **Wed:** train M2 with the head on all 10 training tracks (human + bot runs), validate on Ghost Valley 2, and **export by 18:00** to the drive. *Exported at 23:25 (`m2-final`, `m2-cam-final`), on the drive Dec 10.*
- [ ] **Wed night:** cross-validation, M2 with the head, 3 seeds, **last-epoch** scores (#9 review), same epoch budget for every model. With 10 training tracks there are 10 folds instead of 7 (~40 % more time): if it does not fit, hold out only the tracks with human runs (as `cross_validate.py` does since #11). If the machine has time, also M2 without bot runs (`--players`, training runs only, as in the #11 review). *Partly done: 1 seed (11 folds, 0.42 ± 0.12, [results](10_results.md)); seeds 1 and 2 still to run. Without bot runs: one Ghost Valley 2 run instead of a cross-validation.*
- **Bring Thursday:** the cross-validation table (mean ± std over tracks), Ghost Valley 2 with vs without bot data.

### Kenza: closed loop, report

- [ ] **Tue:** merge #14; small PR making the `stable_retro` import lazy in `smk/env.py` and removing `collect_ignore` in `tests/conftest.py` (#10 review).
- [ ] **Tue–Wed:** `model` condition in `scripts/closed_loop.py`: `Predictor` on the rendered frames every 4th emulator frame, `moving` from frame differences (not RAM), with speech and with tones. Test it with the current export (no steering head) first.
- [ ] **Wed–Thu morning:** with Rita's export, run the closed loop: no guidance / oracle / model, speech and tones, 11 tracks (10 train + Ghost Valley 2) × 3 seeds (~15 min). Also the current export without the head, as an ablation (perception without corrections).
- [ ] **Wed:** `--tones` in the live loop (stereo mixer, tones on a second channel), so Rihab's demo can use them.
- [ ] **Tue–Wed:** report outline, 4 pages: sections, each table and figure, who owns it. Shared on Wednesday evening.
- **Bring Thursday:** the oracle vs model table, the outline.

### Rihab: live system, demo, real camera

- [ ] **Tue:** merge #12 (after #13).
- [ ] **Tue:** camera capture: film the two laps (Mario Circuit 1, Ghost Valley 2) while recording them, then `rerender.py` them. Put the clips and recordings on the drive (never in git).
- [ ] **Tue–Wed:** `scripts/align_camera.py`: corner clicks → homography, brightness cross-correlation → frame offset, write the `phone` run. Visual check on 3 points per lap.
- [ ] **Wed:** `--runs` in `evaluate_camera.py`; run the paired evaluation (clean / phone / synthetic × without / with `--camera-p`). Add Rita's new export Thursday morning if it is ready.
- [ ] **Tue–Wed:** switch the live loop to `smk.inference.Predictor` (keep your `moving` detection) and test it with the current export.
- [ ] **Wed–Thu morning:** with Rita's export and Kenza's `--tones`, record a **demo lap on Mario Circuit 1 and on Ghost Valley 2** with audible guidance (`--demo`). Never on the test tracks (Mario Circuit 2, Vanilla Lake 1): we look at them once, at the freeze.
- [ ] *Optional, if time:* say vs Piper: time from message to first audible sound, a few cues each. Moves after Thursday if the camera work takes longer.
- **Bring Thursday:** the camera table and one figure (clean / phone / synthetic frame side by side), the demo video (≤ 2 min), the latency numbers (per stage).

Kenza helps with the capture on Tuesday (one drives, one checks the phone framing) and reviews the alignment script.

## Thursday Dec 10: meeting agenda

1. **Demo video** (2 min).
2. **Results:** cross-validation table; oracle vs model in the closed loop; speech vs tones; **real camera: clean vs phone vs synthetic**.
3. **Report outline.**
4. **Before the freeze, ask:**
   - Test evaluation: once, Mario Circuit 2 (theme seen in training) and Vanilla Lake 1 (new theme) reported separately. OK?
   - Camera: is the 2-lap phone set enough for the report, or should we film the test tracks once at the freeze too?
   - With 10 training tracks, is a negative generalisation result acceptable if we show what we ruled out (model size, pretraining, balancing, camera augmentation)?
   - Anything the professor expects in the report that this plan does not produce.

## After Thursday

- **Fri–Sun:** last fixes from the meeting; **Sun Dec 13 freeze**: final model chosen on cross-validation, evaluated once on the test tracks, final closed-loop run.
- **Mon Dec 14 – Thu Dec 17:** writing, figures, code clean-up, README.

## Fallbacks

| If … | Then |
|---|---|
| No steering head by Wed 18:00 | Closed loop and demo with the current export: turns and wrong way only. Report it as "perception without corrections", next to the oracle |
| Cross-validation not finished Thursday | Show Ghost Valley 2 (human + bot vs human only) and the folds done so far |
| Demo with the model unusable | Oracle demo (works today) + a model demo on a short straight section |
| A merge breaks CI Tuesday | Fix before merging the next PR; do not merge on red |
| Automatic time alignment fails | Align by hand: pick ~10 key moments per lap (start light, item boxes, finish line), interpolate between them, evaluate only frames within ±1 s of a key moment |
| No usable phone footage by Wed evening | Show 5–10 phone frames next to their synthetic versions (qualitative) and the plan for the freeze |

## Risks

- **One machine trains everything.** The relabel, rerender, head, export and cross-validation all run on Rita's machine from Tuesday to Wednesday night. Start the relabel and rerender right after the merges.
- **Bot data may hurt.** It is scripted and drives close to the reference line. The with vs without comparison tells us before the freeze.
- **The live loop with the model** has not run on real predictions yet. Testing with the current export on Tuesday finds problems early.
- **Phone footage of a monitor** has flicker and rolling bands (screen refresh vs shutter), moiré and reflections. Lock exposure, film at 60 fps, turn off lamps behind the phone. Some of it is exactly what we want to measure, so do not over-clean.
- **Alignment drift.** The phone frame rate is not exactly 60 fps; using its timestamps and checking 3 points per lap catches it. A 2-frame error is fine for labels that change slowly, not for turn onsets: also report F1 with a ±4-frame tolerance.
- **Two laps is a small test set.** It gives a paired comparison, not a precise number; report it as such.
