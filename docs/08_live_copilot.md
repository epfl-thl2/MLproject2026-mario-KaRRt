# Live voice copilot and demo

*Code: `scripts/live.py` (keyboard play, inference, speech and MP4 capture), `smk/speech.py` (cue audio), `scripts/voice_lines.py` (lines for a recorded voice), `scripts/benchmark_speech.py` (synthesis timing).*

## 1. Run the live loop

Follow the [repository setup](../README.md#setup), then run from the repository root.

```bash
.venv/bin/python scripts/live.py
```

The default run is Mario Circuit 1 Time Trial with the RAM oracle. Hold **X** to accelerate, steer with the **arrow keys**, and press **Esc** to quit. Use `--state <Course>.TimeTrial` to choose another generated start state. Oracle mode also needs a reference file in `references/` for that course.

The emulator targets 60 fps and the guidance policy runs every four frames (about 15 Hz). The oracle derives perception from emulator RAM and the reference line. With `--checkpoint`, the live loop feeds predictions from an exported M1–M4 model on game frames into the same policy, including the steering corrections (`NUDGE_*` and `BACK_*`) from the `steer_to_line_8` head; models exported before that head give turn and wrong-way guidance only. `Predictor` decides whether the kart is moving from frame differences, with the same threshold as the closed loop. See the [guidance interface](07_guidance.md) for the perception fields and cue vocabulary. On exit, the script reports frame rate, cue count, and median and 95th-percentile timings for its stages.

## 2. Speech and latency

- By default the live loop runs the same guidance policy as the [closed-loop evaluation](07_guidance.md#4-closed-loop-protocol), without praise. `--fewer-cues` is an option for the demo that has not been evaluated in the closed loop yet: it skips ordinary advance warnings (sharp-turn warnings stay), it drops a nudge toward the upcoming turn while the kart is less than 40° off the line, and it says nothing but the wrong-way warning while the kart faces backwards. Immediate turn cues, wrong-way warnings and off-track recovery are unchanged.
- The live loop counts down “Three! Two! One!”, 3, 2 and 1 s before the start (the game's race timer, RAM `0x146`, which counts up to 0 at GO), and says “Go!” when the Time Trial countdown ends, announces the first four completed laps when speech is free, and says “Lap five complete. Finish!” at the end. Immediate guidance (turn now, steering corrections, wrong way) can interrupt a lap cue; advance warnings and “Straight” wait for it to end. The game’s **Retry** option resets lap tracking, guidance, and frame history at the next start.
- After the finish, the live loop reads the final timer digits from the native game image, prints the result to the terminal, and announces it to the hundredth of a second. Speech synthesis for the time runs in the background while the emulator keeps rendering. If the digits are unreadable, the terminal reports that and the finish cue still plays.
- Add `--tones` to use the [guidance layer’s stereo tones](07_guidance.md#7-stereo-tone-cues-dec-2) for immediate turns and steering corrections. Left cues play on the left and right cues play on the right. Start, finish, and advance warnings remain spoken. MP4 capture includes both audio channels.
- Add `--steer-tone` for two stereo sounds built on those tones, in the same left-ear-means-left convention (`smk/steer_tone.py`):
  - **Steering ticks**, like a parking sensor: short ticks (quieter than the beeps, on a third channel) in the ear of the side to steer to, that ear only, faster (2 → 8 a second) and higher (left a low hollow “bop”, 330 → 440 Hz; right a high clear “bip”, 880 → 1170 Hz) the further the kart points off the line 8 tiles ahead (6 levels from 15° to 75°); they stop when it points along it (within 15°: a sighted driver is typically 18° off, 9 times in 10 within 42°).
  - **Off-road hum**: off the road (more than 1 tile, from the game's road margin, i.e. the track's tile map), a low throbbing hum (110 + 165 Hz, on a fourth channel) in the ear of the side the road is on (the side of the line 8 tiles ahead, not the nearest road, which can be another part of the track across a hairpin), louder the further off (loudest from 10 tiles); it stops back on the road, so “On the road.” is not said.

  - **Which way, and how much**: with the game (`--steer-tone game`) the ticks follow the turn back to the line and along the road (`smk.guidance.road_turn`): align with the road 8 tiles ahead, plus an approach toward the line of atan(offset / 8 tiles), never steeper than 45°. Far off the road that is a firm turn toward it, then, as you get closer, a small turn back to run along it, instead of aiming at the line point 8 tiles ahead (a 90° turn from 17 tiles off, then as much back). With `--steer-tone model` the ticks look 0.6 s ahead instead (`LEAD`; with the game, the reaction-aware ticks below do this): the bearing plus its rate of change): already turning toward the road, they stop early and, if you keep turning fast near the line, tick briefly the other way. It was 0.3 s until the live runs of Dec 16, where the kart kept turning for about 1 s (45-75°) after the ticks of a side had ended. In the emulator, simulated drivers who react in 0.5-0.65 s get 17 % further with 0.6 s (12 settings, 60 races each). After the start they keep ticking while the kart stands still (stuck: which way to turn to get out), and while a word plays they tick at half volume instead of stopping.

  - **Counting on your reaction** (`smk/anticipate.py`, the default with `--steer-tone game`; `--reaction MS`, default 650): a tick changes the steering only ~0.6 s later, and the arrow is let go as late after the last one. The ticks now remember those you have not reacted to yet, play the kart forward over them (it turns 105°/s with an arrow held, 0.25 s lag: 91 % of the turning in 7 live runs), and give only the turn still needed after that. They are silent within 22° (not 15°) and never slower than 5 a second (not 2), so that their end is noticed sooner. In the emulator, a simulated blind driver (reaction 0.45-0.65 s, sometimes slower; holds the arrow while it ticks) is off the road 28 % of the time instead of 50 % and gets 2.54 laps instead of 1.64 (3 train tracks × 12 races of 75 s); on 5 other tracks, not used for tuning, 21 % instead of 29 %. With reactions of 0.35 s and 0.75 s it is still better (27 % instead of 41 %, 39 % instead of 54 %). The same driver in the live app, one race each on Mario Circuit 1: 16 % instead of 46 %. **It did not carry over to the player** (one race, Dec 16, 19:39: 46 % off the road, 44 % with the older ticks at 18:38). The simulated driver tapped 0.25 s for a lone tick; the player holds ~0.5 s, skips about one lone tick in four, and lets go 0.85-1.0 s after the last tick. With those timings the simulation gives 45 % (older ticks 53 %) and no setting of the ticks tried (24) got below about 41 %, while holding the kart to 18 tiles/s gives 32 % and as many laps (2.02 against 1.81), and 15 tiles/s 29 %.

  - **Not against the bend** (`AGAINST_BEND`): in a bend, or 0.8 s before it, no tick asks to steer against it unless the kart points more than 35° too far that way now; "you will turn too far" is silence instead. In a race driven with eyes open (Donut Plains 1, Dec 16, 20:53, 7 % off the road) 52 % of the ticks in bends were in the opposite ear. Replayed on it, the rule leaves 62 of those 200 ticks. For the simulated driver with the player's timings it is about neutral: off the road 44 % instead of 41 % on 3 tracks × 14 races, 29 % instead of 32 % on 5 others × 5 (standard errors 1 and 4 points).

  - **Tested and removed: a gas note** (was `--gas-cue`): a steady 300 Hz note in both ears before a bend too sharp for the speed; let go of the gas until it stops. With the first simulated driver: off the road 21 % instead of 28 %. With the player's real timings (below) it does nothing useful: 41 % instead of 42 %, 1.83 laps instead of 1.96 (3 tracks × 16 races of 75 s).

  - **Tested and not built: a note above a set speed** (let go of the gas while it plays; lifted 0.6 s late). Best setting (on when the speed expected 0.6 s later passes 18 tiles/s, off at 15): off the road 32 % instead of 42 %, but 1.61 laps instead of 1.96, with the note on 38 % of the time, 30 times a minute. On Mario Circuit 1 33 % instead of 39 % and 2.07 laps instead of 2.75, so about 12 s off the road per lap instead of 11.

  - **Removed: the older ticks** (were `--tone-lead MS`, default 150, with the 0.6 s look-ahead above, which `--steer-tone model` still uses): the ticks were for where the kart will be that much later, going straight on at its speed (labels `*_early`, no longer computed). In the live runs of Dec 16 the kart turned 0.6-0.9 s after a first tick on a new side (median per run; the player's reaction plus the kart's own response). In the emulator, a simulated blind driver who hears only the ticks (reaction 0.25-0.45 s, 3 train tracks, 75 s, 144 races per setting) drives 2.12 laps without a lead, 2.26 with 150 ms, 2.36 with 300 ms and 2.38 with 450 ms (standard error 0.06). Tapping the key at each tick beat holding it while they tick: 2.35 against 1.90 laps without a lead.

  While going the wrong way the hum is quiet, but the ticks go on, always toward the road, so there is one direction to follow at all times. Facing back (the road more than 120° round) they keep their ear until the other way is clearly shorter, instead of jumping from side to side at 180°. (For a while on Dec 16 they followed a side fixed from the heading when the turn back started: often the longer way round, then a jump to the other ear.) “Wrong way” comes from the game's heading, and its "turned around" flag only while moving and facing more than 90° off: standing it stays set, and it also came on 3-65° off the road's direction (false “Wrong way!”, live runs Dec 16). The ticks are quiet before the kart first moves; the hum gets softer while a word or a turn beep plays. With `--coach` alone the first turn is said at “Go!” even before the kart moves (Mario Circuit 1 starts in a left curve). They replace the correction beeps (`NUDGE_*`, `BACK_*`), and with `--coach` all steering words except “Left / right turn ahead.” (live runs, Dec 16: “Left!”, “Enough left” and “Road on your left” often went against the ticks, in a second voice). Speech is then only:

  - “Left / right turn ahead.”, once per turn, also for sharp ones (no “slow down”), and not while the ticks point the other way by more than 15°. With `--steer-tone game` and `--camera` the call comes from the game's map, 2 s before each turn of 30° or more (`game_turn_ahead`): in 6 live runs it would call all 113 turns, the model called 56. With `--steer-tone model` the model gives the call; with `--camera` the game's turns check it (`game_turn_sides`: here, within 32 tiles or 4 s ahead), so a call for a side without a turn is dropped: 46 of 167 in 9 live runs of Dec 16. The model still misses about half of the turns;
  - “Wrong way!”, at most every 8 s, and “Stop! Back on track.” (`BACK_ON_TRACK`) once after it, when the kart is on the road again and facing along it within 45°;
  - “Okay, good! You're on track.” (`ON_TRACK`) after 0.5 s on the road, moving and within 25° of the right direction: after each recovery, else after 8 s without speech;
  - start, laps and finish.

  Every cue with a side (“Left turn ahead.”, …) plays in that ear only, like the ticks (`smk.speech.one_ear`).

  With `--voice-dir`, every line is in that voice. A coach line without its own clip plays another clip of the folder (`smk.speech.STAND_INS`: e.g. `ON_TRACK` plays `NICE`, “Nice turn!”; `TURN_BACK_LEFT` plays `WRONG_WAY` in the left ear), and the finish time is printed but not spoken. In `data/voices/mario`, `BACK_ON_TRACK` is the “Wahoo!” of `LAP_1` and `COUNT_1`-`COUNT_3` are the numbers of the lap clips; replace them with recorded lines when there are some. Replaying three live runs of Dec 16 (afternoon) through the policy, spoken messages without the turn calls drop from 15-19 to 4 a minute, with “on track” 3-13 times a race.

  The bearing for the ticks comes from the game (`--steer-tone`, `--steer-tone game`: with `--camera`, or the RAM oracle without `--checkpoint`) or from the model's `steer_to_line_8` head (`--steer-tone model`); off the road (`--coach`) the ticks follow the game, as the model only guesses there, and the hum always needs the game. On the recorded phone race (Dec 14) the ticks stop 42 % of the time and stay at levels 1-2 60 % of the time; on a live run off the road 68 % of the time (Dec 16, 52 s) the spoken messages drop from 30 to 16 a minute. `--camera-debug` logs every tick and hum change in `session.npz` (`tone_t`, `tone_level`, `hum_t`, `hum_volume`) and the game buttons held, at each change during the race (`key_t`, `key_held`, e.g. `B+LEFT`; no other key); `scripts/analyze_live.py` then tells taps from holds and how soon the arrows follow the ticks; `--demo` MP4s include the ticks but not the hum.
- **Where the cues come from, and the live races (a pilot).** `--steer-tone` defaults to `game`: the ticks, the off-road hum, “turn ahead”, “wrong way”, “back on track” and “on track” then come from the game's RAM and the reference line, not the model. Only `--steer-tone model` takes the ticks and the turn calls from the camera model. All the live races below used `--camera --coach --tones --steer-tone game`, so they measure the sound design with perfect guidance, not the camera model; the report and the demo video must say so. Team members, one blind race per condition (5 laps, Dec 16), each “after” played after its “before” (learning effect): a first test, not evidence of an improvement.

  | Track | Race | Ticks | Off the road | Race time |
  |---|---|---|---|---|
  | Mario Circuit 1 | before | older ticks (`--tone-lead`, removed) | 44 % | 144 s |
  | Mario Circuit 1 | after | reaction-aware | 44 % | 125 s |
  | Donut Plains 1 | before | reaction-aware, before “not against the bend” | 53 % | 243 s |
  | Donut Plains 1 | after | + “not against the bend” | 47 % | 187 s |
  | Donut Plains 1 | eyes open | reaction-aware, before “not against the bend” | 7 % | 114 s |

- **Tested and removed: driving help** (was `--assist`; not wanted, as it changes how the game drives): the player still steered and drove, but the game ignored an arrow once the kart had turned enough that way (counting the ~0.3 s it keeps turning) or when it pointed away from the road, and (`full`) the gas while the kart pointed more than 45° off at more than 14 tiles/s. In the emulator, a simulated blind driver letting go ~0.6 s after the last tick (3 train tracks × 5 races of 75 s) was off the road 46 % of the time without it, 16 % with the arrows only and 5 % with the gas too (1.89, 3.17 and 3.16 laps). In a live race with it (Mario Circuit 1, Dec 16, 19:01) the player was off the road 8 % of the time, against 44 % without.
- The default engine is macOS `say`. The script prepares missing clips before opening the game and reuses them from `runs/speech-cache/` on later launches. If `say` generates a silent clip, that cue falls back to asynchronous live speech while the other cached clips remain available.
- To use Piper, install `piper-tts` into the project environment and download a voice. Keep its `.onnx` and `.onnx.json` files together. Pass `--piper-model /path/to/voice.onnx` to the live script. See the [Piper CLI instructions](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md).
- **Recorded voice** (e.g. a character voice for a young player, as the professor suggested): `--voice-dir <folder>` plays one recorded clip per cue, named after the cue (`LEFT_NOW.mp3`, `GO.wav`, …; `.wav`, `.mp3`, `.ogg`, `.m4a`, `.aiff` or `.flac`, converted with macOS `afconvert` when pygame cannot read them). Cues without a clip are synthesized as before, and so is the finish time, which is only known after the race. `scripts/voice_lines.py` lists the 34 lines (21, the countdown `COUNT_3`, `COUNT_2`, `COUNT_1`, plus 10 for `--coach`: `ON_TRACK`, `ENOUGH_LEFT`, `ENOUGH_RIGHT`, `GOOD`, and with `--camera` `TURN_BACK_LEFT`, `TURN_BACK_RIGHT`, `BACK_ON_TRACK`, `ROAD_LEFT`, `ROAD_RIGHT`, `BACK_ON_ROAD`) (`--csv` writes them for whoever records them) and `--check <folder>` reports which clips are missing or misnamed. The wording can change, but keep each line's meaning and side, and keep steering lines short: the policy waits for a clip to end before the next message, so a longer clip delays the next cue. With `--tones` the 4 correction cues (`NUDGE_*`, `BACK_*`) are always tones and need no clip; the 4 turn-now cues are tones too, except for a turn that got no spoken warning, which is spoken (record them). Keep voice clips out of git (e.g. under `data/voices/`).

```bash
.venv/bin/python scripts/voice_lines.py --csv voice_lines.csv
.venv/bin/python scripts/voice_lines.py --check data/voices/mario
```

### Mario voice in English or Swedish

The copilot is meant for the professor's young nephew, who is Swedish, so we generated Mario's voice (fish.audio) in **English** and in **Swedish**. The clips are on the shared drive, not in git (`data/` is ignored). Only the folder passed to `--voice-dir` selects the language: the guidance is the same.

1. Copy the two folders from the drive into the repository: `data/voices/mario/` (English) and `data/voices/mario-sv/` (Swedish), each with 21 files named after the cues.
2. Check them: `.venv/bin/python scripts/voice_lines.py --check data/voices/mario-sv` should report `21 / 34` until the countdown (`COUNT_3`, `COUNT_2`, `COUNT_1`) and the 10 `--coach` lines are recorded (“Okay, good! You're on track.”, the only one used with `--steer-tone`; “Enough left.”, “Enough right.”, “Good, straight.”, “Wrong way! Turn left.”, “Wrong way! Turn right.”, “Stop! Back on track.”, “Road on your left!”, “Road on your right!”, “On the road.”); without them those cues use the computer voice.
3. Run the copilot in the language you want (hold **X**, arrows to steer, **Esc** to quit; headphones for the tones):

```bash
.venv/bin/python scripts/live.py --voice-dir data/voices/mario --tones       # English
.venv/bin/python scripts/live.py --voice-dir data/voices/mario-sv --tones    # Swedish
```

Add `--checkpoint checkpoints/m2-final/model.pt` for guidance from the model instead of the RAM oracle, `--state <Course>.TimeTrial` for another track. Without `--tones`, the steering cues are spoken too (all 21 clips are in both folders). With `--tones`, a turn that got no spoken warning (e.g. a right turn right after a left one) is spoken (“Right!”) instead of beeped.

| | English (`mario/`) | Swedish (`mario-sv/`) |
|---|---|---|
| Start (`GO`) | “Let's-a go!” | “Nu kör vi!” |
| Advance warnings | “Left turn ahead.”, “Sharp left ahead, slow down!” | “Vänstersväng snart.”, “Skarp vänster, sakta ner!” |
| Turn now / corrections (without `--tones`) | “Left!”, “Hard left!”, “Bit left.”, “Back left!” | “Vänster!”, “Skarpt vänster!”, “Lite vänster.”, “Tillbaka, vänster!” |
| Straight / wrong way | “Straight!”, “Oh no, wrong way! Turn around!” | “Rakt fram!”, “Oj, fel håll! Vänd om!” |
| Laps 1–4 | “Wahoo! Lap one complete!” … “Lap four complete! One more!” | “Wahoo!” (laps 1, 3) / “Yahoo!” (laps 2, 4), cut from the Swedish clips: the full lines were too long |
| Finish | “Lap five complete. Finish! Yahoo!” | “Varv fem klart. Mål! Yahoo!” |
| Finish time | Printed, not spoken | Printed, not spoken |

To regenerate a clip, use the line above (or `scripts/voice_lines.py` for the English list), save it under the cue's name in the right folder, and run `--check` again. A clip for a cue overrides synthesis only in the folder it is in, so a missing Swedish clip falls back to the English computer voice, not to the English Mario clip.

- To check audio quickly, run `say "Left turn ahead"` in the terminal. Add `--mute` to the live script to test gameplay and policy timing without audio. Recovery tokens such as `BACK_LEFT` mean steer left while moving forward to get back toward the driving line.

```bash
.venv/bin/python scripts/benchmark_speech.py --piper-model /path/to/voice.onnx
```

The benchmark reports uncached synthesis time and leading silence for the same four cues in each engine. Omit `--piper-model` for a macOS-only run. The live timing summary measures software dispatch; measuring first audible sound requires capturing the audio output.

## 3. Record a demo

Install FFmpeg and make sure `ffmpeg` is on your PATH. For the model demo, install PyTorch in the project environment and run `python scripts/export_model.py --best`, or use the exported `model.pt` from the shared drive. To export a specific training run, pass its name to `scripts/export_model.py` in place of `--best`.

```bash
.venv/bin/python scripts/live.py \
  --checkpoint checkpoints/example-run/model.pt \
  --piper-model /path/to/voice.onnx \
  --demo runs/live-demo.mp4
```

Replace the example checkpoint and voice paths with your own. Drive a lap and press **Esc** to encode the MP4. The video contains gameplay frames and the cached speech cues as they were scheduled during the run. You can omit `--checkpoint` to record an oracle demo, and omit `--piper-model` if macOS produces usable cached clips. Use a new output filename for each capture. If `say` falls back to live speech, use working Piper clips for recording the speech track.

The recorder stores raw RGB frames until encoding. At 60 fps this uses about 10 MB/s of temporary disk space, or about 1.2 GB for two minutes.

## 4. Verified and still to do

| Area | Verified | Still to do |
|---|---|---|
| Live loop | Headless oracle run sustained 60 fps and dispatched guidance. Guidance tests pass in CI. | Playtest cue timing with real speech and headphones and tune cues that arrive too late. |
| Speech | Cache reuse and silent-clip fallback checked. One shell run produced silent `say` files and took 609–630 ms per uncached clip. Kenza's Mac produced 15 audible clips on the first launch. | Run Piper with a real voice, compare the spoken cues, and measure message-to-audible-onset latency. |
| Demo | Verified MP4 video and audio with synthetic cues at live guidance events. [PR #7](https://github.com/epfl-thl2/MLproject2026-mario-KaRRt/pull/7) adds `scripts/export_model.py --best` to produce a self-contained `model.pt` and `smk.inference.Predictor` for inference on live frames. | Verify live predictions and inference latency with the exported model, and record a complete lap with audible guidance. |
| Training data | Recordings are on the shared drive under `data/raw/<player>/`. Training and evaluation on the frozen track split are in [PR #4](https://github.com/epfl-thl2/MLproject2026-mario-KaRRt/pull/4), with leave-one-track-out cross-validation in [PR #9](https://github.com/epfl-thl2/MLproject2026-mario-KaRRt/pull/9). | Finish any missing runs or reference laps. |
| Camera capture | Guided setup: `live.py --camera ... --camera-wizard` (photo with retake, corners with a magnifier, live match meter); `scripts/camera_setup.py --fake` tries it without a phone. Alignment and paired evaluation are built (`scripts/align_camera.py`, `evaluate_camera.py --runs`). First real clip (iPhone 15 Pro Max, Mario Circuit 1, Dec 14): mean brightness did not work (auto-exposure flattens it), so frames are matched on thumbnails with the static content removed. The emulator ran at 58.7 fps, not 60, while recording, with a stutter after the start, so the clip is mapped piecewise (1 s windows). Frames with a distinct match: median 0.35, 90th percentile 0.87 emulator frames off; the race timers agree in the check images. | Film Ghost Valley 2 the same way, then `make_labels.py`, `align_camera.py <run>.npz <clip> --move-source` (the filmed run goes to `data/camera/source/`, never trained on), look at `runs/camera/<run>/`, and `evaluate_camera.py <models> --runs`. |
