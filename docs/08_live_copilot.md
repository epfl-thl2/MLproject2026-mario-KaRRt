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
- The live loop says “Go!” when the Time Trial countdown ends, announces the first four completed laps when speech is free, and says “Lap five complete. Finish!” at the end. Immediate guidance (turn now, steering corrections, wrong way) can interrupt a lap cue; advance warnings and “Straight” wait for it to end. The game’s **Retry** option resets lap tracking, guidance, and frame history at the next start.
- After the finish, the live loop reads the final timer digits from the native game image, prints the result to the terminal, and announces it to the hundredth of a second. Speech synthesis for the time runs in the background while the emulator keeps rendering. If the digits are unreadable, the terminal reports that and the finish cue still plays.
- Add `--tones` to use the [guidance layer’s stereo tones](07_guidance.md#7-stereo-tone-cues-dec-2) for immediate turns and steering corrections. Left cues play on the left and right cues play on the right. Start, finish, and advance warnings remain spoken. MP4 capture includes both audio channels.
- The default engine is macOS `say`. The script prepares missing clips before opening the game and reuses them from `runs/speech-cache/` on later launches. If `say` generates a silent clip, that cue falls back to asynchronous live speech while the other cached clips remain available.
- To use Piper, install `piper-tts` into the project environment and download a voice. Keep its `.onnx` and `.onnx.json` files together. Pass `--piper-model /path/to/voice.onnx` to the live script. See the [Piper CLI instructions](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md).
- **Recorded voice** (e.g. a character voice for a young player, as the professor suggested): `--voice-dir <folder>` plays one recorded clip per cue, named after the cue (`LEFT_NOW.mp3`, `GO.wav`, …; `.wav`, `.mp3`, `.ogg`, `.m4a`, `.aiff` or `.flac`, converted with macOS `afconvert` when pygame cannot read them). Cues without a clip are synthesized as before, and so is the finish time, which is only known after the race. `scripts/voice_lines.py` lists the 27 lines (21, plus 6 for `--coach`: `ENOUGH_LEFT`, `ENOUGH_RIGHT`, `GOOD`, and with `--camera` `TURN_BACK_LEFT`, `TURN_BACK_RIGHT`, `BACK_ON_TRACK`) (`--csv` writes them for whoever records them) and `--check <folder>` reports which clips are missing or misnamed. The wording can change, but keep each line's meaning and side, and keep steering lines short: the policy waits for a clip to end before the next message, so a longer clip delays the next cue. With `--tones` the 4 correction cues (`NUDGE_*`, `BACK_*`) are always tones and need no clip; the 4 turn-now cues are tones too, except for a turn that got no spoken warning, which is spoken (record them). Keep voice clips out of git (e.g. under `data/voices/`).

```bash
.venv/bin/python scripts/voice_lines.py --csv voice_lines.csv
.venv/bin/python scripts/voice_lines.py --check data/voices/mario
```

### Mario voice in English or Swedish

The copilot is meant for the professor's young nephew, who is Swedish, so we generated Mario's voice (fish.audio) in **English** and in **Swedish**. The clips are on the shared drive, not in git (`data/` is ignored). Only the folder passed to `--voice-dir` selects the language: the guidance is the same.

1. Copy the two folders from the drive into the repository: `data/voices/mario/` (English) and `data/voices/mario-sv/` (Swedish), each with 21 files named after the cues.
2. Check them: `.venv/bin/python scripts/voice_lines.py --check data/voices/mario-sv` should report `21 / 27` until the 6 `--coach` lines are recorded (“Enough left.”, “Enough right.”, “Good, straight.”, “Wrong way! Turn left.”, “Wrong way! Turn right.”, “Stop! Back on track.”); without them those cues use the computer voice.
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
| Finish time | English, synthesized after the race | English too (not recorded) |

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
