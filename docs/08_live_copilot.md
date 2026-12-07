# Live voice copilot and demo

*Code: `scripts/live.py` (keyboard play, inference, speech and MP4 capture), `scripts/benchmark_speech.py` (synthesis timing).*

## 1. Run the live loop

Follow the [repository setup](../README.md#setup), then run from the repository root.

```bash
.venv/bin/python -m scripts.live
```

The default run is Mario Circuit 1 Time Trial with the RAM oracle. Hold **X** to accelerate, steer with the **arrow keys**, and press **Esc** to quit. Use `--state <Course>.TimeTrial` to choose another generated start state. Oracle mode also needs a reference file in `references/` for that course.

The emulator targets 60 fps and the guidance policy runs every four frames (about 15 Hz). The oracle derives perception from emulator RAM and the reference line. With `--checkpoint`, the live loop instead fills the same perception fields from a training CNN's predictions on game frames. Both modes feed the same policy and speak its short cues. See the [guidance interface](07_guidance.md) for the perception fields and cue vocabulary. On exit, the script reports frame rate, cue count, and median and 95th-percentile timings for its stages.

## 2. Speech and latency

- Live play uses fewer cues during gentle turns and small heading changes. It skips ordinary advance warnings and praise, while keeping immediate turn cues, sharp-turn warnings, and off-track recovery. On-road nudges are reserved for edge risk, and a nudge in the same direction as an upcoming turn is suppressed unless the kart is very close to the edge.
- The live loop says “Go!” when the Time Trial countdown ends, announces the first four completed laps when speech is free, and says “Lap five complete. Finish!” at the end. Immediate guidance can interrupt a lap cue. The game’s **Retry** option resets lap tracking, guidance, and frame history at the next start.
- After the finish, the live loop reads the final timer digits from the native game image, prints the result to the terminal, and announces it to the hundredth of a second. Speech synthesis for the time runs in the background while the emulator keeps rendering. If the digits are unreadable, the terminal reports that and the finish cue still plays.
- Add `--tones` to use the [guidance layer’s stereo tones](07_guidance.md#7-stereo-tone-cues-dec-2) for immediate turns and steering corrections. Left cues play on the left and right cues play on the right. Start, finish, and advance warnings remain spoken. MP4 capture includes both audio channels.
- The default engine is macOS `say`. The script prepares missing clips before opening the game and reuses them from `runs/speech-cache/` on later launches. If macOS generates a silent clip, the script falls back to invoking `say` asynchronously as each cue is issued.
- To use Piper, install `piper-tts` into the project environment and download a voice. Keep its `.onnx` and `.onnx.json` files together. Pass `--piper-model /path/to/voice.onnx` to the live script. See the [Piper CLI instructions](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md).
- To check audio quickly, run `say "Left turn ahead"` in the terminal. Add `--mute` to the live script to test gameplay and policy timing without audio. Recovery tokens such as `BACK_LEFT` mean steer left while moving forward to get back toward the driving line.

```bash
.venv/bin/python -m scripts.benchmark_speech --piper-model /path/to/voice.onnx
```

The benchmark reports uncached synthesis time and leading silence for the same four cues in each engine. Omit `--piper-model` for a macOS-only run. The live timing summary measures software dispatch; measuring first audible sound requires capturing the audio output.

## 3. Record a demo

Install FFmpeg and make sure `ffmpeg` is on your PATH. For the model demo, install PyTorch in the project environment and use an M1 or M2 SmallCNN checkpoint from `scripts.train`:

```bash
.venv/bin/python -m scripts.live \
  --checkpoint checkpoints/example-run/best.pt \
  --piper-model /path/to/voice.onnx \
  --demo runs/live-demo.mp4
```

Replace the example checkpoint and voice paths with your own. Drive a lap and press **Esc** to encode the MP4. The video contains gameplay frames and the cached speech cues as they were scheduled during the run. You can omit `--checkpoint` to record an oracle demo, and omit `--piper-model` if macOS produces usable cached clips. Use a new output filename for each capture. If `say` falls back to live speech, use working Piper clips for recording the speech track.

## 4. Verified and still to do

| Area | Verified | Still to do |
|---|---|---|
| Live loop | Headless oracle run sustained 60 fps and dispatched guidance. All 10 guidance tests passed. | Playtest cue timing with real speech and headphones and tune cues that arrive too late. |
| Speech | Cache reuse and silent-clip fallback checked. In one shell run, macOS took 609–630 ms per uncached clip and generated silent files. | Run Piper with a real voice, compare the spoken cues, and measure message-to-audible-onset latency. |
| Demo | Verified MP4 video and audio with synthetic cues at live guidance events. | Run Rita’s actual checkpoint, verify the live predictions and inference latency, and record a complete lap with audible guidance. |
| Training data | The recorder, start-state generator, and replay pipeline are in place. | Confirm which recordings are on the shared drive, finish any missing runs or reference laps, and evaluate the trained model on the frozen track split. |
| Camera capture | The capture approach is outlined in the [team plan](06_plan_nov26_dec03.md). | Film a track with an iPhone, log emulator RAM, and align the video and log with a visible flash frame. |
