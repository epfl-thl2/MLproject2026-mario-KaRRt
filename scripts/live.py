"""Drive a saved Time Trial with live spoken guidance.

    python scripts/live.py
    python scripts/live.py --checkpoint checkpoints/my-run/model.pt

Uses the recorder's driving controls (X to accelerate, arrows to steer, Esc to quit).
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import pygame

from smk.controls import KEYMAP, SCALE
from smk.dataset import DEFAULT_STRIDE
from smk.env import GAME_MODE_RACE, action, list_states, make_env, physics_map
from smk.guidance import MIN_GAP, GuidancePolicy, Message, TONE_SPEC, speech_duration
from smk.oracle import OracleLabeler
from smk.reference import Reference
from smk.speech import AUDIO_RATE, FINISH, GO, LAP_CUES, load_speech, speech_command

FPS = 60
START_PHASE_OFFSET = 0x3A
COUNTDOWN_PHASE, GO_PHASE = 4, 6
FIRST_LAP = 128
TIME_TRIAL_FINISHED_LAP = FIRST_LAP + len(LAP_CUES) + 1
# White pixels in the native 6 x 11 HUD numerals, packed leftmost pixel first.
TIMER_DIGITS = {rows: str(digit) for digit, rows in enumerate((
    (30, 63, 51, 51, 51, 51, 51, 51, 51, 63, 30),
    (12, 14, 14, 12, 12, 12, 12, 12, 12, 30, 30),
    (30, 63, 51, 48, 56, 28, 14, 7, 35, 63, 63),
    (30, 63, 51, 48, 60, 28, 48, 48, 51, 63, 30),
    (24, 28, 30, 27, 27, 27, 27, 63, 63, 24, 24),
    (63, 63, 3, 3, 31, 63, 48, 48, 51, 63, 30),
    (30, 63, 51, 3, 31, 63, 51, 51, 51, 63, 30),
    (63, 63, 51, 48, 24, 24, 24, 12, 12, 12, 12),
    (30, 63, 51, 51, 63, 30, 51, 51, 51, 63, 30),
    (30, 63, 51, 51, 63, 62, 48, 48, 51, 63, 30),
))}
TIMER_COLUMNS = (177, 185, 201, 209, 225, 233)
TIMER_WEIGHTS = 1 << np.arange(6)


def read_hud_time(obs):
    """Read the native Time Trial HUD as (minutes, seconds, hundredths)."""
    digits = []
    for x in TIMER_COLUMNS:
        white = np.all(obs[8:19, x:x + 6] >= 240, axis=2)
        digit = TIMER_DIGITS.get(tuple(white @ TIMER_WEIGHTS))
        if digit is None:
            return None
        digits.append(digit)
    minutes, seconds, hundredths = (int(digits[i] + digits[i + 1]) for i in (0, 2, 4))
    return (minutes, seconds, hundredths) if seconds < 60 else None


def load_predictor(path):
    """Exported model for live frames; Predictor detects movement from frame differences."""
    import torch
    from smk.inference import Predictor

    torch.set_num_threads(1)
    return Predictor(path)


def make_tone(pan, frequency, beeps, duration):
    samples = np.zeros((round(duration * AUDIO_RATE), 2), dtype=np.int16)
    slot = len(samples) // beeps
    length = slot if beeps == 1 else round(slot * 0.75)
    t = np.arange(length) / AUDIO_RATE
    fade = np.minimum(1, np.minimum(np.arange(length), np.arange(length)[::-1]) / 100)
    wave = (8000 * np.sin(2 * np.pi * frequency * t) * fade).astype(np.int16)
    for i in range(beeps):
        samples[i * slot:i * slot + length, int(pan > 0)] = wave
    return pygame.mixer.Sound(buffer=samples.tobytes())


def synthesize_time(text, piper_model):
    # The total is only known after the race, so synthesize this clip on demand.
    with TemporaryDirectory() as temp:
        path = Path(temp) / "finish.wav"
        try:
            subprocess.run(speech_command(text, path, piper_model), check=True, timeout=10)
            return path.read_bytes()
        except (OSError, subprocess.SubprocessError):
            return None


def save_demo(path, video, cues, frames):
    audio = np.zeros((round(frames * AUDIO_RATE / FPS), 2), dtype=np.int32)
    for track in cues.values():
        # Reproduce interruptions within each playback channel and mix the two channels.
        for i, (frame, pcm) in enumerate(track):
            next_frame = track[i + 1][0] if i + 1 < len(track) else frames
            start = round(frame * AUDIO_RATE / FPS)
            samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)
            length = min(len(samples), round(next_frame * AUDIO_RATE / FPS) - start)
            audio[start:start + length] += samples[:length]
    audio = audio.clip(-32768, 32767).astype("<i2")
    audio_path = video.with_suffix(".pcm")
    audio.tofile(audio_path)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "256x224",
        "-framerate", str(FPS), "-i", str(video),
        "-f", "s16le", "-ar", str(AUDIO_RATE), "-ac", "2", "-i", str(audio_path),
        "-vf", "scale=768:672:flags=neighbor", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(path),
    ], check=True)
    print(f"Saved demo to {path}")


def run(args):
    if args.demo and args.demo.exists():
        raise FileExistsError(args.demo)
    predictor = load_predictor(args.checkpoint) if args.checkpoint else None
    ref = None if predictor else Reference.load(args.state.removesuffix(".TimeTrial"))
    env = make_env(state=args.state)
    speech_process = None
    time_worker = None
    demo_dir = demo_stream = None
    try:
        sounds, tones = {}, {}
        if not args.mute:
            pygame.mixer.init(frequency=AUDIO_RATE, size=-16, channels=2, buffer=256, allowedchanges=0)
            if args.voice_dir is not None and not args.voice_dir.is_dir():
                raise ValueError(f"--voice-dir {args.voice_dir} is not a folder")
            sounds = load_speech(args.piper_model, args.tones, args.voice_dir)
            if args.tones:
                tones = {name: make_tone(*spec) for name, spec in TONE_SPEC.items()}
        if args.demo:
            if not sounds and not args.mute:
                raise ValueError("demo audio requires working speech clips; try --piper-model")
            args.demo.parent.mkdir(parents=True, exist_ok=True)
            demo_dir = TemporaryDirectory()
            demo_video = Path(demo_dir.name) / "frames.rgb"
            demo_stream = demo_video.open("wb")
        demo_cues = defaultdict(list)
        pygame.display.init()
        screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
        pygame.display.set_caption(f"SMK voice copilot | {args.state}")
        env.reset()
        oracle = None
        policy = GuidancePolicy(tones=args.tones, enable_fun=False, fewer_cues=args.fewer_cues)
        previous_phase = None
        go_frame = None
        finish_frame = None
        completed_laps = 0
        pending_lap = None
        time_text = None
        time_clip = None
        timings = defaultdict(list)
        frames = 0
        started = next_frame = perf_counter()

        try:
            while not any(event.type == pygame.QUIT or
                          (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
                          for event in pygame.event.get()):
                begin = perf_counter()
                keys = pygame.key.get_pressed()
                pressed = [name for key, name in KEYMAP.items() if keys[key]]
                obs, _, _, _, info = env.step(action(env, *pressed))
                timings["emulator"].append(perf_counter() - begin)

                message = None
                phase = int(env.unwrapped.get_ram()[START_PHASE_OFFSET])
                t = perf_counter() - started
                if info["game_mode"] == GAME_MODE_RACE and phase == COUNTDOWN_PHASE:
                    time_text = time_clip = None
                if (info["game_mode"] == GAME_MODE_RACE
                        and previous_phase == COUNTDOWN_PHASE and phase == GO_PHASE):
                    go_frame = frames
                    finish_frame = None
                    completed_laps = 0
                    pending_lap = None
                    oracle = None
                    if predictor:
                        predictor.reset()
                    policy = GuidancePolicy(tones=args.tones, enable_fun=False,
                                            fewer_cues=args.fewer_cues, log=policy.log)
                    message = Message(GO, t, speech_duration(GO))
                if info["game_mode"] == GAME_MODE_RACE and finish_frame is None:
                    lap = info["lap_raw"] - FIRST_LAP
                    if go_frame is not None and info["lap_raw"] == TIME_TRIAL_FINISHED_LAP:
                        finish_frame = frames
                        pending_lap = None
                        message = Message(FINISH, t, speech_duration(FINISH))
                    elif go_frame is not None and completed_laps < lap <= len(LAP_CUES):
                        completed_laps = lap
                        pending_lap = LAP_CUES[lap - 1]
                    if message:
                        policy.speaking = message
                        policy.log.append(message)
                previous_phase = phase

                if (info["game_mode"] == GAME_MODE_RACE and phase == GO_PHASE
                        and go_frame is not None and finish_frame is None and message is None):
                    begin = perf_counter()
                    if ref is not None:
                        if oracle is None:
                            oracle = OracleLabeler(ref, physics_map(env))
                        labels = oracle.update(info)
                        timings["oracle update"].append(perf_counter() - begin)
                    if frames % DEFAULT_STRIDE == 0:
                        begin = perf_counter()
                        t = begin - started
                        perception = predictor.perception(obs, t) if predictor else oracle.perception(labels, t)
                        predicted = perf_counter()
                        message = policy.step(perception)
                        issued = perf_counter()
                        timings["model" if predictor else "oracle adapter"].append(predicted - begin)
                        timings["guidance"].append(issued - predicted)
                        if (message is None and pending_lap and perception.wrong_way_p <= 0.5 and
                                (policy.speaking is None or t >= policy.speaking.end + MIN_GAP)):
                            message = Message(pending_lap, t, speech_duration(pending_lap))
                            policy.speaking = message
                            policy.log.append(message)
                            pending_lap = None
                if message and not args.mute:
                    issued = perf_counter()
                    channel = 1 if message.modality == "tone" else 0
                    name = message.token.name
                    sound = tones.get(name) if channel else sounds.get(name)
                    if message.token.name in ("FINISH", "WRONG_WAY"):
                        pygame.mixer.Channel(1).stop()
                        if demo_stream:
                            demo_cues[1].append((frames, b""))
                    if channel == 0 and speech_process is not None and speech_process.poll() is None:
                        speech_process.terminate()
                    if sound is not None:
                        pygame.mixer.Channel(channel).play(sound)
                        message.duration = sound.get_length()
                        if demo_stream:
                            demo_cues[channel].append((frames, sound.get_raw()))
                    elif channel == 0:
                        pygame.mixer.Channel(0).stop()
                        if demo_stream:
                            demo_cues[0].append((frames, b""))
                        speech_process = subprocess.Popen(["say", message.token.text])
                    timings["message to audio dispatch"].append(perf_counter() - issued)

                if finish_frame is not None and frames == finish_frame + 12:
                    # The HUD clock can tick once more after the fifth lap counter advances.
                    result = read_hud_time(obs)
                    if result is None:
                        print("Could not read the finish time from the HUD.", flush=True)
                    else:
                        minutes, seconds, hundredths = result
                        print(f"Time Trial finished in {minutes:02}:{seconds:02}.{hundredths:02}.", flush=True)
                        unit = "minute" if minutes == 1 else "minutes"
                        minutes_text = f"{minutes} {unit}, " if minutes else ""
                        fraction = " ".join(f"{hundredths:02}")
                        time_text = f"Your time was {minutes_text}{seconds} point {fraction} seconds."
                        if not args.mute and sounds:
                            if time_worker is None:
                                time_worker = ThreadPoolExecutor(max_workers=1)
                            time_clip = time_worker.submit(synthesize_time, time_text, args.piper_model)

                if (time_text and not args.mute
                        and (time_clip is None or time_clip.done())
                        and not pygame.mixer.Channel(0).get_busy()
                        and (speech_process is None or speech_process.poll() is not None)):
                    wav = time_clip.result() if time_clip is not None else None
                    if wav:
                        try:
                            sound = pygame.mixer.Sound(file=BytesIO(wav))
                            if any(sound.get_raw()):
                                pygame.mixer.Channel(0).play(sound)
                                if demo_stream:
                                    demo_cues[0].append((frames, sound.get_raw()))
                                time_text = None
                        except pygame.error:
                            pass
                    if time_text and not demo_stream and args.piper_model is None:
                        speech_process = subprocess.Popen(["say", time_text])
                    time_text = None

                begin = perf_counter()
                surf = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
                screen.blit(pygame.transform.scale(surf, screen.get_size()), (0, 0))
                pygame.display.flip()
                timings["render"].append(perf_counter() - begin)
                if demo_stream:
                    demo_stream.write(obs.tobytes())
                frames += 1
                next_frame = max(next_frame + 1 / FPS, perf_counter())
                sleep(max(0, next_frame - perf_counter()))
                if args.max_seconds is not None and perf_counter() - started >= args.max_seconds:
                    break
        finally:
            elapsed = perf_counter() - started
            print(f"{frames} frames in {elapsed:.2f} s ({frames / elapsed:.1f} fps), "
                  f"{len(policy.log)} guidance messages")
            for stage, durations in timings.items():
                p50, p95 = np.percentile(durations, [50, 95]) * 1000
                print(f"{stage:26} {len(durations):5} samples  p50 {p50:6.2f} ms  p95 {p95:6.2f} ms")
        if demo_stream and frames:
            demo_stream.close()
            save_demo(args.demo, demo_video, demo_cues, frames)
    finally:
        if time_worker:
            time_worker.shutdown(wait=False)
        if demo_stream:
            demo_stream.close()
        if demo_dir:
            demo_dir.cleanup()
        if speech_process is not None and speech_process.poll() is None:
            speech_process.terminate()
            speech_process.wait()
        env.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default="MarioCircuit1.TimeTrial", choices=list_states())
    parser.add_argument("--checkpoint", type=Path,
                        help="exported model.pt; defaults to RAM oracle")
    parser.add_argument("--piper-model", type=Path, help="Piper .onnx voice with adjacent .onnx.json")
    parser.add_argument("--voice-dir", type=Path,
                        help="folder of recorded cue clips named after the cues (scripts/voice_lines.py); "
                             "cues without a clip are synthesized")
    parser.add_argument("--demo", type=Path, help="save gameplay and speech as an MP4 (requires ffmpeg)")
    parser.add_argument("--tones", action="store_true", help="use stereo tones for immediate steering cues")
    parser.add_argument("--fewer-cues", action="store_true",
                        help="skip gentle advance warnings and nudges toward the next turn (not the evaluated policy)")
    parser.add_argument("--mute", action="store_true", help="run guidance without opening an audio device")
    parser.add_argument("--max-seconds", type=float, help="automatically exit after this many seconds")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, ImportError, pygame.error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"live copilot: {exc}\n")


if __name__ == "__main__":
    main()
