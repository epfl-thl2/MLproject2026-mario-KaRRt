"""Drive a saved Time Trial with live spoken guidance.

    python -m scripts.live
    python -m scripts.live --checkpoint checkpoints/my-run/best.pt

Uses the recorder's driving controls (X to accelerate, arrows to steer, Esc to quit).
"""
import argparse
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import pygame

from scripts.record import KEYMAP, SCALE
from smk.dataset import DEFAULT_FACTOR, DEFAULT_STRIDE, black_out_hud, downsample
from smk.env import GAME_MODE_RACE, REPO, TOP_HALF_ROWS, action, list_states, make_env, physics_map
from smk.guidance import GuidancePolicy, Perception, TOKENS
from smk.oracle import OracleLabeler
from smk.reference import Reference

FPS = 60


class Vision:
    """Adapt a training CNN checkpoint to the live guidance interface."""

    def __init__(self, path):
        import torch
        from smk.models import SmallCNN

        self.torch = torch
        torch.set_num_threads(1)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["model"] != "cnn":
            raise ValueError("live vision requires a SmallCNN (M1 or M2) checkpoint")
        self.model = SmallCNN(n_stack=config["n_stack"], width=config["width"])
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.frames = deque(maxlen=config["n_stack"])

    def __call__(self, obs, t):
        frame = downsample(black_out_hud(obs[None, :TOP_HALF_ROWS].copy()), DEFAULT_FACTOR)[0]
        previous = self.frames[-1] if self.frames else frame
        # Ignore the HUD and require an average RGB change of one intensity level.
        moving = np.abs(frame.astype(np.int16) - previous).mean() > 1.0
        while len(self.frames) < self.frames.maxlen:
            self.frames.append(frame)
        self.frames.append(frame)
        frames = self.torch.from_numpy(np.stack(self.frames)).permute(0, 3, 1, 2)
        x = frames.reshape(1, -1, *frame.shape[:2]).float().div_(255.0)
        with self.torch.inference_mode():
            out = self.model(x)
        return Perception(
            t=t,
            turn_class_8=int(out["turn_class_8"].argmax()),
            turn_class_16=int(out["turn_class_16"].argmax()),
            turn_class_32=int(out["turn_class_32"].argmax()),
            warning_p=float(out["turn_warning"].sigmoid().item()),
            wrong_way_p=float(out["wrong_way"].sigmoid().item()),
            road_margin=float(out["road_margin"].item()),
            moving=bool(moving),
        )


def speech_command(text, path, piper_model):
    if piper_model is not None:
        return [sys.executable, "-m", "piper", "-m", str(piper_model),
                "-f", str(path), "--", text]
    return ["say", "--file-format=WAVE", "--data-format=LEI16@22050",
            "-o", str(path), text]


def load_speech(piper_model=None):
    """Load cached speech and generate missing clips before opening the game window."""
    cache = REPO / "runs" / "speech-cache"
    cache.mkdir(parents=True, exist_ok=True)
    if piper_model is not None:
        piper_model = piper_model.resolve(strict=True)
        config = piper_model.with_suffix(piper_model.suffix + ".json")
        voice_version = [str(piper_model.stat().st_mtime_ns), str(config.stat().st_mtime_ns)]
    else:
        voice_version = []
    sounds = {}
    generating = False
    for name, token in TOKENS.items():
        cache_key = speech_command(token.text, "", piper_model) + voice_version
        digest = sha256("\0".join(cache_key).encode()).hexdigest()[:16]
        path = cache / f"{name}-{digest}.wav"
        try:
            sound = pygame.mixer.Sound(file=str(path))
            if any(sound.get_raw()):
                sounds[name] = sound
                continue
        except (FileNotFoundError, pygame.error):
            pass
        if not generating:
            print("Preparing missing voice clips for this and future launches…", flush=True)
            generating = True
        with TemporaryDirectory(dir=cache) as temp:
            clip = Path(temp) / "speech.wav"
            subprocess.run(speech_command(token.text, clip, piper_model), check=True)
            sound = pygame.mixer.Sound(file=str(clip))
            if not any(sound.get_raw()):
                if piper_model is not None:
                    raise ValueError("Piper generated a silent clip")
                print("macOS returned a silent clip. Using live speech instead.", flush=True)
                return {}
            sounds[name] = sound
            clip.replace(path)
    return sounds


def save_demo(path, video, cues, frames):
    # Place each cue at its frame and cut off earlier speech just as playback does.
    rate = 22050
    audio = np.zeros(round(frames * rate / FPS), dtype="<i2")
    for (frame, pcm), (next_frame, _) in zip(cues, [*cues[1:], (frames, None)]):
        start = round(frame * rate / FPS)
        samples = np.frombuffer(pcm, dtype="<i2")
        length = min(len(samples), round(next_frame * rate / FPS) - start)
        audio[start:start + length] = samples[:length]
    audio_path = video.with_suffix(".pcm")
    audio.tofile(audio_path)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "256x224",
        "-framerate", str(FPS), "-i", str(video),
        "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", str(audio_path),
        "-vf", "scale=768:672:flags=neighbor", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(path),
    ], check=True)
    print(f"Saved demo to {path}")


def run(args):
    if args.demo and args.demo.exists():
        raise FileExistsError(args.demo)
    vision = Vision(args.checkpoint) if args.checkpoint else None
    ref = None if vision else Reference.load(args.state.removesuffix(".TimeTrial"))
    env = make_env(state=args.state)
    speech_process = None
    demo_dir = demo_stream = None
    try:
        sounds = {}
        if not args.mute:
            pygame.mixer.init(frequency=22050, channels=1, buffer=256)
            sounds = load_speech(args.piper_model)
        if args.demo:
            if not sounds and not args.mute:
                raise ValueError("demo audio requires working speech clips; try --piper-model")
            args.demo.parent.mkdir(parents=True, exist_ok=True)
            demo_dir = TemporaryDirectory()
            demo_video = Path(demo_dir.name) / "frames.rgb"
            demo_stream = demo_video.open("wb")
        demo_cues = []
        pygame.display.init()
        screen = pygame.display.set_mode((256 * SCALE, 224 * SCALE))
        pygame.display.set_caption(f"SMK voice copilot | {args.state}")
        env.reset()
        oracle = None
        policy = GuidancePolicy()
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

                if info["game_mode"] == GAME_MODE_RACE:
                    begin = perf_counter()
                    if ref is not None:
                        if oracle is None:
                            oracle = OracleLabeler(ref, physics_map(env))
                        labels = oracle.update(info)
                        timings["oracle update"].append(perf_counter() - begin)
                    if frames % DEFAULT_STRIDE == 0:
                        begin = perf_counter()
                        t = begin - started
                        perception = vision(obs, t) if vision else oracle.perception(labels, t)
                        predicted = perf_counter()
                        message = policy.step(perception)
                        issued = perf_counter()
                        timings["vision" if vision else "oracle adapter"].append(predicted - begin)
                        timings["guidance"].append(issued - predicted)
                        if message and not args.mute:
                            if sounds:
                                sound = sounds[message.token.name]
                                # A new cue replaces speech still playing on this channel.
                                pygame.mixer.Channel(0).play(sound)
                                message.duration = sound.get_length()
                                if demo_stream:
                                    demo_cues.append((frames, sound.get_raw()))
                            else:
                                if speech_process is not None and speech_process.poll() is None:
                                    speech_process.terminate()
                                speech_process = subprocess.Popen(["say", message.token.text])
                            timings["message to speech dispatch"].append(perf_counter() - issued)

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
    parser.add_argument("--checkpoint", type=Path, help="training best.pt; defaults to RAM oracle")
    parser.add_argument("--piper-model", type=Path, help="Piper .onnx voice with adjacent .onnx.json")
    parser.add_argument("--demo", type=Path, help="save gameplay and speech as an MP4 (requires ffmpeg)")
    parser.add_argument("--mute", action="store_true", help="run guidance without opening an audio device")
    parser.add_argument("--max-seconds", type=float, help="automatically exit after this many seconds")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, ImportError, pygame.error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"live copilot: {exc}\n")


if __name__ == "__main__":
    main()
