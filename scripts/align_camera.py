"""Turn a phone clip of the screen into a test run: registered, time-aligned, with the run's labels.

    .venv/bin/python scripts/align_camera.py data/camera/source/rihab/MarioCircuit1.TimeTrial/20261208-150000.npz \\
        ~/Movies/mc1_phone.mov
    # a run still in data/raw is moved to data/camera/source/ first (see "Source run" below):
    .venv/bin/python scripts/align_camera.py data/raw/rihab/MarioCircuit1.TimeTrial/20261208-150000.npz \\
        ~/Movies/mc1_phone.mov --move-source
    # the corners are clicked on a frame of the clip (top-left, top-right, bottom-right, bottom-left)
    # and printed; pass them back to redo a clip without clicking:
    ... --corners 412,188 1503,201 1490,1131 398,1112
    ... --take lamp        # a second clip of the same run (another light / angle)

The run must have labels (make_labels.py). The clip is the phone filming the monitor while the
run was recorded with record.py (60 fps, exposure and focus locked).

Source run: the filmed run is a test run, so it must never be trained on. It is read from
data/camera/source/<player>/<state>/ (its labels stay in data/labels/), outside data/raw: there,
rerender.py would give it frames and training would pick it up, and the camera evaluation would
then score clean frames of a run the model trained on. A run given from data/raw is refused,
or moved to data/camera/source/ with --move-source; a copy of it left in data/raw is refused too.

Steps (smk/camera.py):

1. Screen registration: the 4 clicked corners give a homography; every phone frame is warped to
   the 256 x 224 screen (box-filtered). Nothing but the screen is cropped.
2. Time alignment: small grayscale thumbnails of the warped phone frames vs the replayed
   emulator frames (what never changes removed, normalised per frame against auto-exposure).
   Every 1 s window of the clip is matched against the whole run: the emulator does not run at
   exactly 60 fps while recording, so the windows give a piecewise-linear map phone time ->
   emulator frame, checked frame by frame. Each emulator frame kept by --stride gets its nearest
   phone frame; frames where the nearby phone frames (+-0.5 s) match more than --max-offset frames
   off the map are dropped.
3. Output, outside data/raw so it can never be trained or validated on:
       data/camera/raw/phone/<state>/<name>.{json,npz,frames_s4.npz}    the phone frames
       data/camera/raw/clean/<state>/<name>.{json,npz,frames_s4.npz}    the replayed frames, same frame_idx
       data/camera/labels/{phone,clean}/<state>/<name>.labels.{npz,json}
   <name> is the run name (+ "-<take>"). Both runs have exactly the same frames and labels, so
   scripts/evaluate_camera.py --runs compares clean / phone / synthetic on the same samples.
4. Visual check in runs/camera/<name>/: the clean, phone and synthetic (smk.augment) frame side by
   side at the start, middle and finish of the race, and alignment.png: the window matches and,
   for every phone frame, how far the best-matching emulator frame is from the mapped one.
   Look at them: the kart and the track must be in the same place in the clean and phone frames.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from smk.camera import EMU_FPS, ScreenWarp, align, check_corners, descriptors, match_frames
from smk.dataset import DEFAULT_STRIDE, LABEL_DIR, RAW_DIR, REPO
from smk.recording import replay

CAMERA_DIR = REPO / "data" / "camera"
SOURCE_DIR = CAMERA_DIR / "source"     # filmed runs: never in data/raw, so never trained on
CHECK_DIR = REPO / "runs" / "camera"
SCREEN_TOP = 112                      # rows kept in frames_s<stride>.npz (rerender.py)
CHECK_EVERY = EMU_FPS                 # full replayed frames kept for the check images (1 s)


# --------------------------------------------------------------------------- video I/O (ffmpeg)

def grab_frame(video: Path, at: float) -> np.ndarray:
    """One frame of the clip at ``at`` seconds, rotated as the phone displays it."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    from io import BytesIO
    return np.asarray(Image.open(BytesIO(out)).convert("RGB"))


def frame_times(video: Path) -> np.ndarray:
    """Presentation time (s) of every decoded video frame."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout
    times = np.array([float(x.strip().rstrip(",")) for x in out.split() if x.strip().rstrip(",")])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise SystemExit(f"{video}: could not read increasing frame timestamps")
    return times


def video_frames(video: Path, box: tuple[int, int, int, int]):
    """Yield every frame of the clip cropped to ``box`` = (x, y, w, h), as (h, w, 3) uint8, without
    dropping or duplicating frames (variable frame rate kept)."""
    x, y, w, h = box
    # crop after the conversion to RGB: on yuv420p video ffmpeg rounds an odd crop size down to
    # even, and the frames would no longer be w x h (iPhone clip, Dec 14)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-vf", f"format=rgb24,crop={w}:{h}:{x}:{y}",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = w * h * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    if proc.returncode not in (0, None):
        raise SystemExit(f"ffmpeg failed on {video} (exit {proc.returncode})")


# --------------------------------------------------------------------------- corners

def parse_corners(values) -> np.ndarray:
    try:
        return check_corners([[float(v) for v in c.split(",")] for c in values])
    except ValueError as err:
        raise SystemExit(f"--corners: {err}") from err


def click_corners(image: np.ndarray) -> np.ndarray:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image)
    ax.set_title("Click the 4 corners of the GAME SCREEN: top-left, top-right, bottom-right, bottom-left")
    points = fig.ginput(4, timeout=0)
    plt.close(fig)
    if len(points) != 4:
        raise SystemExit("4 corners are needed")
    try:
        return check_corners(points)
    except ValueError as err:
        raise SystemExit(f"clicked corners: {err}") from err


def crop_box(corners: np.ndarray, shape, margin: int = 2) -> tuple[int, int, int, int]:
    """(x, y, w, h) around the corners, inside the image: ffmpeg decodes only this part."""
    h, w = shape[:2]
    x0, y0 = np.clip(np.floor(corners.min(axis=0)).astype(int) - margin, 0, None)
    x1 = min(w, int(np.ceil(corners[:, 0].max())) + margin)
    y1 = min(h, int(np.ceil(corners[:, 1].max())) + margin)
    return int(x0), int(y0), x1 - int(x0), y1 - int(y0)


# --------------------------------------------------------------------------- source run

def source_run(episode: Path, move: bool, raw_dir: Path = RAW_DIR, source_dir: Path = SOURCE_DIR) -> Path:
    """The filmed run's episode, outside ``raw_dir``: one given from ``raw_dir`` is moved to
    ``source_dir``/<player>/<state>/ (with its .json and any re-rendered frames) if ``move``, else
    refused. Also refused while a run of that name is in ``raw_dir`` (it would be trained on)."""
    episode, raw_dir = episode.resolve(), raw_dir.resolve()
    if not episode.exists():
        raise SystemExit(f"{episode}: no such run")
    state = episode.parent.name
    if episode.is_relative_to(raw_dir):
        if not move:
            raise SystemExit(f"{episode} is in {raw_dir}, where it would be trained on: pass --move-source to "
                             f"move it to {source_dir}/<player>/<state>/ first")
        player = episode.parent.parent.name
        target = source_dir / player / state
        target.mkdir(parents=True, exist_ok=True)
        for f in sorted(episode.parent.glob(f"{episode.stem}.*")):     # .npz, .json, .frames_s*.npz
            if (target / f.name).exists():
                raise SystemExit(f"{target / f.name} exists: remove the copy in {raw_dir} by hand")
            f.rename(target / f.name)
            print(f"moved {f} -> {target / f.name}")
        episode = target / episode.name
    copies = sorted(raw_dir.glob(f"*/{state}/{episode.stem}.npz"))
    if copies:
        raise SystemExit(f"{episode.stem} is also in {raw_dir} ({copies[0]}), where it would be trained on: "
                         f"remove it there (or use --move-source on it)")
    return episode


# --------------------------------------------------------------------------- output

def run_files(out_dir: Path, player: str, state: str, name: str) -> dict:
    raw, lab = out_dir / "raw" / player / state, out_dir / "labels" / player / state
    return {"meta": raw / f"{name}.json", "episode": raw / f"{name}.npz", "raw": raw,
            "labels": lab / f"{name}.labels.npz", "labels_meta": lab / f"{name}.labels.json", "lab": lab}


def write_run(out_dir, player, state, name, stride, episode, labels, meta, frame_idx, frames, arrays, camera):
    """One run in the usual layout (meta, episode, frames, labels), so smk.dataset.find_runs reads it."""
    f = run_files(out_dir, player, state, name)
    f["raw"].mkdir(parents=True, exist_ok=True)
    f["lab"].mkdir(parents=True, exist_ok=True)
    shutil.copyfile(episode, f["episode"])
    shutil.copyfile(labels, f["labels"])
    if labels.with_suffix(".json").exists():
        shutil.copyfile(labels.with_suffix(".json"), f["labels_meta"])
    f["meta"].write_text(json.dumps({**meta, "player": player, "camera": camera}, indent=2))
    np.savez_compressed(f["raw"] / f"{name}.frames_s{stride}.npz", frame_idx=frame_idx, frames=frames, **arrays)
    return f["raw"] / f"{name}.frames_s{stride}.npz"


def synthetic(frame: np.ndarray, seed: int) -> np.ndarray | None:
    """The synthetic camera degradation of smk.augment on one clean frame (None without torch)."""
    try:
        import torch
        from smk.augment import camera_degrade
    except ImportError:
        return None
    torch.manual_seed(seed)
    x = torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].float() / 255
    return (camera_degrade(x)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def save_checks(check_dir: Path, points: dict, clean: dict, phone: dict, phone_t, alignment, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check_dir.mkdir(parents=True, exist_ok=True)
    for label, t in points.items():
        row = [clean[t], phone[t]]
        syn = synthetic(clean[t], seed)
        if syn is not None:
            row.append(syn)
        sep = np.full((224, 4, 3), 255, np.uint8)
        Image.fromarray(np.concatenate(sum(([im, sep] for im in row), [])[:-1], axis=1)).resize(
            (2 * (len(row) * 256 + 4 * (len(row) - 1)), 448), Image.NEAREST).save(check_dir / f"check_{label}.png")

    t0 = phone_t[0]
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    w = alignment.windows
    wt = np.array([x["t"] for x in w]) - t0
    lag = np.array([x["frame"] for x in w]) - wt * EMU_FPS
    used = np.array([x["used"] for x in w])
    kt = np.array(alignment.knot_t) - t0
    axes[0].plot(wt[used], lag[used], "o", ms=3, label="window match (used)")
    axes[0].plot(wt[~used], lag[~used], "x", label="window match (not used)")
    axes[0].plot(kt, np.array(alignment.knot_frame) - kt * EMU_FPS, "-", lw=1,
                 label=f"map (emulator at {alignment.rate * EMU_FPS:.2f} fps on average)")
    axes[0].set(ylabel="emulator frame - 60 x phone time")
    axes[0].legend(loc="best")
    off = np.array(alignment.check["offsets"])
    distinct = np.array(alignment.check["distinct"])
    axes[1].plot(phone_t[~distinct] - t0, off[~distinct], ".", ms=1, color="0.75", label="ambiguous match")
    axes[1].plot(phone_t[distinct] - t0, off[distinct], ".", ms=1, label="distinct match (counted)")
    axes[1].legend(loc="lower right", markerscale=8)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set(xlabel="phone time (s)", ylabel="best match - mapped (frames)",
                title=f"per frame: median |offset| {alignment.check['median_abs_offset']:.2f}, "
                      f"90th percentile {alignment.check['p90_abs_offset']:.2f} frames")
    fig.tight_layout()
    fig.savefig(check_dir / "alignment.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episode", type=Path, help="filmed run, data/camera/source/<player>/<state>/<run>.npz")
    p.add_argument("--move-source", action="store_true",
                   help="the run is still in data/raw: move it to data/camera/source/ first, so it is never trained on")
    p.add_argument("video", type=Path, help="phone clip of the screen during that run")
    p.add_argument("--corners", nargs=4, metavar="X,Y",
                   help="screen corners in the clip (top-left, top-right, bottom-right, bottom-left); "
                        "clicked if omitted")
    p.add_argument("--click-at", type=float, default=5.0, help="clip time (s) of the frame to click on")
    p.add_argument("--take", help="suffix for a second clip of the same run, e.g. 'lamp'")
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--tolerance", type=float, default=1.0,
                   help="max time error (emulator frames) between an emulator frame and its phone frame")
    p.add_argument("--max-offset", type=float, default=2.0,
                   help="fail if the 90th percentile of the per-frame check offset exceeds this (emulator frames)")
    p.add_argument("--supersample", type=int, default=0, help="samples per output pixel side (0 = auto)")
    p.add_argument("--seed", type=int, default=0, help="seed of the synthetic frames in the check images")
    p.add_argument("--out", type=Path, default=CAMERA_DIR)
    p.add_argument("--check-dir", type=Path, default=CHECK_DIR, help="where the check images go (<dir>/<name>/)")
    p.add_argument("--force", action="store_true", help="overwrite an existing output run")
    args = p.parse_args()

    if not args.video.exists():
        raise SystemExit(f"{args.video}: no such clip")
    episode = source_run(args.episode, args.move_source)
    player, state = episode.parent.parent.name, episode.parent.name
    stem = episode.stem
    name = f"{stem}-{args.take}" if args.take else stem
    labels = LABEL_DIR / player / state / f"{stem}.labels.npz"
    if not labels.exists():
        raise SystemExit(f"no labels for this run ({labels}): run make_labels.py first")
    phone_out = args.out / "raw" / "phone" / state / f"{name}.frames_s{args.stride}.npz"
    if phone_out.exists() and not args.force:
        raise SystemExit(f"{phone_out} exists (--force to redo it, --take for another clip)")
    meta = json.loads(episode.with_suffix(".json").read_text())
    check_dir = args.check_dir / name

    # 1. screen registration
    ref = grab_frame(args.video, args.click_at)
    corners = parse_corners(args.corners) if args.corners else click_corners(ref)
    print("corners: --corners " + " ".join(f"{x:.0f},{y:.0f}" for x, y in corners))
    box = crop_box(corners, ref.shape)
    local = corners - np.array(box[:2], np.float64)
    shape = (box[3], box[2])
    screen_px = np.linalg.norm(corners[1] - corners[0])
    s = args.supersample or int(np.clip(round(screen_px / 256), 1, 4))
    coarse, fine = ScreenWarp(local, shape, 1), ScreenWarp(local, shape, s)   # coarse: thumbnails only
    check_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ScreenWarp(corners, ref.shape, s)(ref)).save(check_dir / "registered.png")

    # 2. thumbnails: phone (pass 1 over the clip) and emulator (replay)
    phone_t = frame_times(args.video)
    print(f"clip: {len(phone_t)} frames, {phone_t[-1] - phone_t[0]:.1f} s, "
          f"{(len(phone_t) - 1) / (phone_t[-1] - phone_t[0]):.2f} fps mean; screen {screen_px:.0f} px wide, "
          f"supersample {s}")
    phone_desc = np.concatenate([descriptors(coarse(f)) for f in video_frames(args.video, box)])
    if len(phone_desc) != len(phone_t):
        raise SystemExit(f"decoded {len(phone_desc)} frames but ffprobe listed {len(phone_t)}")

    emu_desc, clean_top, clean_full = [], {}, {}
    try:
        for t, obs in replay(episode):
            emu_desc.append(descriptors(obs))
            if t % args.stride == 0:
                clean_top[t] = obs[:SCREEN_TOP].copy()
            if t % CHECK_EVERY == 0:
                clean_full[t] = obs.copy()
    except RuntimeError as err:
        raise SystemExit(f"{err}: the run does not replay, so its frames cannot be matched") from err
    emu_desc = np.concatenate(emu_desc)
    n_emu = len(emu_desc)
    print(f"run: {n_emu} frames ({n_emu / EMU_FPS:.1f} s)")

    # 3. alignment
    try:
        alignment = align(phone_t, phone_desc, emu_desc)
    except ValueError as err:
        raise SystemExit(f"alignment failed: {err}") from err
    used = sum(w["used"] for w in alignment.windows)
    check = alignment.check
    print(f"alignment: {used}/{len(alignment.windows)} windows matched; emulator at "
          f"{alignment.rate * EMU_FPS:.2f} fps on average; clip covers emulator frames "
          f"{alignment.knot_frame[0]:.0f}-{alignment.knot_frame[-1]:.0f}")
    print(f"check: {check['frames']} phone frames with a distinct match, |best match - mapped| median "
          f"{check['median_abs_offset']:.2f}, 90th percentile {check['p90_abs_offset']:.2f} emulator frames")

    with np.load(labels) as lz:
        racing = lz["racing"].astype(bool)
    emu_idx = np.arange(0, n_emu, args.stride)
    phone_j, error = match_frames(emu_idx, phone_t, alignment, args.tolerance)
    keep = phone_j >= 0
    local = np.array(check["local_offset"])[np.maximum(phone_j, 0)]
    off_map = keep & (np.abs(local) > args.max_offset)                  # NaN (no distinct match) is kept
    if off_map.any():
        print(f"dropped {off_map.sum()} frames where the clip drifts more than {args.max_offset} frames off the map")
    keep &= ~off_map
    emu_idx, phone_j, error = emu_idx[keep], phone_j[keep], error[keep]
    if not racing[emu_idx].any():
        raise SystemExit("no racing frame of the run is covered by the clip: wrong clip or failed alignment")

    # 4. phone frames (pass 2), only those needed
    race = emu_idx[racing[emu_idx]]
    points = {"start": race[0], "middle": race[len(race) // 2], "finish": race[-1]}
    # on whole seconds (full frames kept), rounded inwards so they stay inside the clip
    points = {k: int({"start": np.ceil, "finish": np.floor}.get(k, np.round)(v / CHECK_EVERY) * CHECK_EVERY)
              for k, v in points.items()}
    points = {k: v for k, v in points.items() if v in clean_full and v in set(emu_idx.tolist())}
    need = {int(j) for j in phone_j}
    check_j = {int(phone_j[np.flatnonzero(emu_idx == t)[0]]): t for t in points.values()}
    phone_top, phone_full = {}, {}
    for j, frame in enumerate(video_frames(args.video, box)):
        if j in need or j in check_j:
            screen = fine(frame)
            phone_top[j] = screen[:SCREEN_TOP]
            if j in check_j:
                phone_full[check_j[j]] = screen

    frames_phone = np.stack([phone_top[int(j)] for j in phone_j])
    frames_clean = np.stack([clean_top[int(t)] for t in emu_idx])
    camera = {"video": str(args.video.resolve()), "take": args.take, "corners": corners.tolist(),
              "supersample": s, "rate": alignment.rate,
              "knots": {"phone_t": alignment.knot_t, "emulator_frame": alignment.knot_frame},
              "check": {k: v for k, v in check.items() if k not in ("offsets", "scores", "distinct", "local_offset")},
              "dropped_off_map": int(off_map.sum()),
              "windows": alignment.windows, "tolerance": args.tolerance,
              "max_time_error": float(np.abs(error).max()), "source_player": player, "source_run": stem,
              "source": str(episode.relative_to(REPO)) if episode.is_relative_to(REPO) else str(episode)}
    for out_player, frames, extra in (
            ("phone", frames_phone, {"phone_frame": phone_j, "time_error": error.astype(np.float32)}),
            ("clean", frames_clean, {})):
        path = write_run(args.out, out_player, state, name, args.stride, episode, labels, meta, emu_idx,
                         frames, extra, camera)
        print(f"{out_player}: {len(frames)} frames ({racing[emu_idx].sum()} racing) -> {path}")
    (check_dir / "alignment.json").write_text(json.dumps(camera, indent=2))
    save_checks(check_dir, points, clean_full, phone_full, phone_t, alignment, args.seed)
    print(f"check images: {check_dir} (time error max {np.abs(error).max():.2f} emulator frames)")
    if not check["p90_abs_offset"] <= args.max_offset:
        sys.exit(f"the alignment is off by {check['p90_abs_offset']:.1f} frames for 10 % of the frames (> "
                 f"--max-offset {args.max_offset}): look at {check_dir / 'alignment.png'} before using this run")


if __name__ == "__main__":
    main()
