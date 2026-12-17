from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import numpy as np

# CI installs smk, while scripts/live.py is a standalone entry point.
script_path = Path(__file__).resolve().parents[1] / "scripts" / "live.py"
spec = spec_from_file_location("live", script_path)
assert spec is not None and spec.loader is not None
live = module_from_spec(spec)
spec.loader.exec_module(live)


def test_save_demo_places_cues_and_preserves_stereo_interruptions(tmp_path, monkeypatch):
    encode = Mock()
    monkeypatch.setattr(live.subprocess, "run", encode)
    video = tmp_path / "frames.rgb"
    output = tmp_path / "demo.mp4"
    start, interrupt = (round(frame * live.AUDIO_RATE / live.FPS) for frame in (1, 2))
    speech = np.full((2 * interrupt, 2), 30_000, dtype="<i2")
    tone = np.tile(np.array([10_000, 0], dtype="<i2"), (4, 1))
    cues = {0: [(1, speech.tobytes()), (2, b"")], 1: [(2, tone.tobytes())]}

    live.save_demo(output, video, cues, frames=3)

    audio = np.fromfile(video.with_suffix(".pcm"), dtype="<i2").reshape(-1, 2)
    assert len(audio) == round(3 * live.AUDIO_RATE / live.FPS)
    assert not audio[:start].any()
    assert (audio[start:interrupt] == 30_000).all()
    assert np.array_equal(audio[interrupt:interrupt + len(tone)], tone)
    assert not audio[interrupt + len(tone):].any()
    command = encode.call_args.args[0]
    assert command[0] == "ffmpeg" and command[-1] == str(output)


def test_pick_corners_maps_clicks_to_camera_pixels_with_undo(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((640, 480))          # a 1280x720 frame is shown at 0.5, 60 px down
        frame = np.zeros((720, 1280, 3), np.uint8)
        clicks = [(110, 110), (300, 300),                     # a wrong click, undone with Backspace
                  (400, 120), (390, 340), (100, 330)]
        events = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1) for p in clicks[:2]]
        events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE))
        events += [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1) for p in clicks[2:]]
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        corners = live.pick_corners(screen, frame)
        assert np.allclose(corners, [[220, 100], [800, 120], [780, 560], [200, 540]])
    finally:
        pygame.display.quit()


def test_preview_camera_starts_on_enter_and_redoes_corners_on_r(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((256 * 3, 224 * 3))
        rng = np.random.default_rng(0)
        obs = rng.integers(0, 256, (224, 256, 3), dtype=np.uint8)
        frame = np.zeros((720, 1280, 3), np.uint8)              # the game filmed at 2x, 100 px in
        frame[100:548, 100:612] = obs.repeat(2, 0).repeat(2, 1)
        warp = live.ScreenWarp([[100, 100], [612, 100], [612, 548], [100, 548]], frame.shape)
        stream = Mock()
        stream.read.return_value = (frame, 0.0)
        batches = []                                            # event batches, one per shown frame
        monkeypatch.setattr(pygame.event, "get", lambda: batches.pop(0))
        for key, started in ((pygame.K_RETURN, True), (pygame.K_r, False)):
            batches[:] = [[], [pygame.event.Event(pygame.KEYDOWN, key=key)]]  # one frame shown first
            assert live.preview_camera(screen, stream, warp, obs) is started
        assert "looks right" in pygame.display.get_caption()[0]
        stream.read.return_value = (np.zeros_like(frame), 0.0)               # the camera sees nothing
        batches[:] = [[], [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)]]
        live.preview_camera(screen, stream, warp, obs)
        assert "does NOT look like the game" in pygame.display.get_caption()[0]
    finally:
        pygame.display.quit()


def test_camera_needs_a_model():
    args = Mock(camera="rihab Camera", checkpoint=None, demo=None)
    try:
        live.run(args)
    except ValueError as err:
        assert "--checkpoint" in str(err)
    else:
        raise AssertionError("--camera without --checkpoint must fail")


def test_kart_speed_in_tiles_per_second_ignoring_respawns():
    speed = live.KartSpeed()
    tile = live.POS_PER_TILE
    for k in range(20):                                     # 0.25 tile per frame = 15 tiles/s
        speed.update({"kart_x": k * tile // 4, "kart_y": 0})
    assert abs(speed.speed - 15) < 1e-9
    speed.update({"kart_x": 1000 * tile, "kart_y": 0})       # a respawn jump counts as standing still
    assert speed.speed < 15


def test_turn_now_horizon_follows_speed():
    assert [live.now_horizon(v) for v in (0, 5, 10, 12.3, 12.4, 25)] == [16, 16, 16, 16, 32, 32]


def test_session_log_saves_what_the_analysis_reads(tmp_path):
    from smk.guidance import TOKENS, Message, Perception
    from smk.speech import GO

    log = live.SessionLog("MarioCircuit1.TimeTrial", Path("model.pt"), [[0, 0], [10, 0], [10, 10], [0, 10]])
    frame = np.zeros((224, 256, 3), np.uint8)
    truth = {name: 1.0 for name in live.SessionLog.TRUTH}
    for k in range(3):
        p = Perception(t=k / 15, turn_class_8=0, turn_class_16=1, turn_class_32=2, warning_p=0.1,
                       wrong_way_p=0.0, road_margin=2.0, steer_angle=None if k == 0 else 0.1)
        log.step(k / 15, 4 * k, frame, frame, p, truth if k else None, 32)
    for t, pressed in ((0.0, ["B"]), (0.1, ["LEFT", "B"]), (0.2, ["B", "LEFT"]), (0.3, ["B"])):
        log.press(t, pressed)
    path = tmp_path / "session.npz"
    log.save(path, [Message(GO, 0.0, 0.5), Message(TOKENS["LEFT_NOW"], 0.1, 0.1, "tone")])
    with np.load(path) as z:
        assert z["game"].shape == z["camera"].shape == (3, 112, 256, 3)
        assert np.isnan(z["model_steer_angle"][0]) and np.isnan(z["true_speed"][0]) and z["true_speed"][1] == 1
        assert list(z["key_held"]) == ["B", "B+LEFT", "B"] and list(z["key_t"]) == [0.0, 0.1, 0.3]    # changes only
        assert list(z["msg_name"]) == ["GO", "LEFT_NOW"] and list(z["msg_modality"]) == ["speech", "tone"]
    log.save(path, [])                                   # a second run keeps the first one
    assert path.exists() and len(list(tmp_path.glob("session_*.npz"))) == 1


class FakeCamera:
    """Frames over time: ``frames(t)`` gives the image filmed t s after the start."""

    def __init__(self, frames):
        self.frames, self.start = frames, live.perf_counter()

    def read(self):
        return self.frames(live.perf_counter() - self.start), 0.0


def test_show_game_waits_for_a_steady_camera_picture(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((256, 224))
        obs = np.zeros((224, 256, 3), np.uint8)
        rng = np.random.default_rng(0)
        game = np.full((96, 128, 3), 200, np.uint8)

        def frames(t):                                     # dark, then the game while exposure settles, + noise
            base = np.zeros_like(game) if t < 0.3 else (game * min(1.0, t / 0.6)).astype(np.uint8)
            return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)

        start = live.perf_counter()
        frame = live.show_game(screen, obs, FakeCamera(frames), min_wait=0.2, max_wait=3.0, steady=0.4)
        waited = live.perf_counter() - start
        assert 1.0 <= waited < 3.0 and frame.mean() > 190     # after exposure settled (0.6 s) + 0.4 s steady
        moving = FakeCamera(lambda t: np.full_like(game, int(t * 100) % 256))
        start = live.perf_counter()
        live.show_game(screen, obs, moving, min_wait=0.2, max_wait=0.8, steady=0.4)
        assert 0.8 <= live.perf_counter() - start < 1.2        # never steady: gives up at max_wait
    finally:
        pygame.display.quit()


def test_space_in_the_corner_picker_asks_for_a_new_picture(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((640, 480))
        events = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(110, 110), button=1),
                  pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        assert live.pick_corners(screen, np.zeros((720, 1280, 3), np.uint8)) is None
    finally:
        pygame.display.quit()


def test_show_game_does_not_take_a_black_picture(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(live, "SETTLE_DARK_MAX", 0.6)
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((256, 224))
        obs = np.zeros((224, 256, 3), np.uint8)
        game = np.full((96, 128, 3), 200, np.uint8)
        starting = FakeCamera(lambda t: game if t > 0.4 else np.zeros_like(game))  # black while starting
        frame = live.show_game(screen, obs, starting, min_wait=0.1, max_wait=0.2, steady=0.1)
        assert frame.mean() == 200                          # not the black start, even past max_wait
        black = FakeCamera(lambda t: np.zeros_like(game))
        try:
            live.show_game(screen, obs, black, min_wait=0.1, max_wait=0.2, steady=0.1)
        except RuntimeError as err:
            assert "black" in str(err)
        else:
            raise AssertionError("a camera that stays black must fail")
    finally:
        pygame.display.quit()


def test_backspace_with_no_click_asks_for_a_new_picture(monkeypatch):
    pygame = live.pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((640, 480))
        events = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE)]
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        assert live.pick_corners(screen, np.zeros((720, 1280, 3), np.uint8)) is None
    finally:
        pygame.display.quit()


def test_steer_tone_tick_follows_the_game_and_keeps_quiet():
    from smk.guidance import GuidancePolicy, Perception
    from smk.steer_tone import SteeringTone

    game = {"steer_needed_8": 0.9, "lateral_offset": 0.0, "heading_error": -0.9,
            "speed": 15.0, "wrong_way": 0.0}
    moved = GuidancePolicy()
    moved.step(Perception(t=0.0, turn_class_8=0, turn_class_16=0, turn_class_32=0, warning_p=0.0,
                          wrong_way_p=0.0, road_margin=3.0, moving=True))

    def tick(**kw):
        return live.steer_tone_tick(**{"source": "game", "tone": SteeringTone(), "policy": GuidancePolicy(),
                                       "t": 1.0, "game": game, "model_bearing": -0.9, "model_backwards": False,
                                       "speed": None, "speech_process": None, **kw})[0]

    assert tick() > 0                                     # the game: steer right
    assert tick(source="model") < 0                       # the model: steer left
    assert tick(game={**game, "speed": 1.0}) is None      # standing at the start
    assert tick(game={**game, "speed": 1.0}, policy=moved) > 0   # stuck later: which way to turn
    assert tick(game={**game, "heading_error": 2.5}) > 0         # facing back: still ticking toward the road
    assert tick(source="model", game=None, model_backwards=True) is None
    turning = GuidancePolicy(coach=True, steer_tone=True)
    for k in range(20):
        turning.step(Perception(t=k / 15, turn_class_8=0, turn_class_16=0, turn_class_32=0, warning_p=0.0,
                                wrong_way_p=1.0, road_margin=3.0, track_heading=-2.5))
    assert turning.turning_back and tick(game={**game, "heading_error": 2.5}, policy=turning) > 0
    assert tick(source="model", game={**game, "heading_error": 2.5}, policy=turning) > 0    # the game there too


def test_game_wrong_way_ignores_the_turned_around_flag_when_standing_or_facing_ahead():
    sideways = {"heading_error": 1.8, "wrong_way": 1.0}
    assert live.game_wrong_way(sideways, 15.0) and not live.game_wrong_way(sideways, 0.0)
    assert not live.game_wrong_way({"heading_error": 0.85, "wrong_way": 1.0}, 15.0)      # 49 deg off: live run, Dec 16
    assert live.game_wrong_way({"heading_error": 2.5, "wrong_way": 0.0}, 0.0)


def test_road_hum_follows_the_game_and_stops():
    from smk.guidance import GuidancePolicy
    from smk.steer_tone import RoadSound

    road, policy = RoadSound(), GuidancePolicy()
    game = {"road_margin": -6.0, "steer_needed_8": 0.0, "lateral_offset": 6.0, "heading_error": 0.0}
    left, right = live.road_hum_volume(road, policy, game, None)
    assert left > 0 and right == 0                            # right of the line: the road is left
    assert live.road_hum_volume(road, policy, {**game, "heading_error": 2.5}, None) == (0.0, 0.0)
    assert live.road_hum_volume(road, policy, None, None) == (0.0, 0.0)      # not racing
    assert live.road_hum_volume(road, policy, {**game, "road_margin": 2.0}, None) == (0.0, 0.0)


def test_game_turn_sides_here_and_soon():
    game = {"turn_class_8": 0, "turn_class_16": 0, "turn_class_32": 1, "next_turn_dist": 60.0, "next_turn_dir": 1,
            "speed": 12.0}
    assert live.game_turn_sides(game) == (-1,)                                   # left within 32 tiles, right 5 s away
    assert live.game_turn_sides({**game, "speed": 20.0}) == (-1, 1)              # right 3 s away
    assert live.game_turn_sides({**game, "turn_class_32": 0}) == ()


def test_game_turn_ahead_calls_a_real_turn_in_time():
    game = {"next_turn_dist": 30.0, "next_turn_dir": -1, "next_turn_angle": -1.9, "speed": 20.0}
    assert live.game_turn_ahead(game) == (-1, -1.9)
    assert live.game_turn_ahead({**game, "next_turn_dist": 60.0}) == (0, 0.0)         # too early
    assert live.game_turn_ahead({**game, "next_turn_angle": -0.2}) == (0, 0.0)        # too gentle


def test_game_turns_are_called_once_each_even_twice_the_same_way():
    from smk.guidance import GuidancePolicy, Perception

    policy = GuidancePolicy(coach=True, steer_tone=True)
    turns = [(0, 0.0)] * 15 + [(-1, -1.9)] * 30 + [(-1, -1.2)] * 45 + [(0, 0.0)] * 15
    for k, turn in enumerate(turns):
        policy.step(Perception(t=k / 15, turn_class_8=0, turn_class_16=0, turn_class_32=0, warning_p=0.0,
                               wrong_way_p=0.0, road_margin=3.0, moving=True, track_heading=0.0,
                               game_road_margin=3.0, game_line_bearing=0.0, game_turn_ahead=turn))
    assert [m.token.name for m in policy.log if m.token.name.endswith("_SOON")] == ["LEFT_SOON"] * 2


def test_countdown_says_three_two_one_a_second_apart():
    def ram(frames_left):
        out = np.zeros(0x200, np.uint8)
        out[0x146], out[0x147] = (-frames_left % 0x10000) & 255, (-frames_left % 0x10000) >> 8
        return out

    said = [(left, live.countdown_cue(ram(left)).name) for left in range(239, -1, -1) if live.countdown_cue(ram(left))]
    assert said == [(180, "COUNT_3"), (120, "COUNT_2"), (60, "COUNT_1")]
