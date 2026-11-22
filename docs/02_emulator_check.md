# Emulator go/no-go check — results

*Run on 2026-11-22 · MacBook Pro M3 Pro, macOS 15.7.4, Python 3.12 (native arm64) · plan: [Appendix A of the assessment](01_technical_assessment.md#appendix-a--emulator-gono-go-check)*

## Verdict: **GO** — stable-retro runs Super Mario Kart natively on Apple Silicon

…with one important condition: **stable-retro must be built from source.** The PyPI wheel does not work for SNES on this machine.

| # | Step | Result |
|---|---|---|
| 1 | Install | ✅ `stable-retro` 1.0.1 installs natively (arm64). ⚠️ The PyPI wheel boots the ROM to a **black screen with frozen RAM** (no CPU activity at all). Building from the GitHub source (commit `817bb84`) fixes it. There is no macOS x86 wheel, so Rosetta was not a quick alternative. |
| 2 | ROM | ✅ US version, 524,288 bytes, SHA-1 `47e103d8398cf5b7cbb42b95df3a3c270691163b`. Not in git (`*.sfc` ignored). |
| 3 | Rendering | ✅ Title screen, menus and race render correctly (Mode 7 included). 1-player screen is split: driver view on top (rows 0–111), course map at the bottom — confirms the crop-to-top-half assumption. |
| 4 | Integration + start state | ✅ `integration/SuperMarioKart-Snes-v0/` written by us. Start state `MarioCircuit1.TimeTrial` (Time Trial, Mario, Mario Circuit 1, timer at 00"00) created by scripted menu navigation. |
| 5 | RAM variables | ✅ All of MariFlow's core addresses confirmed under stable-retro (table below). ⚠️ The track tilemap is at **offset `0x12800`** in stable-retro's `get_ram()` buffer, not `0x10000` as in BizHawk — found by search, 100 % agreement with the `surface` variable, and the map matches the track visually. |
| 6 | Speed + determinism | ✅ **~2,400 steps/s headless (≈40× real time)**; a full lap is ~1,200 frames. Replaying the recorded actions from the start state reproduces the trajectory and every frame **exactly**. |
| 7 | Recorder | ✅ Prototype records actions, RAM variables and top-half frames (15 Hz) to `.npz`. |
| 8 | Label sanity | ✅ Lap trajectory follows the road on the RAM map; heading-change-ahead curves lead each other as expected (32 tiles ahead rises before 16 and 8). |

## Verified RAM map (stable-retro addresses, `integration/.../data.json`)

| Variable | SNES address | Type | Verified behaviour |
|---|---|---|---|
| `kart_x`, `kart_y` | `$7E0088`, `$7E008C` | int16 LE | World position; **÷32 = tile index** in the 128×128 map. y decreases going north. |
| `direction` | `$7E102B` | uint8 | 256 units per full turn, **0 = north, clockwise positive** (left turn decreases it). |
| `speed` | `$7E10EA` | int16 LE | 0 at rest; ≈590 on grass, ≈900 on road at full throttle. |
| `surface` | `$7E10AE` | uint8 | 64 = road, 84 = grass/dirt, 128 = wall (MariFlow's mapping). |
| `lap_raw` | `$7E10C1` | uint8 | 127 before the start line, 128 on lap 1, +1 per lap. |
| `course` | `$7E0124` | uint8 | 7 on Mario Circuit 1. |
| `game_mode` | `$7E00B5` | uint8 | 16 in menus, 28 in a race. |
| `turned_around`, `item_box` | `$7E010B`, `$7E0D70` | uint8 | Read but not yet checked. |
| Track tilemap | buffer offset `0x12800` | 128×128 uint8 | Tile ids; physics per tile = `ram[0xB00 + tile]`. |

![RAM map check](figures/emulator_check_ram_check.png)

*Scripted inputs (accelerate, left, straight, right, coast) on the RAM road map. The kart drives straight off the first corner onto grass — exactly where `surface` switches from 64 to 84.*

![Label sanity](figures/emulator_check_label_sanity.png)

*Left: a full lap driven by a throwaway ray-casting autopilot, coloured by distance. Right: prototype anticipation labels — heading change ahead at 8, 16 and 32 tiles. Negative = left turn (the lap is mostly left turns, with one right-hand S-bend).*

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # ~8 min: builds stable-retro from source
cp "/path/to/Super Mario Kart (USA).sfc" integration/SuperMarioKart-Snes-v0/rom.sfc
cd scripts/emulator_check
../../.venv/bin/python 01_render_check.py
../../.venv/bin/python menu_nav.py "WAIT:700 START:4 WAIT:90 B:4 WAIT:90 DOWN:4 WAIT:30 B:4 WAIT:60 B:4 WAIT:180 B:4 WAIT:90 B:4 WAIT:180 B:4 WAIT:60 B:4 WAIT:60 B:4 WAIT:200" --save-state MarioCircuit1.TimeTrial
../../.venv/bin/python 02_ram_check.py
../../.venv/bin/python 03_lap_record_replay.py
../../.venv/bin/python 04_label_sanity.py
```

Save states (`*.state`) and outputs (`runs/`) are not committed; the `menu_nav.py` command regenerates the start state.

## Implications for the plan

- **Platform decided:** stable-retro on our Macs; no Linux/BizHawk fallback needed.
- **Data is cheap:** at 40× real time, RAM-derived labels for a lap take well under a second to generate. Human recording runs at 60 fps in real time.
- **Labels are feasible:** the RAM road map + trajectory gives exact geometry for the anticipation labels; determinism means we can re-render any recorded run (e.g. different crops, resolutions, augmentations) from actions alone.
- **Free baseline driver:** the ray-casting autopilot completes Mario Circuit 1 from RAM alone. It is not a model and not part of the contribution, but it can drive the closed-loop "audio-only driver" tests and generate extra varied data.

## Not yet done

- Human keyboard play (`pygame` window at 60 fps) — needed for data collection, not for the go/no-go.
- Start states for other tracks (same `menu_nav.py`, different cup/course presses).
- Checking `turned_around` and `item_box`, and the full set of physics codes on other tracks.
