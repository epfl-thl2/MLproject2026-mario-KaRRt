"""Step 4 helper: drive the menus with a scripted button sequence and screenshot the result.

Usage: python menu_nav.py "WAIT:300 B:5 WAIT:60 DOWN:5 ..." [--save-state NAME]
Each token is BUTTON[+BUTTON]:frames (held) or WAIT:frames (no input).
"""
import argparse
import gzip

from PIL import Image

from smk_env import INTEGRATION_DIR, GAME, OUT, action, make_env

p = argparse.ArgumentParser()
p.add_argument("sequence")
p.add_argument("--save-state")
p.add_argument("--shots", default="run")
args = p.parse_args()

out = OUT / "menus"
out.mkdir(parents=True, exist_ok=True)
env = make_env()
env.reset()
noop = [0] * len(env.unwrapped.buttons)
obs = None
for i, tok in enumerate(args.sequence.split()):
    name, n = tok.split(":")
    a = noop if name == "WAIT" else action(env, *name.split("+"))
    for _ in range(int(n)):
        obs, *_ = env.step(a)
        if name != "WAIT":
            pass
    for _ in range(0 if name == "WAIT" else 20):  # release buttons between presses
        obs, *_ = env.step(noop)
    Image.fromarray(obs).save(out / f"{args.shots}_{i:02d}_{name}.png")
info = env.unwrapped.data.lookup_all()
print("final info:", info)
if args.save_state:
    path = INTEGRATION_DIR / GAME / f"{args.save_state}.state"
    with gzip.open(path, "wb") as f:
        f.write(env.unwrapped.em.get_state())
    print("saved", path)
env.close()
