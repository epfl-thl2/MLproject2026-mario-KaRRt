"""Step 3: boot the ROM with no input and save periodic screenshots to check rendering."""
import platform

from PIL import Image

from smk_env import OUT, make_env

out = OUT / "render"
out.mkdir(parents=True, exist_ok=True)

env = make_env()
print("machine:", platform.machine())
print("buttons:", env.unwrapped.buttons)
obs, info = env.reset()
print("obs shape:", obs.shape)
noop = [0] * env.action_space.n
for t in range(1, 901):
    obs, *_ = env.step(noop)
    if t % 150 == 0:
        big = Image.fromarray(obs).resize((obs.shape[1] * 2, obs.shape[0] * 2), Image.NEAREST)
        big.save(out / f"frame_{t:04d}.png")
print("ram size:", len(env.unwrapped.get_ram()))
print("info:", info)
env.close()
