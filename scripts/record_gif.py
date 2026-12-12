"""Record the demo GIF: the real game next to what the network sees and decides.

usage: python scripts/record_gif.py <model> <out.gif> [seed] [max_steps]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import breaker  # noqa: E402
import neural_network as nn  # noqa: E402
import player  # noqa: E402

model_path, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 900

BG, PANEL, INK, MUTED, ACCENT, TRACK = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#f47230", "#30363d"
ACTIONS = ["NOOP", "FIRE", "RIGHT", "LEFT"]
INPUTS = ["ball y", "ball x", "paddle x"]
SCALE, PANEL_W = 2, 300


def font(size, bold=False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_TEXT, F_SMALL = font(15, True), font(13), font(11)
frames, state = [], {"score": 0, "steps": 0}


def bar(draw, x, y, w, value, color, label, right_text):
    draw.text((x, y), label, font=F_TEXT, fill=INK)
    draw.text((x + w, y), right_text, font=F_TEXT, fill=MUTED, anchor="ra")
    draw.rounded_rectangle((x, y + 19, x + w, y + 27), 4, fill=TRACK)
    if value > 0.01:
        draw.rounded_rectangle((x, y + 19, x + max(8, w * value), y + 27), 4, fill=color)


def on_step(env, inputs, probabilities):
    state["steps"] += 1
    if state["steps"] % 2:  # every other move keeps the GIF light and still smooth
        return
    game = Image.fromarray(env.render()).resize((160 * SCALE, 210 * SCALE), Image.NEAREST)
    frame = Image.new("RGB", (game.width + PANEL_W, game.height), BG)
    frame.paste(game, (0, 0))
    d = ImageDraw.Draw(frame)
    x0, w = game.width + 22, PANEL_W - 44
    d.rectangle((game.width, 0, frame.width, frame.height), fill=PANEL)
    d.text((x0, 18), "INPUT  3 RAM bytes", font=F_TITLE, fill=INK)
    for i, (name, v) in enumerate(zip(INPUTS, inputs)):
        bar(d, x0, 48 + i * 40, w, v / 255, "#257de0", name, str(int(v)))
    d.text((x0, 180), "NETWORK  329,860 params", font=F_SMALL, fill=MUTED)
    d.text((x0, 210), "OUTPUT  action probabilities", font=F_TITLE, fill=INK)
    best = int(np.argmax(probabilities))
    for i, (name, p) in enumerate(zip(ACTIONS, probabilities)):
        bar(d, x0, 240 + i * 40, w, float(p), ACCENT if i == best else MUTED,
            ("> " if i == best else "  ") + name, f"{p:.2f}")
    d.text((x0, 410 - 12), f"steps {state['steps']}", font=F_SMALL, fill=MUTED)
    frames.append(frame)


net = nn.NeuralNetwork()
net.load(model_path)
env = breaker.make_env("rgb_array")


class Stop(Exception):
    pass


def limited(env_, inputs, probabilities):
    on_step(env_, inputs, probabilities)
    if state["steps"] >= max_steps:
        raise Stop


try:
    player.play(net, env, 1, breaker.RAM_OBS, printer=True, seed=seed, on_step=limited)
except Stop:
    pass
env.close()

with tempfile.TemporaryDirectory() as tmp:
    for i, f in enumerate(frames):
        f.save(f"{tmp}/{i:05d}.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-i", f"{tmp}/%05d.png",
                    "-vf", "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none",
                    out], check=True)
print(f"{out}: {len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB")
