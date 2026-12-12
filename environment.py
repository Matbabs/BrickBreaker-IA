"""The game: Atari 2600 Breakout, observed through its 128 bytes of RAM."""
import warnings

import ale_py
import gymnasium as gym

gym.register_envs(ale_py)
warnings.filterwarnings("ignore", message=".*Breakout-v0 is out of date.*")  # v0 kept on purpose: the original setup

# v0 = the 2021 setup: random frameskip 2-4 and 25 % sticky actions.
ENV_ID = "Breakout-v0"
RAM_Y_BALL = 101
RAM_X_BALL = 99
RAM_X_AGENT = 72
RAM_OBS = [RAM_Y_BALL, RAM_X_BALL, RAM_X_AGENT]


def make_env(render_mode=None):
    return gym.make(ENV_ID, obs_type="ram", render_mode=render_mode)
