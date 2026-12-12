"""Fitness evaluation for the genetic algorithm, run in worker processes.

NumPy and the emulator only: workers never import Keras, so they start fast and stay light.
"""
import numpy as np


def forward(genes, values):
    """Forward pass of the policy network from its weight list (Dense kernels and biases, in order)."""
    x = np.asarray(values, dtype=np.float32)
    for i in range(0, len(genes) - 2, 2):
        x = np.maximum(x @ genes[i] + genes[i + 1], 0)
    x = x @ genes[-2] + genes[-1]
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


class Policy:
    def __init__(self, genes):
        self.genes = genes

    def predict(self, values):
        return forward(self.genes, values)


_env = None


def evaluate(genes, seeds, ram_obs):
    """Mean score of the network over one full game per seed."""
    global _env
    import environment  # lazy: registers the Atari envs in the worker
    import player

    if _env is None:
        _env = environment.make_env()
    return float(np.mean([player.play(Policy(genes), _env, 1, ram_obs, printer=False, seed=s) for s in seeds]))
