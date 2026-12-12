from enum import Enum

import keras
import numpy as np

from fitness import forward


class GeneticAdmixture(Enum):
    MUTATION = 1
    CROSSOVER = 2


class NeuralNetwork:
    """Policy network: 3 RAM bytes (ball y, ball x, paddle x) -> probabilities of the 4 Atari actions."""

    def __init__(self):
        self.model = keras.Sequential([
            keras.Input(shape=(3,)),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dense(512, activation="relu"),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(4, activation="softmax"),
        ])
        self.model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        self._genes = None  # NumPy copy of the weights for fast inference; None = stale

    def train(self, values, targets, epochs=10):
        history = self.model.fit(values, targets, epochs=epochs, verbose=2).history
        self._genes = None
        return history

    def predict(self, values):
        # Plain NumPy forward pass (fitness.forward): much faster than a Keras call for one observation inside the game loop.
        if self._genes is None:
            self._genes = self.model.get_weights()
        return forward(self._genes, values)

    def save(self, path):
        self.model.save_weights(_weights_file(path))

    def load(self, path):
        self.model.load_weights(_weights_file(path))
        self._genes = None

    def genetic_weights_admixture(self, mode, probability, magnitude=None, model=None, rng=None):
        """Each gene (weight or bias) mutates (+ noise) or is taken from `model` with `probability` %."""
        rng = rng or np.random.default_rng()
        genes = self.model.get_weights()
        partner = model.get_weights() if mode == GeneticAdmixture.CROSSOVER else None
        for i, w in enumerate(genes):
            mask = rng.random(w.shape) < probability / 100
            if mode == GeneticAdmixture.MUTATION:
                w += mask * rng.integers(-9, 9, w.shape) * magnitude
            else:
                w[mask] = partner[i][mask]
        self.model.set_weights(genes)
        self._genes = None

    def copy_dna_weights(self, model):
        self.model.set_weights(model.get_weights())
        self._genes = None

    def clone(self):
        child = NeuralNetwork()
        child.copy_dna_weights(self.model)
        return child


def _weights_file(path):
    return path if path.endswith(".weights.h5") else path + ".weights.h5"
