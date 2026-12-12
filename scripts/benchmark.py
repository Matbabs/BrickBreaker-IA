"""Score every model in models/ on the same seeded games; writes docs/results/benchmark.json."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import breaker  # noqa: E402  (sets up the env registry)
import neural_network as nn  # noqa: E402
import numpy as np  # noqa: E402
import player  # noqa: E402
import trainer  # noqa: E402


class Teacher:
    """The hand-written expert the network imitates, wrapped as a model (baseline)."""

    def predict(self, values):
        return np.eye(4)[[trainer.teacher_action(v, [0, 1, 2]) for v in values]]


GAMES = int(os.environ.get("GAMES", 30))

def models():
    yield "teacher", Teacher()
    for path in sorted(glob.glob("models/*.weights.h5")):
        model = nn.NeuralNetwork()
        model.load(path)
        yield os.path.basename(path).removesuffix(".weights.h5"), model


results = {}
for name, model in models():
    env = breaker.make_env()
    scores = []
    for game in range(GAMES):
        scores.append(player.play(model, env, 1, breaker.RAM_OBS, printer=False, seed=1000 + game))
    env.close()
    results[name] = scores
    print(name, sum(scores) / len(scores), flush=True)
json.dump(results, open("docs/results/benchmark.json", "w"), indent=1)
