"""Run the genetic algorithm from a trained model and log every generation.

usage: python scripts/evolve.py <base model> <run dir> <generations> <mutation magnitude> [seed]
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import breaker  # noqa: E402
import darwin  # noqa: E402

if __name__ == "__main__":
    base, run_dir, generations, magnitude = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    os.makedirs(run_dir, exist_ok=True)
    start = os.path.join(run_dir, "base.weights.h5")
    shutil.copy(base if base.endswith(".weights.h5") else base + ".weights.h5", start)
    log = {"magnitude": magnitude, "generations": [], "validation": []}

    def record(generation, scores, validation):
        log["generations"].append(scores)
        if validation is not None:
            log["validation"].append([generation, validation])
        json.dump(log, open(os.path.join(run_dir, "evolution.json"), "w"))

    darwin.natural_selection(breaker.POPULATION, start, generations, breaker.PLAY_GAMES_GEN, breaker.RAM_OBS,
                             magnitude, breaker.MUTATE_PROBABILITY, breaker.CROSSOVER_PROBABILITY,
                             seed=seed, on_generation=record)
