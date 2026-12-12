import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fitness
import neural_network as nn
from neural_network import GeneticAdmixture

# Disjoint seed ranges: evolution never sees the validation games, and neither sees the benchmark (1000+).
TRAIN_SEEDS = 100_000
VALIDATION_SEEDS = 50_000


def evolve(models, scores, mutate_mag, mutate_prob, crossover_prob, rng=None):
    """Build the next generation from a population of 6+ ranked by `scores`.

    2 elites kept untouched, 2 crossovers between the elites and the next 2,
    the rest are mutated copies of the elites.
    """
    rng = rng or np.random.default_rng()
    ranking = np.argsort(scores)[::-1]
    elites = [models[ranking[0]], models[ranking[1]]]
    new_models = list(elites)
    # CROSSOVER: the 3rd and 4th inherit one elite's DNA, mixed with the other elite's genes
    for i in range(2):
        child = models[ranking[2 + i]]
        child.copy_dna_weights(elites[i].model)
        child.genetic_weights_admixture(GeneticAdmixture.CROSSOVER, crossover_prob, model=elites[1 - i].model, rng=rng)
        new_models.append(child)
    # REPRODUCE THE ELITES: fresh copies, so mutating them never touches the parents
    while len(new_models) < len(models):
        new_models.append(elites[len(new_models) % 2].clone())
    # MUTATE everyone but the elites
    for child in new_models[2:]:
        child.genetic_weights_admixture(GeneticAdmixture.MUTATION, mutate_prob, magnitude=mutate_mag, rng=rng)
    return new_models


def natural_selection(population, path, generations, games, ram_obs, mutate_mag, mutate_prob, crossover_prob,
                      seed=None, on_generation=None, validation_games=20, validate_every=5, workers=None):
    """Evolve the network saved at `path`; the champion (best on validation games) is saved as <path>_darwin_best.

    Every generation the whole population plays the *same* fresh games (common random numbers):
    individuals are compared on equal terms, and fresh games each time avoid over-fitting a few seeds.
    """
    rng = np.random.default_rng(seed)
    base = path.removesuffix(".weights.h5")
    champion_path = f"{base}_darwin_best"
    validation_seeds = list(range(VALIDATION_SEEDS, VALIDATION_SEEDS + validation_games))
    ctx = multiprocessing.get_context("spawn")  # never fork a process that has TensorFlow loaded
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=ctx) as pool:

        def score(models, seeds):
            return list(pool.map(fitness.evaluate, [m.model.get_weights() for m in models],
                                 [seeds] * len(models), [ram_obs] * len(models)))

        # INITIAL POPULATION: the trained network itself + mutated copies of it
        models = [nn.NeuralNetwork() for _ in range(population)]
        for i, model in enumerate(models):
            model.load(path)
            if i:
                model.genetic_weights_admixture(GeneticAdmixture.MUTATION, mutate_prob, magnitude=mutate_mag, rng=rng)
        champion_score = score(models[:1], validation_seeds)[0]
        models[0].save(champion_path)
        print(f"--> Start: validation score {champion_score:.2f}")

        for generation in range(generations):
            seeds = list(range(TRAIN_SEEDS + generation * games, TRAIN_SEEDS + (generation + 1) * games))
            scores = score(models, seeds)
            best = int(np.argmax(scores))
            validation = None
            if (generation + 1) % validate_every == 0 or generation == generations - 1:
                validation = score([models[best]], validation_seeds)[0]
                if validation > champion_score:
                    champion_score = validation
                    models[best].save(champion_path)
            print(f"* Generation {generation}: best {scores[best]:.2f}, mean {np.mean(scores):.2f}"
                  + (f", validation {validation:.2f} (champion {champion_score:.2f})" if validation is not None else ""))
            if on_generation:
                on_generation(generation, scores, validation)
            models = evolve(models, scores, mutate_mag, mutate_prob, crossover_prob, rng)
    print(f"--> Champion saved: {champion_path} (validation score {champion_score:.2f})")
    return champion_path, champion_score
