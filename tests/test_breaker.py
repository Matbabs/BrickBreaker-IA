import numpy as np

import breaker
import neural_network as nn
import player
import trainer
from darwin import evolve
from neural_network import GeneticAdmixture


def weights(net):
    return net.model.get_weights()


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(weights(a), weights(b)))


def test_policy_outputs_action_probabilities():
    out = nn.NeuralNetwork().predict([[100, 80, 70], [0, 0, 0]])
    assert out.shape == (2, 4)
    assert np.allclose(out.sum(axis=1), 1, atol=1e-5)


def test_mutation_and_crossover():
    a, b = nn.NeuralNetwork(), nn.NeuralNetwork()
    before = weights(a)
    a.genetic_weights_admixture(GeneticAdmixture.MUTATION, 0, magnitude=1)
    assert all(np.array_equal(x, y) for x, y in zip(before, weights(a)))
    a.genetic_weights_admixture(GeneticAdmixture.MUTATION, 100, magnitude=1)
    assert not all(np.array_equal(x, y) for x, y in zip(before, weights(a)))
    a.genetic_weights_admixture(GeneticAdmixture.CROSSOVER, 100, model=b.model)
    assert same(a, b)


def test_evolve_keeps_elites_intact_and_independent():
    population = [nn.NeuralNetwork() for _ in range(6)]
    best, second = population[4].clone(), population[1].clone()
    new = evolve(population, [1, 5, 0, 2, 9, 3], 1e-2, 50, 50, np.random.default_rng(0))
    assert len(new) == 6
    assert same(new[0], best) and same(new[1], second)
    assert len({id(m) for m in new}) == 6  # no child is an alias of another
    assert not same(new[4], best)  # mutated copies really differ


def test_teacher_and_network_play_the_real_game():
    env = breaker.make_env()
    values, targets = trainer.get_train_data(env, 1, 0, breaker.RAM_OBS, seed=0)
    assert values.shape[1] == 3 and len(values) == len(targets) > 0
    model = nn.NeuralNetwork()
    model.load("models/base_62.18")
    assert player.play(model, env, 1, breaker.RAM_OBS, printer=False, darwin=True, seed=0) >= 0
    env.close()


def test_numpy_forward_matches_keras():
    net = nn.NeuralNetwork()
    net.load("models/base_62.18")
    x = np.array([[100, 80, 70], [30, 120, 60], [0, 0, 0]], np.float32)
    assert np.allclose(net.predict(x), net.model(x, training=False).numpy(), atol=1e-5)
