import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import darwin
import neural_network as nn
import player
import trainer
from environment import RAM_OBS, make_env

# TRAIN
TRAIN_GAMES = 200
SCORE_REQUIREMENTS = 100

# PLAY
PLAY_GAMES = 50

# DARWIN
POPULATION = 12
CREATE_GENERATIONS = 50
PLAY_GAMES_GEN = 4  # full games per individual and generation, the same for the whole population
MUTATE_MAGNITUDE = 1e-03  # noise = integer in [-9, 8] x magnitude
MUTATE_PROBABILITY = 3
CROSSOVER_PROBABILITY = 5


def main():
    parser = argparse.ArgumentParser(description="Breakout played by a neural network tuned by a genetic algorithm.")
    parser.add_argument("mode", choices=["train", "play", "darwin"])
    parser.add_argument("model", help="weights file to write (train) or read (play, darwin), e.g. models/base_62.18")
    parser.add_argument("--games", type=int, help="number of games (train / play)")
    parser.add_argument("--generations", type=int, default=CREATE_GENERATIONS, help="darwin generations")
    parser.add_argument("--render", action="store_true", help="open a window to watch the game (play)")
    parser.add_argument("--seed", type=int, help="seed for reproducible runs")
    args = parser.parse_args()

    env = make_env("human" if args.render else None)
    model = nn.NeuralNetwork()
    if args.mode == "train":
        values, targets = trainer.get_train_data(env, args.games or TRAIN_GAMES, SCORE_REQUIREMENTS, RAM_OBS, args.seed)
        if len(values) == 0:
            raise SystemExit(f"No game reached {SCORE_REQUIREMENTS} points: nothing to learn from.")
        model.train(values, targets)
        model.save(args.model)
    elif args.mode == "play":
        model.load(args.model)
        player.play(model, env, args.games or PLAY_GAMES, RAM_OBS, seed=args.seed)
    else:
        darwin.natural_selection(POPULATION, args.model, args.generations, PLAY_GAMES_GEN, RAM_OBS,
                                 MUTATE_MAGNITUDE, MUTATE_PROBABILITY, CROSSOVER_PROBABILITY, seed=args.seed)
    env.close()


if __name__ == "__main__":
    main()
