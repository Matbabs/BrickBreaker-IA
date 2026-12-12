<p align="center">
  <img src="docs/assets/banner.svg" alt="BrickBreaker IA: a neural network learns Atari Breakout, then a genetic algorithm tries to evolve it" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Matbabs/BrickBreaker-IA/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Matbabs/BrickBreaker-IA/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="Keras 3" src="https://img.shields.io/badge/Keras-3-d00000?style=flat-square&logo=keras&logoColor=white">
  <img alt="Gymnasium + ALE" src="https://img.shields.io/badge/Gymnasium-ALE%20Breakout-0081a5?style=flat-square">
  <img alt="MIT" src="https://img.shields.io/badge/license-MIT-22a06b?style=flat-square">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#project-structure">Structure</a> ·
  <a href="#design-choices-and-limits">Design choices</a>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="The trained network playing Atari Breakout; next to the game, the 3 RAM bytes it reads and the probability it gives to each action" width="620">
  <br>
  <sub>The real game (left) and, live, the 3 bytes the network reads and the action it picks (right).</sub>
</p>

## Why this project

Atari Breakout, played by a neural network that never sees a pixel.

- **Feature engineering over brute force.** Out of the console's 128 bytes of RAM, three are enough: ball y, ball x, paddle x. The network stays small and trains on a laptop CPU in two minutes.
- **Two learning paradigms, chained.** Supervised *behaviour cloning* from a hand-written teacher, then *neuroevolution* (a genetic algorithm on the weights) to try to go beyond the teacher.
- **Measured, not claimed.** Every number on this page comes from seeded runs: the scripts in [`scripts/`](scripts/) replay them, and their raw output is in [`docs/results/`](docs/results/).

## How it works

### 1. The pipeline

```mermaid
flowchart LR
    ALE["Atari 2600 Breakout<br/>(Gymnasium + ALE)"] -->|128 bytes of RAM| SEL["Read 3 bytes<br/>ball y · ball x · paddle x"]
    SEL --> T["Teacher<br/>hand-written rule"]
    T -->|"keep games ≥ 100 pts<br/>(observation, action) pairs"| DS[("Dataset<br/>~68k pairs")]
    DS -->|behaviour cloning| NN["Policy network<br/>3 → … → 4 actions"]
    NN --> GA{{"Genetic algorithm<br/>selection · crossover · mutation"}}
    GA -->|best of each generation| NN2["Evolved network"]
    NN --> PLAY(["Play"])
    NN2 --> PLAY
```

### 2. The network

<p align="center">
  <img src="docs/assets/network.svg" alt="Network: 3 inputs, five dense ReLU layers of 128, 256, 512, 256 and 128 units, 4 softmax outputs; 329,860 parameters" width="100%">
</p>

A Keras `Sequential` multilayer perceptron. Its input is the 3 RAM bytes and its output is a probability for each of the 4 Atari actions (`NOOP`, `FIRE`, `RIGHT`, `LEFT`); the agent plays the most likely one.

### 3. Learning from a teacher

The teacher is three lines of code: *if the ball is left of the paddle go left, if it is right go right, else fire*. It plays 200 games; only the games scoring **at least 100 points** are kept, so the network imitates the teacher at its best. After 10 epochs the network reproduces the teacher's decision in **98.0 %** of the cases.

### 4. Evolving the weights

```mermaid
flowchart TB
    P["Population of 12 networks<br/>the trained one + 11 mutated copies"] --> E
    subgraph E["Evaluate in parallel (one process per core)"]
        direction LR
        G["the same 4 fresh games<br/>for every individual"] --> S["fitness = mean score"]
    end
    E --> R["Rank"]
    R --> K["2 elites<br/>kept untouched"]
    R --> C["2 children<br/>elite DNA + 5 % of the other elite's genes"]
    R --> M["8 mutated copies of the elites<br/>3 % of genes nudged"]
    K & C & M --> N["Next generation"]
    N -->|repeat| E
    R -.->|"every 5 generations: best plays 20 validation games"| V{{"better than the champion?"}}
    V -->|yes| CH[("champion saved")]
```

Every weight and bias is a gene; crossover and mutation work on whole weight tensors with NumPy masks. Three choices make the selection trustworthy in a game where luck is everywhere:

- **Common random numbers.** In a generation, every individual plays the same games (same seeds), so a better score means a better network, not an easier game. The games change every generation, so nobody can over-fit a few of them.
- **Held-out validation.** The champion is picked on 20 validation games the evolution never trains on, and the results below use a third set of games neither of them ever saw.
- **Parallel evaluation.** The fitness workers ([`fitness.py`](fitness.py)) run the network as plain NumPy and never import Keras; one process per core plays 48 games per generation in about 40 seconds on a laptop.

### 5. The game loop

```mermaid
sequenceDiagram
    participant Env as Breakout (ALE)
    participant Agent as player.py
    participant Net as Policy network
    loop every frame group
        Env->>Agent: RAM (128 bytes)
        Agent->>Net: [ball y, ball x, paddle x]
        Net-->>Agent: P(NOOP, FIRE, RIGHT, LEFT)
        Agent->>Env: argmax action
        alt ball lost and not relaunched
            Agent->>Env: FIRE
        end
    end
```

## Results

All players replay **the same 30 seeded games** on the original `Breakout-v0` (random frameskip of 2 to 4 frames, 25 % sticky actions).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
    <img src="docs/assets/benchmark-light.svg" alt="Score per game for each player on the same seeded games" width="100%">
  </picture>
</p>

| Player | Mean score | Best game |
|---|---:|---:|
| Teacher (the hand-written rule) | 74.5 | 293 |
| Network trained in 2021 (`models/base_62.18`) | 65.2 | 183 |
| Network retrained in 2026 (`models/retrained`) | 58.9 | 151 |

**Reading it.** The student gets close to its teacher with nothing but three bytes and 68,457 examples: 88 % of the teacher's mean score for the 2021 network, and a 293-point run for the teacher shows how high the ceiling is. The teacher is the bar the genetic algorithm has to beat: it cannot learn more from imitation alone.

### Evolution

`python breaker.py darwin models/base_62.18` starts from the trained network and logs, every generation, the population's scores on its 4 shared games; every 5 generations the best network plays the 20 validation games and replaces the champion if it does better. `scripts/evolve.py` writes the same run to JSON, and `scripts/make_charts.py` turns it into a curve.

## Quickstart

```bash
git clone https://github.com/Matbabs/BrickBreaker-IA.git && cd BrickBreaker-IA
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python breaker.py play models/base_62.18 --games 5 --render   # watch the trained network
python breaker.py train models/mine --seed 0                   # learn from the teacher (~3 min on CPU)
python breaker.py darwin models/mine --generations 50          # evolve it (~40 min, all cores)
```

Reproduce the figures of this page:

```bash
pip install -r requirements-dev.txt
pytest -q                                                       # 5 tests, ~15 s
python scripts/benchmark.py                                     # docs/results/benchmark.json
python scripts/evolve.py models/base_62.18 runs/m1e-3 50 1e-3   # one logged evolution run
python scripts/make_charts.py                                   # docs/assets/*.svg
python scripts/record_gif.py models/base_62.18 docs/assets/demo.gif
```

## Project structure

```text
breaker.py            CLI (train · play · darwin) and every hyper-parameter
environment.py        the game: Breakout-v0 and the 3 RAM bytes the agent reads
trainer.py            the teacher rule and the dataset it produces
neural_network.py     the policy network (Keras), mutation and crossover of its weights
darwin.py             the genetic algorithm: selection, crossover, mutation, validation
fitness.py            fitness workers: NumPy forward pass + games, no Keras
player.py             the game loop shared by play, evolution and the GIF recorder
models/               trained weights: the 2021 network (converted to Keras 3) and the 2026 retraining
scripts/              benchmark, evolution runs, charts, demo GIF
docs/results/         raw JSON of every figure
tests/                unit tests and a smoke test on the real game
```

## Design choices and limits

- **RAM instead of pixels.** It turns a vision problem into a 3-number control problem. The price: the agent is blind to bricks, so it cannot learn to aim, only to return the ball.
- **Imitation first.** Starting from a teacher gives a working agent in minutes; a pure genetic algorithm from random weights would spend most generations learning to touch the ball.
- **Serving is hard-coded.** After a lost life the loop presses `FIRE` itself: the teacher never shows when to serve, so the network never learns it.
- **Fitness is still a sample.** 4 games per individual keep a generation under a minute; more games per generation, or an evolution strategy such as CMA-ES, are the next steps.
- **History.** Written in March 2021 with TensorFlow 2.4 and `gym`; ported in 2026 to Keras 3, Gymnasium and ALE on the same `Breakout-v0` setup. The 2021 network was converted and gives the same outputs. The evolution step was reworked at the same time: mutations sized to actually change decisions, elites kept as independent copies, every layer and bias evolvable, and the shared-games, validation and parallel evaluation described above.

## License

[MIT](LICENSE) © Matisse Babonneau
