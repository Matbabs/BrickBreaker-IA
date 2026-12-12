from statistics import mean

import numpy as np

FIRE = 1


def play(model, env, games, ram_obs, printer=True, darwin=False, seed=None, on_step=None):
    """Let `model` play `games` games and return the mean score.

    darwin=True stops each game at the first lost life (fast fitness evaluation).
    on_step(env, inputs, probabilities) is called after every move (used to record the demo GIF).
    """
    scores = []
    for game in range(games):
        observation, _ = env.reset(seed=None if seed is None else seed + game)
        env.step(FIRE)
        score = 0
        prev_ball_y = None
        while True:
            inputs = [observation[i] for i in ram_obs]
            probabilities = model.predict([inputs])[0]
            observation, reward, terminated, truncated, info = env.step(int(np.argmax(probabilities)))
            if on_step:
                on_step(env, inputs, probabilities)
            ball_y = observation[ram_obs[0]]
            # Ball lost and not relaunched: press FIRE (the network never learned to serve).
            if ball_y == 0 and prev_ball_y == ball_y:
                env.step(FIRE)
            prev_ball_y = ball_y
            score += reward
            if terminated or truncated or (darwin and info["lives"] == 4):
                break
        if printer:
            print(f"--> Game: {game + 1}/{games}, Score: {score}")
        scores.append(score)
    scores_mean = mean(scores)
    if printer:
        print(f"--> Games scores mean: {scores_mean}")
    return scores_mean
