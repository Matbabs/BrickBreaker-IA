import numpy as np

FIRE, RIGHT, LEFT = 1, 2, 3


def teacher_action(observation, ram_obs):
    """Hand-written expert: move the paddle under the ball."""
    ball_x, paddle_x = observation[ram_obs[1]], observation[ram_obs[2]]
    if ball_x < paddle_x:
        return LEFT
    if ball_x > paddle_x + 16:
        return RIGHT
    return FIRE


def get_train_data(env, games, score_requirement, ram_obs, seed=None):
    """Play `games` games with the teacher and keep (inputs, action) pairs of games scoring >= score_requirement."""
    values, targets = [], []
    for game in range(games):
        observation, _ = env.reset(seed=None if seed is None else seed + game)
        observation, *_ = env.step(FIRE)
        score = 0
        memory = []
        prev_ball_y = None
        while True:
            action = teacher_action(observation, ram_obs)
            memory.append(([observation[i] for i in ram_obs], action))
            observation, reward, terminated, truncated, _ = env.step(action)
            # Same serve rule as player.py: without it a lost ball stalls the game until the frame limit.
            ball_y = observation[ram_obs[0]]
            if ball_y == 0 and prev_ball_y == ball_y:
                env.step(FIRE)
            prev_ball_y = ball_y
            score += reward
            if terminated or truncated:
                break
        if score >= score_requirement:
            print(f"--> Game: {game + 1}/{games}, Score: {score}")
            for inputs, action in memory:
                values.append(inputs)
                targets.append(np.eye(4)[action])
    print(f"--> Data: {len(values)}")
    return np.array(values, dtype=np.float32), np.array(targets, dtype=np.float32)
