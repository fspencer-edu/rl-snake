from __future__ import annotations

import os
from statistics import mean

import numpy as np
import torch

from rl.agent import DQNAgent
from rl.metrics import MetricsLogger
from rl.snake_env import SnakeEnv


DATA_DIR = "data"
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")
STATE_PATH = os.path.join(DATA_DIR, "latest_state.json")
MODEL_PATH = os.path.join(DATA_DIR, "snake_dqn.pt")


def main() -> None:
    env = SnakeEnv(width=20, height=20)
    agent = DQNAgent()
    logger = MetricsLogger(METRICS_PATH, STATE_PATH)

    num_episodes = 1000
    batch_size = 128
    history = []
    best_score = 0
    
    for episode in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        total_loss = 0.0
        loss_count = 0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store(state, action, reward, next_state, done)
            loss = agent.train_step(batch_size=batch_size)

            if loss > 0:
                total_loss += loss
                loss_count += 1

            total_reward += reward
            state = next_state

            logger.write_state({
                "game": env.snapshot().__dict__,
                "network": agent.get_network_snapshot(),
                "episode": episode,
            })

        avg_loss = total_loss / max(1, loss_count)
        moving_reward = mean([row["reward"] for row in history[-49:]] + [total_reward])

        row = {
                "episode": episode,
                "epoch": episode,
                "reward": round(total_reward, 4),
                "avg_reward_50": round(moving_reward, 4),
                "epsilon": round(agent.epsilon, 6),
                "loss": round(avg_loss, 6),
                "score": env.score,
                "steps": env.steps,
                "snake_length": len(env.snake),
                "best_score": max(best_score, env.score),
            }

        history.append(row)
        best_score = max(best_score, env.score)

        logger.write_metrics(history)
        torch.save(agent.policy_net.state_dict(), MODEL_PATH)

        print(
            f"Episode {episode:04d} | Reward {total_reward:8.3f} | "
            f"Avg50 {moving_reward:8.3f} | Score {env.score:3d} | "
            f"Steps {env.steps:4d} | Loss {avg_loss:8.5f} | Epsilon {agent.epsilon:.4f}"
        )

if __name__ == "__main__":
    main()