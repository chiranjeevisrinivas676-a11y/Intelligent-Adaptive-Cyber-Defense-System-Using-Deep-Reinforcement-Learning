"""Train Deep RL agents (DQN and PPO) with Stable-Baselines3 on the full
16-dimensional observation.

    python agents/train_deep_rl.py --algo dqn --steps 150000
    python agents/train_deep_rl.py --algo ppo --steps 150000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from env.network_env import CyberDefenseEnv  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "2")))


def train(algo="dqn", steps=150_000, seed=SEED):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    log = RESULTS_DIR / f"{algo}_monitor"
    env = Monitor(CyberDefenseEnv(seed=seed), str(log))

    if algo == "dqn":
        model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000,
                    learning_starts=2_000, batch_size=128, gamma=0.97,
                    train_freq=4, target_update_interval=1_000,
                    exploration_fraction=0.3, exploration_final_eps=0.03,
                    policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0)
    elif algo == "ppo":
        model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048,
                    batch_size=256, gamma=0.97, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0)
    else:
        raise ValueError(algo)

    model.learn(total_timesteps=steps, progress_bar=False)
    model.save(MODELS_DIR / f"{algo}_agent")

    rewards = np.loadtxt(f"{log}.monitor.csv", delimiter=",", skiprows=2, usecols=0)
    np.save(RESULTS_DIR / f"{algo}_returns.npy", rewards)
    print(f"{algo.upper()}: {len(rewards)} episodes, "
          f"mean return of last 50 = {rewards[-50:].mean():.1f}")
    return model


class SB3Policy:
    """Wraps a trained SB3 model with the same .act(obs) interface as the
    baselines so evaluate.py and the dashboard can treat all agents alike."""

    def __init__(self, algo):
        cls = {"dqn": DQN, "ppo": PPO}[algo]
        self.model = cls.load(MODELS_DIR / f"{algo}_agent", device="cpu")
        self.name = {"dqn": "Deep Q-Network", "ppo": "PPO"}[algo]

    def act(self, obs):
        return int(self.model.predict(obs, deterministic=True)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    ap.add_argument("--steps", type=int, default=150_000)
    args = ap.parse_args()
    train(args.algo, args.steps)
