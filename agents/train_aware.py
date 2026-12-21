"""Phase 2: train the uncertainty-aware PPO agent.

    python agents/train_aware.py                 # with zero-day augmentation
    python agents/train_aware.py --no-augment    # ablation: same features, no
                                                 # zero-day episodes in training
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from env.aware_env import AwareDefenseEnv, make_train_env  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "2")))


def train(augment=True, steps=200_000, seed=SEED):
    name = "ppo_aware" if augment else "ppo_aware_noaug"
    base = make_train_env(seed) if augment else AwareDefenseEnv(seed=seed)
    log = RESULTS_DIR / f"{name}_monitor"
    env = Monitor(base, str(log))
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=256,
                gamma=0.97, ent_coef=0.01, policy_kwargs=dict(net_arch=[128, 128]),
                seed=seed, verbose=0)
    model.learn(total_timesteps=steps)
    model.save(MODELS_DIR / name)
    r = np.loadtxt(f"{log}.monitor.csv", delimiter=",", skiprows=2, usecols=0)
    np.save(RESULTS_DIR / f"{name}_returns.npy", r)
    print(f"{name}: {len(r)} episodes, mean return of last 50 = {r[-50:].mean():.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--steps", type=int, default=200_000)
    a = ap.parse_args()
    train(not a.no_augment, a.steps)
