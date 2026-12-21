"""Phase 3 baseline: a standard MLP policy (Stable-Baselines3 PPO) on the same
kill-chain network, with the node features flattened into one long vector.
It has the same information as the GNN, but no notion of the network graph,
and it only works for the exact network size it was trained on.

    python agents/train_killchain_mlp.py --steps 400000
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
from env.kill_chain_env import DefenderEnv  # noqa: E402

torch.set_num_threads(1)


class MLPDefender:
    name = "MLP-PPO"

    def __init__(self, path=MODELS_DIR / "mlp_killchain"):
        self.model = PPO.load(path, device="cpu")

    def act(self, X):
        return int(self.model.predict(X.ravel(), deterministic=True)[0])


def train(steps=400_000, seed=SEED):
    log = RESULTS_DIR / "mlp_killchain_monitor"
    env = Monitor(DefenderEnv("small", seed=seed, flatten=True), str(log))
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=512,
                gamma=0.97, ent_coef=0.01, policy_kwargs=dict(net_arch=[256, 256]),
                seed=seed, verbose=0)
    model.learn(total_timesteps=steps)
    model.save(MODELS_DIR / "mlp_killchain")
    r = np.loadtxt(f"{log}.monitor.csv", delimiter=",", skiprows=2, usecols=0)
    np.save(RESULTS_DIR / "mlp_killchain_returns.npy", r)
    print(f"MLP-PPO: {len(r)} episodes, mean return of last 50 = {r[-50:].mean():.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400_000)
    train(ap.parse_args().steps)
