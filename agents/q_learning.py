"""Tabular Q-Learning agent (the simple, explainable baseline RL agent).

Tabular Q-learning needs a small discrete state, so the 16-number observation
is compressed into:
    predicted class (7) x confidence bin (3) x host alert bin (3)
    x network alert bin (2)                    = 126 states, 4 actions
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from env.network_env import CyberDefenseEnv  # noqa: E402

N_CLASSES = 7


def discretize(obs) -> tuple:
    p = obs[:N_CLASSES]
    pred = int(p.argmax())
    conf = float(p.max())
    conf_bin = 0 if conf < 0.6 else (1 if conf < 0.85 else 2)
    host_alert = float(obs[N_CLASSES + 2])
    host_bin = 0 if host_alert < 0.15 else (1 if host_alert < 0.45 else 2)
    net_bin = int(obs[N_CLASSES + 5] > 0.15)
    return pred, conf_bin, host_bin, net_bin


class QLearningAgent:
    name = "Q-Learning"

    def __init__(self, n_actions=4, alpha=0.1, gamma=0.95):
        self.Q = np.zeros((N_CLASSES, 3, 3, 2, n_actions))
        self.alpha, self.gamma = alpha, gamma

    def act(self, obs, eps=0.0, rng=None):
        if rng is not None and rng.random() < eps:
            return int(rng.integers(self.Q.shape[-1]))
        return int(self.Q[discretize(obs)].argmax())

    def update(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * self.Q[s2].max()
        self.Q[s + (a,)] += self.alpha * (target - self.Q[s + (a,)])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.Q, f)

    @classmethod
    def load(cls, path):
        agent = cls()
        with open(path, "rb") as f:
            agent.Q = pickle.load(f)
        return agent


def train(episodes=1500, seed=SEED):
    env = CyberDefenseEnv(seed=seed)
    agent = QLearningAgent()
    rng = np.random.default_rng(seed)
    returns = []
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))     # linear epsilon decay
        obs, _ = env.reset(seed=seed + ep)
        s, total, done = discretize(obs), 0.0, False
        while not done:
            a = agent.act(obs, eps, rng)
            obs, r, term, trunc, _ = env.step(a)
            s2 = discretize(obs)
            agent.update(s, a, r, s2, term)
            s, total, done = s2, total + r, term or trunc
        returns.append(total)
        if (ep + 1) % 250 == 0:
            print(f"  episode {ep + 1:5d}  eps={eps:.2f}  "
                  f"mean return (last 250) = {np.mean(returns[-250:]):8.1f}")
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    agent.save(MODELS_DIR / "q_table.pkl")
    np.save(RESULTS_DIR / "q_learning_returns.npy", np.array(returns))
    return agent


if __name__ == "__main__":
    train()
