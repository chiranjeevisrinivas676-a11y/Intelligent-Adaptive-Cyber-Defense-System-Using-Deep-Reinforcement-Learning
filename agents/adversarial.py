"""Phase 4: adversarial (red team vs blue team) training.

A defender trained only against a fixed playbook may be exploitable by an
attacker who ADAPTS. This script runs two rounds of an arms race:

  D0  GNN defender trained against the scripted kill chain       (Phase 3)
  A1  RL attacker trained to beat D0  -> finds D0's weak spots
  D1  D0 fine-tuned against a mix of the scripted attacker and A1
      ("robust defender")
  A2  a NEW RL attacker trained to beat D1 -> is D1 still robust?

Then every defender is evaluated against every attacker (robustness matrix).

    python agents/adversarial.py --att-steps 200000 --def-steps 300000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from env.kill_chain_env import AttackerEnv, DefenderEnv, ScriptedAttacker  # noqa: E402
from agents.gnn_ppo import GNNDefender, train as train_gnn  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "2")))


class RLAttacker:
    """A trained attacker, usable inside DefenderEnv (acts on the simulator)."""

    def __init__(self, path, name="RL attacker"):
        self.model = PPO.load(path, device="cpu")
        self.name = name

    def act(self, sim):
        obs = np.append(sim.attacker_obs().ravel(),
                        sim.t / sim.cfg["episode_len"]).astype(np.float32)
        return int(self.model.predict(obs, deterministic=False)[0])


class MixedAttacker:
    """Picks a different attacker for every episode."""

    def __init__(self, attackers, seed=None):
        self.attackers = attackers
        self.rng = np.random.default_rng(seed)
        self.current = attackers[0]

    def act(self, sim):
        if sim.t == 0:
            self.current = self.attackers[self.rng.integers(len(self.attackers))]
        return self.current.act(sim)


def small_adj():
    return DefenderEnv("small").adj


def train_attacker(defender, name, steps, seed=SEED):
    log = RESULTS_DIR / f"{name}_monitor"
    env = Monitor(AttackerEnv(defender, "small", seed=seed), str(log))
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=512,
                gamma=0.98, ent_coef=0.02, policy_kwargs=dict(net_arch=[256, 256]),
                seed=seed, verbose=0)
    model.learn(total_timesteps=steps)
    model.save(MODELS_DIR / name)
    r = np.loadtxt(f"{log}.monitor.csv", delimiter=",", skiprows=2, usecols=0)
    np.save(RESULTS_DIR / f"{name}_returns.npy", r)
    print(f"{name}: {len(r)} episodes, attacker return (last 50) = {r[-50:].mean():.1f}",
          flush=True)


def main(att_steps, def_steps):
    adj = small_adj()
    d0 = GNNDefender(MODELS_DIR / "gnn_defender.pt", adj)

    print("== Round 1: attacker A1 vs defender D0 ==", flush=True)
    train_attacker(d0, "attacker_a1", att_steps, seed=SEED + 1)

    print("== Round 1: defender D1 = D0 fine-tuned vs {scripted, A1} ==", flush=True)

    def mixed(seed):
        return MixedAttacker([ScriptedAttacker(seed),
                              RLAttacker(MODELS_DIR / "attacker_a1")], seed)

    train_gnn(steps=def_steps, attacker_factory=mixed, lr=1.5e-4,
              init_from=MODELS_DIR / "gnn_defender.pt", out_name="gnn_defender_robust",
              seed=SEED + 2)

    print("== Round 2: attacker A2 vs defender D1 ==", flush=True)
    d1 = GNNDefender(MODELS_DIR / "gnn_defender_robust.pt", adj)
    train_attacker(d1, "attacker_a2", att_steps, seed=SEED + 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--att-steps", type=int, default=200_000)
    ap.add_argument("--def-steps", type=int, default=300_000)
    a = ap.parse_args()
    main(a.att_steps, a.def_steps)
