"""Phase 2: uncertainty-aware defence environment (flow level).

Extends CyberDefenseEnv in three ways:

1. Extra observations: the autoencoder ANOMALY score, the forest's
   UNCERTAINTY (tree disagreement) and the remaining ANALYST BUDGET.
2. A fifth action, ESCALATE: hand the flow to a human analyst. The analyst
   always gets it right (isolates a compromised host, blocks an attack, allows
   normal traffic) but costs -1 and the budget is limited (20 per episode),
   so the agent must learn WHEN it is worth asking for help.
3. Zero-day training: at each reset there is a chance that the episode uses a
   detector that was trained WITHOUT one attack class, so the agent regularly
   meets attacks the classifier has never seen. The class used for the final
   zero-day test (DDoS) is never hidden during training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ALLOW, BLOCK, CLASSES, DATA_DIR, ISOLATE, MONITOR  # noqa: E402
from env.network_env import N_CLASSES, OBS_NAMES, CyberDefenseEnv  # noqa: E402

ESCALATE = 4
AWARE_ACTIONS = ["Allow", "Monitor", "Block", "Isolate", "Escalate"]
AWARE_OBS_NAMES = OBS_NAMES + ["anomaly", "uncertainty", "analyst_budget"]
TRAIN_ZERO_DAYS = ["PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration"]
TEST_ZERO_DAY = "DDoS"


def load_pool(path):
    d = np.load(path)
    return dict(y=d["y"], proba=d["proba"], anomaly=d["anomaly"],
                uncertainty=d["uncertainty"])


class AwareDefenseEnv(CyberDefenseEnv):
    def __init__(self, pool_path=DATA_DIR / "test_pool.npz", zero_day_pools=(),
                 zero_day_prob=0.4, analyst_budget=20, escalate_cost=-1.0,
                 seed=None, **overrides):
        super().__init__(pool_path=pool_path, seed=seed, **overrides)
        self.base_pool = load_pool(pool_path)
        self.zd_pools = [load_pool(p) for p in zero_day_pools]
        self.zero_day_prob = zero_day_prob
        self.budget0, self.escalate_cost = analyst_budget, escalate_cost
        self.action_space = spaces.Discrete(len(AWARE_ACTIONS))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(len(AWARE_OBS_NAMES),),
                                            dtype=np.float32)

    def _use_pool(self, pool):
        self.pool_y, self.pool_p = pool["y"], pool["proba"]
        self.pool_a, self.pool_u = pool["anomaly"], pool["uncertainty"]
        self.by_class = {k: np.flatnonzero(self.pool_y == k) for k in range(N_CLASSES)}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.zd_pools and self._rng.random() < self.zero_day_prob:
            self._use_pool(self.zd_pools[self._rng.integers(len(self.zd_pools))])
        else:
            self._use_pool(self.base_pool)
        self.budget = self.budget0
        obs, info = super().reset(seed=None, options=options)
        self.stats.update(escalations=0)
        return obs, info

    def _obs(self):
        base = super()._obs()
        i = self.flow_idx
        return np.concatenate([base, [self.pool_a[i], self.pool_u[i],
                                      self.budget / self.budget0]]).astype(np.float32)

    def step(self, action):
        a = int(action)
        extra, label = 0.0, None
        if a == ESCALATE:
            if self.budget > 0:
                self.budget -= 1
                self.stats["escalations"] += 1
                extra = self.escalate_cost
                if self.compromised[self.host]:
                    a = ISOLATE
                elif self.true_cls != 0:
                    a = BLOCK
                else:
                    a = ALLOW
                label = f"Escalate→{['Allow', 'Monitor', 'Block', 'Isolate'][a]}"
            else:
                a, label = MONITOR, "Escalate (no budget)→Monitor"
        obs, r, term, trunc, info = super().step(a)
        if label:
            info["action"] = label
        return obs, r + extra, term, trunc, info


def zero_day_paths(classes):
    return [DATA_DIR / f"test_pool_zeroday_{c}.npz" for c in classes]


def make_train_env(seed=None):
    return AwareDefenseEnv(zero_day_pools=zero_day_paths(TRAIN_ZERO_DAYS), seed=seed)


def make_zero_day_test_env(seed=None):
    """Every episode uses the detector that has never seen DDoS."""
    return AwareDefenseEnv(pool_path=DATA_DIR / f"test_pool_zeroday_{TEST_ZERO_DAY}.npz",
                           seed=seed)
