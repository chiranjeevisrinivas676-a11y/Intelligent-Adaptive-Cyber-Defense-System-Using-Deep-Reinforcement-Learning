"""Stateful network-defense environment (Gymnasium).

Why this is a real RL problem and not just classification
---------------------------------------------------------
The network has memory. Allowing an attack can compromise a host; a
compromised host keeps sending malicious traffic, slowly infects other hosts
(lateral movement) and costs reward every step until it is isolated.
Isolating a host cleans it, but takes it offline for several steps, which
costs service availability. So the agent's action now changes the states and
rewards it sees later - the defining property of a sequential decision
problem.

Each step one network flow arrives at one internal host. The agent sees the
threat detector's output for that flow plus context about the host and the
whole network (it does NOT see the true label or which hosts are really
compromised - just like a real SOC), and picks Allow / Monitor / Block /
Isolate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (ACTIONS, ALLOW, BLOCK, CLASSES, DATA_DIR, ENV, ISOLATE,  # noqa: E402
                    MONITOR, REWARD, SEVERITY)

N_CLASSES = len(CLASSES)
SEV = np.array([SEVERITY[c] for c in CLASSES])
EXTERNAL_ATTACKS = [CLASSES.index(c) for c in
                    ["DDoS", "PortScan", "BruteForce", "WebAttack", "Infiltration"]]
EXTERNAL_WEIGHTS = np.array([0.30, 0.30, 0.18, 0.14, 0.08])
INSIDER_ATTACKS = [CLASSES.index(c) for c in ["Botnet", "Infiltration"]]

# observation layout (length 7 + 9 = 16)
OBS_NAMES = [f"p_{c}" for c in CLASSES] + [
    "confidence", "pred_severity", "host_alert_score", "host_criticality",
    "host_recently_isolated", "net_alert_level", "frac_isolated",
    "recent_attack_rate", "time_frac"]


class CyberDefenseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, pool_path: str | Path = DATA_DIR / "test_pool.npz",
                 seed: int | None = None, **overrides):
        super().__init__()
        self.cfg = {**ENV, **overrides}
        pool = np.load(pool_path)
        self.pool_y, self.pool_p = pool["y"], pool["proba"]
        self.by_class = {k: np.flatnonzero(self.pool_y == k) for k in range(N_CLASSES)}

        self.n = self.cfg["n_hosts"]
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(len(OBS_NAMES),),
                                            dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ helpers
    def _sample_flow(self, cls: int) -> int:
        return int(self._rng.choice(self.by_class[cls]))

    def _next_event(self):
        """Choose the next flow: insider traffic from a compromised host,
        an external attack, or normal traffic."""
        online = np.flatnonzero(self.isolated == 0)
        if len(online) == 0:
            online = np.arange(self.n)
        comp_online = np.flatnonzero((self.compromised == 1) & (self.isolated == 0))
        r = self._rng.random()
        if len(comp_online) and r < self.cfg["botnet_emit_rate"] * len(comp_online) / self.n * 2:
            host = int(self._rng.choice(comp_online))
            cls = int(self._rng.choice(INSIDER_ATTACKS, p=[0.75, 0.25]))
            origin = "insider"
        elif self._rng.random() < self.cfg["attack_rate"]:
            host = int(self._rng.choice(online))
            cls = int(self._rng.choice(EXTERNAL_ATTACKS, p=EXTERNAL_WEIGHTS))
            origin = "external"
        else:
            host = int(self._rng.choice(online))
            cls = 0
            origin = "normal"
        return host, cls, self._sample_flow(cls), origin

    def _obs(self) -> np.ndarray:
        p = self.pool_p[self.flow_idx]
        pred = int(p.argmax())
        h = self.host
        obs = np.concatenate([p, [
            p.max(),
            SEV[pred] / 3.0,
            min(self.alert_score[h] / 5.0, 1.0),
            self.criticality[h],
            float(self.since_isolated[h] < 20),
            min(np.mean(self.alert_score > 1.5), 1.0),
            np.mean(self.isolated > 0),
            np.mean(self.recent_attacks) if self.recent_attacks else 0.0,
            self.t / self.cfg["episode_len"],
        ]]).astype(np.float32)
        return obs

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        n = self.n
        self.t = 0
        self.compromised = np.zeros(n, dtype=int)
        self.isolated = np.zeros(n, dtype=int)            # steps remaining offline
        self.since_isolated = np.full(n, 999)
        self.alert_score = np.zeros(n)                    # decaying per-host suspicion
        self.criticality = self._rng.uniform(0.2, 1.0, n)  # servers matter more
        self.recent_attacks: list[float] = []
        self.stats = dict(attacks=0, attacks_stopped=0, attacks_allowed=0,
                          benign=0, false_positives=0, compromises=0,
                          cleaned=0, isolations=0, breach=False)
        self.host, self.true_cls, self.flow_idx, self.origin = self._next_event()
        return self._obs(), {}

    def step(self, action: int):
        R, cfg = REWARD, self.cfg
        a, h, cls = int(action), self.host, self.true_cls
        sev = SEV[cls]
        is_attack = cls != 0
        reward = 0.0
        info = dict(host=h, true=CLASSES[cls], origin=self.origin,
                    pred=CLASSES[int(self.pool_p[self.flow_idx].argmax())],
                    confidence=float(self.pool_p[self.flow_idx].max()),
                    action=ACTIONS[a], was_compromised=bool(self.compromised[h]))

        # ---- immediate outcome of the action on this flow
        if is_attack:
            self.stats["attacks"] += 1
            if a == ALLOW:
                reward += R["attack_allow"] * sev
                if self._rng.random() < cfg["compromise_prob"][sev]:
                    self._compromise(h)
                self.stats["attacks_allowed"] += 1
            elif a == MONITOR:
                reward += R["attack_monitor"] * sev
                if self._rng.random() < cfg["compromise_prob"][sev] * cfg["monitor_factor"]:
                    self._compromise(h)
                self.alert_score[h] += 1.0          # monitoring gathers evidence
            elif a == BLOCK:
                reward += R["attack_block"] * sev
                self.stats["attacks_stopped"] += 1
            if a in (BLOCK, ISOLATE):
                self.alert_score[h] += 1.5
        else:
            self.stats["benign"] += 1
            reward += {ALLOW: R["benign_allow"], MONITOR: R["benign_monitor"],
                       BLOCK: R["benign_block"], ISOLATE: 0.0}[a]
            if a == BLOCK:
                self.stats["false_positives"] += 1

        if a == ISOLATE:
            self.stats["isolations"] += 1
            if is_attack:
                reward += R["attack_isolate"] * sev
                self.stats["attacks_stopped"] += 1
            if self.compromised[h]:
                reward += R["clean_compromised"]
                self.compromised[h] = 0
                self.stats["cleaned"] += 1
            elif not is_attack:
                reward += R["benign_isolate"]
                self.stats["false_positives"] += 1
            self.isolated[h] = cfg["isolate_steps"]
            self.since_isolated[h] = 0
            self.alert_score[h] = 0.0

        self.recent_attacks = (self.recent_attacks + [float(is_attack)])[-20:]

        # ---- network dynamics (the part that makes this sequential)
        self._lateral_movement()
        n_comp = int(self.compromised.sum())
        reward += R["compromised_per_step"] * n_comp
        reward += R["isolated_per_step"] * float(self.criticality[self.isolated > 0].sum())

        self.isolated = np.maximum(self.isolated - 1, 0)
        self.since_isolated += 1
        self.alert_score *= 0.95
        self.t += 1

        terminated = n_comp > cfg["max_compromised_frac"] * self.n
        if terminated:
            reward += R["breach"]
            self.stats["breach"] = True
        truncated = self.t >= cfg["episode_len"]

        info.update(reward=reward, n_compromised=n_comp,
                    n_isolated=int((self.isolated > 0).sum()), t=self.t)
        if terminated or truncated:
            info["episode_stats"] = dict(self.stats)

        self.host, self.true_cls, self.flow_idx, self.origin = self._next_event()
        return self._obs(), float(reward), terminated, truncated, info

    def _compromise(self, h: int):
        if not self.compromised[h]:
            self.compromised[h] = 1
            self.stats["compromises"] += 1

    def _lateral_movement(self):
        for h in np.flatnonzero((self.compromised == 1) & (self.isolated == 0)):
            if self._rng.random() < self.cfg["lateral_spread"]:
                targets = np.flatnonzero((self.compromised == 0) & (self.isolated == 0))
                if len(targets):
                    self._compromise(int(self._rng.choice(targets)))


def make_env(**kw):
    return CyberDefenseEnv(**kw)


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = CyberDefenseEnv(seed=0)
    check_env(env)
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        done = term or trunc
    print("env check passed. random-policy return:", round(total, 1))
    print(info["episode_stats"])
