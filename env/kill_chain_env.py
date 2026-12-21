"""Phase 3 & 4: enterprise network with a MITRE ATT&CK-style kill chain.

The network
-----------
Hosts belong to zones, like a real company network:
  DMZ          internet-facing web / mail servers  (criticality 0.5)
  Workstation  employee PCs, reachable by phishing  (0.3)
  Server       application / file servers           (0.7)
  Crown jewel  database and domain controller       (1.0)
Edges are allowed network paths. An attacker can only move along them.

The attacker (kill chain, MITRE ATT&CK tactics)
-----------------------------------------------
  Reconnaissance     SCAN a reachable host              -> PortScan flow
  Initial access /   EXPLOIT_LOUD a reachable host      -> WebAttack (DMZ) /
  Lateral movement                                         BruteForce flow
                     EXPLOIT_QUIET (phishing / stealthy) -> Infiltration flow
  Command & control  every compromised host beacons     -> Botnet flows
  Impact             IMPACT on a compromised server or  -> exfiltration /
                     crown jewel                           ransomware
"Reachable" means internet-facing (DMZ, or workstations for phishing) or
adjacent to a host the attacker already controls. The attacker can be the
scripted kill-chain playbook below, or a trained RL agent (Phase 4).

The defender (one action per step)
----------------------------------
For any host: MONITOR (EDR: halves attack success, 10 steps), BLOCK (drop its
inbound attacks for 5 steps, but also its normal traffic), ISOLATE (offline 8
steps, removes any compromise) or ESCALATE (a human analyst checks it and
reports the truth, limited budget), or do nothing.

What the defender sees (per host, the GNN's node features)
---------------------------------------------------------
Detector output for this step's flows at the host (class probabilities,
anomaly score, uncertainty), decayed alert memory, zone, criticality, own
action timers and analyst findings. It NEVER sees the true compromise state.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, DATA_DIR  # noqa: E402

C = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
ZONES = ["DMZ", "Workstation", "Server", "Crown"]
CRIT = {"DMZ": 0.5, "Workstation": 0.3, "Server": 0.7, "Crown": 1.0}

# defender actions per host
D_MONITOR, D_BLOCK, D_ISOLATE, D_ESCALATE = range(4)
D_ACTIONS = ["Monitor", "Block", "Isolate", "Escalate"]
# attacker techniques per host
A_SCAN, A_LOUD, A_QUIET, A_IMPACT = range(4)
A_ACTIONS = ["Scan", "Exploit (loud)", "Exploit (quiet)", "Impact"]

N_NODE_FEATS = 24
N_ATT_FEATS = 10

CFG = dict(episode_len=150, benign_per_step=6, c2_rate=0.4, ddos_noise=0.05,
           monitor_steps=10, block_steps=5, isolate_steps=8, analyst_steps=15,
           analyst_budget=10, persist_steps=8, breach_impact_steps=8,
           max_compromised_frac=0.5)

REWARD = dict(monitor=-0.2, blocked_benign=-0.3, isolated_per_step=-0.5,
              escalate=-0.5, clean=6.0, isolate_healthy=-2.0,
              compromised_per_step=-1.0, crown_compromised=-10.0,
              impact_per_step=-3.0, ddos_unblocked=-1.0, breach=-50.0)


# ------------------------------------------------------------------ topology
def make_topology(size="small"):
    """Returns (names, zones, edges). 'small' = 15 hosts (training),
    'large' = 25 hosts (used to test zero-shot transfer of the GNN)."""
    if size == "small":
        dmz, ws, srv, crown = ["web1", "web2", "mail"], [f"ws{i}" for i in range(1, 9)], \
            ["app", "file"], ["db", "dc"]
    else:
        dmz, ws, srv, crown = ["web1", "web2", "web3", "mail"], \
            [f"ws{i}" for i in range(1, 15)], ["app1", "app2", "file", "backup"], \
            ["db", "dc", "dc2"]
    names = dmz + ws + srv + crown
    zones = ["DMZ"] * len(dmz) + ["Workstation"] * len(ws) + \
        ["Server"] * len(srv) + ["Crown"] * len(crown)
    idx = {n: i for i, n in enumerate(names)}
    E = set()

    def link(a, b):
        E.add((min(idx[a], idx[b]), max(idx[a], idx[b])))

    apps = [s for s in srv if s.startswith("app")]
    for d in dmz:
        for a in apps:
            link(d, a)
    for i, w in enumerate(ws):                      # small office segments
        link(w, ws[(i + 1) % len(ws)])
        link(w, "file")
        if i % 2 == 0:
            link(w, apps[i // 2 % len(apps)])
    for a in apps:
        link(a, "db")
    for s in srv:
        for c in crown:
            if c.startswith("dc"):
                link(s, c)
    if "backup" in idx:
        link("backup", "db")
        link("backup", "file")
    link(ws[0], "dc")                               # one IT admin PC reaches the DC
    if "dc2" in idx:
        link("dc", "dc2")
    return names, zones, sorted(E)


# ------------------------------------------------------------------ attacker
class ScriptedAttacker:
    """Kill-chain playbook: recon -> initial access -> lateral movement along
    the shortest path to a crown jewel -> impact."""
    name = "Scripted kill chain"

    def __init__(self, seed=None, activity=0.5):
        self.rng = np.random.default_rng(seed)
        self.activity = activity

    def act(self, sim):
        r, n = self.rng, sim.n
        if r.random() > self.activity:
            return sim.att_wait
        comp = np.flatnonzero(sim.compromised > 0)
        crown_comp = [h for h in comp if sim.zones[h] == "Crown" and not sim.isolated[h]
                      and sim.compromised[h] == 2]
        if crown_comp:
            return int(r.choice(crown_comp)) * 4 + A_IMPACT
        targets = sim.reachable_targets()
        if not len(targets):
            return sim.att_wait
        # prefer targets closest to a crown jewel
        d = sim.dist_to_crown[targets]
        best = targets[d == d.min()]
        h = int(r.choice(best)) if r.random() < 0.7 else int(r.choice(targets))
        if not sim.scanned[h] and r.random() < 0.5:
            return h * 4 + A_SCAN
        if sim.zones[h] == "Workstation" and not len(comp):
            return h * 4 + A_QUIET                     # phishing
        return h * 4 + (A_LOUD if r.random() < 0.5 else A_QUIET)


# ------------------------------------------------------------------ simulator
class NetworkSimulator:
    """Shared simulation core. DefenderEnv / AttackerEnv expose it to RL."""

    def __init__(self, topology="small", pool_path=DATA_DIR / "test_pool.npz",
                 zero_day_pools=(), zero_day_prob=0.0, seed=None, **cfg):
        self.cfg = {**CFG, **cfg}
        self.names, self.zones, self.edges = make_topology(topology)
        self.n = len(self.names)
        self.att_wait = self.n * 4
        self.def_noop = self.n * 4
        self.adj = np.zeros((self.n, self.n), dtype=np.float32)
        for a, b in self.edges:
            self.adj[a, b] = self.adj[b, a] = 1
        self.zone_idx = np.array([ZONES.index(z) for z in self.zones])
        self.crit = np.array([CRIT[z] for z in self.zones], dtype=np.float32)
        self.exposed = np.isin(self.zone_idx, [0, 1])           # DMZ + phishing
        self.dist_to_crown = self._bfs_dist(np.flatnonzero(self.zone_idx == 3))
        self.rng = np.random.default_rng(seed)
        self.pools = [self._load(pool_path)] + [self._load(p) for p in zero_day_pools]
        self.zero_day_prob = zero_day_prob

    @staticmethod
    def _load(path):
        d = np.load(path)
        pool = dict(y=d["y"], proba=d["proba"], anomaly=d["anomaly"],
                    uncertainty=d["uncertainty"])
        pool["by_class"] = {k: np.flatnonzero(d["y"] == k) for k in range(N_CLASSES)}
        return pool

    def _bfs_dist(self, sources):
        dist = np.full(self.n, 99)
        q = deque(sources)
        dist[sources] = 0
        while q:
            u = q.popleft()
            for v in np.flatnonzero(self.adj[u]):
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    # ---------------------------------------------------------------- state
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        use_zd = len(self.pools) > 1 and self.rng.random() < self.zero_day_prob
        self.pool = self.pools[1 + self.rng.integers(len(self.pools) - 1)] if use_zd \
            else self.pools[0]
        n = self.n
        self.t = 0
        self.compromised = np.zeros(n, int)       # 0 clean, 1 foothold, 2 persistent
        self.comp_age = np.zeros(n, int)
        self.scanned = np.zeros(n, bool)
        self.impact_steps = 0
        self.isolated = np.zeros(n, int)
        self.blocked = np.zeros(n, int)
        self.monitored = np.zeros(n, int)
        self.analyst = np.zeros(n, int)           # steps left on analyst finding
        self.analyst_says = np.zeros(n, int)      # +1 compromised, -1 clean
        self.budget = self.cfg["analyst_budget"]
        self.alert_mem = np.zeros(n)
        self.anom_mem = np.zeros(n)
        self.flows = []                           # (host, true_cls, pool_idx)
        self.stats = dict(compromises=0, crown_compromised=0, cleaned=0,
                          isolations=0, false_isolations=0, escalations=0,
                          attacks=0, attacks_blocked=0, breach=False,
                          blocked_benign=0, impact_steps=0, damage=0.0)
        self.log = []
        self._generate_traffic(None)

    def reachable_targets(self):
        comp = self.compromised > 0
        frontier = (self.adj[comp].sum(0) > 0) if comp.any() else np.zeros(self.n, bool)
        ok = (self.exposed | frontier) & ~comp & (self.isolated == 0)
        return np.flatnonzero(ok)

    def _flow(self, host, cls):
        idx = int(self.rng.choice(self.pool["by_class"][cls]))
        self.flows.append((host, cls, idx))

    # ---------------------------------------------------------------- dynamics
    def _apply_defender(self, a):
        R, cfg = REWARD, self.cfg
        r, desc = 0.0, "No action"
        if a == self.def_noop:
            return r, desc
        h, k = divmod(int(a), 4)
        desc = f"{D_ACTIONS[k]} {self.names[h]}"
        if k == D_MONITOR:
            self.monitored[h] = cfg["monitor_steps"]
            r += R["monitor"]
        elif k == D_BLOCK:
            self.blocked[h] = cfg["block_steps"]
        elif k == D_ISOLATE:
            if not self.isolated[h]:
                self.stats["isolations"] += 1
                if self.compromised[h]:
                    r += R["clean"]
                    self.stats["cleaned"] += 1
                else:
                    r += R["isolate_healthy"]
                    self.stats["false_isolations"] += 1
            self.compromised[h] = 0
            self.comp_age[h] = 0
            self.isolated[h] = cfg["isolate_steps"]
            self.alert_mem[h] = self.anom_mem[h] = 0
            self.analyst[h] = 0
        elif k == D_ESCALATE:
            r += R["escalate"]
            if self.budget > 0:
                self.budget -= 1
                self.stats["escalations"] += 1
                self.analyst[h] = cfg["analyst_steps"]
                self.analyst_says[h] = 1 if self.compromised[h] else -1
                desc += " (analyst: " + ("COMPROMISED" if self.compromised[h] else "clean") + ")"
            else:
                desc += " (no analyst budget left)"
        return r, desc

    def _apply_attacker(self, a):
        """Returns a short description. Success probabilities depend on the
        technique, prior recon, and the defender's monitor/block state."""
        if a == self.att_wait:
            return "Attacker waits"
        h, k = divmod(int(a), 4)
        name = self.names[h]
        if k == A_IMPACT:
            # ransomware / exfiltration needs an ESTABLISHED foothold (persistent C2)
            if self.compromised[h] == 2 and not self.isolated[h] and self.zones[h] in ("Crown", "Server"):
                self.impact_steps += 1
                self.stats["impact_steps"] += 1
                self._flow(h, C["Infiltration"])          # exfiltration traffic
                return f"IMPACT on {name}"
            return f"Impact on {name} failed"
        if h not in set(self.reachable_targets()):
            return f"{A_ACTIONS[k]} {name}: unreachable"
        self.stats["attacks"] += 1
        if k == A_SCAN:
            self._flow(h, C["PortScan"])
            if not self.blocked[h]:
                self.scanned[h] = True
            return f"Scan {name}"
        loud = k == A_LOUD
        cls = C["WebAttack"] if (loud and self.zones[h] == "DMZ") else \
            C["BruteForce"] if loud else C["Infiltration"]
        self._flow(h, cls)
        p = (0.35 if loud else 0.2) + (0.25 if loud else 0.15) * self.scanned[h]
        if self.zones[h] == "Crown":
            p *= 0.5                                   # hardened servers
        if self.monitored[h]:
            p *= 0.5
        if self.blocked[h] and self.rng.random() < 0.9:
            self.stats["attacks_blocked"] += 1
            return f"{A_ACTIONS[k]} {name}: blocked"
        if self.rng.random() < p:
            self.compromised[h] = 1
            self.comp_age[h] = 0
            self.stats["compromises"] += 1
            if self.zones[h] == "Crown":
                self.stats["crown_compromised"] += 1
            return f"{A_ACTIONS[k]} {name}: SUCCESS"
        return f"{A_ACTIONS[k]} {name}: failed"

    def _generate_traffic(self, _):
        n, cfg = self.n, self.cfg
        online = np.flatnonzero(self.isolated == 0)
        for h in self.rng.choice(online, size=min(cfg["benign_per_step"], len(online))):
            self._flow(int(h), 0)
        for h in np.flatnonzero((self.compromised > 0) & (self.isolated == 0)):
            if self.rng.random() < cfg["c2_rate"]:
                self._flow(int(h), C["Botnet"])
        self.ddos_hit = None
        if self.rng.random() < cfg["ddos_noise"]:
            dmz = np.flatnonzero((self.zone_idx == 0) & (self.isolated == 0))
            if len(dmz):
                self.ddos_hit = int(self.rng.choice(dmz))
                self._flow(self.ddos_hit, C["DDoS"])

    def step(self, def_action, att_action):
        """One time step: defender acts on what it saw, then the attacker
        acts, then the network evolves and new traffic is observed."""
        R, cfg = REWARD, self.cfg
        self.flows = []
        r_def, d_desc = self._apply_defender(def_action)
        n_comp_before = int((self.compromised > 0).sum())
        a_desc = self._apply_attacker(att_action)
        self._generate_traffic(None)

        # blocked hosts drop their normal traffic too (availability cost)
        for h, cls, _ in self.flows:
            if self.blocked[h] and cls == 0:
                r_def += R["blocked_benign"]
                self.stats["blocked_benign"] += 1
        if self.ddos_hit is not None and not self.blocked[self.ddos_hit]:
            r_def += R["ddos_unblocked"]

        # damage
        live = (self.compromised > 0) & (self.isolated == 0)
        dmg = float((self.crit * np.where(self.compromised == 2, 1.0, 0.5))[live].sum())
        r_damage = R["compromised_per_step"] * dmg
        newly_crown = self.stats["crown_compromised"] - getattr(self, "_crown_seen", 0)
        self._crown_seen = self.stats["crown_compromised"]
        r_damage += R["crown_compromised"] * newly_crown
        if "IMPACT" in a_desc:
            r_damage += R["impact_per_step"]
        r_def += R["isolated_per_step"] * float(self.crit[self.isolated > 0].sum())

        # persistence, timers, memories
        self.comp_age[self.compromised > 0] += 1
        self.compromised[(self.compromised == 1) & (self.comp_age >= cfg["persist_steps"])] = 2
        for arr in (self.isolated, self.blocked, self.monitored, self.analyst):
            np.subtract(arr, 1, out=arr, where=arr > 0)
        self.analyst_says[self.analyst == 0] = 0
        self.alert_mem *= 0.9
        self.anom_mem *= 0.9
        for h, cls, i in self.flows:
            p = self.pool["proba"][i]
            self.alert_mem[h] += 1 - p[0]
            self.anom_mem[h] += self.pool["anomaly"][i]

        self.t += 1
        breach = (self.impact_steps >= cfg["breach_impact_steps"] or
                  (self.compromised > 0).sum() > cfg["max_compromised_frac"] * self.n)
        if breach:
            # an early breach is worse: the business stays down for the rest
            # of the episode
            r_damage += R["breach"] - 1.0 * (cfg["episode_len"] - self.t)
            self.stats["breach"] = True
        self.stats["damage"] += -r_damage
        terminated = bool(breach)
        truncated = self.t >= cfg["episode_len"]
        r_total = r_def + r_damage
        self.log.append(dict(t=self.t, defender=d_desc, attacker=a_desc,
                             reward=r_total, compromised=int((self.compromised > 0).sum()),
                             isolated=int((self.isolated > 0).sum()),
                             new_compromise=int((self.compromised > 0).sum()) > n_comp_before))
        # attacker's reward = the damage it causes (zero-sum on damage)
        return r_total, -r_damage, terminated, truncated

    # ---------------------------------------------------------------- views
    def defender_obs(self):
        n = self.n
        X = np.zeros((n, N_NODE_FEATS), dtype=np.float32)
        cnt = np.zeros(n)
        for h, cls, i in self.flows:
            X[h, :N_CLASSES] = np.maximum(X[h, :N_CLASSES], self.pool["proba"][i])
            X[h, 7] = max(X[h, 7], self.pool["anomaly"][i])
            X[h, 8] = max(X[h, 8], self.pool["uncertainty"][i])
            cnt[h] += 1
        X[:, 9] = np.minimum(cnt / 5, 1)
        X[:, 10] = np.minimum(self.alert_mem / 3, 1)
        X[:, 11] = np.minimum(self.anom_mem / 3, 1)
        X[np.arange(n), 12 + self.zone_idx] = 1
        X[:, 16] = self.crit
        X[:, 17] = self.isolated / self.cfg["isolate_steps"]
        X[:, 18] = self.blocked / self.cfg["block_steps"]
        X[:, 19] = self.monitored / self.cfg["monitor_steps"]
        X[:, 20] = self.analyst_says == 1
        X[:, 21] = self.analyst_says == -1
        X[:, 22] = self.t / self.cfg["episode_len"]
        X[:, 23] = self.budget / self.cfg["analyst_budget"]
        return X

    def attacker_obs(self):
        n = self.n
        X = np.zeros((n, N_ATT_FEATS), dtype=np.float32)
        X[:, 0] = self.compromised > 0
        X[:, 1] = self.scanned
        X[:, 2] = self.isolated > 0                 # visible: host went dark
        X[:, 3] = self.blocked > 0                  # visible: connections refused
        X[np.arange(n), 4 + self.zone_idx] = 1
        X[:, 8] = np.isin(np.arange(n), self.reachable_targets())
        X[:, 9] = np.minimum(self.dist_to_crown, 6) / 6
        return X


# ------------------------------------------------------------------ gym envs
class DefenderEnv(gym.Env):
    """Defender's view. obs: (n_hosts, 24) node-feature matrix.
    action: host * 4 + {Monitor, Block, Isolate, Escalate}, or n_hosts*4 = no-op."""

    def __init__(self, topology="small", attacker=None, seed=None, flatten=False, **kw):
        self.sim = NetworkSimulator(topology, seed=seed, **kw)
        self.attacker = attacker or ScriptedAttacker(seed)
        self.flatten = flatten
        n = self.sim.n
        shape = (n * N_NODE_FEATS,) if flatten else (n, N_NODE_FEATS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=shape, dtype=np.float32)
        self.action_space = spaces.Discrete(n * 4 + 1)
        self.adj = self.sim.adj

    def _obs(self):
        X = self.sim.defender_obs()
        return X.ravel() if self.flatten else X

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(seed)
        if hasattr(self.attacker, "rng") and seed is not None:
            self.attacker.rng = np.random.default_rng(seed + 1)
        return self._obs(), {}

    def step(self, action):
        att = self.attacker.act(self.sim)
        r, _, term, trunc = self.sim.step(int(action), int(att))
        info = {}
        if term or trunc:
            info["episode_stats"] = dict(self.sim.stats)
        return self._obs(), r, term, trunc, info


class AttackerEnv(gym.Env):
    """Attacker's view, for training an RL attacker against a FIXED defender.
    obs: flattened (n_hosts * 10). action: host * 4 + technique, or wait."""

    def __init__(self, defender, topology="small", seed=None, **kw):
        self.sim = NetworkSimulator(topology, seed=seed, **kw)
        self.defender = defender            # object with .act(def_obs) -> int
        n = self.sim.n
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n * N_ATT_FEATS + 1,),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(n * 4 + 1)

    def _obs(self):
        return np.append(self.sim.attacker_obs().ravel(),
                         self.sim.t / self.sim.cfg["episode_len"]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(seed)
        return self._obs(), {}

    def step(self, action):
        d = self.defender.act(self.sim.defender_obs())
        _, r_att, term, trunc = self.sim.step(int(d), int(action))
        info = {"episode_stats": dict(self.sim.stats)} if (term or trunc) else {}
        return self._obs(), r_att, term, trunc, info


class RuleBasedDefender:
    """Static SOC playbook on the same detector output: isolate the host with
    the strongest high-severity alert, otherwise block the strongest alert,
    otherwise monitor anomalous hosts, otherwise do nothing."""
    name = "Rule-based playbook"

    def act(self, X):
        n = X.shape[0]
        attack_p = 1 - X[:, 0]
        live = X[:, 9] > 0
        crit_attack = X[:, [C["DDoS"], C["Botnet"], C["Infiltration"]]].max(1)
        free = X[:, 17] == 0
        score = np.where(live & free, crit_attack, 0)
        if score.max() > 0.8:
            return int(score.argmax()) * 4 + D_ISOLATE
        score = np.where(live & (X[:, 18] == 0), attack_p, 0)
        if score.max() > 0.5:
            return int(score.argmax()) * 4 + D_BLOCK
        score = np.where(live & (X[:, 19] == 0), X[:, 7], 0)
        if score.max() > 0.5:
            return int(score.argmax()) * 4 + D_MONITOR
        return n * 4


class NoDefense:
    name = "No defence"

    def act(self, X):
        return X.shape[0] * 4


if __name__ == "__main__":
    for topo in ("small", "large"):
        env = DefenderEnv(topo, seed=0)
        print(topo, "hosts:", env.sim.n, "edges:", len(env.sim.edges),
              "dist-to-crown:", env.sim.dist_to_crown.tolist())
    for pol in (NoDefense(), RuleBasedDefender()):
        rets, br = [], []
        for s in range(30):
            env = DefenderEnv("small", seed=s)
            X, _ = env.reset(seed=s)
            tot, done = 0.0, False
            while not done:
                X, r, te, tr, info = env.step(pol.act(X))
                tot += r
                done = te or tr
            rets.append(tot)
            br.append(info["episode_stats"]["breach"])
        print(f"{pol.name:22s} return {np.mean(rets):8.1f}  breach {np.mean(br):.0%}")
