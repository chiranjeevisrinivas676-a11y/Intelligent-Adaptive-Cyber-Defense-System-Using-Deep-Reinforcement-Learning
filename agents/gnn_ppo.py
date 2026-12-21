"""Phase 3: Graph Neural Network defender trained with PPO (written from
scratch in PyTorch, no extra libraries).

Why a GNN?
  The network IS a graph. A GNN passes messages along network links, so a
  host's decision can use what its neighbours look like ("my neighbour is
  beaconing to a botnet, and I am next on the path to the database"). The
  same weights are shared by every host, which means:
    * it learns faster (one rule, applied everywhere), and
    * it works on a network of a DIFFERENT SIZE without retraining
      (zero-shot transfer), which a normal MLP cannot do at all, because
      its input size is fixed.

Architecture
  node features (24) -> Linear 64 -> 3 x GCN layer (with residuals)
    -> per-host head: 4 logits (Monitor / Block / Isolate / Escalate)
    -> graph readout (mean + max) -> "do nothing" logit and state value

    python agents/gnn_ppo.py --steps 300000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR, SEED  # noqa: E402
from env.kill_chain_env import N_NODE_FEATS, DefenderEnv  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", "2")))


def norm_adj(adj: np.ndarray) -> torch.Tensor:
    A = adj + np.eye(len(adj), dtype=np.float32)
    d = 1 / np.sqrt(A.sum(1))
    return torch.tensor(A * d[:, None] * d[None, :], dtype=torch.float32)


class GCNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, H, A):              # H: (B, N, d), A: (N, N)
        return torch.relu(self.lin(A @ H)) + H


class GNNActorCritic(nn.Module):
    def __init__(self, n_feats=N_NODE_FEATS, hidden=64, layers=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_feats, hidden), nn.ReLU())
        self.gcn = nn.ModuleList([GCNLayer(hidden) for _ in range(layers)])
        self.node_head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(),
                                       nn.Linear(hidden, 4))
        self.noop_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                       nn.Linear(hidden, 1))
        self.value_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                        nn.Linear(hidden, 1))

    def forward(self, X, A):
        H = self.inp(X)
        for layer in self.gcn:
            H = layer(H, A)
        g = torch.cat([H.mean(1), H.max(1).values], -1)                 # (B, 2d)
        node_in = torch.cat([H, g[:, None].expand(-1, H.shape[1], -1)], -1)
        logits = torch.cat([self.node_head(node_in).flatten(1),         # (B, N*4)
                            self.noop_head(g)], -1)                     # + no-op
        return logits, self.value_head(g).squeeze(-1)


class GNNDefender:
    """Inference wrapper with the same .act(obs) interface as the baselines.
    Works on any topology: pass that topology's adjacency matrix."""
    name = "GNN-PPO"

    def __init__(self, path=MODELS_DIR / "gnn_defender.pt", adj=None, deterministic=True):
        self.net = GNNActorCritic()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()
        self.A = norm_adj(adj) if adj is not None else None
        self.deterministic = deterministic

    def set_topology(self, adj):
        self.A = norm_adj(adj)
        return self

    @torch.no_grad()
    def act(self, X):
        logits, _ = self.net(torch.as_tensor(X)[None], self.A)
        if self.deterministic:
            return int(logits.argmax())
        return int(torch.distributions.Categorical(logits=logits).sample())

    @torch.no_grad()
    def action_probs(self, X):
        logits, v = self.net(torch.as_tensor(X)[None], self.A)
        return torch.softmax(logits, -1)[0].numpy(), float(v)


def train(steps=300_000, n_envs=8, n_steps=256, epochs=6, minibatch=512,
          lr=3e-4, gamma=0.97, lam=0.95, clip=0.2, ent=0.01, seed=SEED,
          attacker_factory=None, init_from=None, out_name="gnn_defender",
          topology="small"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    envs = [DefenderEnv(topology, seed=seed + i,
                        attacker=attacker_factory(seed + i) if attacker_factory else None)
            for i in range(n_envs)]
    A = norm_adj(envs[0].adj)
    net = GNNActorCritic()
    if init_from:
        net.load_state_dict(torch.load(init_from, map_location="cpu"))
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    ep_seed = seed * 1000
    obs = []
    for e in envs:
        o, _ = e.reset(seed=ep_seed)
        ep_seed += 1
        obs.append(o)
    obs = np.stack(obs)
    ep_ret, returns, t0 = np.zeros(n_envs), [], time.time()
    n_updates = steps // (n_envs * n_steps)

    for update in range(n_updates):
        buf_o, buf_a, buf_lp, buf_v, buf_r, buf_d = [], [], [], [], [], []
        for _ in range(n_steps):
            with torch.no_grad():
                logits, v = net(torch.as_tensor(obs), A)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                lp = dist.log_prob(a)
            nxt, rew, done = [], np.zeros(n_envs), np.zeros(n_envs)
            for i, e in enumerate(envs):
                o, r, te, tr, _ = e.step(int(a[i]))
                ep_ret[i] += r
                rew[i] = r
                if te or tr:
                    returns.append(ep_ret[i])
                    ep_ret[i] = 0
                    o, _ = e.reset(seed=ep_seed)
                    ep_seed += 1
                done[i] = te or tr
                nxt.append(o)
            buf_o.append(obs); buf_a.append(a); buf_lp.append(lp); buf_v.append(v)
            buf_r.append(rew); buf_d.append(done)
            obs = np.stack(nxt)
        with torch.no_grad():
            _, last_v = net(torch.as_tensor(obs), A)
        # GAE
        V = torch.stack(buf_v + [last_v]).numpy()
        Rw, D = np.array(buf_r), np.array(buf_d)
        adv = np.zeros_like(Rw)
        g = 0
        for t in reversed(range(n_steps)):
            delta = Rw[t] + gamma * V[t + 1] * (1 - D[t]) - V[t]
            g = delta + gamma * lam * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V[:-1]
        O = torch.as_tensor(np.array(buf_o)).flatten(0, 1)
        Aa = torch.stack(buf_a).flatten()
        LP = torch.stack(buf_lp).flatten()
        ADV = torch.as_tensor(adv, dtype=torch.float32).flatten()
        RET = torch.as_tensor(ret, dtype=torch.float32).flatten()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(epochs):
            perm = torch.as_tensor(rng.permutation(len(O)))
            for s in range(0, len(O), minibatch):
                mb = perm[s:s + minibatch]
                logits, v = net(O[mb], A)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(Aa[mb]) - LP[mb])
                pg = -torch.min(ratio * ADV[mb],
                                torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[mb]).mean()
                vl = ((v - RET[mb]) ** 2).mean()
                loss = pg + 0.5 * vl - ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if (update + 1) % 20 == 0 or update == n_updates - 1:
            print(f"  update {update + 1}/{n_updates}  episodes {len(returns)}  "
                  f"mean return (last 50) {np.mean(returns[-50:]):8.1f}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    torch.save(net.state_dict(), MODELS_DIR / f"{out_name}.pt")
    ret_path = RESULTS_DIR / f"{out_name}_returns.npy"
    if init_from and Path(init_from).stem == out_name and ret_path.exists():
        returns = list(np.load(ret_path)) + returns          # resumed run
    np.save(ret_path, np.array(returns))
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--resume", action="store_true",
                    help="continue training models/gnn_defender.pt")
    args = ap.parse_args()
    train(args.steps, init_from=MODELS_DIR / "gnn_defender.pt" if args.resume else None,
          seed=SEED + (7 if args.resume else 0))
