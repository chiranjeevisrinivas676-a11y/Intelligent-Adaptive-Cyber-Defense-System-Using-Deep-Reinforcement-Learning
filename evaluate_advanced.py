"""Evaluate the advanced phases on unseen scenarios and make report charts.

    python evaluate_advanced.py            # phases 2, 3 and 4
    python evaluate_advanced.py --phase 3  # one phase only

Outputs go to results/advanced/.
"""
import argparse
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASSES, MODELS_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "advanced"
SEEDS = range(20_000, 20_100)            # never used in training
BLUE, NAVY, PURPLE, GREY = "#2a78d6", "#1d4f91", "#5b3fa6", "#9aa5b1"


def table(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


# ================================================================ Phase 2
def phase2():
    from stable_baselines3 import PPO
    from agents.baselines import RuleBasedPolicy
    from env.aware_env import AwareDefenseEnv, make_zero_day_test_env

    class SB3(object):
        def __init__(self, path, name, n_obs):
            self.m, self.name, self.n_obs = PPO.load(path, device="cpu"), name, n_obs

        def act(self, o):
            return int(self.m.predict(o[:self.n_obs], deterministic=True)[0])

    class Rule(RuleBasedPolicy):
        name = "Rule-based"

        def act(self, o):
            return super().act(o[:16])

    pols = [Rule(), SB3(MODELS_DIR / "ppo_agent", "PPO (original, no anomaly info)", 16),
            SB3(MODELS_DIR / "ppo_aware_noaug", "Aware PPO (no zero-day training)", 19),
            SB3(MODELS_DIR / "ppo_aware", "Aware PPO + zero-day training", 19)]
    ddos = CLASSES.index("DDoS")
    rows = []
    for scen, make in [("Known attacks", lambda s: AwareDefenseEnv(seed=s)),
                       ("Zero-day (DDoS never seen by detector)", make_zero_day_test_env)]:
        for p in pols:
            R, br, stop, dd_stop, fp, esc = [], [], [], [], [], []
            for s in SEEDS:
                env = make(s)
                o, _ = env.reset(seed=s)
                tot, done, dd = 0.0, False, Counter()
                while not done:
                    o, r, te, tr, info = env.step(p.act(o))
                    tot += r
                    done = te or tr
                    if info["true"] == "DDoS":
                        dd["n"] += 1
                        dd["stopped"] += any(w in info["action"] for w in ("Block", "Isolate"))
                st = info["episode_stats"]
                R.append(tot)
                br.append(st["breach"])
                stop.append(st["attacks_stopped"] / max(st["attacks"], 1))
                dd_stop.append(dd["stopped"] / max(dd["n"], 1))
                fp.append(st["false_positives"] / max(st["benign"], 1))
                esc.append(st.get("escalations", 0))
            rows.append({"Scenario": scen, "Defender": p.name, "Mean return": np.mean(R),
                         "Breach rate": np.mean(br), "Attacks stopped": np.mean(stop),
                         "DDoS stopped": np.mean(dd_stop), "False-positive rate": np.mean(fp),
                         "Analyst escalations": np.mean(esc)})
            print(f"  {scen[:10]} | {p.name}", flush=True)
    df = pd.DataFrame(rows)
    table(df, "phase2_zero_day")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric in zip(axes, ["Mean return", "DDoS stopped"]):
        piv = df.pivot(index="Defender", columns="Scenario", values=metric).loc[[p.name for p in pols]]
        piv.plot.bar(ax=ax, color=[BLUE, PURPLE], rot=15)
        ax.set_title(metric)
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=8)
        ax.set_xlabel("")
    fig.suptitle("Phase 2 - handling a zero-day attack")
    fig.tight_layout()
    fig.savefig(OUT / "phase2_zero_day.png", dpi=130)


# ================================================================ Phase 3/4 helpers
def run_killchain(defender, topology="small", attacker=None, seeds=SEEDS, adj_setter=None):
    from env.kill_chain_env import DefenderEnv
    rows = []
    for s in seeds:
        att = attacker(s) if attacker else None
        env = DefenderEnv(topology, seed=s, attacker=att)
        if adj_setter:
            adj_setter(defender, env.adj)
        X, _ = env.reset(seed=s)
        tot, done, steps = 0.0, False, 0
        while not done:
            X, r, te, tr, info = env.step(defender.act(X))
            tot += r
            steps += 1
            done = te or tr
        st = info["episode_stats"]
        rows.append(dict(ret=tot, steps=steps, **st))
    return pd.DataFrame(rows)


def summarise(df):
    return {"Mean return": df.ret.mean(), "Breach rate": df.breach.mean(),
            "Damage caused": df.damage.mean(),
            "Survived steps": df.steps.mean(),
            "Hosts compromised": df.compromises.mean(),
            "Crown jewels compromised": df.crown_compromised.mean(),
            "Compromised hosts cleaned": df.cleaned.mean(),
            "False isolations": df.false_isolations.mean(),
            "Normal flows blocked": df.blocked_benign.mean(),
            "Analyst escalations": df.escalations.mean()}


def gnn_setter(d, adj):
    d.set_topology(adj)


# ================================================================ Phase 3
def phase3():
    from agents.gnn_ppo import GNNDefender
    from agents.train_killchain_mlp import MLPDefender
    from env.kill_chain_env import NoDefense, RuleBasedDefender

    rows = []
    for topo, label in [("small", "15-host network (training size)"),
                        ("large", "25-host network (never seen)")]:
        defs = [NoDefense(), RuleBasedDefender()]
        if topo == "small" and (MODELS_DIR / "mlp_killchain.zip").exists():
            defs.append(MLPDefender())
        defs.append(GNNDefender(MODELS_DIR / "gnn_defender.pt"))
        for d in defs:
            df = run_killchain(d, topo, adj_setter=gnn_setter if d.name == "GNN-PPO" else None)
            rows.append({"Network": label, "Defender": d.name, **summarise(df)})
            print(f"  {topo} | {d.name}", flush=True)
        if topo == "large":
            rows.append({"Network": label, "Defender": "MLP-PPO",
                         **{k: np.nan for k in summarise(df)}})
    df = pd.DataFrame(rows)
    table(df, "phase3_killchain")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric in zip(axes, ["Damage caused", "Breach rate"]):
        piv = df.pivot(index="Defender", columns="Network", values=metric)
        piv = piv.loc[[n for n in ["No defence", "Rule-based playbook", "MLP-PPO", "GNN-PPO"]
                       if n in piv.index]]
        piv.plot.bar(ax=ax, color=[BLUE, PURPLE], rot=0)
        ax.set_title(metric + ("  (MLP cannot run on the 25-host network)" if metric == "Breach rate" else ""),
                     fontsize=10)
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=8)
        ax.set_xlabel("")
    fig.suptitle("Phase 3 - kill-chain defence and zero-shot transfer")
    fig.tight_layout()
    fig.savefig(OUT / "phase3_killchain.png", dpi=130)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, f, c in [("GNN-PPO", "gnn_defender_returns.npy", NAVY),
                       ("MLP-PPO", "mlp_killchain_returns.npy", GREY)]:
        p = RESULTS_DIR / f
        if p.exists():
            r = np.load(p)
            ax.plot(pd.Series(r).rolling(100, min_periods=1).mean(), label=name, color=c)
    rb = df[(df.Defender == "Rule-based playbook") & df.Network.str.startswith("15")]["Mean return"]
    ax.axhline(rb.iloc[0], ls="--", color=PURPLE, label="Rule-based playbook")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return (100-episode avg)")
    ax.set_title("Phase 3 learning curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "phase3_learning_curves.png", dpi=130)


# ================================================================ Phase 4
def phase4():
    from agents.adversarial import RLAttacker
    from agents.gnn_ppo import GNNDefender
    from env.kill_chain_env import RuleBasedDefender, ScriptedAttacker

    defenders = [("Rule-based playbook", RuleBasedDefender()),
                 ("GNN D0 (trained vs playbook)", GNNDefender(MODELS_DIR / "gnn_defender.pt")),
                 ("GNN D1 (adversarially trained)",
                  GNNDefender(MODELS_DIR / "gnn_defender_robust.pt"))]
    attackers = [("Scripted kill chain", lambda s: ScriptedAttacker(s)),
                 ("RL attacker A1 (vs D0)", lambda s: RLAttacker(MODELS_DIR / "attacker_a1")),
                 ("RL attacker A2 (vs D1)", lambda s: RLAttacker(MODELS_DIR / "attacker_a2"))]
    rows = []
    for dn, d in defenders:
        for an, a in attackers:
            df = run_killchain(d, "small", attacker=a,
                               adj_setter=gnn_setter if dn.startswith("GNN") else None)
            rows.append({"Defender": dn, "Attacker": an, **summarise(df)})
            print(f"  {dn} vs {an}", flush=True)
    df = pd.DataFrame(rows)
    table(df, "phase4_robustness")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, metric, cmap in zip(axes, ["Damage caused", "Crown jewels compromised"],
                                ["Reds", "Oranges"]):
        piv = df.pivot(index="Defender", columns="Attacker", values=metric)
        piv = piv.loc[[d for d, _ in defenders], [a for a, _ in attackers]]
        ax.imshow(piv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=12, fontsize=8)
        ax.set_yticks(range(len(piv.index)), piv.index, fontsize=8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.0f}" if metric == "Damage caused" else f"{v:.2f}",
                        ha="center", va="center", fontsize=9)
        ax.set_title(metric + " (lower is better)")
    fig.suptitle("Phase 4 - robustness against adaptive attackers")
    fig.tight_layout()
    fig.savefig(OUT / "phase4_robustness.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[2, 3, 4])
    a = ap.parse_args()
    for ph, fn in [(2, phase2), (3, phase3), (4, phase4)]:
        if a.phase in (None, ph):
            print(f"\n=== Phase {ph} ===", flush=True)
            fn()
    sys.exit(0)
