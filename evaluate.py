"""Evaluate every defender on the same unseen episodes and produce the
comparison table and plots for the report.

Outputs (results/):
  comparison.csv           mean metrics per defender
  comparison_returns.png   bar chart of mean episode return
  learning_curves.png      training curves of the RL agents
  action_distribution.png  which actions each agent chooses per true class
"""
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ACTIONS, CLASSES, MODELS_DIR, RESULTS_DIR
from agents.baselines import AllowAllPolicy, RandomPolicy, RuleBasedPolicy
from agents.q_learning import QLearningAgent
from env.network_env import CyberDefenseEnv

EVAL_SEEDS = range(10_000, 10_100)      # never used during training


def load_policies():
    pols = [AllowAllPolicy(), RandomPolicy(), RuleBasedPolicy()]
    if (MODELS_DIR / "q_table.pkl").exists():
        pols.append(QLearningAgent.load(MODELS_DIR / "q_table.pkl"))
    try:
        from agents.train_deep_rl import SB3Policy
        for algo in ("dqn", "ppo"):
            if (MODELS_DIR / f"{algo}_agent.zip").exists():
                pols.append(SB3Policy(algo))
    except ImportError:
        print("stable-baselines3 not installed - skipping DQN/PPO")
    return pols


def run(policy, seeds=EVAL_SEEDS):
    rows, actions = [], defaultdict(Counter)
    for s in seeds:
        env = CyberDefenseEnv(seed=s)
        obs, _ = env.reset(seed=s)
        total, done, steps = 0.0, False, 0
        while not done:
            a = policy.act(obs)
            obs, r, term, trunc, info = env.step(a)
            actions[info["true"]][ACTIONS[a]] += 1
            total, steps, done = total + r, steps + 1, term or trunc
        st = info["episode_stats"]
        rows.append(dict(
            return_=total, steps=steps, breach=st["breach"],
            attack_stop_rate=st["attacks_stopped"] / max(st["attacks"], 1),
            false_positive_rate=st["false_positives"] / max(st["benign"], 1),
            compromises=st["compromises"], hosts_cleaned=st["cleaned"],
            isolations=st["isolations"]))
    return pd.DataFrame(rows), actions


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    policies = load_policies()
    summary, all_actions = [], {}
    for pol in policies:
        df, acts = run(pol)
        all_actions[pol.name] = acts
        summary.append(dict(
            Defender=pol.name,
            **{"Mean return": df.return_.mean(),
               "Std return": df.return_.std(),
               "Breach rate": df.breach.mean(),
               "Attacks stopped": df.attack_stop_rate.mean(),
               "False-positive rate": df.false_positive_rate.mean(),
               "Hosts compromised": df.compromises.mean(),
               "Hosts cleaned": df.hosts_cleaned.mean(),
               "Isolations": df.isolations.mean(),
               "Episode length": df.steps.mean()}))
        print(f"  evaluated {pol.name}")
    table = pd.DataFrame(summary)
    table.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))

    # ---- bar chart
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#9aa5b1"] * 3 + ["#2a78d6", "#1d4f91", "#5b3fa6"]
    ax.bar(table.Defender, table["Mean return"], yerr=table["Std return"],
           color=colors[:len(table)], capsize=4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean episode return (100 unseen episodes)")
    ax.set_title("Defender comparison")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_returns.png", dpi=130)

    # ---- learning curves
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, f, c in [("Q-Learning", "q_learning_returns.npy", "#2a78d6"),
                       ("DQN", "dqn_returns.npy", "#1d4f91"),
                       ("PPO", "ppo_returns.npy", "#5b3fa6")]:
        p = RESULTS_DIR / f
        if p.exists():
            r = np.load(p)
            smooth = pd.Series(r).rolling(50, min_periods=1).mean()
            ax.plot(smooth, label=name, color=c)
    rb = table.loc[table.Defender == "Rule-based", "Mean return"]
    if len(rb):
        ax.axhline(rb.iloc[0], ls="--", color="#9aa5b1", label="Rule-based (eval)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return (50-episode moving avg)")
    ax.set_title("Learning curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "learning_curves.png", dpi=130)

    # ---- action distribution per true class, for the RL agents
    rl = [n for n in all_actions if n not in ("Allow-all", "Random")]
    fig, axes = plt.subplots(1, len(rl), figsize=(4.2 * len(rl), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, rl):
        m = np.array([[all_actions[name][c][a] for a in ACTIONS] for c in CLASSES], float)
        m = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(4), ACTIONS, rotation=30)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        for i in range(len(CLASSES)):
            for j in range(4):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if m[i, j] > 0.55 else "black")
        ax.set_title(name)
    fig.suptitle("Action chosen for each TRUE traffic class")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "action_distribution.png", dpi=130)
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    sys.exit(main())
