"""Dashboard pages for the advanced phases: an interactive kill-chain network
replay (Phases 3-4) and the advanced results (Phases 1-4)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RESULTS_DIR  # noqa: E402
from env.kill_chain_env import (D_ACTIONS, DefenderEnv, NoDefense,  # noqa: E402
                                RuleBasedDefender, ScriptedAttacker)

STATE_COLOR = {"Healthy": "#4caf50", "Compromised": "#f44336", "Persistent C2": "#b71c1c",
               "Isolated": "#ff9800", "Blocked": "#ffd54f", "Monitored": "#42a5f5"}
ZONE_X = {"DMZ": 1, "Workstation": 2, "Server": 3, "Crown": 4}
ADV = RESULTS_DIR / "advanced"


@st.cache_resource
def _defenders():
    out = {"Rule-based playbook": RuleBasedDefender(), "No defence": NoDefense()}
    try:
        from agents.gnn_ppo import GNNDefender
        if (MODELS_DIR / "gnn_defender_robust.pt").exists():
            out = {"GNN D1 (adversarially trained)":
                   GNNDefender(MODELS_DIR / "gnn_defender_robust.pt"), **out}
        if (MODELS_DIR / "gnn_defender.pt").exists():
            out = {"GNN-PPO (D0)": GNNDefender(MODELS_DIR / "gnn_defender.pt"), **out}
    except Exception as e:                                  # noqa: BLE001
        st.warning(f"GNN defender not loaded: {e}")
    return out


def _attackers():
    out = {"Scripted kill chain": lambda s: ScriptedAttacker(s)}
    try:
        from agents.adversarial import RLAttacker
        for name, f in [("RL attacker A1", "attacker_a1"), ("RL attacker A2", "attacker_a2")]:
            if (MODELS_DIR / f"{f}.zip").exists():
                out[name] = (lambda path: (lambda s: RLAttacker(path)))(MODELS_DIR / f)
    except Exception:                                       # noqa: BLE001
        pass
    return out


def _layout(sim):
    pos = {}
    for z in ZONE_X:
        idx = [i for i, zz in enumerate(sim.zones) if zz == z]
        ys = np.linspace(1, -1, len(idx)) if len(idx) > 1 else [0]
        for i, y in zip(idx, ys):
            pos[i] = (ZONE_X[z], y * (1.15 if z == "Workstation" else 0.6))
    return pos


def _state(snap, i):
    if snap["isolated"][i]:
        return "Isolated"
    if snap["compromised"][i] == 2:
        return "Persistent C2"
    if snap["compromised"][i] == 1:
        return "Compromised"
    if snap["blocked"][i]:
        return "Blocked"
    if snap["monitored"][i]:
        return "Monitored"
    return "Healthy"


def _graph(sim, snap, focus=None):
    pos = _layout(sim)
    fig = go.Figure()
    ex, ey = [], []
    for a, b in sim.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    for i in np.flatnonzero(sim.exposed):            # internet exposure
        ex += [0, pos[i][0], None]
        ey += [0, pos[i][1], None]
    fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="#555", width=1),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[0], y=[0], mode="markers+text", text=["Internet"],
                    textposition="bottom center", marker=dict(size=26, color="#9e9e9e",
                                                              symbol="diamond"),
                    showlegend=False, hoverinfo="skip")
    states = [_state(snap, i) for i in range(sim.n)]
    for s, col in STATE_COLOR.items():
        idx = [i for i in range(sim.n) if states[i] == s]
        if not idx:
            continue
        fig.add_scatter(
            x=[pos[i][0] for i in idx], y=[pos[i][1] for i in idx], mode="markers+text",
            text=[sim.names[i] for i in idx], textposition="top center", name=s,
            marker=dict(size=[16 + 18 * sim.crit[i] for i in idx], color=col,
                        line=dict(width=[4 if i == focus else 1 for i in idx], color="white")),
            hovertext=[f"{sim.names[i]} ({sim.zones[i]})<br>{s}<br>alert memory "
                       f"{snap['alert'][i]:.2f}" for i in idx], hoverinfo="text")
    for z, x in ZONE_X.items():
        fig.add_annotation(x=x, y=1.35, text=f"<b>{z}</b>", showarrow=False)
    fig.update_layout(template="plotly_dark", height=560, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(visible=False, range=[-0.5, 4.6]),
                      yaxis=dict(visible=False, range=[-1.35, 1.5]),
                      legend=dict(orientation="h", y=-0.02))
    return fig


def _run(defender, attacker_fn, topology, seed):
    env = DefenderEnv(topology, seed=seed, attacker=attacker_fn(seed))
    if hasattr(defender, "set_topology"):
        defender.set_topology(env.adj)
    X, _ = env.reset(seed=seed)
    snaps, probs = [], []
    done = False
    while not done:
        if hasattr(defender, "action_probs"):
            p, v = defender.action_probs(X)
            top = np.argsort(p)[::-1][:5]
            probs.append([(env.sim.names[a // 4] + " · " + D_ACTIONS[a % 4]
                           if a < env.sim.n * 4 else "Do nothing", float(p[a])) for a in top])
        else:
            probs.append(None)
        X, r, te, tr, info = env.step(defender.act(X))
        done = te or tr
        s = env.sim
        snaps.append(dict(compromised=s.compromised.copy(), isolated=s.isolated.copy(),
                          blocked=s.blocked.copy(), monitored=s.monitored.copy(),
                          alert=np.minimum(s.alert_mem / 3, 1)))
    return env.sim, snaps, probs, info["episode_stats"]


def killchain_page():
    st.write("A company network under a multi-stage attack (MITRE ATT&CK kill chain: "
             "recon → initial access → lateral movement → C2 → impact on the database / "
             "domain controller). Pick a defender and an attacker, run the scenario, then "
             "scrub through time.")
    defs, atts = _defenders(), _attackers()
    c = st.columns(4)
    dname = c[0].selectbox("Defender", list(defs))
    aname = c[1].selectbox("Attacker", list(atts))
    topo = c[2].selectbox("Network", ["small (15 hosts)", "large (25 hosts, unseen)"])
    seed = c[3].number_input("Scenario seed", 0, 99_999, 7)
    if dname.startswith("MLP") and topo.startswith("large"):
        st.error("The MLP agent only works on the 15-host network.")
        return
    if st.button("▶ Run attack scenario", type="primary"):
        st.session_state["kc"] = (_run(defs[dname], atts[aname], topo.split()[0], int(seed)),
                                  dname, aname)
    if "kc" not in st.session_state:
        st.info("Choose a scenario and press **Run attack scenario**.")
        return
    (sim, snaps, probs, stats), dname, aname = st.session_state["kc"]
    log = pd.DataFrame(sim.log)
    m = st.columns(6)
    m[0].metric("Outcome", "BREACHED" if stats["breach"] else "Defended")
    m[1].metric("Steps survived", len(log))
    m[2].metric("Hosts compromised", stats["compromises"])
    m[3].metric("Compromised hosts cleaned", stats["cleaned"])
    m[4].metric("False isolations", stats["false_isolations"])
    m[5].metric("Total reward", f"{log.reward.sum():.0f}")

    t = st.slider("Time step", 1, len(snaps), len(snaps))
    left, right = st.columns([3, 2])
    with left:
        row = log.iloc[t - 1]
        focus = None
        for i, n in enumerate(sim.names):
            if row.defender.endswith(" " + n) or f" {n} (" in row.defender:
                focus = i
        st.plotly_chart(_graph(sim, snaps[t - 1], focus), width="stretch", key=f"g{t}")
    with right:
        st.markdown(f"**Step {t}**")
        st.markdown(f"🔴 **Attacker:** {row.attacker}")
        st.markdown(f"🔵 **Defender:** {row.defender}")
        if probs[t - 1]:
            st.markdown("**What the GNN was considering** (top 5 actions):")
            st.dataframe(pd.DataFrame(probs[t - 1], columns=["action", "probability"])
                         .style.format({"probability": "{:.0%}"}), hide_index=True,
                         width="stretch")
        st.markdown("**Event log**")
        st.dataframe(log.iloc[max(0, t - 12):t][["t", "attacker", "defender", "reward"]]
                     .iloc[::-1].style.format({"reward": "{:+.1f}"}),
                     hide_index=True, width="stretch", height=300)


def _show(name, title, caption=None):
    p = ADV / name
    csv = p.with_suffix(".csv")
    st.subheader(title)
    if caption:
        st.caption(caption)
    if csv.exists():
        st.dataframe(pd.read_csv(csv).round(3), hide_index=True, width="stretch")
    if p.exists():
        st.image(str(p))


def advanced_results_page():
    st.subheader("Phase 1 - cross-dataset generalisation")
    p = RESULTS_DIR / "cross_dataset.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p).round(3), hide_index=True, width="stretch")
        st.image(str(RESULTS_DIR / "cross_dataset.png"))
    _show("phase2_zero_day.png", "Phase 2 - zero-day attack and the uncertainty-aware agent",
          "The detector used in the zero-day scenario was trained without any DDoS traffic.")
    _show("phase3_killchain.png", "Phase 3 - kill-chain defence with a Graph Neural Network",
          "The 25-host network was never seen in training: only the GNN can run on it.")
    if (ADV / "phase3_learning_curves.png").exists():
        st.image(str(ADV / "phase3_learning_curves.png"))
    _show("phase4_robustness.png", "Phase 4 - robustness against adaptive (RL) attackers")
