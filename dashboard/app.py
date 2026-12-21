"""Streamlit dashboard for the Intelligent Adaptive Cyber Defense System.

Run from the project folder:
    streamlit run dashboard/app.py
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (ACTIONS, CLASSES, FEATURES, MODELS_DIR, RESULTS_DIR,  # noqa: E402
                    SEVERITY, SEVERITY_NAME)
from agents.baselines import AllowAllPolicy, RandomPolicy, RuleBasedPolicy  # noqa: E402
from agents.q_learning import QLearningAgent  # noqa: E402
from env.network_env import CyberDefenseEnv  # noqa: E402

st.set_page_config(page_title="Adaptive Cyber Defense", page_icon="🛡️", layout="wide")

SEV_COLOR = {"None": "#4caf50", "Low": "#2196f3", "Medium": "#ff9800", "Critical": "#f44336"}
ACT_COLOR = {"Allow": "#9e9e9e", "Monitor": "#2196f3", "Block": "#ff9800", "Isolate": "#f44336"}


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_agents():
    agents = {}
    try:
        from agents.train_deep_rl import SB3Policy
        for algo in ("dqn", "ppo"):
            if (MODELS_DIR / f"{algo}_agent.zip").exists():
                p = SB3Policy(algo)
                agents[p.name] = p
    except ImportError:
        pass
    if (MODELS_DIR / "q_table.pkl").exists():
        agents["Q-Learning"] = QLearningAgent.load(MODELS_DIR / "q_table.pkl")
    for p in (RuleBasedPolicy(), RandomPolicy(), AllowAllPolicy()):
        agents[p.name] = p
    return agents


@st.cache_resource
def load_detector():
    path = MODELS_DIR / "detector.joblib"
    return joblib.load(path) if path.exists() else None


def host_ip(h):
    return f"10.0.0.{10 + h}"


def run_episode(agent, seed, steps, live_area=None, delay=0.0):
    env = CyberDefenseEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    log = []
    for t in range(steps):
        a = agent.act(obs)
        obs, r, term, trunc, info = env.step(a)
        sev = SEVERITY_NAME[SEVERITY[info["pred"]]]
        log.append(dict(step=t + 1, host=host_ip(info["host"]), true=info["true"],
                        predicted=info["pred"], confidence=info["confidence"],
                        severity=sev, action=info["action"], reward=r,
                        compromised=info["n_compromised"],
                        isolated=info["n_isolated"], origin=info["origin"]))
        if live_area is not None and (t % 5 == 4 or term or trunc):
            with live_area.container():
                render(pd.DataFrame(log), env, live=True)
            time.sleep(delay)
        if term or trunc:
            break
    return pd.DataFrame(log), env


# ------------------------------------------------------------------ render
def render(df, env, live=False):
    alerts = df[df.predicted != "BENIGN"]
    stopped = df[(df.true != "BENIGN") & df.action.isin(["Block", "Isolate"])]
    fps = df[(df.true == "BENIGN") & df.action.isin(["Block", "Isolate"])]

    c = st.columns(6)
    c[0].metric("Flows analysed", f"{len(df):,}")
    c[1].metric("Total alerts", f"{len(alerts):,}")
    c[2].metric("Critical alerts", f"{(alerts.severity == 'Critical').sum():,}")
    c[3].metric("Attacks stopped", f"{len(stopped):,}")
    c[4].metric("Hosts compromised now", int(df.compromised.iloc[-1]))
    c[5].metric("Cumulative reward", f"{df.reward.sum():,.0f}")

    left, right = st.columns([2, 1])
    with left:
        w = df.assign(window=(df.step - 1) // 10 * 10)
        w["kind"] = np.where(w.predicted == "BENIGN", "Normal",
                             np.where(w.severity == "Critical", "Malicious", "Suspicious"))
        tr = w.groupby(["window", "kind"]).size().reset_index(name="flows")
        fig = px.line(tr, x="window", y="flows", color="kind", markers=True,
                      color_discrete_map={"Normal": "#2a78d6", "Suspicious": "#ff9800",
                                          "Malicious": "#f44336"},
                      title="Traffic overview (per 10 steps)", template="plotly_dark")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch", key=f"traffic_{live}_{len(df)}")
    with right:
        if len(alerts):
            ct = alerts.predicted.value_counts().reset_index()
            ct.columns = ["type", "count"]
            fig = px.pie(ct, names="type", values="count", hole=0.55,
                         title="Top attack types (detected)", template="plotly_dark")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch", key=f"pie_{live}_{len(df)}")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Recent alerts and RL decisions")
        recent = alerts.tail(12).iloc[::-1][
            ["step", "host", "predicted", "confidence", "severity", "action", "true", "reward"]]
        recent = recent.rename(columns={"predicted": "detected as", "true": "ground truth"})
        st.dataframe(
            recent.style.format({"confidence": "{:.0%}", "reward": "{:+.1f}"})
                  .map(lambda v: f"color:{SEV_COLOR.get(v, '')}", subset=["severity"])
                  .map(lambda v: f"color:{ACT_COLOR.get(v, '')}", subset=["action"]),
            width="stretch", hide_index=True, height=420)
    with right:
        st.subheader("Host status")
        status = np.where(env.isolated > 0, "Isolated",
                          np.where(env.compromised == 1, "Compromised", "Healthy"))
        grid = pd.DataFrame({"host": [host_ip(h) for h in range(env.n)],
                             "status": status,
                             "criticality": env.criticality.round(2)})
        st.dataframe(grid.style.format({"criticality": "{:.2f}"}).map(
            lambda v: {"Healthy": "color:#4caf50", "Compromised": "color:#f44336",
                       "Isolated": "color:#ff9800"}.get(v, ""), subset=["status"]),
            hide_index=True, width="stretch", height=420)
        st.caption("Compromised status is ground truth from the simulator; "
                   "the agent never sees it directly.")

    if not live:
        st.subheader("Response effectiveness")
        a, b = st.columns(2)
        with a:
            mix = df.groupby(["true", "action"]).size().reset_index(name="n")
            fig = px.bar(mix, x="true", y="n", color="action", barmode="stack",
                         color_discrete_map=ACT_COLOR, template="plotly_dark",
                         title="Action taken per true traffic class")
            fig.update_layout(height=340)
            st.plotly_chart(fig, width="stretch")
        with b:
            fig = go.Figure()
            fig.add_scatter(x=df.step, y=df.reward.cumsum(), name="cumulative reward")
            fig.add_scatter(x=df.step, y=df.compromised, name="compromised hosts", yaxis="y2")
            fig.update_layout(template="plotly_dark", height=340,
                              title="Reward and compromised hosts over time",
                              yaxis2=dict(overlaying="y", side="right"))
            st.plotly_chart(fig, width="stretch")
        attacks = (df.true != "BENIGN").sum()
        st.write(f"**Attack stop rate:** {len(stopped) / max(attacks, 1):.0%}  ·  "
                 f"**False positives:** {len(fps)} of {(df.true == 'BENIGN').sum()} "
                 f"normal flows  ·  **Episode ended:** step {len(df)}"
                 + (" (network breached)" if len(df) < env.cfg["episode_len"]
                    and df.compromised.iloc[-1] > env.cfg["max_compromised_frac"] * env.n else ""))


# ------------------------------------------------------------------ pages
st.title("🛡️ Intelligent Adaptive Cyber Defense System")
st.caption("Threat detection (Random Forest) + adaptive response (Deep Reinforcement Learning)")

agents = load_agents()
if not (MODELS_DIR / "detector.joblib").exists():
    st.error("No trained models found. Run `python run_all.py` first.")
    st.stop()

with st.sidebar:
    st.header("Simulation")
    agent_name = st.selectbox("Defender", list(agents))
    seed = st.number_input("Scenario seed", 0, 99_999, 2024)
    steps = st.slider("Steps", 50, 200, 200, 10)
    live = st.checkbox("Live replay", value=True)
    delay = st.slider("Replay speed (s per 5 steps)", 0.0, 1.0, 0.15, 0.05)
    go_btn = st.button("▶ Run simulation", type="primary", width="stretch")

tab_sim, tab_kc, tab_cmp, tab_adv, tab_flow, tab_det = st.tabs(
    ["Live defense", "Kill-chain network (GNN)", "Agent comparison",
     "Advanced results", "Analyse a flow", "Detector"])

with tab_kc:
    from dashboard.killchain_view import advanced_results_page, killchain_page
    killchain_page()

with tab_adv:
    advanced_results_page()

with tab_sim:
    if go_btn:
        area = st.empty() if live else None
        df, env = run_episode(agents[agent_name], int(seed), steps, area, delay)
        if area is not None:
            area.empty()
        st.session_state["last"] = (df, env, agent_name)
    if "last" in st.session_state:
        df, env, name = st.session_state["last"]
        st.markdown(f"**Defender:** {name}")
        render(df, env)
    else:
        st.info("Pick a defender in the sidebar and press **Run simulation**.")

with tab_cmp:
    p = RESULTS_DIR / "comparison.csv"
    if p.exists():
        t = pd.read_csv(p)
        st.dataframe(t.style.format({c: "{:.2f}" for c in t.columns if c != "Defender"})
                     .format({c: "{:.0%}" for c in ["Breach rate", "Attacks stopped",
                                                     "False-positive rate"]}),
                     hide_index=True, width="stretch")
        st.caption("Averaged over 100 unseen scenarios (seeds never used in training).")
        for img in ("comparison_returns.png", "learning_curves.png", "action_distribution.png"):
            if (RESULTS_DIR / img).exists():
                st.image(str(RESULTS_DIR / img))
    else:
        st.info("Run `python evaluate.py` to generate the comparison.")

with tab_flow:
    st.write("Enter a network flow; the detector classifies it and the selected "
             "RL agent recommends a response.")
    detector = load_detector()
    defaults = [80, 120000, 6, 5, 60, 120, 5000, 90, 0, 45, 8192, 1000]
    cols = st.columns(4)
    vals = [cols[i % 4].number_input(f, value=float(d), min_value=0.0)
            for i, (f, d) in enumerate(zip(FEATURES, defaults))]
    host_alert = st.slider("Recent alerts on this host (0 = clean, 1 = many)", 0.0, 1.0, 0.0)
    if st.button("Analyse flow"):
        proba = detector.predict_proba(np.array([vals]))[0]
        pred = CLASSES[int(proba.argmax())]
        obs = np.zeros(16, dtype=np.float32)
        obs[:7] = proba
        obs[7] = proba.max()
        obs[8] = SEVERITY[pred] / 3
        obs[9] = host_alert
        obs[10] = 0.6
        action = ACTIONS[agents[agent_name].act(obs)]
        a, b, c, d = st.columns(4)
        a.metric("Detected as", pred, f"{proba.max():.0%} confidence")
        b.metric("Severity", SEVERITY_NAME[SEVERITY[pred]])
        c.metric(f"{agent_name} response", action)
        anomaly_model = MODELS_DIR / "anomaly.joblib"
        if anomaly_model.exists():
            score = float(joblib.load(anomaly_model).score(np.array([vals]))[0])
            d.metric("Anomaly score", f"{score:.2f}",
                     "unusual traffic" if score > 0.5 else "looks normal",
                     delta_color="inverse" if score > 0.5 else "normal")
        st.bar_chart(pd.Series(proba, index=CLASSES, name="probability"))

with tab_det:
    st.caption("Random Forest classifier, plus the autoencoder anomaly detector and the "
               "forest's uncertainty (share of trees that disagree) for each class.")
    rep = RESULTS_DIR / "detector_report.txt"
    if rep.exists():
        st.code(rep.read_text())
    if (RESULTS_DIR / "confusion_matrix.png").exists():
        st.image(str(RESULTS_DIR / "confusion_matrix.png"), width=600)
