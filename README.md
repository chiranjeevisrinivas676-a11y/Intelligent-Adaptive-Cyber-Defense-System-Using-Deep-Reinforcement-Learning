# Intelligent Adaptive Cyber Defense System Using Deep Reinforcement Learning

A machine-learning detection layer works out **what** network traffic is and **how sure** it is. Deep reinforcement learning agents learn **how to respond** (monitor, block, isolate, or call a human analyst) by trial and error in simulated company networks.

The project has two levels:

| Level | What it is | Agents |
|---|---|---|
| **Base system** (Review 2) | Flow-by-flow defence of a 12-host network | Q-Learning, DQN, PPO vs rule-based IPS |
| **Advanced system** (Review 3) | Phase 1: real-data and cross-dataset testing · Phase 2: anomaly detection, uncertainty and zero-day handling · Phase 3: MITRE ATT&CK kill-chain network with a Graph Neural Network agent · Phase 4: adversarial red-team / blue-team training | Uncertainty-aware PPO, GNN-PPO (built from scratch), MLP-PPO, RL attackers |

```
 network flows ──► DETECTION LAYER
                    ├─ Random Forest classifier ──► class probabilities (7 classes)
                    ├─ forest uncertainty ─────────► how much the trees disagree
                    └─ autoencoder (normal only) ──► anomaly score (catches the unknown)
                                   │
          network graph + host context (zone, criticality, alert memory, timers)
                                   ▼
                    RL DEFENDER (PPO / GNN-PPO)
                                   │  Monitor · Block · Isolate · Escalate to analyst
                                   ▼
        SIMULATED ENTERPRISE NETWORK  ◄──── ATTACKER (scripted kill chain or RL agent)
        DMZ · workstations · servers · database & domain controller
        recon → initial access → lateral movement → C2 → impact
```

---

## Quick start

**Windows:** double-click `run_project.bat`. It creates a virtual environment, installs everything, retrains if needed, and opens the dashboard.

**Manually:**
```bash
pip install -r requirements.txt
python run_all.py            # base system            (~8 min on a laptop CPU)
python run_advanced.py       # advanced phases 1-4    (~45-60 min)
streamlit run dashboard/app.py
```
Use `python run_advanced.py --quick` to check the pipeline in a few minutes, with short training.

### Using the real datasets
1. **CICIDS2017:** download `MachineLearningCSV.zip` from https://www.unb.ca/cic/datasets/ids-2017.html and put the 8 CSVs in `data/raw/`.
2. **CSE-CIC-IDS2018:** put one or more "Processed Traffic Data for ML Algorithms" day CSVs in `data/raw2018/`, e.g. `Wednesday-14-02-2018`, `Friday-16-02-2018` and `Friday-02-03-2018` (public AWS bucket `cse-cic-ids2018`).
3. Run `python run_all.py --cicids` and then `python run_advanced.py --real`.

Without the real data, everything runs on a synthetic generator that uses the same CICIDS column names. A shifted version of it stands in for CIC-IDS2018.

---

## Project structure

| Path | Purpose |
|---|---|
| `config.py` | Classes, severities, base environment and reward settings |
| `data/generate_synthetic.py` | CICIDS-like synthetic flows; `--shifted` = a "different network" |
| `data/load_cicids.py` · `data/load_cic2018.py` | Real dataset loaders (CIC-IDS2018 column names mapped to 2017's) |
| `detection/train_detector.py` | Random Forest + uncertainty + anomaly scores; `--zero-day CLASS` |
| `detection/anomaly.py` | Autoencoder anomaly detector, trained on normal traffic only |
| `detection/cross_dataset.py` | **Phase 1:** 2017 → 2018 generalisation and adaptation test |
| `env/network_env.py` | Base flow-level environment (Gymnasium) |
| `env/aware_env.py` | **Phase 2:** uncertainty-aware environment with Escalate action and zero-day episodes |
| `env/kill_chain_env.py` | **Phases 3-4:** enterprise topology, MITRE ATT&CK kill chain, defender and attacker views |
| `agents/q_learning.py` · `agents/train_deep_rl.py` · `agents/baselines.py` | Base agents and baselines |
| `agents/train_aware.py` | **Phase 2:** uncertainty-aware PPO (+ ablation) |
| `agents/gnn_ppo.py` | **Phase 3:** Graph Neural Network + PPO, written from scratch in PyTorch |
| `agents/train_killchain_mlp.py` | **Phase 3:** standard MLP-PPO baseline |
| `agents/adversarial.py` | **Phase 4:** RL attacker and adversarial training rounds |
| `evaluate.py` · `evaluate_advanced.py` | Evaluation on unseen scenarios; tables and charts in `results/` |
| `dashboard/app.py` · `dashboard/killchain_view.py` | Streamlit dashboard (6 tabs) |
| `run_all.py` · `run_advanced.py` · `run_project.bat` | One-command pipelines |

---

## Base system (flow-level defence)

12 internal hosts. Each step one flow arrives at one host: normal traffic, an external attack, or traffic from an already-compromised host. If an attack is allowed, the host can be compromised. Compromised hosts then beacon, spread (lateral movement) and cost reward every step until isolated, so actions have long-term consequences.

**State (16):** detector probabilities, confidence, predicted severity, host alert score, criticality, recently-isolated flag, network alert level, fraction isolated, recent attack rate, time. **Actions:** Allow · Monitor · Block · Isolate.

| Event | Reward |
|---|---|
| Normal flow allowed / monitored | +1 / +0.5 |
| Normal flow blocked (false positive) | −4 |
| Healthy host isolated on normal traffic | −8 |
| Attack allowed / monitored / blocked / isolated | −4 / +0.5 / +3 / +2 × severity |
| Isolating a truly compromised host | +12 |
| Per compromised host per step / per isolated host per step | −1 / −0.4 × criticality |
| Breach (> 50% hosts compromised) | −100 |

| Defender (100 unseen episodes) | Mean return | Breach rate | Attacks stopped | False-positive rate |
|---|---|---|---|---|
| Allow-all | −423 | 100% | 0% | 0.0% |
| Random | −396 | 40% | 49% | 47.3% |
| Rule-based IPS | −69 | 64% | 74% | 2.4% |
| Q-Learning | 380 | 1% | 88% | 3.8% |
| Deep Q-Network | 406 | 3% | 91% | 5.7% |
| **PPO** | **455** | **0%** | **91%** | 5.0% |

---

## Phase 1: Real data and cross-dataset generalisation

A detector that scores 99% on the dataset it was trained on can still fail on a different network. `detection/cross_dataset.py` tests this directly. It trains on CICIDS2017 and tests on CIC-IDS2018 (and the reverse), then checks how much 5% labelled data from the new network recovers.

Results on the synthetic stand-in (re-run with `--real` for the real numbers):

| Experiment | Macro F1 | Attack recall | False alarms |
|---|---|---|---|
| In-domain (2017 → 2017) | 0.811 | 0.866 | 3.2% |
| Cross-domain (2017 → 2018) | 0.731 | 0.800 | 2.3% |
| Reverse (2018 → 2017) | 0.728 | 0.807 | 4.8% |
| Adapted (2017 + 5% of 2018 → 2018) | 0.768 | 0.815 | 2.2% |

On the new network the autoencoder's false alarms on normal traffic rise from 1% to 7%. This is the classic sign of distribution shift, and the reason Phases 2 to 4 treat detector output as uncertain.

## Phase 2: Anomaly detection, uncertainty and zero-day attacks

- **Uncertainty:** the share of the forest's 150 trees that disagree with its final vote. It is low for DDoS and PortScan (0.00–0.01) and high for stealthy Botnet and Infiltration traffic (0.33–0.41).
- **Anomaly score:** an autoencoder trained only on normal traffic. Badly reconstructed flows are unusual, whatever their label.
- **Escalate action:** a human analyst investigates and always decides correctly, but costs −1 per call and is limited to 20 per episode.
- **Zero-day training:** 40% of training episodes use a detector that never saw one attack class (PortScan, BruteForce, WebAttack, Botnet or Infiltration). The test zero-day class, **DDoS, is never hidden during training.**

When the detector has never seen DDoS, it labels 59% of DDoS flows as normal traffic. The anomaly detector still flags 75% of them, and tree disagreement jumps from 0.01 to 0.54.

| Defender | Known attacks: return | Zero-day: return | Zero-day: DDoS stopped | Zero-day: breach rate | False positives (known) |
|---|---|---|---|---|---|
| Rule-based IPS | −86 | −275 | 11% | 100% | 2.5% |
| PPO (original) | 441 | 359 | 72% | 3% | 5.2% |
| Aware PPO, no zero-day training | **480** | 326 | 64% | 10% | **1.8%** |
| Aware PPO + zero-day training | 449 | 354 | 71% | 6% | 2.7% |

**Findings:**
- The static rule set collapses when an unseen attack appears, from 98% to 11% of DDoS stopped. All RL agents stay above 64%.
- The uncertainty-aware agents halve false positives, because escalation lets them avoid blocking normal traffic when unsure.
- Zero-day training makes the aware agent more robust (326 → 354).
- An honest negative result: on synthetic data the aware agent does not beat the original PPO on the zero-day test. Here the autoencoder rarely flags the attack types hidden during training (only PortScan stands out), so the agent learns to rely on the anomaly score only weakly. Real CICIDS data, where attacks look more distinct from normal traffic, is the right place to re-test this.

## Phase 3: MITRE ATT&CK kill chain and a Graph Neural Network defender

**Network (15 hosts):** DMZ web and mail servers, 8 workstations, app and file servers, and two crown jewels (database and domain controller), linked by realistic paths.

**Attacker kill chain:**

| Tactic | Action | Traffic produced |
|---|---|---|
| Reconnaissance | Scan a reachable host | PortScan |
| Initial access / lateral movement | Loud exploit | WebAttack / BruteForce |
| | Quiet exploit or phishing | Infiltration |
| Command & control | Compromised hosts beacon | Botnet |
| Impact | Exfiltration or ransomware on a persistently compromised server or crown jewel | Infiltration |

An attacker can only reach internet-facing hosts or neighbours of hosts it already controls.

**Defender:** chooses Monitor, Block, Isolate or Escalate for any host, or does nothing. It sees per-host detector output, anomaly, uncertainty, alert memory, zone and its own timers, but **never the true compromise state**. A breach means ransomware on a crown jewel or more than 50% of hosts compromised.

**GNN-PPO**, written from scratch in PyTorch: node features (24) → 3 graph-convolution layers that pass messages along network links → per-host action scores, plus a graph readout for "do nothing" and the value estimate. All hosts share the same weights, so **the trained agent runs on a network of a different size without retraining.**

| Defender (100 unseen episodes) | 15-host: damage ↓ | 15-host: breach rate | 25-host (never seen): damage ↓ | 25-host: breach rate |
|---|---|---|---|---|
| No defence | 232 | 100% | 232 | 100% |
| Rule-based SOC playbook | 174 | 69% | 169 | 69% |
| MLP-PPO | **19** | **0%** | *cannot run* | *cannot run* |
| **GNN-PPO** | 48 | 3% | **79** | **4%** |

**Findings:**
- Both RL agents beat the playbook by a wide margin. The playbook blocks about 75 normal flows per episode, while the GNN blocks none, because it learned that isolating and cleaning is more effective.
- On the training network the MLP is slightly better.
- The GNN's real advantage is **zero-shot transfer**: it defends a 25-host network it has never seen, with 4% breaches against the playbook's 69%. A standard MLP cannot even accept that network as input.

## Phase 4: Adversarial red-team / blue-team training

1. **D0:** the GNN defender trained against the scripted kill chain.
2. **A1:** an RL attacker (PPO) trained to beat D0. Its reward is the damage it causes.
3. **D1:** D0 fine-tuned against a mix of the scripted attacker and A1.
4. **A2:** a brand-new RL attacker trained to beat D1.

**Damage caused (lower is better)**, over 100 unseen episodes:

| Defender ↓ / Attacker → | Scripted kill chain | RL attacker A1 | RL attacker A2 |
|---|---|---|---|
| Rule-based playbook | 174 | 232 | 235 |
| GNN D0 | 48 | **128** | 94 |
| **GNN D1 (adversarially trained)** | **35** | **69** | **65** |

**Findings:**
- The adaptive attacker A1 found weaknesses in D0 and caused **2.7× more damage** than the scripted playbook (128 vs 48), hitting the crown jewels more often.
- After adversarial training, D1 cut A1's damage by **46%** and also improved against the scripted attacker (48 → 35).
- A fresh attacker A2, trained specifically against D1, could not find a comparable hole (65).
- The adversarially trained D1 was never breached in any matchup. D0 was breached in 3% of scripted-attacker episodes.

(Note: the defender's *return* is not a good robustness measure here, because cleaning a compromised host earns +6. Aggressive attackers create more compromises to clean, so return goes up. Damage caused is the fair measure.)

---

## Dashboard
`streamlit run dashboard/app.py` has 6 tabs:
1. **Live defense:** replay of the base system with any agent.
2. **Kill-chain network (GNN):** interactive network graph. Pick a defender, an attacker and a network size, then scrub through time to see hosts get compromised, isolated and cleaned, with the GNN's top-5 action probabilities at each step.
3. **Agent comparison:** base results.
4. **Advanced results:** Phases 1-4 tables and charts.
5. **Analyse a flow:** detection, anomaly score and recommended action for one flow.
6. **Detector:** classification report, anomaly and uncertainty per class, confusion matrix.

## Limitations
- The numbers above come from synthetic data. Run with the real datasets for final reported results.
- The network simulation (success probabilities, spread rates, timers) uses simplified assumptions, not measurements.
- One defender action per step. Real security teams act on many hosts in parallel.
- Phase 4 runs two rounds of adversarial training. Full convergence would need more rounds or population-based training.

## Future work
Offline RL from real SOC logs · LLM-written incident reports · live traffic capture with CICFlowMeter and Suricata · Docker network testbed with PCAP replay · multi-action (parallel) defence · more adversarial rounds.
