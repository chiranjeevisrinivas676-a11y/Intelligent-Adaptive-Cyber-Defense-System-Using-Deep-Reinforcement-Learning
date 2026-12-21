"""Central configuration for the Intelligent Adaptive Cyber Defense System."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # put CICIDS2017 CSV files here
PROCESSED = DATA_DIR / "flows.csv"     # unified dataset used by the project
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42

# ---------------------------------------------------------------- data
FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Fwd Packet Length Mean",
    "Bwd Packet Length Mean", "Flow Bytes/s", "Flow Packets/s",
    "SYN Flag Count", "Packet Length Std", "Init_Win_bytes_forward",
    "Active Mean",
]

CLASSES = ["BENIGN", "DDoS", "PortScan", "BruteForce",
           "WebAttack", "Botnet", "Infiltration"]

# 0 = none, 1 = low, 2 = medium, 3 = high/critical
SEVERITY = {"BENIGN": 0, "PortScan": 1, "BruteForce": 2, "WebAttack": 2,
            "DDoS": 3, "Botnet": 3, "Infiltration": 3}
SEVERITY_NAME = {0: "None", 1: "Low", 2: "Medium", 3: "Critical"}

# ---------------------------------------------------------------- actions
ACTIONS = ["Allow", "Monitor", "Block", "Isolate"]
ALLOW, MONITOR, BLOCK, ISOLATE = range(4)

# ---------------------------------------------------------------- environment
ENV = dict(
    n_hosts=12,
    episode_len=200,
    attack_rate=0.35,          # chance an external attack flow arrives each step
    botnet_emit_rate=0.6,      # chance a compromised host produces malicious traffic
    lateral_spread=0.03,       # per-step chance a compromised host infects another
    isolate_steps=8,           # how long an isolated host stays offline
    compromise_prob={1: 0.15, 2: 0.45, 3: 0.75},   # if attack is allowed
    monitor_factor=0.4,        # monitoring reduces compromise chance to 40%
    max_compromised_frac=0.5,  # episode ends (breach) above this
)

# Reward design (see README for the reasoning behind each value)
REWARD = dict(
    benign_allow=1.0,
    benign_monitor=0.5,
    benign_block=-4.0,          # false positive: user traffic dropped
    benign_isolate=-8.0,        # isolating a healthy device
    attack_allow=-4.0,          # x severity
    attack_monitor=0.5,         # x severity
    attack_block=3.0,           # x severity
    attack_isolate=2.0,         # x severity
    clean_compromised=12.0,     # isolating a host that really was compromised
    compromised_per_step=-1.0,  # ongoing damage for each compromised host
    isolated_per_step=-0.4,     # ongoing service loss, x host criticality
    breach=-100.0,              # network overrun -> episode ends
)
