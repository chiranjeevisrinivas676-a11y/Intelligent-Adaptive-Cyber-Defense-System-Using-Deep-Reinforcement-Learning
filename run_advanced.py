"""Run the advanced phases (1-4) end to end. Run run_all.py first (or have
its outputs), because the advanced phases build on the base detector data.

    python run_advanced.py                 # synthetic data, everything
    python run_advanced.py --real          # use real CICIDS2017 + CIC-IDS2018
    python run_advanced.py --quick         # short training, to test the pipeline

Approximate time on a laptop CPU (full): 45-60 minutes.
"""
import argparse
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--real", action="store_true",
                help="data/raw (CICIDS2017) and data/raw2018 (CIC-IDS2018) CSVs")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

py = sys.executable
k = 0.05 if a.quick else 1.0
s = lambda n: str(int(n * k))                                 # noqa: E731
os.environ.setdefault("TORCH_THREADS", "2")

steps = []
if a.real:
    steps += [([py, "data/load_cicids.py"], "Loading CICIDS2017"),
              ([py, "data/load_cic2018.py"], "Loading CIC-IDS2018")]
else:
    steps += [([py, "data/generate_synthetic.py"], "Synthetic 'CICIDS2017'"),
              ([py, "data/generate_synthetic.py", "--shifted"], "Synthetic 'CIC-IDS2018'")]
steps += [
    ([py, "detection/train_detector.py"], "Phase 2: detector + anomaly + uncertainty"),
    *[([py, "detection/train_detector.py", "--zero-day", c], f"Phase 2: zero-day pool ({c})")
      for c in ["PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration", "DDoS"]],
    ([py, "detection/cross_dataset.py"], "Phase 1: cross-dataset test"),
    ([py, "agents/train_aware.py", "--steps", s(200_000)], "Phase 2: aware PPO"),
    ([py, "agents/train_aware.py", "--no-augment", "--steps", s(200_000)],
     "Phase 2: aware PPO (ablation)"),
    ([py, "agents/gnn_ppo.py", "--steps", s(400_000)], "Phase 3: GNN-PPO"),
    ([py, "agents/gnn_ppo.py", "--resume", "--steps", s(400_000)], "Phase 3: GNN-PPO (cont.)"),
    ([py, "agents/train_killchain_mlp.py", "--steps", s(800_000)], "Phase 3: MLP-PPO baseline"),
    ([py, "agents/adversarial.py", "--att-steps", s(200_000), "--def-steps", s(300_000)],
     "Phase 4: adversarial training"),
    ([py, "evaluate_advanced.py"], "Evaluating phases 2-4"),
]
for i, (cmd, title) in enumerate(steps, 1):
    print(f"\n=== {i}/{len(steps)} {title} ===", flush=True)
    subprocess.run(cmd, check=True)
print("\nDone. Launch the dashboard with:  streamlit run dashboard/app.py")
