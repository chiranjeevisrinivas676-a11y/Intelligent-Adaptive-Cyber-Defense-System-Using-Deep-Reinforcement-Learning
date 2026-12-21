"""Run the whole pipeline end to end.

    python run_all.py                 # synthetic data (works out of the box)
    python run_all.py --cicids        # use CICIDS2017 CSVs from data/raw/
    python run_all.py --steps 300000  # longer deep-RL training
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--cicids", action="store_true", help="use CICIDS2017 from data/raw/")
ap.add_argument("--steps", type=int, default=150_000, help="DQN/PPO training steps")
ap.add_argument("--skip-ppo", action="store_true")
args = ap.parse_args()

py = sys.executable
steps = [
    ([py, "data/load_cicids.py"] if args.cicids else [py, "data/generate_synthetic.py"],
     "1/6 Preparing dataset"),
    ([py, "detection/train_detector.py"], "2/6 Training threat detector"),
    ([py, "agents/q_learning.py"], "3/6 Training Q-Learning agent"),
    ([py, "agents/train_deep_rl.py", "--algo", "dqn", "--steps", str(args.steps)],
     "4/6 Training Deep Q-Network"),
]
if not args.skip_ppo:
    steps.append(([py, "agents/train_deep_rl.py", "--algo", "ppo", "--steps", str(args.steps)],
                  "5/6 Training PPO"))
steps.append(([py, "evaluate.py"], "6/6 Evaluating all defenders"))

for cmd, title in steps:
    print(f"\n=== {title} ===", flush=True)
    subprocess.run(cmd, check=True)

print("\nDone. Launch the dashboard with:  streamlit run dashboard/app.py")
