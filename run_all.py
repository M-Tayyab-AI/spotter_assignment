"""Run the whole pipeline end to end.

    python run_all.py              # everything (backtest takes ~10-15 min)
    python run_all.py --skip-backtest
"""
import argparse
import subprocess
import sys

STEPS = [
    ("explore", [sys.executable, "-m", "scripts.explore"]),
    ("backtest", [sys.executable, "-m", "scripts.backtest"]),
    ("compare", [sys.executable, "-m", "scripts.compare_models"]),
    ("predict", [sys.executable, "-m", "scripts.predict"]),
    ("score", [sys.executable, "score.py", "--predictions", "validation_predictions.csv",
               "--december-predictions", "data/december_chart_inputs.csv"]),
    ("report", [sys.executable, "-m", "scripts.build_report"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args()
    for name, cmd in STEPS:
        if name in ("backtest", "compare") and args.skip_backtest:
            continue
        print(f"\n===== {name} =====", flush=True)
        subprocess.run(cmd, check=True)
