"""Run the numerical study in the working copy prepared by the root runner."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parent


def run(script):
    subprocess.run([sys.executable, "-B", str(CODE / script)], cwd=CODE, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    args = parser.parse_args()
    reference = CODE.parent / "reference"
    data = CODE / "data"
    data.mkdir(exist_ok=False)
    for path in reference.glob("*.json"):
        shutil.copy2(path, data)
    run("simulations/plot_bounds_and_survival.py")
    run("verify_all.py")
    run("checks/negative_controls.py")
    if args.mode == "full":
        run("checks/clock_trace.py")
        run("checks/replay_distances.py")
        run("checks/replay_exploratory.py")


if __name__ == "__main__":
    main()
