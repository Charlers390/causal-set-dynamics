"""Run the three studies in an isolated output directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="v1.0.1")
    parser.add_argument("--topic", choices=["spectra", "gravity", "dynamics"])
    parser.add_argument("--full", action="store_true", help="include all figures")
    args = parser.parse_args()
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    work = Path(mkdtemp(dir=dest, prefix="run-"))
    print("Results:", work, flush=True)
    manifest = json.loads((ROOT / "figures.json").read_text())

    def run(path):
        target = work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
        subprocess.run([sys.executable, "-B", str(target)], cwd=work,
                       env=dict(os.environ, MPLBACKEND="Agg"), check=True)
        return target.parent

    for topic in ([args.topic] if args.topic else ["spectra", "gravity", "dynamics"]):
        folder = Path(topic)
        code = folder / "code"
        figures = work / folder / "figures"
        figures.mkdir(parents=True)
        if topic == "spectra":
            run(code / "certify_stability.py")
            run("tests/verify_repairs.py")
        if topic == "gravity":
            run(code / "recompute_J.py")
        if args.full or args.topic:
            for script, (figure, data) in manifest[topic].items():
                output = run(code / script)
                json.loads((output / data).read_text(encoding="utf8"))
                if not (figures / figure).read_bytes().startswith(b"%PDF-"):
                    raise ValueError(figure)
                print("Verified", topic, figure, flush=True)
    if not args.topic:
        (work / "evidence").mkdir()
        run("scripts/independent.py")


if __name__ == "__main__":
    main()
