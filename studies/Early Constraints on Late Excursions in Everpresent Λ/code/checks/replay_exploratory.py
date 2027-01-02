"""Rebuild the two auxiliary experiments without using archived inputs."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as folder:
        work = Path(folder)
        src = work / "code/exploratory"
        shutil.copytree(root/"exploratory", src, ignore=shutil.ignore_patterns("__pycache__"))
        for script, stem, clock in [
                ("background_mcmc", "background", "runtime_sec"),
                ("sensitivity_study", "sensitivity", "elapsed_seconds")]:
            subprocess.run([sys.executable, "-B", "-u", str(src/(script+".py"))],
                           cwd=work, check=True)
            name = "exploratory_" + stem + ".json"
            actual, expected = [json.loads((p/"data"/name).read_bytes())
                                for p in (work/"code", root)]
            for item in (actual, expected):
                item["metadata"].pop(clock)
                json.dumps(item, allow_nan=False)
            if actual != expected:
                bad = [k for k in sorted(set(actual) | set(expected))
                       if k not in actual or k not in expected or actual[k] != expected[k]]
                raise ValueError(f"{name} differences in {bad}")
            print(f"{name} matched except {clock}", flush=True)
        for ext in ("png", "pdf"):
            if not (work/"code/figures"/("exploratory_distances."+ext)).stat().st_size:
                raise ValueError("Empty diagnostic figure")


if __name__ == "__main__":
    main()
