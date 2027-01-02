"""Rebuild Table 4 summaries in temporary directories. Never overwrite stored data."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import tempfile

CODE = Path(__file__).resolve().parents[1]


def compare(endpoint, work):
    name = "distances_" + endpoint + ".json"
    original = json.loads((CODE / "data" / name).read_bytes())
    generated = json.loads((work / "code" / "data" / name).read_bytes())
    for obj in (original, generated):
        del obj["metadata"]["elapsed_seconds"]
    if original != generated:
        keys = sorted(k for k in set(original) | set(generated)
                      if k not in original or k not in generated or original[k]!=generated[k])
        raise AssertionError(f"{name} changed fields: {keys}")
    rows = generated["baseline_physical_likelihood_sweep"]
    n = sum(row["M"] for row in rows)
    n_ok = sum(row["integration_counts"]["completed"] for row in rows)
    print(f"{endpoint}: {n_ok}/{n} baseline completions. All JSON values agree except elapsed time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",choices=("both","scaled","mean"),default="both")
    args = parser.parse_args()
    endpoints = ("scaled","mean") if args.endpoint == "both" else (args.endpoint,)
    for endpoint in endpoints:
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "code" / "simulations"
            target.mkdir(parents=True)
            script = Path(shutil.copy2(CODE / "simulations/distance_screen.py", target))
            subprocess.run([sys.executable, "-B", str(script), "--endpoint", endpoint],
                           check=True, cwd=target)
            compare(endpoint,Path(folder))


if __name__ == "__main__":
    main()
