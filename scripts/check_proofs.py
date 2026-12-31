"""Run additional proof checks independently of the archived figure suite."""
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Run without -O")

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    for name in ("root_brackets.py", "tensor_exact.py", "band_limit.py", "check_identities.py"):
        print("Running", name, flush=True)
        subprocess.run([sys.executable, "-B", str(folder / name)], check=True)
    print("Supplementary checks passed")
