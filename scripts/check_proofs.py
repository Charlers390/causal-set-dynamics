"""Run additional proof checks independently of the archived figure suite."""
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Run without -O")

if __name__ == "__main__":
    try:
        import flint
    except ImportError as exc:
        raise SystemExit(
            "Arb is required for the root enclosures. Install the pinned dependencies "
            "with python -m pip install -r requirements.txt in this environment."
        ) from exc
    folder = Path(__file__).resolve().parent
    for name in ("root_brackets.py", "tensor_exact.py", "band_limit.py", "check_identities.py",
                 "moment_checks.py", "covariance_curvature.py", "layer_polynomials.py", "resonance.py"):
        print("Running", name, flush=True)
        subprocess.run([sys.executable, "-B", str(folder / name)], check=True)
    print("Supplementary checks passed")
