"""Rebuild the numerical results from the repository root."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
(root / "evidence").mkdir(exist_ok=True)
steps = ["output/Core/certify_stability.py", "output/verify_repairs.py",
         "output/Core/recompute_J.py", "scripts/independent.py"]
if "--full" in sys.argv:
    for script in sorted(root.glob("output/Papers/*/code/*.py")):
        (script.parent.parent / "figures").mkdir(exist_ok=True)
        steps.append(script.relative_to(root))
for step in steps:
    print(step, flush=True)
    subprocess.run([sys.executable, "-B", str(step)], cwd=root, check=True)
