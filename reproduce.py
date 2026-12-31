"""Reproduce causal-set calculations in a fresh results directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
TITLES = {
    "bdg-variance-clt": "Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action",
    "curvature-locking": "Curvature-Locking Identities and Noncompact SO⁺(1,2) Boost Infrared–Ultraviolet Mixing in Continuum-Averaged Four-Dimensional Causal Set Gravity",
    "path-integral-obstructions": "Nonperturbative Path-Integral Obstructions, Leading Poisson Variance, and Boost-Cutoff Transitions in Four-Dimensional Causal Set Dynamics",
    "spectral-obstructions": "Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory"
}
ALIASES = {
    "spectra": TITLES["spectral-obstructions"],
    "gravity": TITLES["curvature-locking"],
    "dynamics": TITLES["path-integral-obstructions"],
}


def discover():
    return sorted(p.name for p in STUDIES.iterdir()
                  if (p / "figures.json").is_file() or (p / "code/reproduce.py").is_file())


def run(script, *args):
    print("Running", script.name, *args, flush=True)
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=script.parent,
                   env=dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1"),
                   check=True)


def run_study(name, work, figures, full):
    src = STUDIES / name
    dst = work / "studies" / name
    code = dst / "code"
    shutil.copytree(src / "code", code, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.egg-info", "data", "*.json"))
    if (code / "reproduce.py").is_file():
        shutil.copytree(src / "reference", dst / "reference")
        run(code / "reproduce.py", "--mode", "full" if full else "fast")
        return

    (dst / "figures").mkdir()
    if (code / "certify_stability.py").is_file():
        run(code / "certify_stability.py")
        test = work / "tests/verify_repairs.py"
        test.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "tests" / test.name, test)
        run(test)
    if (code / "recompute_J.py").is_file():
        run(code / "recompute_J.py")
    if figures:
        manifest = json.loads((src / "figures.json").read_text(encoding="utf8"))
        for script, (figure, data) in manifest.items():
            run(code / script)
            json.loads((code / data).read_text(encoding="utf8"))
            if not (dst / "figures" / figure).read_bytes().startswith(b"%PDF-"):
                raise ValueError(figure)
            print("Verified", name, figure, flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    names = discover()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show available studies")
    parser.add_argument("--version", action="version", version="causal-set-dynamics (development)")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--study", type=lambda value: TITLES.get(value, value), choices=names, help="run one study, including its figures")
    select.add_argument("--topic", choices=ALIASES, help=argparse.SUPPRESS)
    parser.add_argument("--full", action="store_true",
                        help="include figures and live certificate recomputation")
    args = parser.parse_args()
    if args.list:
        print("\n".join(names))
        return
    choice = args.study or ALIASES.get(args.topic)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    work = Path(mkdtemp(dir=dest, prefix="run-"))
    print("Results:", work, flush=True)
    for name in ([choice] if choice else names):
        run_study(name, work, bool(choice or args.full), args.full)
    if not choice:
        (work / "evidence").mkdir()
        script = work / "scripts/independent.py"
        script.parent.mkdir()
        shutil.copyfile(ROOT / "scripts" / script.name, script)
        run(script)
    print("Completed:", work, flush=True)


if __name__ == "__main__":
    main()
