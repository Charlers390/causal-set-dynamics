"""Check direct execution, fresh certificate precedence and failure reporting."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")
repo = Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    test = base / "tests/verify_repairs.py"
    ref = base / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/reference/rim_cover.json"
    fresh = base / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/code/rim_cover.json"
    for f in (test, ref, fresh):
        f.parent.mkdir(parents=True)
    for f in (test, ref):
        shutil.copyfile(repo / f.relative_to(base), f)

    def check(valid, marker):
        q = subprocess.run([sys.executable, "-B", str(test)], cwd=base,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert (q.returncode == 0) == valid and marker in q.stdout.replace("\\", "/"), q.stdout
        print("PASS", marker, "accepted" if valid else "rejected")

    check(True, "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/reference/rim_cover.json")
    fresh.write_text("{}", encoding="utf8")
    check(False, "Missing or unexpected kernels")
    shutil.copyfile(ref, fresh)
    ref.write_text("{}", encoding="utf8")
    check(True, "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/code/rim_cover.json")
    fresh.unlink()
    ref.unlink()
    check(False, "Missing interval cover")

    # Exercise only the exceptional path in a disposable instrumented copy.
    # A zero test polynomial forces the first bin to remain unresolved.
    src = (repo / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/code/certify_stability.py").read_text(encoding="utf8")
    original = "classify(i,i+4,poly(B)(h),poly(D)(h),i+2,0)"
    assert src.count(original) == 1
    code = src.replace(original, "classify(0,4,lambda x: a(0),poly(D)(h),2,41)")
    probe = base / "probe.py"
    probe.write_text(code, encoding="utf8")
    q = subprocess.run([sys.executable, "-B", str(probe)], cwd=base,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert q.returncode and "ValueError: ('Unresolved rim interval', 0, 4," in q.stdout, q.stdout
    assert "UnboundLocalError" not in q.stdout
    print("PASS controlled zero-endpoint depth failure")
