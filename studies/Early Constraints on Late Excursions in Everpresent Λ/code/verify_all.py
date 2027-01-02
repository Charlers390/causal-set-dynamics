"""Four-gate verification harness for the Everpresent Lambda study.

Run inside the generated study copy after building the figure.
    python -B code/verify_all.py
"""

from __future__ import annotations

import ast
import math
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
DATA_DIR = CODE_DIR / "data"
CERT_DIR = CODE_DIR / "certificates"


def gate1_hygiene() -> None:
    """Gate 1: Python 3.9+ AST syntax, Unix LF, strict RFC-8259 JSON and table data."""
    py_files = sorted(CODE_DIR.rglob("*.py"))
    assert py_files, "No Python files found under code/"
    for p in py_files:
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p}"
        src = raw.decode("utf-8")
        tree = ast.parse(src, filename=str(p))
        assert tree is not None

    json_files = sorted(DATA_DIR.glob("*.json"))
    assert len(json_files) == 8, f"Expected 8 JSON data files, found {len(json_files)}"
    for jp in json_files:
        raw = jp.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {jp}"
        text = raw.decode("utf-8")
        obj = json.loads(text)
        # Re-serialize with allow_nan=False to guarantee strict RFC-8259
        json.dumps(obj, allow_nan=False)

    assert (ROOT/"reference/table_values.txt").is_file()
    print(f"[Gate 1 PASS] {len(py_files)} Python files and {len(json_files)} JSON files checked.")


def _run_script(path: pathlib.Path) -> None:
    res = subprocess.run(
        [sys.executable, "-B", str(path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Script failed ({res.returncode}): {path.relative_to(ROOT)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def gate2_exact_rational_certificates() -> None:
    """Gate 2: Exact rational (Fraction) proof certificates."""
    scripts = [
        CERT_DIR / "fixed_parameters.py",
        CERT_DIR / "adaptive_amplitude.py",
        CERT_DIR / "joint_parameter_scan.py",
        CERT_DIR / "fixed_memory_integer.py",
        CERT_DIR / "one_sided_integer.py",
        CERT_DIR / "check_printed_bounds.py",
    ]
    for s in scripts:
        _run_script(s)
    print(f"[Gate 2 PASS] All {len(scripts)} exact rational Fraction certificates verified.")


def compare(saved, computed, label):
    """Preserve types and integer enclosures. Only quadrature uses tolerance."""
    if type(saved) is not type(computed):
        raise AssertionError(f"{label}: mismatched types")
    if isinstance(computed, dict):
        assert saved.keys() == computed.keys(), f"{label}: mismatched keys"
        for key in saved:
            compare(saved[key], computed[key], f"{label}.{key}")
    elif isinstance(computed, float):
        assert math.isfinite(saved) and math.isclose(saved, computed, rel_tol=5e-12, abs_tol=0.), label
    else:
        assert saved == computed, label


def check_saved():
    if __package__:
        from .certificates import fixed_memory_interval as it, reference_cone as cb
    else:
        from certificates import fixed_memory_interval as it, reference_cone as cb
    for file, compute in (("fixed_memory_bounds.json", it.certify), ("reference_cone.json", cb.bounds)):
        saved = json.loads((DATA_DIR / file).read_text(encoding="utf-8"))
        compare(saved, json.loads(json.dumps(compute(), allow_nan=False)), file)


def check_three_arrivals(eligible, sizes, pair_counts):
    """Test whether a nonnegative integer 2 x 2 x 2 table exists.

    sizes lists the three arrival counts, pair_counts the 01, 02, 12
    intersections. The eight cells are affine in the common triple count.
    """
    a, b, c = sizes
    ab, ac, bc = pair_counts
    assert all(type(i) is int for i in (eligible, a, b, c, ab, ac, bc))
    lo = max(0, ab+ac-a, ab+bc-b, ac+bc-c)
    hi = min(ab, ac, bc, eligible-a-b-c+ab+ac+bc)
    assert lo <= hi, "infeasible arrival triples"


def check_grids():
    base = json.loads((DATA_DIR / "volume_clock.json").read_text(encoding="utf-8"))
    ext = json.loads((DATA_DIR / "grid_refinement.json").read_text(encoding="utf-8"))
    json.dumps(ext, allow_nan=False)
    n = base["n"]
    assert n == ext["n"] == 4096
    assert base["grid"] == [2.**(-j) for j in range(3, 11)]
    assert base["codes"] == ["initial", "boundary", "target", "both", "scheme_error", "horizon"]
    def key(row):
        return row["tau"], row["alpha"]
    pairs = {(t, a) for t in (1., 4.) for a in (.06, .1)}
    assert len(base["runs"]) == len(ext["volume"]) == 4
    coarse = {key(run): run["rows"] for run in base["runs"]}
    assert set(coarse) == {key(run) for run in ext["volume"]} == pairs
    assert base["floors"] == [.1, .01, .001] and base["horizon"] == 96
    assert base["seed"] == 46042 and base["refine_seed"] == 46043
    assert base["omega_m"] == .143
    for run in ext["volume"]:
        rows = run["rows"]
        prior = coarse[key(run)]
        assert run["steps"] == [1024, 2048, 4096]
        assert len(rows) == 3 and len(prior) == 8 and len(run["changes"]) == 2
        for field in ("counts", "reach_above_floor", "median_rs"):
            compare(prior[-1][field], rows[0][field], str((key(run), field)))
        # The 2^-10 grid is recovered by two floating-point OU recursions.
        # Require their overlapping unconditional bridge statistics to agree.
        for field in ("bridge_mean", "bridge_se"):
            assert math.isclose(prior[-1][field],rows[0][field],rel_tol=0.,abs_tol=2e-12), field
        for block in (prior, rows):
            end = block[-1]["counts"][2]
            for row in block:
                counts = row["counts"]
                assert len(counts) == 6 and sum(counts) == n and counts[4] == 0
                assert all(type(i) is int and i >= 0 for i in counts)
                u, w, z = row["reach_above_floor"]
                assert counts[0] == prior[0]["counts"][0], "initial failures differ"
                k = counts[2]
                # The bridge statistic is zero for non-arrivals and bounded by one.
                mean, se = row["bridge_mean"], row["bridge_se"]
                assert 0 <= mean <= k/n and 0 <= se
                assert (n-1)*se*se <= mean*(1-mean)+1e-14, "bridge variance"
                if k:
                    assert (n-1)*se*se >= mean**2*(n/k-1)-1e-14, "bridge support"
                assert 0 <= u <= w <= z <= k
                j = row["common_reach"]
                eligible = n-counts[0]  # initial failures are identical on nested paths
                assert type(j) is int and max(0, k+end-eligible) <= j <= min(k,end)
                discord = row["discord_vs_fine"]
                assert type(discord) is int
                if sum(counts[3:])+sum(block[-1]["counts"][3:]) == 0:
                    # The only other outcome after initial positivity is a boundary hit.
                    assert discord == k+end-2*j, "paired discordance"
                else:
                    assert k+end-2*j <= discord <= eligible-j
            assert block[-1]["discord_vs_fine"] == 0
        for old, new, delta in zip(rows, rows[1:], run["changes"]):
            a, b = old["counts"][2], new["counts"][2]
            lost, gained = delta["loss"], delta["gain"]
            assert type(lost) is type(gained) is int
            assert 0 <= lost <= a and 0 <= gained <= n-a and a-lost+gained == b
            # For a binary arrival indicator on the same paths, two adjacent
            # grids have exactly a-lost common arrivals. The last pair is
            # also stored relative to the finest grid.
            if new is rows[-1]:
                assert old["common_reach"] == a-lost == b-gained, "paired arrivals"
        d01, d12 = (x["loss"]+x["gain"] for x in run["changes"])
        d02 = rows[0]["counts"][2]+rows[2]["counts"][2]-2*rows[0]["common_reach"]
        assert abs(d01-d12) <= d02 <= d01+d12, "paired triangle"
        hits = [row["counts"][2] for row in rows]
        check_three_arrivals(n-rows[0]["counts"][0], hits,
                             (hits[0]-run["changes"][0]["loss"],
                              rows[0]["common_reach"], rows[1]["common_reach"]))
    check_refinement(ext)
    assert len(ext["scale"]) == 8
    assert {(key(row), row["nodes"]) for row in ext["scale"]} == {
        (pair, k) for pair in ((4., .1), (1., .06)) for k in (400, 800, 1600, 3200)}
    for row in ext["scale"]:
        assert row["seed"] == 46310+10*row["nodes"]+int(row["tau"])
        a, b = row["completed"]
        assert max(0, a+b-n) <= row["both_completed"] <= min(a, b) <= max(a, b) <= n
        assert 0 <= row["median_abs_score_difference"] < math.inf


def check_refinement(ext):
    runs = {(v["tau"],v["alpha"]):v for v in ext["volume"]}
    order = [(4.,.06),(4.,.10),(1.,.06),(1.,.10)]
    assert [[runs[k]["rows"][i]["counts"][2] for k in order] for i in (1,2)] == [
        [3914,829,2090,0], [3911,819,2070,0]], "refined counts"
    third = runs[1.,.06]
    assert [r["reach_above_floor"][1] for r in third["rows"]] == [2003,1969,1944], "floor counts"
    assert third["changes"] == [dict(loss=36,gain=0),dict(loss=20,gain=0)], "paired changes"
    scale = {x["nodes"]:x for x in ext["scale"] if (x["tau"],x["alpha"])==(4.,.10)}
    assert scale[400]["completed"] == [2017,1804] and scale[3200]["completed"] == [1381,1300], "scale counts"
    assert scale[3200]["both_completed"] == 1280, "shared completions"
    assert round(scale[3200]["median_abs_score_difference"]) == 2958, "paired scores"



def gate3_interval_and_independent_checks() -> None:
    """Gate 3: Interval arithmetic, volume-clock quadrature, multi-precision & independent recomputations."""
    check_saved()
    check_grids()
    scripts = [
        CODE_DIR / "checks/analytic_crosscheck.py",
        CODE_DIR / "checks/local_drift.py",
        CODE_DIR / "checks/smooth_distances.py",
        CODE_DIR / "checks/frozen_branch.py",
        CODE_DIR / "checks/frozen_origin.py",
        CODE_DIR / "checks/negative_conformal.py",
        CODE_DIR / "checks/threshold_and_inputs.py",
        CERT_DIR / "high_precision_checks.py",
        CERT_DIR / "independent_checks.py",
    ]
    for s in scripts:
        _run_script(s)
    print(f"[Gate 3 PASS] Stored certificates, mesh checks and {len(scripts)} independent diagnostics passed.")


def gate4_unit_tests() -> None:
    """Gate 4: Full 50-test mathematical and numerical verification suite."""
    import importlib.util

    test_script = CODE_DIR / "tests" / "test_everpresent_lambda.py"
    spec = importlib.util.spec_from_file_location("test_everpresent_lambda", test_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    test_names = sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)))
    assert len(test_names) == 50, f"Expected 50 unit tests, found {len(test_names)}"
    for name in test_names:
        getattr(mod, name)()
    print(f"[Gate 4 PASS] Unit test suite: {len(test_names)}/{len(test_names)} unit tests passed.")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O. Verification requires assertions.")
    paths = list(DATA_DIR.glob("*.json"))
    before = {p: p.read_bytes() for p in paths}
    gate1_hygiene()
    gate2_exact_rational_certificates()
    gate3_interval_and_independent_checks()
    gate4_unit_tests()
    assert all(p.read_bytes() == data for p, data in before.items()), "Verification modified data"
    print("\nALL 4 VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
