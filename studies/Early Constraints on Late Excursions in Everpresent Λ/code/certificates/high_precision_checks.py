"""Independent high-precision numerical cross-checks (Python >= 3.9).

Combines:
  1. 80-digit Decimal cross-check of Table 2 / Remark 4.5 (fixed_memory_bounds.json) and
     auxiliary minimax interval witnesses (distances_scaled.json,
     distances_mean.json) — without importing any project solver.
  2. 55-digit mpmath confluent hypergeometric (hyp1f1) cross-check of the
     Theorem 5.2 (Appendix B.2) simultaneous-tuning rational majorant.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def check_ou_joint_and_screen_decimal() -> None:
    """80-digit Decimal verification of fixed_memory_bounds.json and auxiliary minimax witnesses."""
    getcontext().prec = 80
    table = json.loads((DATA_DIR / "fixed_memory_bounds.json").read_text(encoding="utf-8"))
    pi = D("3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986")
    exp = D.exp

    for key, K, T, Dmax in [("baseline", D("6.68"), 82, 65), ("relaxed", D("5.4"), 41, 58)]:
        row = table[key]
        tau = [1, 2, 4, 8, 16, 32, 64]
        maxp = [exp(-T * (4 * pi ** 2 - D(".5")) / t) for t in tau]
        q = (2 / pi).sqrt() * Dmax / (4 * exp(D(1)) * T * (K - 1) ** 2)
        for index in range(100, 1600):
            lo, hi = D(index) / 400, D(index + 1) / 400
            C = exp(hi ** 2 / 2) - 1
            mu = max(1 / C, (pi / hi / 2) ** 2 - D(".5"))
            m = min(D(1), hi * (2 / pi).sqrt())

            def lb(y: D) -> D:
                return (exp(y * y / 2) - exp(D(".5"))) * 5 / (6 * y)

            y = (K - 1) * lo
            F_lb = max(y ** 2 / 2 + y ** 4 / 12 + y ** 6 / 90, lb(y))
            q = max(q, m * Dmax / (exp(D(1)) * T * mu * F_lb))
            L_lb = lb(K * lo)
            for k, t in enumerate(tau):
                maxp[k] = max(maxp[k], m * exp(-mu * T / t) * (C + D(Dmax) / t) / L_lb)
        for k, t in enumerate(tau):
            maxp[k] = max(maxp[k], 8 * K * (1 + D(Dmax) / t) * exp(-8 * (K * K - 1)))
        q = max(q, 8 * (K - 1) * Dmax / (exp(D(1)) * T) * exp(-8 * ((K - 1) ** 2 - 1)))
        for value, upper in zip([q] + maxp, [row["uniform_tau"]] + [row["fixed_tau"][str(t)] for t in tau]):
            assert value <= D(upper) / table["divisor"] <= value * (1 + D("1e-19"))
        print(f"[Decimal 80d] ou_joint {key}: uniform={q:.6e}, tau4={maxp[2]:.6e}")

    f = D(".045")
    for name in ("distances_scaled.json", "distances_mean.json"):
        info = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
        vals = info["baseline_physical_likelihood_sweep"]
        completed = sum(r["integration_counts"]["completed"] for r in vals)
        best_tot = min(r["best_chi2_total"] for r in vals)
        print(f"[Decimal 80d] {name}: completed={completed}, best_chi2_total={best_tot:.3f}")
        th = info["auxiliary_minimax_bounds"]
        for block in [th] + list(th["sensitivity_bounds"].values()):
            pars = block["parameters"]
            z = D(pars["z_early_range"][1])
            T = 6 * ((1 + z) / 1001).ln() + 2 * ((1 - f) / (1 + f)).ln()
            L = 8 * (1 + z).ln() + 2 * ((1 + D(str(pars["f_minus_late"]))) / (1 - f)).ln()
            for item in block["minimax_table_by_tau_c"]:
                t = item["tau_c"]
                a = D(item["alpha_decimal_witness"])
                u = D(str(pars["Omega_req_late"])) * (pi / 210).sqrt() / a
                B = f * (16 * pi / 1485).sqrt() * (1 + f) / (1 - f) / a
                assert u > D("2.05")
                c2 = sum(D(-1) ** i * 2 ** (i + 1) / ((2 * i + 1) * math.factorial(i)) for i in range(50))
                early = exp(-T / t * ((pi / B / 2) ** 2 - D(".5")))
                late = (
                    exp(-u * u / 2) / ((2 * pi).sqrt() * u)
                    + ((exp(D(".5")) - 1 + u.ln()) / 2 + L / t) * u / (c2 * (exp(u * u / 2) - exp(D(2))))
                )
                assert max(early, late) <= D(str(item["P_minimax_iv_certified_upper"]))


def check_ou_uniform_hyp1f1(T: str, D_val: str, H: str, q: str) -> tuple[int, int]:
    """55-digit mpmath hyp1f1 verification of the rational majorant H(l, r_0, c)."""
    mp.mp.dps = 55
    T_m, D_m, H_m, q_m = map(mp.mpf, (T, D_val, H, q))

    def cutoff(u: mp.mpf, c: mp.mpf) -> mp.mpf:
        lam = (mp.pi ** 2 / (4 * u * u) - mp.mpf(".5")) * T_m / D_m
        return (
            mp.erf(u / mp.sqrt(2))
            * mp.hyp1f1(lam / 2, mp.mpf(".5"), u * u / 2)
            / mp.hyp1f1(lam / 2, mp.mpf(".5"), (u * c) ** 2 / 2)
        )

    def major(lo: mp.mpf, hi: mp.mpf, c: mp.mpf) -> mp.mpf:
        A = (mp.mpf("3.14") ** 2 / 4 - hi ** 2 / 2) * T_m / D_m
        t = [
            (mp.rf(A / (2 * lo ** 2), j) * (2 * lo ** 2) ** j if lo else A ** j) / mp.factorial(2 * j)
            for j in range(25)
        ]
        return sum(t) / sum(t[j] * c ** (2 * j) for j in range(25))

    grid = []
    for i in range(200):
        lo, hi = mp.mpf(i) / 200, mp.mpf(i + 1) / 200
        bound = mp.mpf(".8") * hi * major(lo, hi, H_m)
        for u in ((lo + hi) / 2, hi):
            assert cutoff(u, H_m) <= bound
        grid.append(bound)

    head = 0
    for i in range(100):
        u = q_m ** i
        term = mp.mpf(".8") * u * major(u, u, H_m * q_m)
        assert cutoff(u, H_m * q_m) <= term
        head += int(mp.ceil(term * 10 ** 16))

    fixed_int = int(mp.ceil(max(grid) * 10 ** 16))
    print(f"[mpmath 55d] OU uniform (T={T}, D={D_val}, K={H}): fixed_bin={grid.index(max(grid))}, fixed={fixed_int}, adaptive_head={head}")
    return fixed_int, head


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    check_ou_joint_and_screen_decimal()
    assert check_ou_uniform_hyp1f1("82.7", "50.23", "9.955", ".95") == (11291876, 1202864945)
    assert check_ou_uniform_hyp1f1("41.26", "44.56", "8.123", ".92") == (20711602531, 1415076298831)
    print("CROSS-CHECKS PASS")


if __name__ == "__main__":
    main()
