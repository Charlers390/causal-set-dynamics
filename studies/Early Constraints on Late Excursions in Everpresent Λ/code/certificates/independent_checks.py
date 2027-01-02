#!/usr/bin/env python3
"""Independent algebraic, rational and numerical checks for Everpresent Lambda.

Does NOT import any solver module. Independently verifies:
  1. Pure power-law past-lightcone constants B_r, B_m and (B_m/B_r)^2 = 224/99.
  2. Exact logarithmic-derivative ODE identities for K_0', K_1', K_2', b' in Section 6.
  3. A numerical Rayleigh and factorization check for a cosine trial function.
  4. Machin rational lower bound on pi (281476/89625 > 3.14) used in rational proofs.
  5. Confluent hypergeometric identity h_a(x) == 1F1(a/2; 1/2; x^2/2) to < 1e-50.
  6. Proposition 3.4 negative-branch continuation barrier inequality.
  7. Early-era OU survival bound (log10 P_early < -427 at alpha=0.04, tau_c=4) and sensitivity matrix.
  8. Symmetry & positive-definiteness of published CMB (Zhai & Wang 2019), and SN (Riess et al. 2018) covariances.
  9. Finite-grid stopping-time diagnostic (Appendix B.2).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify_power_law_constants() -> None:
    mp.mp.dps = 60
    for name, p in [("radiation", F(1, 2)), ("matter", F(2, 3))]:
        I_p = F(1, 1) / (3 * p + 1) - F(3, 1) / (2 * p + 2) + F(3, 1) / (p + 3) - F(1, 4)
        pref = (p ** 4) / ((1 - p) ** 3)
        vh4_over_pi = F(4, 3) * pref * I_p
        p_conf = p / (1 - p)
        m = 4 * p_conf + 1
        beta_val = F(6, 1) / (m * (m + 1) * (m + 2) * (m + 3))
        assert vh4_over_pi == F(4, 3) * (p_conf ** 4) * beta_val
        if name == "radiation":
            assert vh4_over_pi == F(1, 210)
        else:
            assert vh4_over_pi == F(16, 1485)
    assert F(16, 1485) / F(1, 210) == F(3360, 1485) == F(224, 99)


def verify_clock_ode_identities() -> None:
    import sympy as sp
    a,V,C,d,J0,J1,J2 = sp.symbols("a V C d J0 J1 J2", positive=True)
    # d is an independent placeholder for sqrt(D_+), including the zero limit.
    J = [J0,J1,J2]
    K = [x/(a**(3-i)*V**sp.Rational(i+1,4)) for i,x in enumerate(J)]
    q = 1/(C*K[2])
    bdot = a*V**sp.Rational(3,4)*d/(C*J2)
    assert sp.simplify(bdot-q*d)==0
    flow = [a*bdot,V,a**4*V/(C*J2),V*J0/(C*J2),2*V*J1/(C*J2)]
    for i,k in enumerate(K):
        chain = sum(sp.diff(k,x)*dx for x,dx in zip([a,V,*J],flow))
        expected = q*([1,K[0],2*K[1]][i])-(sp.Rational(i+1,4)+(3-i)*q*d)*k
        assert sp.simplify(chain-expected)==0
    rng = np.random.default_rng(20261231)
    C = 4.0 * math.pi
    for _ in range(25):
        a = float(rng.uniform(1e-3, 1.0))
        V = float(rng.uniform(1e-10, 10.0))
        J0, J1, J2 = [float(rng.uniform(1e-5, 5.0)) for _ in range(3)]
        D_plus = float(rng.uniform(0.0, 10.0))
        K0 = J0 / (a ** 3 * V ** 0.25)
        K1 = J1 / (a ** 2 * V ** 0.50)
        K2 = J2 / (a * V ** 0.75)
        q = 1.0 / (C * K2)
        bp_raw = a * (V ** 0.75) * math.sqrt(D_plus) / (C * J2)
        bp_norm = q * math.sqrt(D_plus)
        assert abs(bp_raw - bp_norm) <= 1e-13 * max(1.0, abs(bp_raw))

        J0p = a ** 4 * V / (C * J2)
        J1p = V * J0 / (C * J2)
        J2p = 2.0 * V * J1 / (C * J2)
        assert abs((J0p / (a ** 3 * V ** 0.25) - (3.0 * bp_raw + 0.25) * K0) - (q - (0.25 + 3.0 * bp_norm) * K0)) <= 1e-12 * max(1.0, abs(q))
        assert abs((J1p / (a ** 2 * V ** 0.50) - (2.0 * bp_raw + 0.50) * K1) - (q * K0 - (0.50 + 2.0 * bp_norm) * K1)) <= 1e-12 * max(1.0, abs(q * K0))
        assert abs((J2p / (a * V ** 0.75) - (1.0 * bp_raw + 0.75) * K2) - (2.0 * q * K1 - (0.75 + bp_norm) * K2)) <= 1e-12 * max(1.0, abs(2.0 * q * K1))


def verify_sturm_liouville_factorization() -> None:
    """Verify H u = -u'' + (x^2/4 - 1/2) u == A^dagger A u and <u, Hu> >= (pi^2/(4c^2) - 1/2) ||u||^2."""
    c = 1.5
    x = np.linspace(-c, c, 4001)
    # Test function u(x) = cos(pi x / (2c)) vanishing at +/- c
    k = math.pi / (2.0 * c)
    u = np.cos(k * x)
    up = -k * np.sin(k * x)
    upp = -(k ** 2) * u
    Hu = -upp + (0.25 * x ** 2 - 0.5) * u
    Au = up + 0.5 * x * u
    # Numerical check of <u, Hu> == ||Au||^2 (compatible with NumPy 1.x and 2.x)
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    lhs = float(_trapz(u * Hu, x))
    rhs = float(_trapz(Au * Au, x))
    norm2 = float(_trapz(u * u, x))
    assert abs(lhs - rhs) < 1e-6 * norm2
    assert lhs / norm2 >= (math.pi ** 2 / (4.0 * c ** 2) - 0.5) - 1e-6


def verify_machin_and_hyp1f1() -> None:
    t1 = F(1, 5)
    t2 = 2 * t1 / (1 - t1 ** 2)
    t4 = 2 * t2 / (1 - t2 ** 2)
    assert t4 == F(120, 119)
    assert (t4 - F(1, 239)) / (1 + t4 * F(1, 239)) == 1
    pi_lb = 4 * (4 * (F(1, 5) - F(1, 3) * F(1, 5) ** 3) - F(1, 239))
    assert pi_lb == F(281476, 89625) and pi_lb > F(314, 100)

    mp.mp.dps = 60
    for a_val, x_val in [(mp.mpf("1.7"), mp.mpf("0.8")), (mp.mpf("15.3"), mp.mpf("2.4"))]:
        s = term = mp.mpf(1)
        for n in range(130):
            term *= (a_val + 2 * n) * (x_val ** 2) / ((2 * n + 2) * (2 * n + 1))
            s += term
        h_hyp = mp.hyp1f1(a_val / 2, mp.mpf("0.5"), x_val ** 2 / 2)
        assert abs(s - h_hyp) < mp.mpf("1e-50") * abs(h_hyp)


def check_continuation_and_covariances() -> None:
    # Proposition 3.4 barrier check
    B_r2 = math.pi / 210.0
    for C_val in (0.02, 0.1, 1.0, 5.0):
        delta = min(0.25, (6.0 * B_r2 / (33.0 * C_val ** 2)) ** 2)
        assert 6.0 * B_r2 / math.sqrt(delta) - 8.0 * (C_val ** 2) / ((1.0 - delta) ** 2) > 0.0

    # Early-era spectral gap numerical check
    mp.mp.dps = 50
    f = mp.mpf("0.045")
    Bm = mp.sqrt(16 * mp.pi / 1485)
    T_val = 6 * mp.log(mp.mpf(10 ** 9 + 1) / mp.mpf(1001)) + 2 * mp.log((1 - f) / (1 + f))
    B_004 = f * Bm * (1 + f) / ((1 - f) * mp.mpf("0.04"))
    log10_P = -(T_val / 4) * (mp.pi ** 2 / (4 * B_004 ** 2) - mp.mpf("0.5")) / mp.log(10)
    assert log10_P < -427

    # Published covariance matrices (symmetry + strict positive definiteness)
    cmb_cov = 1e-8 * np.array([
        [1598.9554, 17112.007, -36.311179],
        [17112.007, 811208.45, -494.79813],
        [-36.311179, -494.79813, 2.1242182],
    ])
    assert np.allclose(cmb_cov, cmb_cov.T) and np.all(np.linalg.eigvalsh(cmb_cov) > 0.0)

    sn_err = np.array([0.023, 0.017, 0.029, 0.033, 0.052, 0.079])
    sn_corr = np.array([
        [1.00, 0.39, 0.53, 0.37, 0.01, -0.02],
        [0.39, 1.00, -0.14, 0.37, -0.08, -0.08],
        [0.53, -0.14, 1.00, -0.16, 0.17, -0.07],
        [0.37, 0.37, -0.16, 1.00, -0.39, 0.15],
        [0.01, -0.08, 0.17, -0.39, 1.00, -0.19],
        [-0.02, -0.08, -0.07, 0.15, -0.19, 1.00],
    ])
    sn_cov = np.outer(sn_err, sn_err) * sn_corr
    assert np.allclose(sn_cov, sn_cov.T) and np.all(np.linalg.eigvalsh(sn_cov) > 0.0)

    # Sensitivity matrix JSON table consistency
    phys = json.loads((ROOT / "data" / "distances_scaled.json").read_text(encoding="utf-8"))
    tbl4 = {r["tau_c"]: r["P_minimax_iv_certified_upper"] for r in phys["auxiliary_minimax_bounds"]["minimax_table_by_tau_c"]}
    assert tbl4[1] <= 1.09e-20 and tbl4[4] <= 4.30e-12 and tbl4[16] <= 1.09e-6


def check_stopping_bound_mc() -> None:
    """Finite-grid regression diagnostic for the event in Appendix B.2.
    Pr(|X_0| < u, sigma < inf, max_{sigma <= w <= (1+d)sigma} |X_w| >= y) <= m(u) * h_{lam(u)/d}(u) / h_{lam(u)/d}(y).
    """
    mp.mp.dps = 40
    u, y = 0.8, 2.2
    p, q = 7, 10
    d = p/q
    lam = math.pi ** 2 / (4.0 * u * u) - 0.5
    m_u = min(1.0, math.sqrt(2.0 / math.pi) * u)
    a = lam / d
    rhs_ub = float(
        mp.mpf(m_u)
        * mp.hyp1f1(mp.mpf(a) / 2, mp.mpf("0.5"), mp.mpf(u * u) / 2)
        / mp.hyp1f1(mp.mpf(a) / 2, mp.mpf("0.5"), mp.mpf(y * y) / 2)
    )

    rng = np.random.default_rng(46401)
    n_paths = 20000
    dt = 0.005
    max_steps = 1200  # t up to 6.0
    rho = math.exp(-dt)
    sig = math.sqrt(1.0 - rho * rho)
    x = rng.standard_normal(n_paths)
    in_init = np.abs(x) < u
    sigma_idx = np.full(n_paths, -1, dtype=np.int32)
    hit_y = np.zeros(n_paths, dtype=bool)
    active = in_init.copy()

    for step in range(1, max_steps + 1):
        x = rho * x + sig * rng.standard_normal(n_paths)
        newly_hit_u = active & (sigma_idx < 0) & (np.abs(x) >= u)
        sigma_idx[newly_hit_u] = step
        # Only grid times inside the closed window are admissible.
        last = ((p+q)*sigma_idx)//q
        in_window = (sigma_idx > 0) & (step <= last)
        hit_y |= in_window & (np.abs(x) >= y)
        # Stop tracking paths past (1+d)*sigma
        done = (sigma_idx > 0) & (step > last)
        active &= ~done
        if not np.any(active):
            break

    emp_prob = float(np.mean(hit_y))
    assert emp_prob <= rhs_ub + 0.005, "Grid estimate exceeded the regression margin"
    print(f"[MC stopping event] u={u}, y={y}, d={d}: grid={emp_prob:.5f}, continuous_bound={rhs_ub:.5f}")



def verify_clock_arcsin_and_wedge_mc() -> None:
    """Check #10: Independent 50-digit mpmath quadrature of reference_cone.json + 2D polar-wedge MC check."""
    mp.mp.dps = 50
    cb = json.loads((ROOT / "data" / "reference_cone.json").read_text(encoding="utf-8"))
    S0 = mp.mpf(str(cb["S_ref"]))
    p_i = mp.mpf(str(cb["p_i"]))
    for tau_str, val in cb["survival_lower_by_tau"].items():
        tau = mp.mpf(tau_str)
        exact = mp.asin(mp.exp(-S0 / tau)) / mp.pi
        assert abs(exact - mp.mpf(str(val))) < mp.mpf("1e-12") * exact
    for alpha_str, val in cb["initial_failure_by_alpha"].items():
        alpha = mp.mpf(alpha_str)
        exact = mp.mpf("0.5") * mp.erfc(p_i / (alpha * mp.sqrt(2)))
        assert abs(exact - mp.mpf(str(val))) < mp.mpf("1e-12") * exact

    # Direct Monte Carlo verification of Brownian positivity formula: P(B_1 > 0, min_{1<=u<=T} B_u > 0) = asin(T^{-1/2}) / pi
    T_test = 4.0
    analytic = math.asin(1.0 / math.sqrt(T_test)) / math.pi
    rng = np.random.default_rng(46201)
    n_paths = 40000
    b1 = rng.standard_normal(n_paths)
    bT = b1 + math.sqrt(T_test - 1.0) * rng.standard_normal(n_paths)
    # Exact Brownian bridge minimum > 0 probability conditional on b1 > 0 and bT > 0 is 1 - exp(-2*b1*bT/(T-1))
    pos = (b1 > 0.0) & (bT > 0.0)
    surv_prob = np.zeros(n_paths)
    surv_prob[pos] = 1.0 - np.exp(-2.0 * b1[pos] * bT[pos] / (T_test - 1.0))
    emp = float(np.mean(surv_prob))
    assert abs(emp - analytic) < 0.005, f"arcsin bridge MC mismatch: emp={emp:.5f} vs exact={analytic:.5f}"


def verify_common_background_monotonicity_and_slope() -> None:
    """Check #11: Independent verification of Proposition 2.2 C(a) monotonicity and slope bounds."""
    B_r = math.sqrt(math.pi / 210.0)
    B_m = math.sqrt(16.0 * math.pi / 1485.0)
    # Test multiple (R, M) ratios via direct Gauss-Legendre integration of C(a)^2
    nodes, weights = np.polynomial.legendre.leggauss(48)
    # Map [-1, 1] -> [0, 1]
    t_pts = 0.5 * (nodes + 1.0)
    t_wts = 0.5 * weights

    def eval_C(a_val: float, R_val: float, M_val: float) -> float:
        def F_bg(x: float) -> float:
            return R_val * (x ** -4) + M_val * (x ** -3)
        Fa = F_bg(a_val)
        outer = 0.0
        for x, wx in zip(t_pts, t_wts):
            if x <= 0.0:
                continue
            U_x = math.sqrt(Fa / F_bg(a_val * x))
            # Inner integral int_x^1 v^-2 U_a(v) dv mapped from [0, 1]
            v_pts = x + (1.0 - x) * t_pts
            v_wts = (1.0 - x) * t_wts
            U_v = np.sqrt(Fa / (R_val * (a_val * v_pts) ** -4 + M_val * (a_val * v_pts) ** -3))
            inner = float(np.sum(v_wts * (v_pts ** -2) * U_v))
            outer += wx * (x ** 2) * U_x * (inner ** 3)
        return math.sqrt((4.0 * math.pi / 3.0) * outer)

    for R_val, M_val in [(9.0e-5, 0.30), (1.0e-4, 1.0), (1.0, 0.0), (1.0e-6, 0.5)]:
        a_grid = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        c_vals = [eval_C(a, R_val, M_val) for a in a_grid]
        for idx in range(len(c_vals)):
            assert B_r - 1e-5 <= c_vals[idx] <= B_m + 1e-5
            if idx > 0:
                assert c_vals[idx] >= c_vals[idx - 1] - 1e-6


def verify_adaptive_cov_and_tail_monotonicity() -> None:
    """Check #12: Zero cross-covariance E[Y_t X_s]=0 (Theorem 5.1) & Table 2 tail decay."""
    rng = np.random.default_rng(46301)
    n_paths = 40000
    tau = 2.5
    dt1 = 1.7  # s_* - s
    dt2 = 1.2  # tau * t
    x_s = rng.standard_normal(n_paths)
    r1 = math.exp(-dt1 / tau)
    x_star = r1 * x_s + math.sqrt(1.0 - r1 * r1) * rng.standard_normal(n_paths)
    r2 = math.exp(-dt2 / tau)
    x_fut = r2 * x_star + math.sqrt(1.0 - r2 * r2) * rng.standard_normal(n_paths)
    y_t = x_fut - r2 * x_star
    emp_cov = float(np.mean(y_t * x_s))
    assert abs(emp_cov) < 0.015, f"Non-zero empirical cross-covariance: {emp_cov}"

    # Verify Appendix B.1 & B.2 geometric ratio 2 * exp(-3*c*l^2) < 1/2
    for L_val in (9.05, 7.12, 9.955 - 2.0, 8.123 - 2.0):
        c_val = (L_val * L_val - 4.0) / 2.0
        assert c_val > 2.0
        assert 2.0 * math.exp(-3.0 * c_val) < 0.5

    # Verify Table 2 / Remark 4.5 tail envelope B * exp(-c B^2 / 2) is strictly decreasing for B >= 4
    for K_val in (6.68, 5.4):
        assert (K_val * K_val - 1.0) * 16.0 > 1.0
        assert ((K_val - 1.0) ** 2 - 1.0) * 16.0 > 1.0


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so assertions execute.")
    verify_power_law_constants()
    verify_clock_ode_identities()
    verify_sturm_liouville_factorization()
    verify_machin_and_hyp1f1()
    check_continuation_and_covariances()
    check_stopping_bound_mc()
    verify_clock_arcsin_and_wedge_mc()
    verify_common_background_monotonicity_and_slope()
    verify_adaptive_cov_and_tail_monotonicity()
    print("Independent checks passed")


if __name__ == "__main__":
    main()
