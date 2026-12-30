#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import scipy.integrate as integrate
import scipy.special as sp
import sympy as sym

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_chaos_mellin_and_boost_cutoff.json")

C4 = math.pi / 24.0


def verify_mellin_plancherel_enhancement() -> dict:
    """Certify Theorem AA1 symbolically and numerically across four 4D kernels."""
    # Step 1: Exact symbolic derivation of w_1(tau; s), K_1(y), W_2(tau; s), K_2(y)
    s, tau, sp_var, y = sym.symbols("s tau sp_var y", positive=True)
    c4_s = sym.pi / 24

    # w_1(tau; s) = pi * tau * (tau^4 - s^4) / (2 s^2) - 2 pi tau^3 ln(tau / s)
    w1 = sym.pi * tau * (tau ** 4 - s ** 4) / (2 * s ** 2) - 2 * sym.pi * (tau ** 3) * sym.log(tau / s)
    G1 = sym.simplify(w1 / (4 * c4_s * tau ** 3))
    assert sym.simplify(G1.subs(tau, s)) == 0
    assert sym.simplify(sym.diff(G1, tau).subs(tau, s)) == 0
    # -G1'(tau; s) * dtau = K_1(y) dy with tau = s * y^{1/4}, dtau = (s/4) y^{-3/4} dy
    K1_sym = sym.simplify((-sym.diff(G1, tau) * (s / 4) * (y ** sym.Rational(-3, 4))).subs(tau, s * (y ** sym.Rational(1, 4))))
    K1_target = -sym.Rational(3, 2) * ((sym.sqrt(y) - 1) ** 2) / (y ** sym.Rational(3, 2))
    assert sym.simplify(K1_sym - K1_target) == 0

    # Double-envelope convolution W_2(tau; s) = int_s^tau w_1(sp_var; s) * w_1(tau; sp_var) d sp_var
    w1_a = w1.subs(tau, sp_var)
    w1_b = w1.subs(s, sp_var)
    W2 = sym.simplify(sym.integrate(w1_a * w1_b, (sp_var, s, tau)))
    H1 = sym.simplify(W2 / (4 * c4_s * tau ** 3))
    H2 = sym.simplify(sym.diff(H1, tau) / (4 * c4_s * tau ** 3))
    for fn in (H1, sym.diff(H1, tau), H2, sym.diff(H2, tau)):
        assert sym.simplify(fn.subs(tau, s)) == 0
    K2_sym = sym.simplify((sym.diff(H2, tau) * (s / 4) * (y ** sym.Rational(-3, 4))).subs(tau, s * (y ** sym.Rational(1, 4))))
    K2_target = sym.Rational(3, 8) * (y ** 2 - 8 * (y ** sym.Rational(3, 2)) + 6 * y * sym.log(y) + 8 * sym.sqrt(y) - 1) / (y ** sym.Rational(5, 2))
    assert sym.simplify(K2_sym - K2_target) == 0

    # Step 2: Exact Mellin multipliers Phi_1(a), Phi_2(a) for Re(a) > -1/2
    a = sym.Symbol("a", positive=True)
    Phi1 = sym.factor(sym.expand_func(sym.integrate(y ** (-a - 1) * K1_target, (y, 1, sym.oo))))
    Phi2 = sym.factor(sym.expand_func(sym.integrate(y ** (-a - 1) * K2_target, (y, 1, sym.oo))))
    assert sym.simplify(Phi1 - (-3 / ((a + 1) * (2 * a + 1) * (2 * a + 3)))) == 0
    assert sym.simplify(Phi2 - (9 / ((a + 1) * (a + 2) * (2 * a + 1) * ((2 * a + 3) ** 2) * (2 * a + 5)))) == 0

    # Step 3: Exact positive rational identity on critical line a = -3/4 + i t, x = 16 t^2 >= 0
    t_s = sym.Symbol("t", real=True)
    x_s = sym.Symbol("x", nonnegative=True)
    M_tl = 1 + 2 * Phi1 + Phi2
    M_crit = M_tl.subs(a, -sym.Rational(3, 4) + sym.I * t_s)
    M_sq_minus_1 = sym.cancel(sym.expand(M_crit * sym.conjugate(M_crit)) - 1)
    M_sq_x = sym.cancel(M_sq_minus_1.subs(t_s, sym.sqrt(x_s) / 4))
    num_x, den_x = sym.fraction(sym.together(M_sq_x))
    num_poly = sym.Poly(sym.expand(num_x), x_s)
    assert num_poly.all_coeffs() == [576, 52992, 2431872, 30585600, 65365056]
    assert sym.simplify(den_x - ((x_s + 1) ** 2 * (x_s + 9) ** 2 * (x_s + 25) * (x_s + 49))) == 0
    # Strict monotonicity: d/dx |M_tl|^2 has all 8 numerator coefficients strictly negative after cancelling common factors
    dM_num, _ = sym.fraction(sym.cancel(sym.diff(M_sq_x, x_s)))
    dM_coeffs = sym.Poly(sym.expand(dM_num), x_s).all_coeffs()
    assert len(dM_coeffs) == 8 and all(c < 0 for c in dM_coeffs)
    peak_val = sym.simplify(1 + M_sq_x.subs(x_s, 0))
    assert peak_val == sym.Rational(808201, 1225)

    # Step 4: Numerical Mellin-Plancherel vs direct real-space verification for BDG, L=6, L=6*, M=7
    def solve_poly_q(extra_q: list[sym.Rational]) -> list[float]:
        L = 4 + len(extra_q)
        qs = sym.symbols("q0:4")
        qa = list(qs) + list(extra_q)
        eqs = [
            sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(L)), 0),
            sym.Eq(sum(qa[n] * sym.gamma(n + 1) for n in range(L)), 0),
            sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(L)), 0),
            sym.Eq(
                sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(L)),
                -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6)),
            ),
        ]
        sol = sym.solve(eqs, qs, dict=True)[0]
        return [float(sym.N(sol[s], 30)) for s in qs] + [float(v) for v in extra_q]

    q_BDG = solve_poly_q([])
    q_L6 = solve_poly_q([sym.Rational(14, 5), sym.Rational(-1, 5)])
    q_L6s = solve_poly_q([sym.Rational(22, 5), sym.Rational(-3, 10)])

    # M=7 R4 (c_{4,log} = 0) multi-scale kernel (exact benchmark parameters)
    lams_M7 = [0.1, 0.25, 0.6, 1.0, 2.0, 4.0, 8.0]
    free_M7 = [-79.53, 61.04]

    def col_ms(lam: float) -> np.ndarray:
        return np.array([lam ** -0.5, lam ** -1.0, lam ** -1.5, -(lam ** -1.5) * math.log(lam), lam ** -2.0])

    A5 = np.column_stack([col_ms(l) for l in lams_M7[:5]])
    rhs5 = np.array([0.0, 0.0, 0.0, -8.0 / (3.0 * math.sqrt(6.0)), 0.0]) - free_M7[0] * col_ms(lams_M7[5]) - free_M7[1] * col_ms(lams_M7[6])
    c_M7 = list(np.linalg.solve(A5, rhs5)) + free_M7

    def eval_M_tl_sq(t_val: float) -> float:
        xv = 16.0 * t_val * t_val
        num = (((576.0 * xv + 52992.0) * xv + 2431872.0) * xv + 30585600.0) * xv + 65365056.0
        den = ((xv + 1.0) ** 2) * ((xv + 9.0) ** 2) * (xv + 25.0) * (xv + 49.0)
        return 1.0 + num / den

    def mellin_C2(mode: str, params) -> tuple[float, float]:
        def MK_sq(t_val: float) -> float:
            a_c = complex(-0.75, t_val)
            if mode == "poly":
                val = sum(q * sp.gamma(a_c + n + 1.0) for n, q in enumerate(params))
            else:
                lams, cs = params
                g_a = sp.gamma(a_c + 1.0)
                val = g_a * sum(c_j * (lam_j ** (-(a_c + 1.0))) for lam_j, c_j in zip(lams, cs))
            return float(abs(val) ** 2)

        # Even in t -> integrate on [0, 30] * 2 / (4 pi) = 1 / (2 pi)
        c2_dir, _ = integrate.quad(lambda tv: MK_sq(tv) / (2.0 * math.pi), 0.0, 28.0, epsabs=1e-11, epsrel=1e-10, limit=300)
        c2_full, _ = integrate.quad(lambda tv: eval_M_tl_sq(tv) * MK_sq(tv) / (2.0 * math.pi), 0.0, 28.0, epsabs=1e-11, epsrel=1e-10, limit=300)
        return c2_dir, c2_full

    # Independent direct real-space cross-check for BDG: 0.5 * int_0^inf xi^{-1/2} g_full(xi)^2 dxi
    # Use z = ln(u / xi) >= 0 with cancellation-free Taylor series for K_2(e^z) when r = expm1(z/2) < 1e-2,
    # evaluated via composite Gauss-Legendre quadrature (zero QUADPACK warnings under -W error).
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)

    def gl_quad(func, a_lo: float, b_hi: float) -> float:
        mid = 0.5 * (a_lo + b_hi)
        half = 0.5 * (b_hi - a_lo)
        nodes = mid + half * gl_x
        return float(half * np.sum(gl_w * func(nodes)))

    def K_bdg_vec(xi_arr: np.ndarray) -> np.ndarray:
        return np.exp(-xi_arr) * (q_BDG[0] + xi_arr * (q_BDG[1] + xi_arr * (q_BDG[2] + xi_arr * q_BDG[3])))

    def K_ind_from_z(z_arr: np.ndarray) -> np.ndarray:
        r = np.expm1(0.5 * z_arr)
        sy = 1.0 + r
        yv = sy * sy
        k1 = -1.5 * (r * r) / (yv * sy)
        # Numerator of K_2: exact series sum_{k>=5} 24 (-1)^{k-1} / (k(k-1)(k-2)) r^k for small r
        num_small = np.zeros_like(r)
        for k_ord in range(5, 13):
            num_small += (24.0 * ((-1) ** (k_ord - 1)) / (k_ord * (k_ord - 1) * (k_ord - 2))) * (r ** k_ord)
        num_direct = yv * yv - 8.0 * yv * sy + 6.0 * yv * z_arr + 8.0 * sy - 1.0
        num_k2 = np.where(r < 2e-2, num_small, num_direct)
        k2 = 0.375 * num_k2 / (yv * yv * sy)
        return 2.0 * k1 + k2

    def g_full_bdg(xi: float) -> float:
        # int_1^inf K(xi y) K_ind(y) dy = int_0^inf K(xi e^z) K_ind(e^z) e^z dz
        z_max = math.log(max(45.0, xi + 40.0) / xi)
        ig = lambda z: K_bdg_vec(xi * np.exp(z)) * K_ind_from_z(z) * np.exp(z)
        splits = [0.0]
        for pt in (0.5, 2.5, 8.0, 20.0):
            if pt < z_max:
                splits.append(pt)
        splits.append(z_max)
        tot = float(K_bdg_vec(np.array([xi]))[0])
        for a_i, b_i in zip(splits[:-1], splits[1:]):
            tot += gl_quad(ig, a_i, b_i)
        return tot

    # Split (0, 1] via xi = exp(-2 v) (0.5 * xi^{-1/2} dxi = exp(-v) dv) and [1, 36] via xi = t^2
    part_small = (
        gl_quad(lambda v: np.exp(-v) * np.array([g_full_bdg(math.exp(-2.0 * float(vi))) ** 2 for vi in v]), 0.0, 6.0)
        + gl_quad(lambda v: np.exp(-v) * np.array([g_full_bdg(math.exp(-2.0 * float(vi))) ** 2 for vi in v]), 6.0, 24.0)
    )
    part_large = gl_quad(lambda t: np.array([g_full_bdg(float(ti) ** 2) ** 2 for ti in t]), 1.0, 6.0)
    c2_full_BDG_real = part_small + part_large

    kernels = {
        "BDG": ("poly", q_BDG),
        "L6": ("poly", q_L6),
        "L6s": ("poly", q_L6s),
        "M7": ("ms", (lams_M7, c_M7)),
    }
    res_kernels = {}
    for name, (md, par) in kernels.items():
        c2d, c2f = mellin_C2(md, par)
        res_kernels[name] = {"C2_direct": c2d, "C2_full": c2f, "amplification": c2f / c2d}

    rel_err_real_BDG = abs(c2_full_BDG_real - res_kernels["BDG"]["C2_full"]) / res_kernels["BDG"]["C2_full"]
    assert rel_err_real_BDG < 1e-5
    assert abs(res_kernels["BDG"]["amplification"] - 39.93) < 0.05
    assert abs(res_kernels["L6"]["amplification"] - 62.99) < 0.05
    assert abs(res_kernels["L6s"]["amplification"] - 59.79) < 0.05
    assert abs(res_kernels["M7"]["amplification"] - 64.68) < 0.05

    return {
        "K1_K2_Phi1_Phi2_symbolic_diff": 0,
        "M_tl_peak_exact": "808201/1225",
        "M_tl_peak_float": float(808201 / 1225),
        "monotone_decreasing_certified": True,
        "real_space_BDG_rel_err": rel_err_real_BDG,
        "kernels": res_kernels,
    }


def verify_noninterval_floor_and_boost_cutoff() -> dict:
    """Certify Theorem AA3b (non-interval 4-point action) and Theorem AI3b (H^3 boost-cutoff transition)."""
    # Step 1: Non-interval 4-point light-cone step Delta g_4^{full}(xi_s) = 10 (e^{-xi_s} - 2 J_1(xi_s) + J_2(xi_s))
    # Recall J_1(xi_s) = int_{s}^inf e^{-c4 tau^4} w_1(tau; s) dtau
    # With y = (tau/s)^4: w_1(tau; s) dtau = 4 c4 tau^3 G_1(tau; s) dtau = xi_s G_1(y) dy where
    # G_1(y) = 3 sqrt(y) - 3 / sqrt(y) - 3 ln(y).
    def J1_val(xi_s: float) -> float:
        val, _ = integrate.quad(
            lambda u: math.exp(-u) * (3.0 * math.sqrt(u / xi_s) - 3.0 / math.sqrt(u / xi_s) - 3.0 * math.log(u / xi_s)),
            xi_s, xi_s + 30.0, epsabs=1e-11, epsrel=1e-10, limit=200
        )
        return val

    # J_2(xi_s) = int_{xi_s}^inf e^{-u} [W_2(tau; s) / (4 c4 tau^3)] du? Wait: d(c4 tau^4) = 4 c4 tau^3 dtau,
    # so J_2(xi_s) = int_s^inf e^{-c4 tau^4} W_2(tau; s) dtau = int_{xi_s}^inf e^{-u} H_1(tau; s) du!
    # Using exact symbolic H_1(y) = W_2 / (4 c4 tau^3):
    # Compute H_1(y) symbolically once!
    s_sym, tau_sym, sp_sym, y_sym = sym.symbols("s tau sp_var y", positive=True)
    c4_s = sym.pi / 24
    w1_s = sym.pi * tau_sym * (tau_sym ** 4 - s_sym ** 4) / (2 * s_sym ** 2) - 2 * sym.pi * (tau_sym ** 3) * sym.log(tau_sym / s_sym)
    W2_s = sym.integrate(w1_s.subs(tau_sym, sp_sym) * w1_s.subs(s_sym, sp_sym), (sp_sym, s_sym, tau_sym))
    H1_y = sym.simplify((W2_s / (4 * c4_s * tau_sym ** 3)).subs(tau_sym, s_sym * (y_sym ** sym.Rational(1, 4))).subs(s_sym, 1))
    # Note W2 has dimension s^8, divided by tau^3 gives s^5? Wait: W2 = int w1(s';s) w1(tau;s') ds':
    # w1 has dim s^3, so W2 has dim s^7; divided by tau^3 gives dim s^4 = xi_s / c4!
    # Let's include c4_s properly: W2(tau; s) dtau = (W2 / (4 c4 tau^3)) d(c4 tau^4), where W2 / (4 c4 tau^3) = (s^4) * f_H1(y) = (xi_s / c4) * f_H1(y)!
    H1_fn = sym.lambdify(y_sym, sym.expand(H1_y).evalf(20), "math")

    def J2_val(xi_s: float) -> float:
        pref = xi_s / C4
        val, _ = integrate.quad(
            lambda u: math.exp(-u) * pref * float(H1_fn(float(u / xi_s))),
            xi_s, xi_s + 30.0, epsabs=1e-11, epsrel=1e-10, limit=200
        )
        return val

    step_ratios = {}
    for xi_t in (0.5, 1.0, 2.0, 4.0, 6.0):
        dg = 10.0 * (math.exp(-xi_t) - 2.0 * J1_val(xi_t) + J2_val(xi_t))
        ratio = dg / (10.0 * math.exp(-xi_t))
        step_ratios[str(xi_t)] = ratio
        assert ratio > 0.50
    assert abs(step_ratios["0.5"] - 0.5413) < 2e-3
    assert abs(step_ratios["6.0"] - 0.9966) < 2e-3

    # Real 4D diamond MC for S_{non-int}^{(4)} = 9 N_{2,chain} - N_{2,anti} at N = 80, 160, 320
    rng = np.random.default_rng(20260402)
    mc_nonint = {}
    for N_mc, M_tr in ((80, 40), (160, 35), (320, 25)):
        vals = []
        p_ch_list = []
        for _ in range(M_tr):
            u = 1.0 - (rng.random(N_mc) ** 0.25)
            t = 0.5 * np.where(rng.random(N_mc) < 0.5, -1.0, 1.0) * u
            r = (0.5 - np.abs(t)) * (rng.random(N_mc) ** (1.0 / 3.0))
            zd = 2.0 * rng.random(N_mc) - 1.0
            ph = 2.0 * math.pi * rng.random(N_mc)
            st = np.sqrt(np.maximum(0.0, 1.0 - zd * zd))
            pts = np.column_stack([t, r * st * np.cos(ph), r * st * np.sin(ph), r * zd])
            pts = pts[np.argsort(pts[:, 0])]
            dt = pts[None, :, 0] - pts[:, None, 0]
            dx2 = np.sum((pts[None, :, 1:] - pts[:, None, 1:]) ** 2, axis=2)
            C = ((dt > 0.0) & (dt * dt > dx2)).astype(np.int32)
            iv = C @ C
            pairs = np.argwhere((C == 1) & (iv == 2))
            n_ch = 0
            n_tot = len(pairs)
            for i, j in pairs:
                mids = np.flatnonzero((C[i, :] == 1) & (C[:, j] == 1))
                if C[mids[0], mids[1]] == 1:
                    n_ch += 1
            n_anti = n_tot - n_ch
            vals.append(9 * n_ch - n_anti)
            if n_tot > 0:
                p_ch_list.append(n_ch / n_tot)
        arr = np.array(vals, dtype=float)
        mc_nonint[N_mc] = {
            "mean": float(np.mean(arr)),
            "var": float(np.var(arr, ddof=1)),
            "p_chain": float(np.mean(p_ch_list)),
        }
    slope_nonint = math.log(mc_nonint[320]["var"] / mc_nonint[80]["var"]) / math.log(4.0)
    assert slope_nonint > 1.50
    assert abs(mc_nonint[320]["p_chain"] - 0.10) < 0.02

    # Step 2: Exact H^3 boost-cutoff ball volume and 4D overlap second-chaos variance transition (Theorem AI3b)
    c_s, b_s = sym.symbols("c_max beta", positive=True)
    vol_H3 = sym.simplify(4 * sym.pi * sym.integrate(sym.sinh(b_s) ** 2, (b_s, 0, sym.acosh(c_s))))
    vol_target = 2 * sym.pi * (c_s * sym.sqrt(c_s ** 2 - 1) - sym.acosh(c_s))
    assert sym.simplify(vol_H3.rewrite(sym.log) - vol_target.rewrite(sym.log)) == 0

    # Exact 4D overlap second-chaos integral for fixed s = 1 (characteristic scale xi_s ~ 1):
    # I_ov(T; c_max) = 4 pi int_0^{min(beta_max(T), acosh(c_max))} sinh^2(beta) * c4 * (T^2 - 2 T cosh(beta) + 1)^2 dbeta
    # where beta_max(T) = ln(T) (exact support T - cosh(beta) > sinh(beta) <=> e^beta < T).
    def exact_overlap_var(N_val: float, c_max: float | None) -> float:
        T = (N_val / C4) ** 0.25
        b_upper = math.log(T) if c_max is None else min(math.log(T), math.acosh(c_max))
        if b_upper <= 0.0:
            return 0.0
        val, _ = integrate.quad(
            lambda b: 4.0 * math.pi * (math.sinh(b) ** 2) * C4 * ((T * T - 2.0 * T * math.cosh(b) + 1.0) ** 2),
            0.0, b_upper, epsabs=1e-10, epsrel=1e-10, limit=250
        )
        return val

    N_ov_grid = [1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12]
    var_inf = [exact_overlap_var(nv, None) for nv in N_ov_grid]
    var_c5 = [exact_overlap_var(nv, 5.0) for nv in N_ov_grid]
    var_c15 = [exact_overlap_var(nv, 1.5) for nv in N_ov_grid]

    slope_inf = math.log(var_inf[-1] / var_inf[4]) / math.log(N_ov_grid[-1] / N_ov_grid[4])
    slope_c5 = math.log(var_c5[-1] / var_c5[4]) / math.log(N_ov_grid[-1] / N_ov_grid[4])
    slope_c15 = math.log(var_c15[-1] / var_c15[4]) / math.log(N_ov_grid[-1] / N_ov_grid[4])
    assert abs(slope_inf - 1.500) < 0.005
    assert abs(slope_c5 - 1.000) < 0.02
    assert abs(slope_c15 - 1.000) < 0.01

    return {
        "step_ratios_Delta_g4": step_ratios,
        "mc_nonint_4pt": mc_nonint,
        "mc_nonint_slope": slope_nonint,
        "vol_H3_symbolic_diff": 0,
        "N_ov_grid": N_ov_grid,
        "var_inf": var_inf,
        "var_c5": var_c5,
        "var_c15": var_c15,
        "slope_Lorentz_inv": slope_inf,
        "slope_cmax_5p0": slope_c5,
        "slope_cmax_1p5": slope_c15,
    }


def make_figure_3(mel_cert: dict, bc_cert: dict) -> None:
    """Generate publication-grade 2-panel Figure 3 for Paper III."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "mathtext.fontset": "cm",
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a): Universal Mellin-Plancherel multiplier |M_tl(-3/4 + i t)|^2 > 1 + kernel amplification inset
    ax = axes[0]
    t_grid = np.linspace(0.0, 4.0, 300)
    xv = 16.0 * t_grid * t_grid
    m_sq = 1.0 + ((((576.0 * xv + 52992.0) * xv + 2431872.0) * xv + 30585600.0) * xv + 65365056.0) / (
        ((xv + 1.0) ** 2) * ((xv + 9.0) ** 2) * (xv + 25.0) * (xv + 49.0)
    )
    ax.semilogy(t_grid, m_sq, color="#c0392b", lw=2.0, label=r"$|M_{\mathrm{tl}}(-\frac{3}{4}+\mathrm{i}t)|^2$ (strictly $> 1$)")
    ax.axhline(1.0, color="#333333", lw=1.0, ls="--", label=r"Direct-only baseline ($1$)")
    ax.fill_between(t_grid, 1.0, m_sq, color="#c0392b", alpha=0.14)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.7, 1200.0)
    ax.set_xlabel(r"Critical-line frequency $t$ ($a = -\frac{3}{4} + \mathrm{i}t$)")
    ax.set_ylabel(r"Mellin--Plancherel multiplier $|M_{\mathrm{tl}}|^2$")
    ax.set_title(r"(a) Universal 2nd-order Wiener--It\^o chaos enhancement")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # Inset bar chart of amplification factors across 4 kernels
    ins = ax.inset_axes([0.46, 0.20, 0.48, 0.40])
    names = ["BDG", r"$L=6$", r"$L=6^*$", r"$M=7$"]
    amps = [mel_cert["kernels"][k]["amplification"] for k in ("BDG", "L6", "L6s", "M7")]
    x_pos = np.arange(len(names))
    bars = ins.bar(x_pos, amps, color=["#1f4e79", "#2e7d32", "#c0392b", "#8e44ad"], width=0.58)
    ins.set_xticks(x_pos)
    ins.set_xticklabels(names)
    for b, a_v in zip(bars, amps):
        ins.text(b.get_x() + b.get_width() / 2.0, a_v + 2.0, f"{a_v:.1f}x", ha="center", va="bottom", fontsize=6.8)
    ins.set_ylim(0, 82)
    ins.set_title(r"$C_2^{\mathrm{tl,full}} / C_2^{\mathrm{dir}}$", fontsize=7.6)
    ins.tick_params(labelsize=7.0)
    ins.grid(True, axis="y", alpha=0.25)

    # Panel (b): Lorentz-invariant Theta(N^{3/2}) vs boost-cutoff extensive O(c_max^2 N) transition
    ax = axes[1]
    Ng = np.array(bc_cert["N_ov_grid"])
    ax.loglog(Ng, bc_cert["var_inf"], "o-", color="#c0392b", lw=1.9, ms=4.0,
              label=rf"Lorentz-invariant ($c_{{\max}}=\infty$, slope {bc_cert['slope_Lorentz_inv']:.3f})")
    ax.loglog(Ng, bc_cert["var_c5"], "s--", color="#1f4e79", lw=1.7, ms=4.0,
              label=rf"Boost cutoff $c_{{\max}}=5.0$ (slope {bc_cert['slope_cmax_5p0']:.3f})")
    ax.loglog(Ng, bc_cert["var_c15"], "^-.", color="#2e7d32", lw=1.7, ms=4.0,
              label=rf"Boost cutoff $c_{{\max}}=1.5$ (slope {bc_cert['slope_cmax_1p5']:.3f})")
    ax.set_xlabel(r"Causal diamond cardinality $N$")
    ax.set_ylabel(r"Exact 4D overlap 2nd-chaos integral ($s=1$)")
    ax.set_title(r"(b) Boost-cutoff variance transition $\Theta(N^{3/2}) \to O(c_{\max}^2 N)$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig3_chaos_mellin_and_boost_cutoff.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    mel = verify_mellin_plancherel_enhancement()
    bc = verify_noninterval_floor_and_boost_cutoff()
    make_figure_3(mel, bc)

    summary = {
        "mellin_plancherel": mel,
        "noninterval_and_boost_cutoff": {
            k: v for k, v in bc.items() if k not in ("N_ov_grid", "var_inf", "var_c5", "var_c15")
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_chaos_mellin_and_boost_cutoff.py: ALL CHECKS PASSED")
    print(f"  Amplifications: BDG={mel['kernels']['BDG']['amplification']:.2f}x, L6*={mel['kernels']['L6s']['amplification']:.2f}x, M7={mel['kernels']['M7']['amplification']:.2f}x")
    print(f"  Non-interval MC slope={bc['mc_nonint_slope']:.3f}; Overlap slopes: inf={bc['slope_Lorentz_inv']:.4f}, c=5:{bc['slope_cmax_5p0']:.4f}, c=1.5:{bc['slope_cmax_1p5']:.4f}")


if __name__ == "__main__":
    main()
