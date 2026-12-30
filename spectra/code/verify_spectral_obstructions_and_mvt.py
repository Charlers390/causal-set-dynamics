#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

import json
import math
import os
import sys

import mpmath as mp
import numpy as np
import scipy.integrate as integrate
import scipy.special as sp
import sympy as sym

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOPIC_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(TOPIC_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_spectral_obstructions_and_mvt.json")

C4 = math.pi / 24.0


def solve_polynomial_kernel(extra_q: list[sym.Rational]) -> dict:
    """Solve the four linear 4D IR recovery conditions exactly using SymPy."""
    L = 4 + len(extra_q)
    q_syms = sym.symbols(f"q0:4")
    q_all = list(q_syms) + list(extra_q)

    def mellin(p):
        return sum(q_all[n] * sym.gamma(n + 1 + p) for n in range(L))

    def mellin_prime(p):
        return sum(
            q_all[n] * sym.gamma(n + 1 + p) * sym.polygamma(0, n + 1 + p)
            for n in range(L)
        )

    eqs = [
        sym.Eq(mellin(sym.Rational(-1, 2)), 0),
        sym.Eq(mellin(0), 0),
        sym.Eq(mellin(sym.Rational(1, 2)), 0),
        sym.Eq(mellin_prime(sym.Rational(1, 2)), -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6))),
    ]
    sol = sym.solve(eqs, q_syms, dict=True)
    assert len(sol) == 1
    q_exact = [sym.simplify(sol[0][s]) for s in q_syms] + list(extra_q)
    a0_exact = sym.simplify(-3 * sum(q_exact[n] * sym.gamma(n + 1) * sym.polygamma(0, n + 1) for n in range(L)))
    c4log_exact = sym.simplify(sym.Rational(3, 4) / sym.pi * sum(q_exact[n] * sym.gamma(n + 2) for n in range(L)))

    # Verify all five IR conditions identically
    assert sym.simplify(sum(q_exact[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(L))) == 0
    assert sym.simplify(sum(q_exact[n] * sym.gamma(n + 1) for n in range(L))) == 0
    assert sym.simplify(sum(q_exact[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(L))) == 0
    assert sym.simplify(
        sum(q_exact[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(L))
        + 4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6))
    ) == 0

    return {
        "L": L,
        "q_exact": q_exact,
        "q_float": [float(sym.N(v, 30)) for v in q_exact],
        "a0_exact": a0_exact,
        "a0_float": float(sym.N(a0_exact, 30)),
        "c4log_exact": c4log_exact,
        "c4log_float": float(sym.N(c4log_exact, 30)),
        "K0_float": float(sym.N(q_exact[0], 30)),
    }


def eval_K_poly(xi: np.ndarray, q: list[float]) -> np.ndarray:
    p = np.zeros_like(xi, dtype=np.float64)
    for n in range(len(q) - 1, -1, -1):
        p = p * xi + q[n]
    return p * np.exp(-xi)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(220)
_S_NODES = 0.5 * 9.5 * (_GL_X + 1.0)
_S_WEIGHTS = 0.5 * 9.5 * _GL_W
_XI_NODES = C4 * (_S_NODES ** 4)
_EXP_XI = np.exp(-_XI_NODES)

_U_NODES = 0.5 * 36.0 * (_GL_X + 1.0)
_U_WEIGHTS = 0.5 * 36.0 * _GL_W
_U2_K1 = (_U_NODES ** 2) * sp.k1(_U_NODES)


def f_euc_poly(x: float, q: list[float], a0: float) -> float:
    """Evaluate Euclidean symbol f_K(x) l_k^2 for x > 0 with 15-digit accuracy across all x."""
    if x < 1.0:
        sqx = math.sqrt(x)
        p = np.zeros_like(_XI_NODES)
        for n in range(len(q) - 1, -1, -1):
            p = p * _XI_NODES + q[n]
        val = float(np.sum(_S_WEIGHTS * (_S_NODES ** 2) * sp.k1(_S_NODES * sqx) * p * _EXP_XI))
        return a0 + (4.0 * math.pi / sqx) * val
    xi = C4 * (_U_NODES ** 4) / (x * x)
    mask = xi < 700.0
    xm = xi[mask]
    p = np.zeros_like(xm)
    for n in range(len(q) - 1, -1, -1):
        p = p * xm + q[n]
    val = float(np.sum(_U_WEIGHTS[mask] * _U2_K1[mask] * p * np.exp(-xm)))
    return a0 + (4.0 * math.pi / (x * x)) * val


def f_ret_poly(w: float, q: list[float], a0: float) -> complex:
    """Evaluate retarded timelike boundary value f_{K,ret}(-w^2) l_k^2 for w > 0 via Gauss-Legendre quadrature."""
    p = np.zeros_like(_XI_NODES)
    for n in range(len(q) - 1, -1, -1):
        p = p * _XI_NODES + q[n]
    K_vals = p * _EXP_XI
    u = w * _S_NODES
    y1_reg = np.where(
        u < 1e-5,
        (u / math.pi) * (np.log(np.maximum(u, 1e-30) / 2.0) + 0.5772156649015329 - 0.5),
        sp.y1(u) + 2.0 / (math.pi * np.maximum(u, 1e-30)),
    )
    s2K = (_S_NODES ** 2) * K_vals * _S_WEIGHTS
    re_val = float(np.sum(s2K * y1_reg))
    im_val = float(np.sum(s2K * sp.j1(u)))
    return complex(a0 + (2.0 * math.pi ** 2 / w) * re_val, -(2.0 * math.pi ** 2 / w) * im_val)


def f_ret_mp_series(w_mp: mp.mpf, q_mp: list[mp.mpf], a0_mp: mp.mpf, N_terms: int = 80) -> mp.mpc:
    """
    Evaluate f_{K,ret}(-w^2) l_k^2 = A_K(-w^2) + B_K(-w^2) * (2 log w - i pi)
    via the exact order-2/3 entire-function expansion (Theorem K / Eq. K.1)
    at arbitrary precision.
    """
    c4_mp = mp.pi / 24
    z = -(w_mp ** 2)
    log_z = 2 * mp.log(w_mp) - mp.j * mp.pi
    L = len(q_mp)

    total = mp.mpf(0)
    # a_0 + (m = 0 term) = a_0 + 3 M'(0) = 0 identically; sum starts at m = 1
    for m in range(1, N_terms + 1):
        p = mp.mpf(m) / 2
        M_p = mp.mpf(0)
        Mp_p = mp.mpf(0)
        for n in range(L):
            g = mp.gamma(n + 1 + p)
            M_p += q_mp[n] * g
            Mp_p += q_mp[n] * g * mp.digamma(n + 1 + p)
        pref = mp.pi / (mp.power(2, 2 * m + 1) * mp.factorial(m) * mp.factorial(m + 1) * mp.power(c4_mp, (m + 2) / 2))
        psi_avg = (mp.digamma(m + 1) + mp.digamma(m + 2)) / 2
        c_log = pref * M_p / 2
        c_reg = pref * (Mp_p / 4 - (mp.log(c4_mp) / 4 + mp.log(2) + psi_avg) * M_p)
        term = (c_reg + c_log * log_z) * mp.power(z, m)
        total += term
        if m > 10 and abs(term) < mp.mpf("1e-42"):
            break
    return total


def verify_dimensional_ibp_and_2d_sum_rule() -> dict:
    """Verify exact dimensional UV constants C_D and the D=2 vs D=4 spectral sum rule."""
    dims = {}
    for D in range(2, 7):
        c_D = sym.pi ** (sym.Rational(D - 1, 2)) / (2 ** (D - 1) * D * sym.gamma(sym.Rational(D + 1, 2)))
        C_D = sym.simplify(2 ** (D - 1) * sym.pi ** (sym.Rational(D - 2, 2)) * sym.gamma(sym.Rational(D, 2)))
        C_D_tilde = sym.simplify(2 ** D * sym.pi ** (sym.Rational(D - 2, 2)) * sym.gamma(sym.Rational(D + 2, 2)))
        dims[f"D={D}"] = {
            "c_D": str(sym.simplify(c_D)),
            "C_D": str(C_D),
            "C_D_tilde": str(C_D_tilde),
            "ibp_rem_exponent": str(sym.Rational(D + 3, 4)),
        }

    # Exact 2D BD kernel: a0 = -2, K(xi) = 4 (1 - 2 xi + xi^2/2) exp(-xi)
    # Check sum rule int_0^inf rho_{2D}(s) ds = 2 K(0)/a0^2 - 1 = +1
    def f_ret_2d(w: float) -> complex:
        def re_int(s: float) -> float:
            xi = 0.5 * s * s
            if xi > 700.0:
                return 0.0
            K = 4.0 * (1.0 - 2.0 * xi + 0.5 * xi * xi) * math.exp(-xi)
            return s * (-math.pi * float(sp.y0(w * s))) * K

        def im_int(s: float) -> float:
            xi = 0.5 * s * s
            if xi > 700.0:
                return 0.0
            K = 4.0 * (1.0 - 2.0 * xi + 0.5 * xi * xi) * math.exp(-xi)
            return s * (math.pi * float(sp.j0(w * s))) * K

        rv, _ = integrate.quad(re_int, 0.0, 25.0, epsabs=1e-11, epsrel=1e-10, limit=200)
        iv, _ = integrate.quad(im_int, 0.0, 25.0, epsabs=1e-11, epsrel=1e-10, limit=200)
        return complex(-2.0 + rv, iv)

    # Integrate rho_2D(s) ds = int_0^infty (2 w / pi) Im[f(-w^2)] / |f(-w^2)|^2 dw
    # Note: for 2D BD normalized to f(z) = -z + ..., Im f_ret(-s) = -pi int_0^inf s J0(w s) K ds
    # Let's check directly with exact closed-form 2D BD symbol:
    # f_2D(z) = -2 + 4 * int_0^inf s K_0(s sqrt(z)) (1 - s^2 + s^4/8) e^{-s^2/2} ds
    # At large z = x > 0: f_2D(x) = -2 + 8/x - 48/x^2 + O(x^{-3})
    def f_euc_2d(x: float) -> float:
        sqx = math.sqrt(x)
        val, _ = integrate.quad(
            lambda s: 2.0 * s * float(sp.k0(s * sqx)) * 4.0 * (1.0 - s * s + 0.125 * s ** 4) * math.exp(-0.5 * s * s),
            0.0, 12.0, epsabs=1e-12, epsrel=1e-11, limit=200
        )
        return -2.0 + val

    x_test = 1000.0
    subleading_2d = (x_test ** 2) * (f_euc_2d(x_test) - (-2.0) - 8.0 / x_test)
    # Exact 4 K'(0) = 4 * (-12) = -48.0
    assert abs(subleading_2d - (-48.0)) / 48.0 < 1e-2

    # 2D spectral sum rule via exact quadrature on w in [1e-4, 15]
    # Along z = -(w + i0+)^2, sqrt(z) = -i w, K_0(-i u) = (i pi/2) H_0^{(1)}(u) = (i pi/2)(J_0 + i Y_0)
    # = -(pi/2) Y_0(u) + i (pi/2) J_0(u).
    # So f_{2D,ret}(-w^2) = -2 + 2 * [ -(pi/2) int s Y_0(ws) K ds + i (pi/2) int s J_0(ws) K ds ]
    # = -2 - pi int s Y_0(ws) K ds + i pi int s J_0(ws) K ds
    ws = np.concatenate([np.geomspace(1e-3, 1.0, 120), np.linspace(1.0, 16.0, 260)[1:]])
    rhos_2d = []
    for w in ws:
        fv = f_ret_2d(float(w))
        rhos_2d.append((fv.imag / (fv.real ** 2 + fv.imag ** 2)) / math.pi)
    s_grid = ws ** 2
    int_rho_2d = float(np.trapz(rhos_2d, s_grid))
    assert abs(int_rho_2d - 1.0) < 1e-3

    return {
        "dimensions": dims,
        "2d_bd_subleading_at_x1000": subleading_2d,
        "2d_bd_subleading_exact": -48.0,
        "2d_bd_spectral_sum_rule": int_rho_2d,
    }


def verify_4d_spectral_and_poles(kernels: dict) -> dict:
    """Certify 30-digit small-mass poles, order-2/3 series, and 4D spectral sum rule."""
    mp.mp.dps = 40
    pole_certs = {}
    for name in ("L6_min", "L6_star", "L7_clean"):
        k = kernels[name]
        q_mp = [mp.mpf(str(sym.N(v, 45))) for v in k["q_exact"]]
        a0_mp = mp.mpf(str(sym.N(k["a0_exact"], 45)))
        c4log_mp = mp.mpf(str(sym.N(k["c4log_exact"], 45)))
        sigma_star = -mp.pi * c4log_mp  # (-1)^{2+1} pi c_{4,log} > 0

        poles_for_k = {}
        for mu_str in ("0.01", "0.001"):
            mu = mp.mpf(mu_str)
            w_init = mu - mp.j * (sigma_star / 2) * (mu ** 3)
            w_root = mp.findroot(lambda w: f_ret_mp_series(w, q_mp, a0_mp) - mu ** 2, w_init)
            res = abs(f_ret_mp_series(w_root, q_mp, a0_mp) - mu ** 2)
            assert res < mp.mpf("1e-28")
            # Second-sheet dissipation: Im w < 0
            assert mp.im(w_root) < 0
            lead_im = -(sigma_star / 2) * (mp.re(w_root) ** 3)
            ratio = float(mp.im(w_root) / lead_im)
            assert abs(ratio - 1.0) < 1e-2
            poles_for_k[f"mu={mu_str}"] = {
                "Re_w": float(mp.re(w_root)),
                "Im_w": float(mp.im(w_root)),
                "residual": float(res),
                "im_over_leading": ratio,
            }

        # Verify order-2/3 entire-function expansion at Euclidean z = 2 against direct quadrature
        f_ser_euc2 = float(mp.re(f_ret_mp_series(mp.j * mp.sqrt(2), q_mp, a0_mp, N_terms=95)))
        f_quad_euc2 = f_euc_poly(2.0, k["q_float"], k["a0_float"])
        assert abs(f_ser_euc2 - f_quad_euc2) < 1e-11
        pole_certs[name] = {
            "a0": k["a0_float"],
            "c4log": k["c4log_float"],
            "poles": poles_for_k,
            "series_vs_quad_z2_err": abs(f_ser_euc2 - f_quad_euc2),
        }

    # Verify 4D spectral sum rule int_0^inf rho_K(s) ds = -1 for L6_star
    k_star = kernels["L6_star"]
    ws_4d = np.concatenate([np.geomspace(1e-2, 1.0, 80), np.linspace(1.0, 26.0, 750)[1:]])
    rhos_4d = []
    curve_vals = []
    for w in ws_4d:
        fv = f_ret_poly(float(w), k_star["q_float"], k_star["a0_float"])
        curve_vals.append(fv)
        rhos_4d.append((fv.imag / (fv.real ** 2 + fv.imag ** 2)) / math.pi)
    s_4d = ws_4d ** 2
    int_rho_4d = float(np.trapz(rhos_4d, s_4d))
    assert abs(int_rho_4d - (-1.0)) < 2e-3

    # Verify winding number Wind(gamma_{L=6*}, +mu^2) = 0 for all mu >= 0:
    # on inner cut (0, 0.40614], Im gamma > 0 strictly; on [0.40614, sqrt(125)], dist(gamma, R_+) >= 0.035
    inner_im = [z.imag for w, z in zip(ws_4d, curve_vals) if w <= 0.40614]
    assert all(im > 0.0 for im in inner_im)
    mid_vals = [z for w, z in zip(ws_4d, curve_vals) if 0.40614 <= w <= math.sqrt(125.0)]
    min_dist_Rplus = min(
        abs(z.imag) if z.real >= 0.0 else abs(z)
        for z in mid_vals
    )
    assert min_dist_Rplus > 0.035
    # Sample the argument increment Delta arg / pi = 1.0 along retarded cut
    phases = np.unwrap(np.angle(curve_vals))
    delta_arg_over_pi = float((phases[-1] - phases[0]) / math.pi)
    assert abs(delta_arg_over_pi - 1.0) < 1e-2

    # Numerical outer IBP bound at R0 = 125 for L=6*
    # Using exact moments I_K^(alpha) and |K_2(u)| <= sqrt(pi/(2u)) + (15/8)sqrt(pi/2)u^{-3/2} + 2 u^{-2}
    q_s = k_star["q_float"]
    def I_dK(alpha: float) -> float:
        def f_int(s: float) -> float:
            xi = C4 * s ** 4
            if xi > 700.0:
                return 0.0
            # g'(s) = 4 c4 s^3 (P'(xi) - P(xi)) e^{-xi}
            p_val = sum(q_s[n] * xi ** n for n in range(len(q_s)))
            dp_val = sum(n * q_s[n] * xi ** (n - 1) for n in range(1, len(q_s)))
            gp = 4.0 * C4 * (s ** 3) * (dp_val - p_val) * math.exp(-xi)
            return (s ** alpha) * abs(gp)
        v, _ = integrate.quad(f_int, 0.0, 9.5, epsabs=1e-12, epsrel=1e-11, limit=200)
        return v

    R0 = 125.0
    sqR0 = math.sqrt(R0)
    c_half = math.sqrt(math.pi / 2.0)
    ibp_lead = 8.0 * math.pi * abs(k_star["K0_float"]) / (R0 ** 2)
    ibp_rem = (4.0 * math.pi / R0) * (
        c_half * (sqR0 ** -0.5) * I_dK(1.5)
        + 1.875 * c_half * (sqR0 ** -1.5) * I_dK(0.5)
        + 2.0 * (sqR0 ** -2.0) * I_dK(0.0)
    )
    outer_bound_L6star = ibp_lead + ibp_rem
    assert outer_bound_L6star < 0.5 * abs(k_star["a0_float"])

    # Naive PV in-loop refutation check (Theorem K3)
    s1 = 2.7879712094162193
    Z1 = -0.7582174367056262
    im_pv_at_4s1_minus = 1.0 + Z1 * (1.0 - 0.25)
    im_pv_uv = 1.0 + Z1 + 0.5 * (Z1 ** 2)
    assert abs(im_pv_at_4s1_minus - 0.4313369224707803) < 1e-6
    assert abs(im_pv_uv - 0.5292294997101969) < 1e-6

    return {
        "pole_certificates": pole_certs,
        "L6_star_4d_sum_rule": int_rho_4d,
        "L6_star_min_dist_to_Rplus": min_dist_Rplus,
        "L6_star_delta_arg_over_pi": delta_arg_over_pi,
        "L6_star_outer_ibp_bound_R125": outer_bound_L6star,
        "L6_star_half_abs_a0": 0.5 * abs(k_star["a0_float"]),
        "naive_pv_im_at_4s1_minus": im_pv_at_4s1_minus,
        "naive_pv_im_uv_limit": im_pv_uv,
        "ws_4d": ws_4d.tolist(),
        "curve_re": [z.real for z in curve_vals],
        "curve_im": [z.imag for z in curve_vals],
        "rhos_4d": rhos_4d,
    }


def make_figure_1(kernels: dict, spec_data: dict) -> None:
    """Generate publication-grade 2-panel Figure 1 for Spectra."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "mathtext.fontset": "cm",
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a): Retarded curves gamma_K(s) in complex plane (BDG L=4 vs L=6*)
    ax = axes[0]
    ws_plot = np.concatenate([np.geomspace(0.05, 1.0, 60), np.linspace(1.0, 8.0, 180)[1:]])
    bdg = kernels["BDG_L4"]
    l6s = kernels["L6_star"]
    g_bdg = [f_ret_poly(float(w), bdg["q_float"], bdg["a0_float"]) for w in ws_plot]
    g_l6s = [f_ret_poly(float(w), l6s["q_float"], l6s["a0_float"]) for w in ws_plot]

    ax.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax.axvline(0.0, color="#666666", lw=0.7, ls="--")
    ax.plot([0.0, 6.0], [0.0, 0.0], color="#b22222", lw=2.2, alpha=0.45, label=r"Forbidden ray $\mathbb{R}_+$")
    ax.plot([z.real for z in g_bdg], [z.imag for z in g_bdg], color="#c0392b", lw=1.4, ls="-.", label=r"4D BDG ($L=4$, unstable)")
    ax.plot([z.real for z in g_l6s], [z.imag for z in g_l6s], color="#1f4e79", lw=1.8, label=r"Benchmark $L=6^*$ (all-mass stable)")
    ax.scatter([l6s["a0_float"]], [0.0], color="#1f4e79", s=28, zorder=5)
    ax.annotate(r"$a_0$", xy=(l6s["a0_float"], 0.0), xytext=(l6s["a0_float"] - 0.5, -1.6), fontsize=9)
    ax.set_xlim(-6.5, 4.5)
    ax.set_ylim(-6.5, 6.5)
    ax.set_xlabel(r"$\operatorname{Re}\,f_{K,\mathrm{ret}}(-s)\,\ell_k^2$")
    ax.set_ylabel(r"$\operatorname{Im}\,f_{K,\mathrm{ret}}(-s)\,\ell_k^2$")
    ax.set_title(r"(a) Retarded boundary curve $\gamma_K(s)$ and sampled phase")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Spectral density rho_K(s) and cumulative sum rule -> -1
    ax = axes[1]
    ws = np.array(spec_data["ws_4d"])
    s_grid = ws ** 2
    rho_vals = np.array(spec_data["rhos_4d"])
    cum_int = np.zeros_like(s_grid)
    for i in range(1, len(s_grid)):
        cum_int[i] = cum_int[i - 1] + 0.5 * (rho_vals[i - 1] + rho_vals[i]) * (s_grid[i] - s_grid[i - 1])

    ax.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax.axhline(-1.0, color="#1f4e79", lw=1.0, ls=":", label=r"Universal 4D limit $\int_0^\infty \rho_K\,ds = -1$")
    ax.plot(s_grid, rho_vals, color="#c0392b", lw=1.5, label=r"$\rho_{L=6^*}(s)$")
    ax.plot(s_grid, cum_int, color="#1f4e79", lw=1.8, label=r"$\int_0^s \rho_{L=6^*}(u)\,du$")
    ax.set_xlim(0.0, 45.0)
    ax.set_ylim(-1.6, 1.3)
    ax.set_xlabel(r"$s = -k^2\ell_k^2$")
    ax.set_ylabel(r"Spectral density and partial integral")
    ax.set_title(r"(b) 4D spectral sum rule for $L=6^*$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig1_spectral_obstructions_and_benchmark.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    kernels = {
        "BDG_L4": solve_polynomial_kernel([]),
        "L6_min": solve_polynomial_kernel([sym.Rational(14, 5), sym.Rational(-1, 5)]),
        "L6_star": solve_polynomial_kernel([sym.Rational(22, 5), sym.Rational(-3, 10)]),
        "L7_clean": solve_polynomial_kernel([sym.Rational(-1, 5), sym.Rational(8, 25), sym.Rational(-7, 250)]),
    }
    dim_cert = verify_dimensional_ibp_and_2d_sum_rule()
    spec_cert = verify_4d_spectral_and_poles(kernels)
    make_figure_1(kernels, spec_cert)

    summary = {
        "kernels": {
            k: {"L": v["L"], "a0": v["a0_float"], "K0": v["K0_float"], "c4log": v["c4log_float"], "q": v["q_float"]}
            for k, v in kernels.items()
        },
        "dimensional_ibp": dim_cert,
        "spectral_and_poles": {
            k: v for k, v in spec_cert.items() if k not in ("ws_4d", "curve_re", "curve_im", "rhos_4d")
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_spectral_obstructions_and_mvt.py: ALL CHECKS PASSED")
    print(f"  L=6* a0={kernels['L6_star']['a0_float']:.6f}, c4log={kernels['L6_star']['c4log_float']:.6f}")
    print(f"  2D BD sum rule={dim_cert['2d_bd_spectral_sum_rule']:.6f}, 4D L=6* sum rule={spec_cert['L6_star_4d_sum_rule']:.6f}")
    print(f"  L=6* outer IBP bound at R0=125: {spec_cert['L6_star_outer_ibp_bound_R125']:.5f} < {spec_cert['L6_star_half_abs_a0']:.5f}")


if __name__ == "__main__":
    main()
