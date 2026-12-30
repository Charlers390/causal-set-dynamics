#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import sympy as sym

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_curvature_locking_and_quadratic_gravity.json")


def verify_curvature_locking_symbolic() -> dict:
    """Verify Gauss-Bonnet conversion, 4-geometry invariants, Kerr a/M=1/2, and dS_4/Weyl/product locking."""
    R, Ric2, C2, G = sym.symbols("R Ric2 C2 G")
    c4log = sym.Symbol("c4log", real=True)

    # 4D Gauss-Bonnet identity: G = C^2 - 2 Ric^2 + (2/3) R^2 => Ric^2 = (1/3) R^2 + (1/2) C^2 - (1/2) G
    Ric2_sub = sym.Rational(1, 3) * R ** 2 + sym.Rational(1, 2) * C2 - sym.Rational(1, 2) * G
    raw_combo = sym.Rational(116, 75) * R ** 2 + sym.Rational(12, 25) * Ric2 - sym.Rational(2, 5) * C2
    gb_combo = sym.expand(raw_combo.subs(Ric2, Ric2_sub))
    expected_gb = sym.Rational(128, 75) * R ** 2 - sym.Rational(4, 25) * C2 - sym.Rational(6, 25) * G
    assert sym.simplify(gb_combo - expected_gb) == 0

    # Check dS_4 (H=1): R=12, Ric^2=36, C^2=0 => +240 c4log
    # From RNC solver: (g1, g2, v1, v2) = (1/2, 13/120, -1/6, 11/480)
    # Exact series inversion of t^2(1 + v1 t + v2 t^2) = s^2 yields c1 = g2 - 2 g1 v1 + 3 v1^2 - 2 v2
    g1, g2, v1, v2 = sym.Rational(1, 2), sym.Rational(13, 120), sym.Rational(-1, 6), sym.Rational(11, 480)
    c1_dS4 = g2 - 2 * g1 * v1 + 3 * v1 ** 2 - 2 * v2
    assert c1_dS4 == sym.Rational(5, 16)
    dS4_from_rnc = -1536 * c4log * (-sym.Rational(1, 2) * c1_dS4)
    dS4_from_action = c4log * raw_combo.subs({R: 12, Ric2: 36, C2: 0})
    assert sym.simplify(dS4_from_rnc - dS4_from_action) == 0
    assert sym.simplify(dS4_from_rnc - 240 * c4log) == 0

    # Check Ricci-flat Weyl Bel-Robinson cancellation:
    # c1(n) = -(15 E^2 + B^2)/1680; boost average <E^2> = (1/5)(8 ch^4 - 6 ch^2 + 1/2) T + C^2/16,
    # <B^2> = <E^2> - C^2/8; multiply by sh^2 = (E^2 - 2 + E^{-2})/4 and extract E^0 term.
    E_var = sym.Symbol("E_var", positive=True)
    T0000 = sym.Symbol("T0000", real=True)
    ch = (E_var + 1 / E_var) / 2
    sh2 = (E_var ** 2 - 2 + E_var ** -2) / 4
    E2_avg = sym.Rational(1, 5) * (8 * ch ** 4 - 6 * ch ** 2 + sym.Rational(1, 2)) * T0000 + C2 / 16
    B2_avg = E2_avg - C2 / 8
    c1_avg = -(15 * E2_avg + B2_avg) / 1680
    expr_weyl = sym.expand(sh2 * c1_avg)
    # Extract E_var^0 constant coefficient
    coeff_E0 = sym.simplify(expr_weyl.as_coefficients_dict().get(sym.Integer(1), 0)
                            + sum(v * k for k, v in expr_weyl.as_coefficients_dict().items() if not k.has(E_var) and k != 1))
    assert sym.simplify(coeff_E0 - C2 / 3840) == 0
    assert sym.simplify(-1536 * c4log * coeff_E0 - (-sym.Rational(2, 5) * c4log * C2)) == 0

    # Check general two-parameter product space M_2(K1) x N_2(K2):
    # R = 2(K1+K2), Ric^2 = 2(K1^2+K2^2), C^2 = (4/3)(K1+K2)^2
    K1, K2 = sym.symbols("K1 K2", real=True)
    prod_action = sym.expand(raw_combo.subs({R: 2 * (K1 + K2), Ric2: 2 * (K1 ** 2 + K2 ** 2), C2: sym.Rational(4, 3) * (K1 + K2) ** 2}))
    prod_expected = sym.Rational(496, 75) * K1 ** 2 + sym.Rational(848, 75) * K1 * K2 + sym.Rational(496, 75) * K2 ** 2
    assert sym.simplify(prod_action - prod_expected) == 0
    # Bertotti-Robinson AdS2 x S2 (K1=-1, K2=+1) and Nariai dS2 x S2 (K1=+1, K2=+1)
    assert prod_expected.subs({K1: -1, K2: 1}) == sym.Rational(48, 25)
    assert prod_expected.subs({K1: 1, K2: 1}) == sym.Rational(368, 15)

    # Kerr polar Weyl zero: a / r_+ = tan(pi/12) = 2 - sqrt(3) => a / M = 1/2
    a, M = sym.symbols("a M", positive=True)
    rp = M + sym.sqrt(M ** 2 - a ** 2)
    eq_kerr = sym.Eq(a / rp, sym.tan(sym.pi / 12))
    # Test the angular identification separately from the root equation.
    rp_half = 1 + sym.sqrt(3)/2
    assert sym.simplify(sym.re(48/(rp_half-sym.I/2)**6)) == 0
    assert float(48/rp_half**6) > 1.13
    sol_kerr = sym.solve(eq_kerr, a)
    assert len(sol_kerr) == 1 and sym.simplify(sol_kerr[0] - M / 2) == 0

    return {
        "gauss_bonnet_basis_diff": 0,
        "dS4_coeff": 240,
        "weyl_bel_robinson_cancelled": True,
        "weyl_coeff": "-2/5",
        "product_space_match": True,
        "equator_M1_half_spin": float(48/rp_half**6),
        "kerr_polar_first_zero_a_over_M": "1/2",
    }


def verify_linearized_stelle_from_raw_metric() -> dict:
    """Derive m_0^2, m_2^2, and m_2^2 / m_0^2 == 32 directly from raw 4D metric perturbations."""
    eps = sym.Symbol("eps", real=True)
    t, x, y, z = sym.symbols("t x y z", real=True)
    coords = [t, x, y, z]

    def ricci_and_R(g_mat):
        g_inv = g_mat.inv()
        # Expand inverse to O(eps^2)
        g_inv = g_inv.applyfunc(lambda e: sym.series(e, eps, 0, 3).removeO())
        # Christoffel symbols Gamma^a_{bc} to O(eps^2)
        Gam = [[[sym.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
        for a in range(4):
            for b in range(4):
                for c in range(b, 4):
                    s = sym.Integer(0)
                    for d in range(4):
                        dg = sym.diff(g_mat[d, b], coords[c]) + sym.diff(g_mat[d, c], coords[b]) - sym.diff(g_mat[b, c], coords[d])
                        if dg != 0 and g_inv[a, d] != 0:
                            s += sym.Rational(1, 2) * g_inv[a, d] * dg
                    val = sym.expand(sym.series(s, eps, 0, 3).removeO())
                    Gam[a][b][c] = val
                    Gam[a][c][b] = val

        # Ricci tensor R_{bd} to O(eps^2)
        Ric = sym.zeros(4, 4)
        for b in range(4):
            for d in range(b, 4):
                s = sym.Integer(0)
                for a in range(4):
                    s += sym.diff(Gam[a][b][d], coords[a]) - sym.diff(Gam[a][b][a], coords[d])
                    for c in range(4):
                        s += Gam[a][a][c] * Gam[c][b][d] - Gam[a][d][c] * Gam[c][b][a]
                val = sym.expand(sym.series(s, eps, 0, 3).removeO())
                Ric[b, d] = val
                Ric[d, b] = val

        R_sc = sym.Integer(0)
        for b in range(4):
            for d in range(4):
                if g_inv[b, d] != 0 and Ric[b, d] != 0:
                    R_sc += g_inv[b, d] * Ric[b, d]
        R_sc = sym.expand(sym.series(R_sc, eps, 0, 3).removeO())
        return Gam, Ric, R_sc, g_inv

    # 1. Spin-0 conformal mode: g = exp(2 eps sigma(z)) eta
    k = sym.Symbol("k", positive=True)
    sig = sym.cos(k * z)
    g_conf = sym.diag(-sym.exp(2 * eps * sig), sym.exp(2 * eps * sig), sym.exp(2 * eps * sig), sym.exp(2 * eps * sig))
    _, _, R_conf, _ = ricci_and_R(g_conf)
    sqrt_g_conf = sym.series(sym.exp(4 * eps * sig), eps, 0, 3).removeO()
    alpha = sym.Symbol("alpha", real=True)
    L_conf = sym.series(sqrt_g_conf * (R_conf + alpha * R_conf ** 2), eps, 0, 3).removeO()
    L_conf_2 = sym.expand(L_conf.coeff(eps, 2))
    # Average over one period z in [0, 2 pi / k] (note <cos^2> = 1/2, <sin^2> = 1/2)
    avg_conf = sym.integrate(L_conf_2, (z, 0, 2 * sym.pi / k)) / (2 * sym.pi / k)
    # In momentum space L_0^(2) = 6 k^2 (1 + 6 alpha k^2) sigma^2 => period average = 3 k^2 (1 + 6 alpha k^2)
    assert sym.simplify(avg_conf - 3 * k ** 2 * (1 + 6 * alpha * k ** 2)) == 0

    # 2. Propagating spin-2 TT mode: h_{12}(t, z) = cos(w t - q z)
    w, q = sym.symbols("w q", positive=True)
    h = sym.cos(w * t - q * z)
    g_tt = sym.Matrix([
        [-1, 0, 0, 0],
        [0, 1, eps * h, 0],
        [0, eps * h, 1, 0],
        [0, 0, 0, 1],
    ])
    Gam_tt, Ric_tt, R_tt, ginv_tt = ricci_and_R(g_tt)
    sqrt_g_tt = sym.series(sym.sqrt(-g_tt.det()), eps, 0, 3).removeO()

    # Compute Riemann tensor R_{abcd} at O(eps) for C^2 = R_{abcd}^2 - 2 Ric_{ab}^2 + (1/3) R^2 at O(eps^2)
    # Since R_tt = O(eps^2) and Ric_tt at O(eps) vanishes on-shell/general (w,q) has Ric^(1) = -(1/2) Box h_{12}
    # Let's compute R^a_{bcd} at O(eps) directly
    Riem1 = [[[[sym.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    val = sym.diff(Gam_tt[a][b][d].coeff(eps, 1), coords[c]) - sym.diff(Gam_tt[a][b][c].coeff(eps, 1), coords[d])
                    Riem1[a][b][c][d] = sym.expand(val)

    eta = [-1, 1, 1, 1]
    K_2 = sym.Integer(0)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    if Riem1[a][b][c][d] != 0:
                        R_down = eta[a] * Riem1[a][b][c][d]
                        R_up = eta[b] * eta[c] * eta[d] * Riem1[a][b][c][d]
                        K_2 += R_down * R_up
    Ric_sq_2 = sym.Integer(0)
    for b in range(4):
        for d in range(4):
            r1 = Ric_tt[b, d].coeff(eps, 1)
            if r1 != 0:
                Ric_sq_2 += eta[b] * eta[d] * r1 ** 2
    C2_tt_2 = sym.expand(K_2 - 2 * Ric_sq_2)  # R^(1) == 0 identically for TT mode
    assert R_tt.coeff(eps, 1) == 0

    beta = sym.Symbol("beta", real=True)
    L_tt_2 = sym.expand(sym.expand(sqrt_g_tt * R_tt).coeff(eps, 2) + beta * C2_tt_2)
    # Period average over phase theta = w t - q z in [0, 2 pi] (substitute t = (th + q z) / w cleanly)
    th = sym.Symbol("th", real=True)
    L_tt_2_th = sym.trigsimp(L_tt_2.subs(t, (th + q * z) / w))
    avg_tt = sym.simplify(sym.integrate(L_tt_2_th, (th, 0, 2 * sym.pi)) / (2 * sym.pi))
    # k^2 = -w^2 + q^2; L_2^(2)(k) = -(1/2) k^2 (1 - 2 beta k^2) h^2 => period average = -(1/4) k^2 (1 - 2 beta k^2)
    k2 = q ** 2 - w ** 2
    assert sym.simplify(avg_tt - (-sym.Rational(1, 4) * k2 * (1 - 2 * beta * k2))) == 0

    # Universal integer mass-squared ratio m_2^2 / m_0^2 = (-1/(2 beta)) / (1/(6 alpha)) = -3 alpha / beta
    c4log = sym.Symbol("c4log", nonzero=True)
    L_log = sym.Symbol("L_log", positive=True)
    alpha_cst = sym.Rational(128, 75) * c4log * L_log
    beta_cst = -sym.Rational(4, 25) * c4log * L_log
    m0_sq = 1 / (6 * alpha_cst)
    m2_sq = -1 / (2 * beta_cst)
    ratio = sym.simplify(m2_sq / m0_sq)
    assert ratio == 32

    # Radiative instability via Seeley-DeWitt a_4 beta functions
    N_S_sm, N_F_sm, N_V_sm = 4, sym.Rational(45, 2), 12
    beta_C2_SM = (N_S_sm + 6 * N_F_sm + 12 * N_V_sm) / (120 * 16 * sym.pi ** 2)
    assert sym.simplify(beta_C2_SM - sym.Rational(283, 1920) / sym.pi ** 2) == 0
    ln_ratio = math.log((1.22089e19 / 0.51099895e-3) ** 2)
    delta_alpha_C2_SM = -float(sym.N(beta_C2_SM, 30)) * ln_ratio
    assert abs(delta_alpha_C2_SM - (-1.5391)) < 1e-3

    # Single causal-set scalar (xi = 1/2 != 1/6)
    beta_R2_1 = (sym.Rational(1, 2) - sym.Rational(1, 6)) ** 2 / (2 * 16 * sym.pi ** 2)
    assert sym.simplify(beta_R2_1 - sym.Rational(1, 288) / sym.pi ** 2) == 0
    delta_alpha_R2_1 = -float(sym.N(beta_R2_1, 30)) * ln_ratio

    return {
        "conformal_linearization_diff": 0,
        "tt_propagating_linearization_diff": 0,
        "m2_sq_over_m0_sq": int(ratio),
        "beta_C2_SM_exact": "283/(1920*pi^2)",
        "beta_C2_SM_float": float(sym.N(beta_C2_SM, 15)),
        "delta_alpha_C2_SM_me": delta_alpha_C2_SM,
        "beta_R2_single_cst_scalar_exact": "1/(288*pi^2)",
        "delta_alpha_R2_single_scalar_me": delta_alpha_R2_1,
    }


def make_figure_1(lin_cert: dict) -> None:
    """Generate publication-grade 2-panel Figure 1 for Paper II."""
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

    # Panel (a): Sixfold matter-gravity sign antagonism vs c_{4,log}[K]
    ax = axes[0]
    c_vals = np.linspace(-0.8, 0.8, 400)
    # Dimensionless inverse mass-squared scales at ln(L_IR / l_k) = 20
    Llog = 20.0
    m0_inv = (256.0 / 25.0) * c_vals * Llog
    m2_inv = (8.0 / 25.0) * c_vals * Llog

    ax.axvspan(-0.8, 0.0, color="#d9ead3", alpha=0.45, label=r"Matter IR stable & $dS_4$ subluminal ($c_{4,\log}\leq 0$)")
    ax.axvspan(0.0, 0.8, color="#f4cccc", alpha=0.45, label=r"Gravity tachyon-free $m_0^2, m_2^2 > 0$ ($c_{4,\log} > 0$)")
    ax.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax.axvline(0.0, color="#222222", lw=1.0, ls=":")
    ax.plot(c_vals, m0_inv, color="#1f4e79", lw=1.9, label=r"$E_k^2 / m_0^2 = \frac{256}{25}c_{4,\log}\ln(L_{\mathrm{IR}}/\ell_k)$")
    ax.plot(c_vals, 32.0 * m2_inv, color="#c0392b", lw=1.5, ls="--", label=r"$32\,E_k^2 / m_2^2$ (exact identity $m_2^2/m_0^2 \equiv 32$)")
    ax.scatter([-0.4391, -0.4227, +0.4244], [0, 0, 0], color=["#1f4e79", "#555555", "#c0392b"], s=32, zorder=5)
    ax.annotate(r"$L=6^*$", xy=(-0.4391, 0), xytext=(-0.60, 42), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8.5)
    ax.annotate(r"$M=7$ ($+$)", xy=(0.4244, 0), xytext=(0.30, -58), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8.5)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xlabel(r"Flat-space infrared moment $c_{4,\log}[K]$")
    ax.set_ylabel(r"Inverse squared mass parameter ($\ln = 20$)")
    ax.set_title(r"(a) Truncation ratio $m_2^2/m_0^2 \equiv 32$ and sign antagonism")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): One-loop Seeley-DeWitt radiative running from tree-level c_{4,log} = 0
    ax = axes[1]
    mu_vals = np.geomspace(5.11e-4, 1.22e19, 300)  # GeV from m_e to E_Pl
    ln_run = np.log((1.22089e19 / mu_vals) ** 2)
    beta_sm = lin_cert["beta_C2_SM_float"]
    beta_r2_1 = 1.0 / (288.0 * math.pi ** 2)
    ax.semilogx(mu_vals, -beta_sm * ln_run, color="#c0392b", lw=1.9, label=r"Standard Model $\Delta\alpha_{C^2}(\mu)$")
    ax.semilogx(mu_vals, -beta_r2_1 * ln_run, color="#1f4e79", lw=1.7, ls="--", label=r"Single CST scalar ($\xi=\frac{1}{2}$) $\Delta\alpha_{R^2}(\mu)$")
    ax.axhline(0.0, color="#555555", lw=0.8, ls=":")
    ax.axvline(91.19, color="#888888", lw=0.8, ls="-.")
    ax.text(130.0, -0.35, r"$M_Z$", fontsize=8.5, color="#555555")
    ax.set_xlabel(r"Renormalization scale $\mu$ [GeV]")
    ax.set_ylabel(r"Radiatively induced coupling $\Delta\alpha(\mu)$")
    ax.set_title(r"(b) One-loop radiative instability of $c_{4,\log}[K]=0$")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig1_curvature_locking_and_mass_ratio.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    curv = verify_curvature_locking_symbolic()
    lin = verify_linearized_stelle_from_raw_metric()
    make_figure_1(lin)

    summary = {"curvature_locking": curv, "linearized_gravity_and_running": lin}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_curvature_locking_and_quadratic_gravity.py: ALL CHECKS PASSED")
    print(f"  m_2^2 / m_0^2 = {lin['m2_sq_over_m0_sq']}, Delta alpha_C2(m_e) = {lin['delta_alpha_C2_SM_me']:.4f}")


if __name__ == "__main__":
    main()
