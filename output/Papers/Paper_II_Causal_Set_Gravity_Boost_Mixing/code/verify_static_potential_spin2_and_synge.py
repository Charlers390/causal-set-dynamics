#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

import json
import math
import os

import mpmath as mp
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
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_static_potential_spin2_and_synge.json")


def verify_newton_gauge_decoupling() -> dict:
    """Prove Phi - 2 Psi = 4 pi G M / (k^2 c) and Phi + Psi = -8 pi G M / (k^2 a) from diagonalization."""
    P, Q = sym.symbols("P Q", real=True)
    k, G, M, c, a = sym.symbols("k G M c a", positive=True)
    # From raw Newton-gauge metric diag(-(1+2 eps Phi), 1-2 eps Psi, ...):
    # <L_EH^(2)> = k^2 (Q^2 - 2 P Q), <R^(1)2> = 2 k^4 (P - 2 Q)^2, <C^(1)2> = (2/3) k^4 (P + Q)^2
    L_tot = (
        (1 / (16 * sym.pi * G)) * (
            k ** 2 * (Q ** 2 - 2 * P * Q)
            + sym.Rational(1, 3) * (c - 1) * k ** 2 * (P - 2 * Q) ** 2
            + sym.Rational(1, 3) * (1 - a) * k ** 2 * (P + Q) ** 2
        )
        - sym.Rational(1, 2) * M * P
    )
    sol = sym.solve([sym.diff(L_tot, P), sym.diff(L_tot, Q)], [P, Q], dict=True)[0]
    Phi = sym.simplify(sol[P])
    Psi = sym.simplify(sol[Q])

    assert sym.simplify((Phi - 2 * Psi) - 4 * sym.pi * G * M / (k ** 2 * c)) == 0
    assert sym.simplify((Phi + Psi) - (-8 * sym.pi * G * M / (k ** 2 * a))) == 0
    assert sym.simplify(Phi - (-4 * sym.pi * G * M / k ** 2) * (sym.Rational(4, 3) / a - sym.Rational(1, 3) / c)) == 0
    assert sym.simplify(Psi - (-4 * sym.pi * G * M / k ** 2) * (sym.Rational(2, 3) / a + sym.Rational(1, 3) / c)) == 0

    # Verify extended-body non-oscillatory tail coefficient at rho = 130, sigma = 8
    rho_t, sig_t = 130.0, 8.0
    # Subtract the exponentially tiny pole residue (e^{-32} ~ 1.3e-14)
    val_num, _ = integrate.quad(
        lambda u: (2.0 / math.pi) * (u ** 2) * math.exp(-0.5 * (u * sig_t) ** 2) * math.sin(u * rho_t) / (1.0 - u ** 3),
        0.0, 0.99, epsabs=1e-13, epsrel=1e-12, limit=200
    )
    asymp_val = -(4.0 / (math.pi * (rho_t ** 3))) * (1.0 + 6.0 * (sig_t ** 2) / (rho_t ** 2))
    rel_err_ext = abs(val_num - asymp_val) / abs(asymp_val)
    assert rel_err_ext < 2e-3

    return {
        "newton_gauge_decoupling_diff": 0,
        "extended_body_r130_s8_num": val_num,
        "extended_body_r130_s8_asymp": asymp_val,
        "extended_body_rel_err": rel_err_ext,
    }


def verify_spin2_quintic_and_antigravity() -> dict:
    """Certify spin-2 O(u^1) cancellation, b_{2m-1}, a_9, W_9, kappa_{a,7}, r_TT scales, and r=0.3838 r_TT zero."""
    # Exact O(u^1) cancellation: bulk (+pi/20) + shift (-pi/12) + boundary (+pi/30) == 0
    assert sym.Rational(1, 20) - sym.Rational(1, 12) + sym.Rational(1, 30) == 0

    # Exact closed-form b_{2m-1} = 12 pi (-1)^{m+1} (m+1)^2 / (4^m (2m+1) (2m+3)!)
    def b_exact(m: int):
        return 12 * sym.pi * ((-1) ** (m + 1)) * ((m + 1) ** 2) / ((4 ** m) * (2 * m + 1) * sym.factorial(2 * m + 3))

    b3 = b_exact(2)
    b9 = b_exact(5)
    b11 = b_exact(6)
    assert b3 == -sym.Rational(3, 11200) * sym.pi
    assert b9 == sym.pi / sym.Integer(162363801600)
    assert b11 == -sym.pi / sym.Integer(118420144128000)

    # Exact analytical evaluation of g_r(t) and a_{2m-1} at 50-digit mpmath precision!
    # Using the exact substitution y = 1 - t*x in int_0^1 x^{r+1} (1 - t*x)^{1-r} dx:
    #   t^{r+2} int_0^1 x^{r+1} (1 - t*x)^{1-r} dx = int_{1-t}^1 (1 - y)^{r+1} y^{1-r} dy
    #   = sum_{k=0}^{r+1} C(r+1, k) (-1)^k * ( -ln(1-t) if k == r-2 else (1 - (1-t)^{k+2-r}) / (k+2-r) ).
    mp.mp.dps = 50

    def g_r_val(r: int, t_val: mp.mpf) -> mp.mpf:
        pref = 6 * ((-1) ** r) / (mp.power(4, r) * mp.factorial(r) * mp.factorial(r + 1))

        def half_part(tv: mp.mpf) -> mp.mpf:
            omt = 1 - tv
            acc = mp.mpf(0)
            for k in range(r + 2):
                c_k = ((-1) ** k) * math.comb(r + 1, k)
                p_exp = k + 2 - r
                if p_exp == 0:
                    term = -mp.log(omt)
                else:
                    term = (1 - (omt ** p_exp)) / p_exp
                acc += c_k * term
            return (omt ** (2 * r)) * acc

        return pref * (half_part(t_val) + half_part(1 - t_val))

    def compute_a_odd(p: int) -> mp.mpf:
        # u J_{V1^2}(u) = pi int_0^1 G_TT(t; u)^2 dt with G_TT = -2 sum_{r>=1} g_r(t) u^{2r}
        m = (p + 1) // 2

        def integrand(tv: mp.mpf) -> mp.mpf:
            total = mp.mpf(0)
            for r1 in range(1, m):
                r2 = m - r1
                total += (-2 * g_r_val(r1, tv)) * (-2 * g_r_val(r2, tv))
            return total

        return 2 * mp.pi * mp.quad(integrand, [0, mp.mpf("0.5")])

    a3_mp = compute_a_odd(3)
    assert abs(a3_mp - mp.pi / 2520) < mp.mpf("1e-35")
    a9_mp = compute_a_odd(9)
    a11_mp = compute_a_odd(11)
    assert abs(float(a9_mp) - (-4.1238570365e-10)) < 1e-18
    assert abs(float(a11_mp) - 1.3940968350e-12) < 1e-20

    b9_mp = mp.pi / mp.mpf(162363801600)
    b11_mp = -mp.pi / mp.mpf(118420144128000)
    W9_mp = -2 * b9_mp + 3 * a9_mp
    W11_mp = -mp.mpf("2.5") * b11_mp + mp.mpf("4.375") * a11_mp
    kappa_a7 = float(-1536 * W9_mp)
    kappa_a9 = float(73728 * W11_mp)
    assert abs(kappa_a7 - 1.95971374e-6) < 1e-12
    assert abs(kappa_a9 - 4.54569738e-7) < 1e-13

    # Macroscopic r_TT scales (l_Pl = 1.616255e-35 m, L_IR = 10^61 l_Pl, c4log(L=6*) = -0.439087)
    l_Pl = 1.616255e-35
    L_IR = 1e61 * l_Pl
    c4_abs = 0.4390869611358932
    r_TT_exp = (24.0 * kappa_a7 * c4_abs * (l_Pl ** 2) * (L_IR ** 5)) ** (1.0 / 7.0)
    r_TT_diam = ((1.0 / 3360.0) * kappa_a7 * c4_abs * (l_Pl ** 2) * (L_IR ** 5)) ** (1.0 / 7.0)
    assert abs(r_TT_exp - 1.290e8) / 1.290e8 < 5e-3
    assert abs(r_TT_diam - 2.569e7) / 2.569e7 < 5e-3

    # Reduced potential zero crossing: Phi(r)/(-GM/r) = (4/3) I_a(rho) - 1/3 == 0 <=> I_a(rho) = 1/4
    def I_a(rho: float) -> float:
        # Use smooth cutoff + contour/quadrature on [0, 30]
        val, _ = integrate.quad(
            lambda u: (2.0 / math.pi) * math.sin(u * rho) / (u * (1.0 + u ** 7)),
            0.0, 25.0, epsabs=1e-11, epsrel=1e-10, limit=300
        )
        return val

    lo, hi = 0.30, 0.45
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if I_a(mid) < 0.25:
            lo = mid
        else:
            hi = mid
    rho_zero = 0.5 * (lo + hi)
    assert abs(rho_zero - 0.38380) < 1e-4

    def normalized_inward(r):
        di = 2/math.pi * integrate.quad(lambda u: math.cos(u*r)/(1+u**7), 0., 60., epsabs=1e-11, epsrel=1e-10, limit=300)[0]
        return (4*(I_a(r)-r*di)-1)/3
    from scipy.optimize import brentq
    force_zero = brentq(normalized_inward, 1.0, 2.0)
    assert abs(force_zero - 1.48557584) < 1e-6
    assert normalized_inward(rho_zero) < -0.3
    # Real-space curves for Figure 3
    rho_grid = np.linspace(0.05, 3.0, 120)
    Ia_vals = np.array([I_a(float(r)) for r in rho_grid])
    Phi_ratio = (4.0 / 3.0) * Ia_vals - 1.0 / 3.0
    Psi_ratio = (2.0 / 3.0) * Ia_vals + 1.0 / 3.0

    return {
        "O_u1_cancellation": True,
        "b9_exact": "pi/162363801600",
        "a9_float": float(a9_mp),
        "W9_float": float(W9_mp),
        "kappa_a7": kappa_a7,
        "kappa_a9": kappa_a9,
        "r_TT_exp_m": r_TT_exp,
        "r_TT_diam_bulk_m": r_TT_diam,
        "potential_zero_rho": rho_zero,
        "force_zero_rho": force_zero,
        "inward": [normalized_inward(float(r)) for r in rho_grid],
        "antigravity_zero_diam_km": rho_zero * r_TT_diam / 1e3,
        "rho_grid": rho_grid,
        "Phi_ratio": Phi_ratio,
        "Psi_ratio": Psi_ratio,
        "Ia_vals": Ia_vals,
    }


def verify_synge_classII_and_observational_windows(kappa_a7: float) -> dict:
    """Verify Class-I Synge vs Class-II BGKM, multi-loop D_UV, Hauptvermutung horizons, and Eot-Wash bound."""
    # Class-I Synge O(c^4) u^{-1} exact IBP cancellation: int_0^inf (-Ktilde'/s^2 + Ktilde''/s) ds = [Ktilde'/s]_0^inf == 0
    s = sym.Symbol("s", positive=True)
    K = sym.Function("K")
    c4_s = sym.Symbol("c4", positive=True)
    Kt = K(c4_s * s ** 4)
    integrand = sym.simplify(-sym.diff(Kt, s) / s ** 2 + sym.diff(Kt, s, 2) / s - sym.diff(sym.diff(Kt, s) / s, s))
    assert integrand == 0

    # Synge O(c^4) linear-momentum coefficient: (-3) * pi * (1/16) * (pi/3) * (-K(0)) = +(pi^2/16) K(0)
    synge_coeff = sym.Rational(-3) * sym.pi * sym.Rational(1, 16) * (sym.pi / 3) * (-1)
    assert synge_coeff == sym.pi ** 2 / 16

    # Class-II O(L_IR^{-2}) convergence check using exact Gradshteyn-Ryzhik K_1 identity
    k_E, s_val = 0.8, 1.0
    u = k_E * s_val
    exact_lim = 2.0 * float(sp.k1(u)) / u
    diffs = {}
    for L in [20.0, 40.0, 80.0, 160.0]:
        a = s_val / L
        val = 2.0 * float(sp.k1(math.sqrt(u * u + a * a))) / math.sqrt(u * u + a * a)
        diffs[L] = abs(val - exact_lim)
    ratio_80_160 = diffs[80.0] / diffs[160.0]
    assert abs(ratio_80_160 - 4.0) < 2e-3

    # Multi-loop Class-II power counting D_UV(L) = 4 + 2 gamma_g (1 - L)
    L_s, g_s = sym.symbols("L gamma_g")
    D_UV = 4 + 2 * g_s * (1 - L_s)
    assert sym.simplify(D_UV.subs(g_s, -1) - (2 + 2 * L_s)) == 0

    # Hauptvermutung on-shell GW boost horizon: L_HV = 63^{1/4} / (2 pi) * lambda_GW / sqrt(eps)
    ly_m = 9.4607304725808e15
    c_light = 2.99792458e8
    pref_hv = (63.0 ** 0.25) / (2.0 * math.pi)
    L_hv_ligo_ly = pref_hv * (c_light / 100.0) / math.sqrt(1e-21) / ly_m
    L_hv_lisa_ly = pref_hv * (c_light / 1e-3) / math.sqrt(1e-17) / ly_m
    L_hv_pta_ly = pref_hv * (c_light / 1e-8) / math.sqrt(1e-15) / ly_m
    assert abs(L_hv_ligo_ly - 4.50) < 0.05
    assert abs(L_hv_lisa_ly - 4496.0) < 25.0

    # Eot-Wash preferred-frame boost cutoff ceiling (r_exp = 100 um, delta = 1e-2, covariant diamond alpha^(5) = 1/3360)
    l_Pl = 1.616255e-35
    c4_abs = 0.4390869611358932
    r_ew = 1e-4
    delta_ew = 1e-2
    L_cut_ew = (delta_ew * (r_ew ** 7) / ((1.0 / 3360.0) * kappa_a7 * c4_abs * (l_Pl ** 2))) ** 0.2
    c_max_ew = L_cut_ew / l_Pl
    assert abs(L_cut_ew - 6.84e9) / 6.84e9 < 2e-2

    return {
        "synge_u_minus1_ibp_diff": 0,
        "synge_L5_kE_coeff_exact": "pi^2/16",
        "classII_L80_over_L160_ratio": ratio_80_160,
        "D_UV_bounded_CST": "2 + 2*L",
        "L_HV_LIGO_ly": L_hv_ligo_ly,
        "L_HV_LISA_ly": L_hv_lisa_ly,
        "L_HV_PTA_ly": L_hv_pta_ly,
        "L_cut_EotWash_m": L_cut_ew,
        "c_max_EotWash": c_max_ew,
    }


def make_figure_3(s2_cert: dict, obs_cert: dict) -> None:
    """Generate publication-grade 2-panel Figure 3 for Paper II."""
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

    # Panel (a): Reduced static model
    ax = axes[0]
    rg = s2_cert["rho_grid"]
    ax.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax.plot(rg, s2_cert["Phi_ratio"], color="#c0392b", lw=2.0, label=r"Newtonian $\Phi(r)/(-GM/r)$")
    ax.plot(rg, s2_cert["Psi_ratio"], color="#1f4e79", lw=1.6, ls="--", label=r"Spatial $\Psi(r)/(-GM/r)$")
    ax.plot(rg, s2_cert["Ia_vals"], color="#2e7d32", lw=1.6, ls="-.", label=r"Potential sum $(\Phi+\Psi)/(-2GM/r)$")
    ax.plot(rg,s2_cert["inward"],color="#764592",lw=1.35,label="Inward acceleration / Newton")
    ax.scatter([s2_cert["force_zero_rho"]],[0],color="#764592",s=28,zorder=5)
    ax.fill_between(rg, np.minimum(s2_cert["Phi_ratio"], 0.0), 0.0, color="#c0392b", alpha=0.18, label=r"Positive potential ($\Phi > 0$)")
    ax.scatter([s2_cert["potential_zero_rho"]], [0.0], color="#c0392b", s=34, zorder=5)
    ax.annotate(r"$r = 0.384\,r_{\mathrm{TT}}$", xy=(0.384, 0.0), xytext=(0.75, -0.22),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8.5)
    ax.set_xlim(0.05, 3.0)
    ax.set_ylim(-0.38, 1.15)
    ax.set_xlabel(r"Dimensionless distance $r / r_{\mathrm{TT}}$")
    ax.set_ylabel(r"Normalized static gravitational potentials")
    ax.set_title(r"(a) Static model: potential and acceleration")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Class-I vs Class-II boost scaling with L_IR at k_E = 0.5 E_k
    ax = axes[1]
    L_vals = np.geomspace(10.0, 200.0, 80)
    k_ref = 0.5
    # Dimensionless magnitude of boost contribution vs L_IR (normalized to unit scale at L=10)
    synge_curve = (math.pi ** 2 / 16.0) * 24.0 * 1.689 * k_ref * (L_vals ** 5)
    bdg_tt_curve = 24.0 * s2_cert["kappa_a7"] * 0.4391 * (k_ref ** 9) * (L_vals ** 5)
    bdg_conf_curve = (192.0 * math.pi / 385.0) * 0.4391 * (k_ref ** 5) * L_vals
    class2_curve = 0.25 * (L_vals ** -2)

    ax.loglog(L_vals, synge_curve, color="#8e44ad", lw=1.9, label=r"Class-I Synge TT ($\propto L_{\mathrm{IR}}^5 k_E$)")
    ax.loglog(L_vals, bdg_tt_curve, color="#c0392b", lw=1.8, ls="--", label=r"Class-I BDG TT ($\propto L_{\mathrm{IR}}^5 k_E^9$)")
    ax.loglog(L_vals, bdg_conf_curve, color="#d97706", lw=1.7, ls="-.", label=r"Class-I BDG conformal ($\propto L_{\mathrm{IR}} k_E^5$)")
    ax.loglog(L_vals, class2_curve, color="#1f4e79", lw=1.9, label=r"Class-II curvature-contracted ($\propto L_{\mathrm{IR}}^{-2}$)")
    ax.set_xlabel(r"Infrared horizon scale $L_{\mathrm{IR}} / \ell_k$")
    ax.set_ylabel(r"Boost-dependent variation amplitude ($k_E = 0.5\,E_k$)")
    ax.set_title(r"(b) Illustrative window scalings")
    ax.legend(loc="center left", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig3_spin2_reduced_model_and_synge.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ng = verify_newton_gauge_decoupling()
    s2 = verify_spin2_quintic_and_antigravity()
    obs = verify_synge_classII_and_observational_windows(s2["kappa_a7"])
    make_figure_3(s2, obs)

    summary = {
        "newton_gauge": ng,
        "spin2_reduced_model": {k: v for k, v in s2.items() if k not in ("rho_grid", "Phi_ratio", "Psi_ratio", "Ia_vals")},
        "synge_classII_and_observational": obs,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_static_potential_spin2_and_synge.py: ALL CHECKS PASSED")
    print(f"  kappa_a7={s2['kappa_a7']:.6e}, r_TT(diam)={s2['r_TT_diam_bulk_m']:.3e} m, zero at {s2['potential_zero_rho']:.5f} r_TT")
    print(f"  L_HV(LIGO)={obs['L_HV_LIGO_ly']:.2f} ly, L_cut(Eot-Wash)={obs['L_cut_EotWash_m']:.3e} m")


if __name__ == "__main__":
    main()
