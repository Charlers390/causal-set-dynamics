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
TOPIC_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(TOPIC_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_quantization_interacting_qft_and_kms.json")

C4 = math.pi / 24.0


def solve_L6_star() -> tuple[list[sym.Expr], sym.Expr, list[float], float]:
    qs = sym.symbols("q0:4")
    q_all = list(qs) + [sym.Rational(22, 5), sym.Rational(-3, 10)]
    eqs = [
        sym.Eq(sum(q_all[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(6)), 0),
        sym.Eq(sum(q_all[n] * sym.gamma(n + 1) for n in range(6)), 0),
        sym.Eq(sum(q_all[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(6)), 0),
        sym.Eq(
            sum(q_all[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(6)),
            -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6)),
        ),
    ]
    sol = sym.solve(eqs, qs, dict=True)[0]
    q_ex = [sym.simplify(sol[s]) for s in qs] + [sym.Rational(22, 5), sym.Rational(-3, 10)]
    a0_ex = sym.simplify(-3 * sum(q_ex[n] * sym.gamma(n + 1) * sym.polygamma(0, n + 1) for n in range(6)))
    return q_ex, a0_ex, [float(sym.N(v, 30)) for v in q_ex], float(sym.N(a0_ex, 30))


def f_sym_series_mp(s_mp: mp.mpf, q_mp: list[mp.mpf], a0_mp: mp.mpf, N_terms: int = 85) -> mp.mpf:
    """Exact real Hermitian symbol f_{L=6*,sym}(s) = A(-s) + B(-s) log(s) for s > 0."""
    c4_mp = mp.pi / 24
    z = -s_mp
    log_s = mp.log(s_mp)
    total = mp.mpf(0)
    for m in range(1, N_terms + 1):
        p = mp.mpf(m) / 2
        M_p = mp.mpf(0)
        Mp_p = mp.mpf(0)
        for n in range(len(q_mp)):
            g = mp.gamma(n + 1 + p)
            M_p += q_mp[n] * g
            Mp_p += q_mp[n] * g * mp.digamma(n + 1 + p)
        pref = mp.pi / (mp.power(2, 2 * m + 1) * mp.factorial(m) * mp.factorial(m + 1) * mp.power(c4_mp, (m + 2) / 2))
        psi_avg = (mp.digamma(m + 1) + mp.digamma(m + 2)) / 2
        c_log = pref * M_p / 2
        c_reg = pref * (Mp_p / 4 - (mp.log(c4_mp) / 4 + mp.log(2) + psi_avg) * M_p)
        term = (c_reg + c_log * log_s) * mp.power(z, m)
        total += term
        if m > 12 and abs(term) < mp.mpf("1e-44"):
            break
    return total


def verify_hermitian_pole_and_symbolic_identities(q_ex, a0_ex) -> dict:
    """Locate one real-part zero for L=6* and check two algebraic identities."""
    mp.mp.dps = 40
    q_mp = [mp.mpf(str(sym.N(v, 45))) for v in q_ex]
    a0_mp = mp.mpf(str(sym.N(a0_ex, 45)))

    s1 = mp.findroot(lambda s: f_sym_series_mp(s, q_mp, a0_mp), mp.mpf("2.788"))
    res_s1 = abs(f_sym_series_mp(s1, q_mp, a0_mp))
    assert res_s1 < mp.mpf("1e-30")

    h = mp.mpf("1e-10")
    fp = (f_sym_series_mp(s1 + h, q_mp, a0_mp) - f_sym_series_mp(s1 - h, q_mp, a0_mp)) / (2 * h)
    fpp = (f_sym_series_mp(s1 + h, q_mp, a0_mp) - 2 * f_sym_series_mp(s1, q_mp, a0_mp) + f_sym_series_mp(s1 - h, q_mp, a0_mp)) / (h ** 2)
    Z1 = 1 / fp
    R_AP_s1 = -fpp / (2 * fp ** 2) - 1 / s1 - 1 / a0_mp
    M_g = mp.sqrt(s1)
    assert abs(float(M_g) - 1.6697218958) < 1e-8
    assert abs(float(Z1) - (-0.7582174367)) < 1e-8
    assert abs(float(R_AP_s1) - 0.449482) < 1e-5

    # Symbolic all-loop superconvergence D_UV = 4L - 4I = 4(1 - V_eff)
    I_s, V_s = sym.symbols("I V", integer=True, positive=True)
    L_s = I_s - V_s + 1
    assert sym.simplify(4 * L_s - 4 * I_s - 4 * (1 - V_s)) == 0

    # Symbolic Pauli-Villars Fakeon Cauchy-Schwarz limit R_CS -> 45/56 (Gradshteyn-Ryzhik 6.576.4)
    def I_GR(p: int):
        return (2 ** (2 * p + 1)) * (sym.factorial(p + 1) ** 4) / sym.factorial(2 * p + 3)

    I0, I1, I2 = I_GR(0), I_GR(1), I_GR(2)
    assert I0 == sym.Rational(1, 3)
    assert I1 == sym.Rational(16, 15)
    assert I2 == sym.Rational(288, 35)
    R_CS_exact = sym.Rational(1, 3) * I0 * I2 / (I1 ** 2)
    assert R_CS_exact == sym.Rational(45, 56)

    return {
        "M_g": float(M_g),
        "s1": float(s1),
        "Z1": float(Z1),
        "R_AP_s1": float(R_AP_s1),
        "s1_residual": float(res_s1),
        "R_CS_PV_exact": str(R_CS_exact),
        "R_CS_PV_float": float(R_CS_exact),
    }


_GL_X, _GL_W = np.polynomial.legendre.leggauss(220)
_S_NODES = 0.5 * 9.5 * (_GL_X + 1.0)
_S_WEIGHTS = 0.5 * 9.5 * _GL_W
_XI_NODES = C4 * (_S_NODES ** 4)
_EXP_XI = np.exp(-_XI_NODES)

_U_NODES = 0.5 * 36.0 * (_GL_X + 1.0)
_U_WEIGHTS = 0.5 * 36.0 * _GL_W
_U2_K1 = (_U_NODES ** 2) * sp.k1(_U_NODES)


def eval_f_euc(x: float, q: list[float], a0: float) -> float:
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


def eval_f_ret(w: float, q: list[float], a0: float) -> complex:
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


def verify_sj_fdt_dyson_largeN_and_kms(q: list[float], a0: float, s1: float, Z1: float) -> dict:
    """Verify SJ CCR collapse, Hadamard bound, FDT ratio, Dyson threshold, large-N ceiling, and KMS diagnostic."""
    # Precompute f_ret(-u) on a fine grid in w = sqrt(u) up to w = 26
    ws = np.concatenate([np.geomspace(5e-3, 1.0, 80), np.linspace(1.0, 26.0, 750)[1:]])
    u_grid = ws ** 2
    f_vals = np.array([eval_f_ret(float(w), q, a0) for w in ws])
    im_f = f_vals.imag

    # 1. FDT sign-changing negative/positive band ratio (should equal 1)
    pos_band = float(np.trapz(np.maximum(im_f, 0.0), u_grid))
    neg_band = float(np.trapz(np.maximum(-im_f, 0.0), u_grid))
    fdt_ratio = neg_band / pos_band
    assert abs(fdt_ratio - 1.0) < 2e-3

    # 2. Dyson-Schwinger strong-coupling threshold c_{Sigma,min}[L=6*] = (1/pi) int [Im f]_- du
    c_sigma_min = neg_band / math.pi
    assert abs(c_sigma_min - 13.69) < 0.1

    # 3. SJ equal-time CCR collapse and Hadamard Z_UV >= 2 at m^2 = 0 and m^2 = 0.20
    rho_m0 = im_f / (math.pi * (f_vals.real ** 2 + f_vals.imag ** 2))
    ccr_m0 = 1.0 + float(np.trapz(rho_m0, u_grid))
    z_uv_m0 = 1.0 + float(np.trapz(np.abs(rho_m0), u_grid))
    assert abs(ccr_m0) < 5e-3
    assert z_uv_m0 > 2.0

    m2 = 0.20
    denom_m = (f_vals.real - m2) ** 2 + f_vals.imag ** 2
    rho_m = im_f / (math.pi * denom_m)
    ccr_m = float(np.trapz(rho_m, u_grid))
    sj_pos = float(np.trapz(np.maximum(rho_m, 0.0), u_grid))
    sj_neg = float(np.trapz(np.maximum(-rho_m, 0.0), u_grid))
    sj_neg_over_pos = sj_neg / sj_pos
    assert abs(ccr_m) < 5e-3
    assert abs(sj_neg_over_pos - 1.0) < 5e-3

    # 4. Exact large-N O(N) ceiling lambda_{R,max}(m=0.20) = 2 / Pi_dyn(0; m=0.20)
    # Pi_dyn(0; m) = (1/(8 pi^2)) int_0^inf k^3 [Delta G_E(k^2; m)]^2 dk
    m_ln = 0.20
    k_grid = np.concatenate([np.geomspace(1e-3, 1.0, 60), np.geomspace(1.0, 40.0, 90)[1:]])
    dG_vals = []
    inv_inf = 1.0 / (-a0 + m_ln ** 2)
    for k in k_grid:
        fe = eval_f_euc(float(k * k), q, a0)
        dG = 1.0 / (-fe + m_ln ** 2) - inv_inf
        dG_vals.append(dG)
    dG_arr = np.array(dG_vals)
    pi_dyn_0 = (1.0 / (8.0 * math.pi ** 2)) * float(np.trapz((k_grid ** 3) * (dG_arr ** 2), k_grid))
    lam_R_max = 2.0 / pi_dyn_0
    assert abs(lam_R_max - 55.31) < 0.3

    # 5. One-loop cuts by prescription (2-pole Feynman vs AP Fakeon)
    s_opt = np.linspace(0.05, 16.0, 400)
    im_feyn = np.ones_like(s_opt)
    mask1 = s_opt > s1
    im_feyn[mask1] += 2.0 * Z1 * (1.0 - s1 / s_opt[mask1])
    mask2 = s_opt > 4.0 * s1
    im_feyn[mask2] += (Z1 ** 2) * np.sqrt(1.0 - 4.0 * s1 / s_opt[mask2])
    min_feyn = float(np.min(im_feyn))
    assert abs(min_feyn - (-0.137326)) < 1e-3

    # 6. Finite-temperature KMS positivity & formal signed-spectrum Matsubara T^2 diagnostic
    # First moment int_0^inf u rho_{PJ}(u; m^2) du = -8 pi K(0) / (a0 - m^2)^2
    K0 = q[0]
    first_mom_exact = -8.0 * math.pi * K0 / ((a0 - m2) ** 2)
    first_mom_num = float(np.trapz(u_grid * rho_m, u_grid))
    assert abs(first_mom_num - first_mom_exact) / abs(first_mom_exact) < 2e-2

    # Formal Matsubara integral I_K(T) = int_0^inf rho_m(u) P_free(T; sqrt(u)) du
    # The high-temperature coefficient is pi K(0) / (3 (a0 - m2)^2)
    coeff_T2_exact = math.pi * K0 / (3.0 * (a0 - m2) ** 2)

    _py_x, _py_w = np.polynomial.legendre.leggauss(80)
    _py_y = 0.5 * 40.0 * (_py_x + 1.0)
    _py_wt = 0.5 * 40.0 * _py_w

    def P_free_vec(T: float, masses: np.ndarray) -> np.ndarray:
        a = masses / T
        out = np.zeros_like(a, dtype=np.float64)
        mask = a < 38.0
        am = a[mask][:, None]
        ym = _py_y[None, :]
        denom = np.expm1(ym + am)
        num = (ym * ym + 2.0 * am * ym) ** 1.5
        out[mask] = (T ** 4 / (6.0 * math.pi ** 2)) * ((num / denom) @ _py_wt)
        return out

    I_K_over_T2 = []
    P_fM_over_T4 = []
    Z_fM = (1.0 ** 4) / ((1.0 + m2) ** 2)  # Stratum I minimal pole f_M (M=1, m^2=0.2)
    m_phys_fM = np.array([math.sqrt(m2 / (1.0 + m2))])
    sqrt_u_grid = np.sqrt(u_grid)
    T_vals = np.array([2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 100.0])
    for T in T_vals:
        P_arr = P_free_vec(float(T), sqrt_u_grid)
        # Subtract P_free(T; 0) = pi^2 T^4 / 90 using the exact zero sum rule int rho_m du = 0
        P0 = (math.pi ** 2 / 90.0) * (float(T) ** 4)
        I_K_T = float(np.trapz(rho_m * (P_arr - P0), u_grid))
        I_K_over_T2.append(I_K_T / (T * T))
        P_fM_over_T4.append(float(Z_fM * P_free_vec(float(T), m_phys_fM)[0] / (T ** 4)))

    at_temperature = dict(zip(T_vals, I_K_over_T2))
    assert len(at_temperature) == len(T_vals) == len(I_K_over_T2)
    assert abs(at_temperature[100.0] - coeff_T2_exact) / coeff_T2_exact < 0.05
    assert abs(P_fM_over_T4[-1] - Z_fM * (math.pi ** 2 / 90.0)) < 1e-4

    # KMS violation at T = 1.0 on negative spectral band
    idx_min = int(np.argmin(rho_m))
    u_neg = float(u_grid[idx_min])
    w_neg = math.sqrt(u_neg)
    G_K_neg = math.pi * (1.0 / math.tanh(0.5 * w_neg)) * float(rho_m[idx_min])
    assert G_K_neg < -0.5

    return {
        "fdt_neg_over_pos_band": fdt_ratio,
        "c_sigma_min_L6star": c_sigma_min,
        "ccr_m0": ccr_m0,
        "z_uv_m0": z_uv_m0,
        "ccr_m2_0p2": ccr_m,
        "sj_neg_over_pos_m2_0p2": sj_neg_over_pos,
        "pi_dyn_0_m0p2": pi_dyn_0,
        "lambda_R_max_m0p2": lam_R_max,
        "one_loop_feyn_min": min_feyn,
        "kms_first_moment_exact": first_mom_exact,
        "kms_first_moment_num": first_mom_num,
        "kms_T2_coeff_exact": coeff_T2_exact,
        "kms_I_K_over_T2_at_T80": at_temperature[80.0],
        "kms_I_K_over_T2_at_T100": at_temperature[100.0],
        "kms_G_K_violation_T1": G_K_neg,
        "s_opt": s_opt,
        "im_feyn": im_feyn,
        "T_vals": T_vals,
        "I_K_over_T2": I_K_over_T2,
        "P_fM_over_T4": P_fM_over_T4,
    }


def make_figure_4(q_cert: dict, s1: float, Z1: float) -> None:
    """Generate publication-grade 2-panel Figure 4 for Spectra."""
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

    # Panel (a): One-loop cuts by prescription (Feynman vs Naive PV vs Anselmi-Piva Fakeon)
    ax = axes[0]
    s_opt = q_cert["s_opt"]
    im_feyn = q_cert["im_feyn"]
    im_pv = np.ones_like(s_opt)
    m1 = s_opt > s1
    im_pv[m1] += Z1 * (1.0 - s1 / s_opt[m1])
    m2 = s_opt > 4.0 * s1
    im_pv[m2] += 0.5 * (Z1 ** 2) * np.sqrt(1.0 - 4.0 * s1 / s_opt[m2])

    ax.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax.plot(s_opt, np.ones_like(s_opt), color="#1f4e79", lw=2.0, label=r"Anselmi--Piva Fakeon ($+1$)")
    ax.plot(s_opt, im_pv, color="#d97706", lw=1.6, ls="--", label=r"Naive in-loop $\mathcal{P}$ (fails $-56.9\%$)")
    ax.plot(s_opt, im_feyn, color="#c0392b", lw=1.7, ls="-.", label=r"Feynman $+i\epsilon$ (negative cut)")
    ax.fill_between(s_opt, np.minimum(im_feyn, 0.0), 0.0, color="#c0392b", alpha=0.18)
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(-0.28, 1.22)
    ax.set_xlabel(r"Center-of-mass invariant $s / E_k^2$")
    ax.set_ylabel(r"$16\pi\operatorname{Im} B(s)$")
    ax.set_title(r"(a) One-loop cuts by prescription ($L=6^*$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Finite-T KMS dichotomy — Stefan-Boltzmann T^4 (Stratum I) vs formal signed Matsubara T^2 (L=6*)
    ax = axes[1]
    T_v = q_cert["T_vals"]
    ax.loglog(T_v, [p * (t ** 4) for p, t in zip(q_cert["P_fM_over_T4"], T_v)], "o-", color="#2e7d32", lw=1.8, label=r"Passive Stratum I $f_M$: $P(T)\propto T^4$")
    ax.loglog(T_v, [i2 * (t ** 2) for i2, t in zip(q_cert["I_K_over_T2"], T_v)], "s--", color="#c0392b", lw=1.7, label=r"Signed formal $I_{L=6^*}(T)\propto T^2$")
    # Reference T^2 asymptote
    c_ex = q_cert["kms_T2_coeff_exact"]
    ax.loglog(T_v, c_ex * (T_v ** 2), ":", color="#333333", lw=1.2, label=r"Exact asymptote $\frac{\pi K(0)}{3(a_0-m^2)^2} T^2$")
    ax.set_xlabel(r"Temperature $T / E_k$")
    ax.set_ylabel(r"Thermal pressure / formal Matsubara integral")
    ax.set_title(r"(b) Finite-$T$ KMS positivity vs signed-spectrum diagnostic")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig4_quantization_interacting_and_kms.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    q_ex, a0_ex, q_f, a0_f = solve_L6_star()
    herm = verify_hermitian_pole_and_symbolic_identities(q_ex, a0_ex)
    q_cert = verify_sj_fdt_dyson_largeN_and_kms(q_f, a0_f, herm["s1"], herm["Z1"])
    make_figure_4(q_cert, herm["s1"], herm["Z1"])

    summary = {
        "hermitian_and_symbolic": herm,
        "quantization_interacting_kms": {
            k: v for k, v in q_cert.items() if k not in ("s_opt", "im_feyn", "T_vals", "I_K_over_T2", "P_fM_over_T4")
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_quantization_interacting_qft_and_kms.py: ALL CHECKS PASSED")
    print(f"  L=6* ghost M_g={herm['M_g']:.6f}, Z1={herm['Z1']:.6f}, R_AP(s1)={herm['R_AP_s1']:.6f}")
    print(f"  c_Sigma_min={q_cert['c_sigma_min_L6star']:.3f}, lambda_R_max={q_cert['lambda_R_max_m0p2']:.2f}, R_CS(PV)={herm['R_CS_PV_exact']}")
    for T in (80, 100):
        value = q_cert[f"kms_I_K_over_T2_at_T{T}"]
        print(f"  Formal I/T^2 at T={T}: {value:.6f} vs limit {q_cert['kms_T2_coeff_exact']:.6f}")


if __name__ == "__main__":
    main()
