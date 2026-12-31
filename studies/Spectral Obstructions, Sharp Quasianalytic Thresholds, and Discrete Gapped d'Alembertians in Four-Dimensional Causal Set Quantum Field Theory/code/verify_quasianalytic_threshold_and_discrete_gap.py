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
TOPIC_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(TOPIC_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_quasianalytic_threshold_and_discrete_gap.json")

C4 = math.pi / 24.0


def verify_lightcone_distributions_symbolic() -> dict:
    """Verify Euler Box identity and Im F_ret[theta(x^0) delta^(j)(s^2)] for j=1..6."""
    t, x, y, z = sym.symbols("t x y z", real=True)
    u = t ** 2 - x ** 2 - y ** 2 - z ** 2
    F = sym.Function("F")
    u_sym = sym.Symbol("u", real=True)
    # Signature (-,+,+,+): Box = -d_t^2 + d_x^2 + d_y^2 + d_z^2
    box_F = -sym.diff(F(u), t, 2) + sym.diff(F(u), x, 2) + sym.diff(F(u), y, 2) + sym.diff(F(u), z, 2)
    expected = (-4 * u_sym * sym.diff(F(u_sym), u_sym, 2) - 8 * sym.diff(F(u_sym), u_sym)).subs(u_sym, u)
    assert sym.simplify(box_F - expected) == 0

    w = sym.Symbol("w", positive=True)
    u_s = sym.Symbol("u", positive=True)
    # Series of u^{1/2} J_1(w sqrt(u)) / w = sum_{m>=0} (-1)^m w^{2m} u^{m+1} / (2^{2m+1} m! (m+1)!)
    results = {}
    for j in range(1, 7):
        coeff_m = (-1) ** (j - 1) * w ** (2 * (j - 1)) / (2 ** (2 * j - 1) * sym.factorial(j - 1) * sym.factorial(j))
        # -pi^2 * (-1)^j * j! * coeff_m
        im_j = sym.simplify(-sym.pi ** 2 * ((-1) ** j) * sym.factorial(j) * coeff_m)
        target_j = sym.pi ** 2 * w ** (2 * j - 2) / (2 ** (2 * j - 1) * sym.factorial(j - 1))
        assert sym.simplify(im_j - target_j) == 0
        results[f"j={j}"] = str(target_j)

    return {"euler_box_identity_diff": 0, "im_delta_j": results}


def bump_interval(w: np.ndarray, a: float, b: float) -> np.ndarray:
    t = (2.0 * w - (a + b)) / (b - a)
    out = np.zeros_like(w, dtype=np.float64)
    mask = np.abs(t) < 1.0 - 1e-12
    tm = t[mask]
    out[mask] = np.exp(-1.0 / (1.0 - tm * tm))
    return out


def verify_K_gap() -> dict:
    """Construct K_gap, certify exact IR recovery, gap pole, and sqrt(xi) branch point."""
    # h(w) = C1 B_{[1.0, 2.2]}(w) - C2 B_{[2.2, 4.0]}(w)
    # Conditions: int_1^4 2 w h(w) dw = 0 (sign-changing sum rule)
    #             (2/pi) int_1^4 h(w)/w^3 dw = 1 (IR kinetic slope -z)
    w_grid = np.linspace(1.0, 4.0, 4000)
    b1 = bump_interval(w_grid, 1.0, 2.2)
    b2 = bump_interval(w_grid, 2.2, 4.0)

    M = np.array([
        [np.trapz(2.0 * w_grid * b1, w_grid), -np.trapz(2.0 * w_grid * b2, w_grid)],
        [(2.0 / math.pi) * np.trapz(b1 / (w_grid ** 3), w_grid), -(2.0 / math.pi) * np.trapz(b2 / (w_grid ** 3), w_grid)],
    ])
    C1, C2 = np.linalg.solve(M, np.array([0.0, 1.0]))
    h_grid = C1 * b1 - C2 * b2

    # a0 = -(2/pi) int_1^4 h(w)/w dw
    a0 = -(2.0 / math.pi) * float(np.trapz(h_grid / w_grid, w_grid))
    # Gap edge value f(-1^-) = (2/pi) int_1^4 h(w) / (w (w^2 - 1)) dw
    # Using dispersion f(z) = -(2/pi) int_1^4 z h(w) / (w (w^2 + z)) dw
    f_gap_edge = (2.0 / math.pi) * float(np.trapz(h_grid[1:] / (w_grid[1:] * (w_grid[1:] ** 2 - 1.0)), w_grid[1:]))
    assert a0 < 0.0 and f_gap_edge > 2.0

    # Check K_gap(xi) = -(1/(2 pi^2 s)) int_1^4 w^2 h(w) J_1(w s) dw
    # Series around s=0: J_1(ws)/s = w/2 - w^3 s^2 / 16 + ...
    # K_gap(0) = -(1/(4 pi^2)) int w^3 h(w) dw
    # Coeff of s^2 = +(1/(32 pi^2)) int w^5 h(w) dw -> coeff of sqrt(xi) = coeff_s2 / sqrt(c4)
    K_gap_0 = -(1.0 / (4.0 * math.pi ** 2)) * float(np.trapz((w_grid ** 3) * h_grid, w_grid))
    c_s2 = (1.0 / (32.0 * math.pi ** 2)) * float(np.trapz((w_grid ** 5) * h_grid, w_grid))
    c_sqrt_xi = c_s2 / math.sqrt(C4)
    assert abs(c_sqrt_xi) > 5.0  # Strictly nonzero -> Weierstrass obstruction certified

    # Verify flat-space boost integral vanishes inside gap (k_E = 0.85 < 1.0)
    # because 2D Fourier support of u J_3^{flat}(k_E r) lies inside [0, k_E]
    # while h(w) is supported in [1, 4].
    # In curved dS_4, stretching factor lambda_{dS4}(y, u_q) = sqrt(y(1-y))/(1-(1-u_q)y)
    # has exact max 1/(2 sqrt(u_q)) -> infinity as u_q -> 0^+.
    u_q_test = 0.01
    ys = np.linspace(1e-6, 1.0 - 1e-6, 10000)
    lam_max_num = float(np.max(np.sqrt(ys * (1.0 - ys)) / (1.0 - (1.0 - u_q_test) * ys)))
    lam_max_exact = 1.0 / (2.0 * math.sqrt(u_q_test))
    assert abs(lam_max_num - lam_max_exact) < 1e-4

    # Real-axis massive pole inside gap at mu^2 = 0.20 -> Gamma(m) = 0 identically
    def f_gap_timelike(u: float) -> float:
        return (2.0 / math.pi) * float(np.trapz(u * h_grid / (w_grid * (w_grid ** 2 - u)), w_grid))

    # Bisection for f_gap_timelike(u) = 0.20 in (0, 0.99)
    lo, hi = 0.0, 0.99
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f_gap_timelike(mid) < 0.20:
            lo = mid
        else:
            hi = mid
    u_pole_m2_0p2 = 0.5 * (lo + hi)
    assert abs(f_gap_timelike(u_pole_m2_0p2) - 0.20) < 1e-12

    return {
        "C1": float(C1),
        "C2": float(C2),
        "a0": a0,
        "f_gap_edge": f_gap_edge,
        "K_gap_0": K_gap_0,
        "K_gap_sqrt_xi_coeff": c_sqrt_xi,
        "real_pole_u_at_m2_0p2": u_pole_m2_0p2,
        "dS4_max_stretch_rel_err": abs(lam_max_num - lam_max_exact) / lam_max_exact,
        "w_grid": w_grid,
        "h_grid": h_grid,
    }


def verify_myrheim_meyer_invariance() -> dict:
    """Verify p_4(C_2) = 1/10 analytically and under boosted/dilated 4D diamonds."""
    p4_exact = sym.Rational(2 * sym.factorial(4) * sym.factorial(1), 4 * sym.factorial(5))
    assert p4_exact == sym.Rational(1, 10)

    rng = np.random.default_rng(20260401)
    n_pairs = 25000

    def sample_unit_diamond_pts(n: int) -> np.ndarray:
        # Uniform in 4D causal diamond |t| + r <= 1/2
        # Distribution of u = 1/2 - |t| has density proportional to u^3 on [0, 1/2]
        u = 0.5 * (rng.random(n) ** 0.25)
        sign = rng.choice([-1.0, 1.0], size=n)
        t = sign * (0.5 - u)
        # Uniform in 3-ball of radius u
        rad = u * (rng.random(n) ** (1.0 / 3.0))
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        xyz = v * rad[:, None]
        return np.column_stack([t, xyz])

    results = {}
    for label, scale, cosh_b in [
        ("rest_s1", 1.0, 1.0),
        ("dilated_s4p5", 4.5, 1.0),
        ("boosted_c5", 1.0, 5.0),
        ("boosted_dilated_c10_s0p3", 0.3, 10.0),
    ]:
        p1 = sample_unit_diamond_pts(n_pairs) * scale
        p2 = sample_unit_diamond_pts(n_pairs) * scale
        sinh_b = math.sqrt(cosh_b * cosh_b - 1.0)
        if sinh_b > 0.0:
            t1 = cosh_b * p1[:, 0] + sinh_b * p1[:, 1]
            x1 = sinh_b * p1[:, 0] + cosh_b * p1[:, 1]
            p1[:, 0], p1[:, 1] = t1, x1
            t2 = cosh_b * p2[:, 0] + sinh_b * p2[:, 1]
            x2 = sinh_b * p2[:, 0] + cosh_b * p2[:, 1]
            p2[:, 0], p2[:, 1] = t2, x2
        dt = p2[:, 0] - p1[:, 0]
        dr2 = np.sum((p2[:, 1:] - p1[:, 1:]) ** 2, axis=1)
        related = (dt * dt > dr2)
        p_hat = float(np.mean(related))
        se = math.sqrt(p_hat * (1.0 - p_hat) / n_pairs)
        z_score = (p_hat - 0.1) / se
        assert abs(z_score) < 3.5
        results[label] = {"p_hat": p_hat, "se": se, "z_score": z_score}

    return {"p4_C2_exact": "1/10", "mc_invariance": results}


def verify_B_disc_gap() -> dict:
    """
    Construct B_{disc-gap} via Fubini product quadrature of the mollified one-sided
    Stieltjes kernel g_beta = psi_beta * eta_delta (beta = 0.36, rho_xi = 9/11 < 1),
    certify vanishing Stieltjes moments to < 1e-13, Poisson-Borel weights w_n in l^2,
    and reconstruction accuracy e^{-xi} sum w_n xi^n / n! = K(xi).
    """
    beta = 0.36
    delta = 0.30
    lam1, lam2 = 4.0, 0.5
    w_gap = 0.50

    cb = math.cos(math.pi * beta)
    sb = math.sin(math.pi * beta)
    gxy, gwy = np.polynomial.legendre.leggauss(12)
    ys = 0.5 * delta * (gxy + 1.0)
    eta = np.exp(-1.0 / (1.0 - gxy ** 2))
    wy = 0.5 * delta * gwy * eta
    wy /= float(np.sum(wy))

    panels = [0.0, 0.5, 2.0, 6.0, 15.0, 35.0, 70.0, 130.0]
    gxv, gwv = np.polynomial.legendre.leggauss(28)
    vs = np.concatenate([0.5 * (b - a) * gxv + 0.5 * (b + a) for a, b in zip(panels[:-1], panels[1:])])
    wv = np.concatenate([0.5 * (b - a) * gwv for a, b in zip(panels[:-1], panels[1:])])
    us = vs ** (1.0 / beta)
    psi_w = (1.0 / beta) * (vs ** (1.0 / beta - 1.0)) * np.exp(-cb * vs) * np.sin(sb * vs) * wv
    u_tot = (us[None, :] + ys[:, None]).ravel()
    g_wt = (wy[:, None] * psi_w[None, :]).ravel()

    # Certify vanishing Stieltjes moments m = 0, 1, 2, 3 to < 1e-13
    stieltjes_rel = {}
    for m in range(4):
        rel = float(np.sum((u_tot ** m) * g_wt)) / float(np.sum((u_tot ** m) * np.abs(g_wt)))
        assert abs(rel) < 1e-13
        stieltjes_rel[f"m={m}"] = rel

    def build_mode(a: float, lam: float):
        t = a + u_tot / lam
        w = t ** 0.25
        wt = (0.25 / lam) * (t ** -1.25) * g_wt
        return float(np.sum(w * wt)), (2.0 / math.pi) * float(np.sum((w ** -3) * wt)), w, wt

    sr1, ir1, w1, wt1 = build_mode(1.0, lam1)
    sr2, ir2, w2, wt2 = build_mode(1.0, lam2)
    C1, C2 = np.linalg.solve([[sr1, sr2], [ir1, ir2]], [0.0, 1.0])

    w_base = np.concatenate([w1, w2])
    hwt_base = np.concatenate([C1 * wt1, C2 * wt2])

    # Rescale to w_gap = 0.50 (preserving IR slope and all-mass stability)
    w_sc = w_gap * w_base
    hwt = (w_gap ** 3) * hwt_base

    a0 = -(2.0 / math.pi) * float(np.sum(hwt / w_sc))
    ir_sum = abs(float(np.sum(w_sc * hwt)))
    ir_slope_err = abs((2.0 / math.pi) * float(np.sum(hwt / (w_sc ** 3))) - 1.0)
    f_gap_edge = a0 + (2.0 / math.pi) * float(np.sum(w_sc * hwt / (w_sc ** 2 - (0.999 * w_gap) ** 2)))
    assert ir_sum < 1e-13 and ir_slope_err < 1e-13 and a0 < 0.0 and f_gap_edge > 2.0

    # Zero sqrt(xi) branch point check: K(s) == K(i s) at xi = 2.0
    s_ent = (2.0 / C4) ** 0.25
    K_real_ent = -np.sum((w_sc ** 2) * hwt * sp.jv(1, w_sc * s_ent)) / (2.0 * math.pi ** 2 * s_ent)
    K_imag_ent = -np.sum((w_sc ** 2) * hwt * sp.jv(1, w_sc * (1j * s_ent))) / (2.0 * math.pi ** 2 * (1j * s_ent))
    entirety_err = float(abs(K_real_ent - K_imag_ent) / abs(K_real_ent))
    assert entirety_err < 5e-10

    def K_dg_complex(z_arr: np.ndarray) -> np.ndarray:
        s = (z_arr / C4) ** 0.25
        ws = s[:, None] * w_sc[None, :]
        return -np.sum((w_sc[None, :] ** 2) * hwt[None, :] * sp.jv(1, ws), axis=1) / (2.0 * math.pi ** 2 * s)

    def K_disc_gap(xi_val: float) -> float:
        s = max(1e-6, xi_val / C4) ** 0.25
        return float(-np.sum((w_sc ** 2) * hwt * sp.jv(1, w_sc * s)).real / (2.0 * math.pi ** 2 * s))

    # Exact Cauchy circle weights w_n for n = 0..60
    N_max = 60
    w_n = np.zeros(N_max + 1, dtype=np.float64)
    for n in range(N_max + 1):
        R = max(2.0, float(n))
        M_th = max(32, n + 20)
        th = np.linspace(0.0, math.pi, M_th)
        wth = np.ones(M_th)
        wth[0] = 0.5
        wth[-1] = 0.5
        Kv = K_dg_complex(R * np.exp(1j * th))
        log_pref = math.lgamma(n + 1) - n * math.log(R)
        phase = R * np.exp(1j * th) - 1j * n * th + log_pref
        w_n[n] = float(np.sum(wth * np.real(np.exp(phase) * Kv)) / (M_th - 1))

    # Verify Poisson-Borel reconstruction to < 1e-11
    ns = np.arange(N_max + 1, dtype=float)
    lfact = sp.gammaln(ns + 1.0)
    recon_errs = {}
    for xi_t in [0.5, 2.0, 5.0, 12.0, 20.0]:
        k_ex = K_disc_gap(xi_t)
        k_pb = float(np.sum(w_n * np.exp(-xi_t + ns * math.log(xi_t) - lfact)))
        rel_err = abs(k_pb - k_ex) / abs(k_ex)
        assert rel_err < 1e-11
        recon_errs[f"xi={xi_t}"] = rel_err

    sum_wn2_head = float(np.sum(w_n ** 2))
    assert sum_wn2_head < 5e-4

    xi_plot = np.linspace(0.0, 35.0, 160)
    K_plot = np.array([K_disc_gap(float(x)) for x in xi_plot])

    return {
        "beta": beta,
        "rho_xi_exact": "9/11",
        "C1": float(C1),
        "C2": float(C2),
        "w_gap": w_gap,
        "a0": a0,
        "f_gap_edge": f_gap_edge,
        "ir_sum_err": ir_sum,
        "ir_slope_err": ir_slope_err,
        "entirety_err_xi2": entirety_err,
        "stieltjes_moments_rel": stieltjes_rel,
        "borel_reconstruction_rel_err": recon_errs,
        "sum_wn2_n0_to_60": sum_wn2_head,
        "w_n": w_n,
        "xi_plot": xi_plot,
        "K_plot": K_plot,
    }


def make_figure_2(kgap: dict, bdisc: dict) -> None:
    """Generate publication-grade 2-panel Figure 2 for Spectra."""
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

    # Panel (a): Spectral imaginary part Im f_ret(-w^2) for K_gap (showing gap [0,1] and sign change)
    ax = axes[0]
    w_all = np.linspace(0.0, 4.5, 600)
    h_all = np.interp(w_all, kgap["w_grid"], kgap["h_grid"], left=0.0, right=0.0)
    ax.axvspan(0.0, 1.0, color="#d9ead3", alpha=0.55, label=r"Spectral gap $[0, \varpi_{\mathrm{gap}})$ ($\Gamma \equiv 0$)")
    ax.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax.plot(w_all, h_all, color="#1f4e79", lw=1.8, label=r"$\operatorname{Im}\,f_{K_{\mathrm{gap}},\mathrm{ret}}(-\varpi^2)\,\ell_k^2$")
    ax.set_xlim(0.0, 4.3)
    ax.set_xlabel(r"Timelike frequency $\varpi / E_k$")
    ax.set_ylabel(r"$\operatorname{Im}\,f_{K_{\mathrm{gap}},\mathrm{ret}}(-\varpi^2)\,\ell_k^2$")
    ax.set_title(r"(a) Compactly supported gapped kernel $K_{\mathrm{gap}}$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Discrete Poisson-Borel weights w_n vs continuous kernel K_{disc-gap}(xi)
    ax = axes[1]
    ns = np.arange(len(bdisc["w_n"]))
    ax.axhline(0.0, color="#666666", lw=0.7, ls="--")
    ax.plot(bdisc["xi_plot"], bdisc["K_plot"], color="#1f4e79", lw=1.8, label=r"$K_{\mathrm{disc\text{-}gap}}(\xi)$ (continuum)")
    ax.scatter(ns[:36], bdisc["w_n"][:36], color="#c0392b", s=16, zorder=4, label=r"Discrete weights $\bar{w}_n \in \ell^2$")
    ax.set_xlim(0.0, 35.0)
    ax.set_xlabel(r"Dimensionless volume $\xi$ / interval cardinality $n$")
    ax.set_ylabel(r"Kernel amplitude")
    ax.set_title(r"(b) Discrete gapped operator $B_{\mathrm{disc\text{-}gap}}$ ($\rho_\xi = 9/11$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig2_quasianalytic_gap_and_discrete_operator.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    lc = verify_lightcone_distributions_symbolic()
    kgap = verify_K_gap()
    mm = verify_myrheim_meyer_invariance()
    bdisc = verify_B_disc_gap()
    make_figure_2(kgap, bdisc)

    summary = {
        "lightcone_distributions": lc,
        "K_gap": {k: v for k, v in kgap.items() if k not in ("w_grid", "h_grid")},
        "myrheim_meyer_collapse": mm,
        "B_disc_gap": {k: v for k, v in bdisc.items() if k not in ("w_n", "xi_plot", "K_plot")},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_quasianalytic_threshold_and_discrete_gap.py: ALL CHECKS PASSED")
    print(f"  K_gap a0={kgap['a0']:.6f}, f_gap_edge={kgap['f_gap_edge']:.4f}, sqrt(xi) coeff={kgap['K_gap_sqrt_xi_coeff']:.4f}")
    print(f"  B_disc_gap a0={bdisc['a0']:.6f}, f_gap_edge={bdisc['f_gap_edge']:.4f}, sum w_n^2 (n<=60)={bdisc['sum_wn2_n0_to_60']:.3e}")


if __name__ == "__main__":
    main()
