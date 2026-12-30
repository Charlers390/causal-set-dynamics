#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import scipy.integrate as integrate
import sympy as sym

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_sprinkling_covariance_and_matrices.json")

C4 = math.pi / 24.0


def solve_poly_q(extra_q: list[sym.Rational]) -> tuple[list[float], float]:
    L = 4 + len(extra_q)
    qs = sym.symbols("q0:4")
    q_all = list(qs) + list(extra_q)
    eqs = [
        sym.Eq(sum(q_all[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(L)), 0),
        sym.Eq(sum(q_all[n] * sym.gamma(n + 1) for n in range(L)), 0),
        sym.Eq(sum(q_all[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(L)), 0),
        sym.Eq(
            sum(q_all[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(L)),
            -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6)),
        ),
    ]
    sol = sym.solve(eqs, qs, dict=True)[0]
    q_ex = [sym.simplify(sol[s]) for s in qs] + list(extra_q)
    a0_ex = sym.simplify(-3 * sum(q_ex[n] * sym.gamma(n + 1) * sym.polygamma(0, n + 1) for n in range(L)))
    return [float(sym.N(v, 30)) for v in q_ex], float(sym.N(a0_ex, 30))


def verify_mecke_slivnyak_and_ds4_symbolic() -> dict:
    """Symbolically verify the universal O(eps) two-point Mecke-Slivnyak covariance law and dS_4 embedding."""
    eps, xi1, xi2, xi12, lam1, lam2 = sym.symbols("eps xi1 xi2 xi12 lam1 lam2", positive=True)

    # Multiscale check for (delta1, delta2) in {(0,0), (1,0), (0,1)}
    ms_diffs = {}
    for d1, d2 in [(0, 0), (1, 0), (0, 1)]:
        exact_bivar = ((1 - eps * lam1) ** d1) * ((1 - eps * lam2) ** d2) * sym.exp(
            -lam1 * xi1 - lam2 * xi2 + eps * lam1 * lam2 * xi12
        )
        cov_term = exact_bivar - sym.exp(-lam1 * xi1 - lam2 * xi2)
        lim_coeff = sym.simplify(sym.diff(cov_term, eps).subs(eps, 0))
        K1 = sym.exp(-lam1 * xi1)
        K2 = sym.exp(-lam2 * xi2)
        K1p = sym.diff(K1, xi1)
        K2p = sym.diff(K2, xi2)
        expected = xi12 * K1p * K2p + d1 * K1p * K2 + d2 * K1 * K2p
        diff = sym.simplify(lim_coeff - expected)
        assert diff == 0
        ms_diffs[f"d=({d1},{d2})"] = 0

    # Polynomial basis check for all (a, b) with 0 <= a, b <= 3 and (d1, d2) in {(0,0), (1,0), (0,1)}
    poly_checked = 0
    xi1_t = xi1 - eps * xi12
    xi2_t = xi2 - eps * xi12

    def E_ab_00(a: int, b: int):
        if a < 0 or b < 0:
            return sym.Integer(0)
        return sym.exp(-xi1 - xi2 + eps * xi12) * sum(
            sym.factorial(r) * sym.binomial(a, r) * sym.binomial(b, r)
            * ((eps * xi12) ** r) * (xi1_t ** (a - r)) * (xi2_t ** (b - r))
            for r in range(min(a, b) + 1)
        )

    for a in range(4):
        for b in range(4):
            Ka = (xi1 ** a) * sym.exp(-xi1)
            Kb = (xi2 ** b) * sym.exp(-xi2)
            Kap = sym.diff(Ka, xi1)
            Kbp = sym.diff(Kb, xi2)
            for d1, d2 in [(0, 0), (1, 0), (0, 1)]:
                if (d1, d2) == (0, 0):
                    E_ab = E_ab_00(a, b)
                elif (d1, d2) == (1, 0):
                    E_ab = (1 - eps) * E_ab_00(a, b) + a * eps * E_ab_00(a - 1, b)
                else:
                    E_ab = (1 - eps) * E_ab_00(a, b) + b * eps * E_ab_00(a, b - 1)
                lim_c = sym.simplify(sym.diff(E_ab - Ka * Kb, eps).subs(eps, 0))
                exp_c = xi12 * Kap * Kbp + d1 * Kap * Kb + d2 * Ka * Kbp
                assert sym.simplify(lim_c - exp_c) == 0
                poly_checked += 1

    # 5D Minkowski embedding of flat-slicing dS_4
    H, s, r = sym.symbols("H s r", positive=True)
    X0 = (1 - s ** 2 + r ** 2) / (2 * H * s)
    X4 = (1 + s ** 2 - r ** 2) / (2 * H * s)
    norm_check = sym.simplify(X4 ** 2 - X0 ** 2 + (r / (H * s)) ** 2 - 1 / H ** 2)
    assert norm_check == 0
    cosh_Htau = sym.simplify(H * X4)
    assert sym.simplify(cosh_Htau - (s ** 2 + 1 - r ** 2) / (2 * s)) == 0

    return {
        "multiscale_2pt_diffs": ms_diffs,
        "polynomial_2pt_pairs_verified": poly_checked,
        "dS4_embedding_norm_diff": 0,
    }


def compute_J2_functional(q: list[float]) -> float:
    def f_int(xi: float) -> float:
        p = sum(q[n] * (xi ** n) for n in range(len(q)))
        return (xi ** -0.5) * ((p * math.exp(-xi)) ** 2)

    val, _ = integrate.quad(f_int, 0.0, 50.0, epsabs=1e-13, epsrel=1e-12, limit=200)
    return math.sqrt(6.0 * math.pi) * val


def verify_unaveraged_4d_matrices(q_bdg: list[float], a0_bdg: float, q_l6s: list[float], a0_l6s: float) -> dict:
    """
    Generate real 4D flat Poisson sprinklings at increasing diamond heights,
    verify exact finite-N algebraic identities, Frobenius trace identity,
    Neumann norm growth for unsmeared BDG/L=6*, and boundedness of Johnston-link L_M.
    """
    rng = np.random.default_rng(20260402)
    m2 = 0.20
    M_link = 1.0
    m2_phys = (m2 * M_link ** 2) / (M_link ** 2 + m2)
    Z_link = (M_link ** 4) / ((M_link ** 2 + m2) ** 2)

    # Unsmeared discrete weights for polynomial kernel (eps = 1):
    # f_1(n) = sum_{a=0}^{L-1} q_a (n)_a 0^{n-a} = a! * q_a for n = a, else 0
    w_bdg = [math.factorial(a) * q_bdg[a] for a in range(len(q_bdg))]
    w_l6s = [math.factorial(a) * q_l6s[a] for a in range(len(q_l6s))]

    heights = [4.8, 5.6, 6.4, 7.1]
    scaling_rows = []

    for T_d in heights:
        vol = C4 * (T_d ** 4)
        N = int(rng.poisson(vol))
        N = max(N, 40)
        # Sample N points uniformly in 4D causal diamond |t| + r <= T_d/2
        u = (0.5 * T_d) * (rng.random(N) ** 0.25)
        sign = rng.choice([-1.0, 1.0], size=N)
        t = sign * (0.5 * T_d - u)
        rad = u * (rng.random(N) ** (1.0 / 3.0))
        v = rng.normal(size=(N, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts = np.column_stack([t, v * rad[:, None]])
        # Time-order so causal matrix C is strictly lower triangular
        order = np.argsort(pts[:, 0])
        pts = pts[order]

        dt = pts[:, 0:1] - pts[:, 0:1].T
        dr2 = np.sum((pts[:, None, 1:] - pts[None, :, 1:]) ** 2, axis=2)
        C = ((dt > 0.0) & (dt * dt > dr2)).astype(np.int32)
        # Cardinality of open causal interval |I(j, i)| = (C @ C)_{ij}
        I_card = C @ C

        # Build unsmeared BDG and L=6* matrices
        B_bdg = a0_bdg * np.eye(N)
        for n, wn in enumerate(w_bdg):
            B_bdg += wn * ((C == 1) & (I_card == n)).astype(np.float64)

        B_l6s = a0_l6s * np.eye(N)
        for n, wn in enumerate(w_l6s):
            B_l6s += wn * ((C == 1) & (I_card == n)).astype(np.float64)

        # Build Johnston link operator K_0 and Branch-II operator L_M (rho = 1)
        L0 = ((C == 1) & (I_card == 0)).astype(np.float64)
        K0 = (1.0 / (2.0 * math.pi * math.sqrt(6.0))) * L0
        eyeN = np.eye(N)
        G_john = -K0 @ np.linalg.inv(eyeN + m2_phys * K0)
        L_M = -(M_link ** 2) * np.linalg.inv(eyeN + (M_link ** 2) * K0)
        G_LM = np.linalg.inv(L_M - m2 * eyeN)

        # Verify exact finite-N matrix identity (W.6) to machine precision
        G_LM_exact = -(1.0 / (M_link ** 2 + m2)) * eyeN + Z_link * G_john
        lm_rel_err = float(np.linalg.norm(G_LM - G_LM_exact) / np.linalg.norm(G_LM_exact))
        assert lm_rel_err < 1e-13

        # Invert BDG and L=6* and verify determinant & Frobenius trace identities
        G_bdg = np.linalg.inv(B_bdg - m2 * eyeN)
        G_l6s = np.linalg.inv(B_l6s - m2 * eyeN)

        # Exact log|det| check on B_l6s - m2 I
        _, logdet_l6s = np.linalg.slogdet(B_l6s - m2 * eyeN)
        expected_logdet = N * math.log(abs(a0_l6s - m2))
        assert abs(logdet_l6s - expected_logdet) / abs(expected_logdet) < 1e-11

        # Exact Frobenius trace identity on i Delta_C = i (G - G^T)
        iDelta_l6s = 1j * (G_l6s - G_l6s.T)
        eigs_l6s = np.linalg.eigvalsh(iDelta_l6s)
        pos_sq = float(np.sum(eigs_l6s[eigs_l6s > 0.0] ** 2))
        d_l6s = 1.0 / (a0_l6s - m2)
        frob_sq = float(np.sum((G_l6s - d_l6s * eyeN) ** 2))
        frob_rel_err = abs(pos_sq - frob_sq) / frob_sq
        assert frob_rel_err < 1e-10
        assert abs(float(np.sum(eigs_l6s))) < 1e-9 * float(np.max(np.abs(eigs_l6s)))

        scaling_rows.append({
            "T_d": T_d,
            "N": N,
            "max_abs_G_BDG": float(np.max(np.abs(G_bdg))),
            "max_abs_G_L6star": float(np.max(np.abs(G_l6s))),
            "max_abs_G_LM": float(np.max(np.abs(G_LM))),
            "max_abs_G_Johnston": float(np.max(np.abs(G_john))),
            "lambda_max_iDelta_L6star": float(np.max(eigs_l6s)),
            "LM_identity_rel_err": lm_rel_err,
            "frob_trace_rel_err": frob_rel_err,
        })

    # Verify strict boundedness of L_M and Johnston vs growth of unsmeared L=6*
    assert scaling_rows[-1]["max_abs_G_L6star"] > 50.0 * scaling_rows[-1]["max_abs_G_LM"]
    assert abs(scaling_rows[-1]["max_abs_G_LM"] - 1.0 / (M_link ** 2 + m2)) < 1e-10

    return {"m2": m2, "scaling": scaling_rows}


def make_figure_3(J2_dict: dict, mat_data: dict) -> None:
    """Generate publication-grade 2-panel Figure 3 for Paper I."""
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

    # Panel (a): Shot-noise functional J_2[K] across operators (highlighting fine-tuning penalty)
    ax = axes[0]
    labels = ["BDG\n($L=4$)", "Minimal\n$L=6$", "Dual-Opt\n$L=6^*$", "Clean\n$L=7$"]
    vals = [J2_dict["BDG_L4"], J2_dict["L6_min"], J2_dict["L6_star"], J2_dict["L7_clean"]]
    colors = ["#c0392b", "#2e7d32", "#1f4e79", "#5c6bc0"]
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="black", lw=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0.0, 22.0)
    ax.set_ylabel(r"Shot-noise functional $\mathcal{J}_2[K]$")
    ax.set_title(r"(a) Single-point 4D shot-noise functional $\mathcal{J}_2[K]$")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (b): Single-realization matrix inversion norm scaling with N
    ax = axes[1]
    rows = mat_data["scaling"]
    Ns = [r["N"] for r in rows]
    ax.semilogy(Ns, [r["max_abs_G_L6star"] for r in rows], "o-", color="#c0392b", lw=1.7, label=r"Unsmeared $L=6^*$ (Neumann blowup)")
    ax.semilogy(Ns, [r["max_abs_G_BDG"] for r in rows], "s--", color="#d97706", lw=1.5, label=r"Unsmeared 4D BDG ($L=4$)")
    ax.semilogy(Ns, [r["max_abs_G_LM"] for r in rows], "^-", color="#1f4e79", lw=1.7, label=r"Branch-II link operator $\mathbf{L}_M$ (bounded)")
    ax.semilogy(Ns, [r["max_abs_G_Johnston"] for r in rows], "d:", color="#2e7d32", lw=1.5, label=r"Local Johnston 2009 (bounded)")
    ax.set_xlabel(r"Causal diamond cardinality $N$")
    ax.set_ylabel(r"$\max_{i,j}|(\mathbf{G}_{\mathrm{ret},\mathcal{C}})_{ij}|$")
    ax.set_title(r"(b) Unaveraged 4D causal-set matrix inversion ($m^2=0.20$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig3_sprinkling_covariance_and_matrices.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sym_cert = verify_mecke_slivnyak_and_ds4_symbolic()
    q_bdg, a0_bdg = solve_poly_q([])
    q_l6, _ = solve_poly_q([sym.Rational(14, 5), sym.Rational(-1, 5)])
    q_l6s, a0_l6s = solve_poly_q([sym.Rational(22, 5), sym.Rational(-3, 10)])
    q_l7, _ = solve_poly_q([sym.Rational(-1, 5), sym.Rational(8, 25), sym.Rational(-7, 250)])

    J2_dict = {
        "BDG_L4": compute_J2_functional(q_bdg),
        "L6_min": compute_J2_functional(q_l6),
        "L6_star": compute_J2_functional(q_l6s),
        "L7_clean": compute_J2_functional(q_l7),
    }
    assert abs(J2_dict["BDG_L4"] - 17.8546) < 1e-2
    assert abs(J2_dict["L6_min"] - 9.2287) < 1e-2
    assert abs(J2_dict["L6_star"] - 11.28) < 0.05

    mat_data = verify_unaveraged_4d_matrices(q_bdg, a0_bdg, q_l6s, a0_l6s)
    make_figure_3(J2_dict, mat_data)

    summary = {
        "symbolic_covariance_and_dS4": sym_cert,
        "J2_shot_noise": J2_dict,
        "unaveraged_matrices": mat_data,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_sprinkling_covariance_and_unaveraged_matrices.py: ALL CHECKS PASSED")
    print(f"  J2: BDG={J2_dict['BDG_L4']:.3f}, L6={J2_dict['L6_min']:.3f}, L6*={J2_dict['L6_star']:.3f}, L7={J2_dict['L7_clean']:.3f}")
    print(f"  Largest diamond N={mat_data['scaling'][-1]['N']}: max|G_L6*|={mat_data['scaling'][-1]['max_abs_G_L6star']:.1f}, max|G_LM|={mat_data['scaling'][-1]['max_abs_G_LM']:.4f}")


if __name__ == "__main__":
    main()
