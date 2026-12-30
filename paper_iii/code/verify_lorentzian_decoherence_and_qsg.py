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
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_lorentzian_decoherence_and_qsg.json")


def sample_4d_minkowski_diamond(N: int, rng: np.random.Generator) -> np.ndarray:
    """Exact rejection-free sampling of N uniform points in the unit-height 4D Minkowski diamond."""
    # Diamond |t| + r < 1/2: density in (t, r) is proportional to r^2 with 0 <= r <= 1/2 - |t|.
    # Let u = 2|t| in [0, 1], then slice volume ~ (1 - u)^3 => P(u > x) = (1 - x)^4 => u = 1 - U^{1/4}!
    u = 1.0 - (rng.random(N) ** 0.25)
    signs = np.where(rng.random(N) < 0.5, -1.0, 1.0)
    t = 0.5 * signs * u
    r_max = 0.5 - np.abs(t)
    r = r_max * (rng.random(N) ** (1.0 / 3.0))
    # Uniform direction on S^2
    z_dir = 2.0 * rng.random(N) - 1.0
    phi = 2.0 * math.pi * rng.random(N)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - z_dir * z_dir))
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * z_dir
    pts = np.column_stack([t, x, y, z])
    return pts[np.argsort(pts[:, 0])]


def bdg_action_eps1(pts: np.ndarray) -> float:
    """Exact 4D BDG (eps = 1) action S_BDG = -(a_0 N + sum f_1(n) N_n) on a 4D sprinkling."""
    # Causal matrix: dt > dr (strictly upper triangular since sorted by t)
    dt = pts[None, :, 0] - pts[:, None, 0]
    dx2 = np.sum((pts[None, :, 1:] - pts[:, None, 1:]) ** 2, axis=2)
    C = ((dt > 0.0) & (dt * dt > dx2)).astype(np.int32)
    # Number of elements strictly between i and j is (C @ C)[i, j]
    iv = C @ C
    N_pts = pts.shape[0]
    upper_c = C == 1
    iv_vals = iv[upper_c]
    N0 = int(np.sum(iv_vals == 0))
    N1 = int(np.sum(iv_vals == 1))
    N2 = int(np.sum(iv_vals == 2))
    N3 = int(np.sum(iv_vals == 3))
    # 4D BDG: a0 = -4/sqrt(6), f_1 = (4/sqrt(6)) * [1, -9, 16, -8]
    c_fac = 4.0 / math.sqrt(6.0)
    return -c_fac * (-N_pts + N0 - 9 * N1 + 16 * N2 - 8 * N3)


def verify_lorentzian_decoherence_gap() -> dict:
    """Certify Theorem Z1 (exact overlap integral, J_{-1/2}[K], and empirical coherent-sum collapse)."""
    x = sym.Symbol("x", positive=True)
    ov_int = sym.integrate(x * (1 - x) ** 2, (x, 0, 1))
    assert ov_int == sym.Rational(1, 12)
    c4 = sym.pi / 24
    assert sym.simplify(sym.pi / (48 * c4) - sym.Rational(1, 2)) == 0

    # Exact direct J_{-1/2}[K] = int_0^inf xi^{-1/2} K(xi)^2 dxi for 4D BDG and L=6*
    q_BDG = [4.0 / math.sqrt(6.0) * v for v in (1.0, -9.0, 8.0, -4.0 / 3.0)]
    qs = sym.symbols("q0:4")
    qa = list(qs) + [sym.Rational(22, 5), sym.Rational(-3, 10)]
    eqs = [
        sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(6)), 0),
        sym.Eq(sum(qa[n] * sym.gamma(n + 1) for n in range(6)), 0),
        sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(6)), 0),
        sym.Eq(
            sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(6)),
            -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6)),
        ),
    ]
    sol = sym.solve(eqs, qs, dict=True)[0]
    q_L6s = [float(sym.N(sol[s], 30)) for s in qs] + [4.4, -0.3]

    def J_mhalf(q_vec: list[float]) -> float:
        tot = 0.0
        for a, qa_v in enumerate(q_vec):
            for b, qb_v in enumerate(q_vec):
                tot += qa_v * qb_v * math.gamma(a + b + 0.5) / (2.0 ** (a + b + 0.5))
        return tot

    Jmh_BDG = J_mhalf(q_BDG)
    Jmh_L6s = J_mhalf(q_L6s)
    assert abs(Jmh_BDG - 4.112437) < 1e-5
    assert abs(Jmh_L6s - 2.597927) < 1e-5

    # Direct empirical coherent sum on M=120 real 4D Minkowski sprinklings at N=80
    rng = np.random.default_rng(20260401)
    M_ens = 120
    N_spr = 80
    S_samples = np.array([bdg_action_eps1(sample_4d_minkowski_diamond(N_spr, rng)) for _ in range(M_ens)])
    K0_BDG = q_BDG[0]
    eta_grid = np.linspace(0.0, 2.0 * math.pi, 181)
    beta_grid = eta_grid / K0_BDG
    coh_curve = np.abs(np.mean(np.exp(1j * np.outer(beta_grid, S_samples)), axis=1))
    in_win = (eta_grid >= 2.0 * math.pi / 3.0) & (eta_grid <= 4.0 * math.pi / 3.0)
    mean_coh_window = float(np.mean(coh_curve[in_win]))
    noise_floor = 1.0 / math.sqrt(M_ens)
    # Coherent peak == 1 at eta=0, collapsed to ~noise_floor inside resonance window
    assert abs(coh_curve[0] - 1.0) < 1e-12
    assert mean_coh_window < 1.35 * noise_floor
    beta_res = math.pi / K0_BDG
    phase_var_res = float((beta_res ** 2) * np.var(S_samples, ddof=1))
    assert phase_var_res > 1.0e4

    return {
        "overlap_integral_exact": "1/12",
        "J_mhalf_BDG": Jmh_BDG,
        "J_mhalf_L6s": Jmh_L6s,
        "N_sprinkling": N_spr,
        "M_ensemble": M_ens,
        "mean_coherent_sum_in_window": mean_coh_window,
        "peak_on_window_grid": float(max(coh_curve[in_win])),
        "random_phase_noise_floor": noise_floor,
        "phase_var_at_eta_pi": phase_var_res,
        "eta_grid": eta_grid,
        "coh_curve": coh_curve,
    }


def verify_complex_qsg_and_kraus_trilemma() -> dict:
    """Certify Theorem Z2, AA2a-b, and AI3a (complex percolation, finite-stage posts, rank-3, spin-1 Kraus)."""
    # Symbolic ell^2 trace trichotomy identity
    xr, yi = sym.symbols("x y", real=True)
    z = xr + sym.I * yi
    lhs = sym.simplify(sym.Abs(z / (1 + z)) ** 2 + sym.Abs(1 / (1 + z)) ** 2 - 1)
    rhs = -2 * xr / ((1 + xr) ** 2 + yi ** 2)
    assert sym.simplify(lhs - rhs) == 0

    def finite_post_measure(N: int, k_idx: int, z_val: complex) -> float:
        """Exact finite-stage post measure for node k_idx in {0..N-1} under t_n = z^n."""
        q = 1.0 / (1.0 + z_val)
        prod_past = 1.0 + 0.0j
        for j in range(1, k_idx + 1):
            prod_past *= (1.0 - (q ** j))
        prod_fut = 1.0 + 0.0j
        for j in range(1, N - k_idx):
            prod_fut *= (1.0 - (q ** j))
        return float(abs(prod_past * prod_fut) ** 2)

    def asymp_post_measure(z_val: complex) -> float:
        q = 1.0 / (1.0 + z_val)
        prod = 1.0 + 0.0j
        for j in range(1, 300):
            prod *= (1.0 - (q ** j))
        return float(abs(prod) ** 4)

    mu_y1_asymp = asymp_post_measure(1.0j)
    mu_y05_asymp = asymp_post_measure(0.5j)
    mu_y2_asymp = asymp_post_measure(2.0j)
    assert abs(mu_y1_asymp - 2.571437) < 1e-5
    assert abs(mu_y05_asymp - 7.0096) < 1e-3
    assert abs(mu_y2_asymp - 1.4272) < 1e-3

    # Exact all-history verification at N=5 (2^10 = 1,024 histories) for single channel and rank-3 superposition
    def exact_all_history_N5(z_list: list[complex], weights: list[float]) -> tuple[float, list[float]]:
        N = 5
        edges = [(i, j) for i in range(N) for j in range(i + 1, N)]
        n_e = len(edges)  # 10
        amps_by_ch = [np.zeros(1 << n_e, dtype=np.complex128) for _ in z_list]
        post_masks = [np.zeros(1 << n_e, dtype=bool) for _ in range(N)]

        for h_idx in range(1 << n_e):
            # Adjacency matrix & transitive closure
            adj = [[False] * N for _ in range(N)]
            e_cnt = 0
            for b, (i, j) in enumerate(edges):
                if (h_idx >> b) & 1:
                    adj[i][j] = True
                    e_cnt += 1
            for mid in range(N):
                for i in range(mid):
                    if adj[i][mid]:
                        for j in range(mid + 1, N):
                            if adj[mid][j]:
                                adj[i][j] = True
            for k in range(N):
                ok = True
                for i in range(k):
                    if not adj[i][k]:
                        ok = False
                        break
                if ok:
                    for j in range(k + 1, N):
                        if not adj[k][j]:
                            ok = False
                            break
                post_masks[k][h_idx] = ok
            for ch_i, zv in enumerate(z_list):
                p = zv / (1.0 + zv)
                q = 1.0 / (1.0 + zv)
                amps_by_ch[ch_i][h_idx] = (p ** e_cnt) * (q ** (n_e - e_cnt))

        tr_D = sum(w * float(np.sum(np.abs(a) ** 2)) for w, a in zip(weights, amps_by_ch))
        mu_posts = []
        for k in range(N):
            val = sum(w * float(abs(np.sum(a[post_masks[k]])) ** 2) for w, a in zip(weights, amps_by_ch))
            mu_posts.append(val)
        return tr_D, mu_posts

    tr_single, posts_single = exact_all_history_N5([1.0j], [1.0])
    assert abs(tr_single - 1.0) < 1e-13
    max_err_single_N5 = max(abs(posts_single[k] - finite_post_measure(5, k, 1.0j)) for k in range(5))
    assert max_err_single_N5 < 1e-13

    # Rank-3 commuting unitary-axis superposition (Theorem AA2a)
    z_r3 = [0.5j, 1.0j, 2.0j]
    w_r3 = [0.25, 0.50, 0.25]
    tr_r3, posts_r3 = exact_all_history_N5(z_r3, w_r3)
    assert abs(tr_r3 - 1.0) < 1e-13
    pred_r3 = [sum(w * finite_post_measure(5, k, zv) for w, zv in zip(w_r3, z_r3)) for k in range(5)]
    max_err_r3_N5 = max(abs(posts_r3[k] - pred_r3[k]) for k in range(5))
    assert max_err_r3_N5 < 1e-13
    asymp_r3 = sum(w * asymp_post_measure(zv) for w, zv in zip(w_r3, z_r3))
    assert abs(asymp_r3 - 3.3949) < 1e-3

    # Finite-stage cylinder convergence at y=1.0 (Theorem AI3a)
    N_cyl = [10, 20, 40, 80, 120, 160]
    mu_cyl_y1 = [finite_post_measure(N, N // 2, 1.0j) for N in N_cyl]
    err_cyl_160 = abs(mu_cyl_y1[-1] - mu_y1_asymp)
    assert abs(mu_cyl_y1[2] - 2.56642) < 1e-4
    assert err_cyl_160 < 1e-11

    # Explicit noncommutative d=3 spin-1 tetrahedral Kraus family (Theorem AA2b)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    Jx = inv_sqrt2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
    Jy = inv_sqrt2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    Jz = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.complex128)
    assert np.linalg.norm(Jx @ Jx + Jy @ Jy + Jz @ Jz - 2.0 * np.eye(3)) < 1e-14

    s3 = 1.0 / math.sqrt(3.0)
    tet_vecs = [
        np.array([s3, s3, s3]),
        np.array([s3, -s3, -s3]),
        np.array([-s3, s3, -s3]),
        np.array([-s3, -s3, s3]),
    ]

    def build_kraus(theta: float) -> list[np.ndarray]:
        # alpha_0 = cos^2(theta/2) - (3/4) sin^2(theta/2)? Choose simple exact 4-branch parameterization:
        # alpha_0 = 1 - (3/4) sin^2(theta), alpha_{1,2,3} = (1/4) sin^2(theta) => sum alpha_a == 1
        # sum alpha_a^2 = (1 - 3s/4)^2 + 3 (s/4)^2 = 1 - 3s/2 + 3s^2/4 (with s = sin^2(theta))
        # Set (8/3) kappa^2 = 1 - sum alpha_a^2 = (3s/2)(1 - s/2) => kappa = sqrt((9/16) s (1 - s/2))
        s = math.sin(theta) ** 2
        alphas = [1.0 - 0.75 * s, 0.25 * s, 0.25 * s, 0.25 * s]
        kappa = math.sqrt((9.0 / 16.0) * s * (1.0 - 0.5 * s))
        ops = []
        for a in range(4):
            nJ = tet_vecs[a][0] * Jx + tet_vecs[a][1] * Jy + tet_vecs[a][2] * Jz
            ops.append(alphas[a] * np.eye(3, dtype=np.complex128) + 1j * kappa * nJ)
        return ops

    rng = np.random.default_rng(77)
    thetas = np.linspace(0.05, 0.5 * math.pi, 25)
    tv20_curve = []
    lb20_curve = []
    max_collin_err = 0.0
    max_cross_err = 0.0

    for th in thetas:
        ops = build_kraus(float(th))
        assert np.linalg.norm(sum(ops) - np.eye(3)) < 1e-14
        assert np.linalg.norm(sum(op.conj().T @ op for op in ops) - np.eye(3)) < 1e-14
        cross = sum(ops[a].conj().T @ ops[b] for a in range(4) for b in range(4) if a != b)
        max_cross_err = max(max_cross_err, float(np.linalg.norm(cross)))
        # Test random unit states
        taus = []
        lbs = []
        for _ in range(12):
            v = rng.normal(size=3) + 1j * rng.normal(size=3)
            psi = v / np.linalg.norm(v)
            vecs = [op @ psi for op in ops]
            norms = [float(np.linalg.norm(u)) for u in vecs]
            tau_v = sum(norms)
            L_v = tau_v
            ps = [nv / L_v for nv in norms]
            es = [vecs[a] / norms[a] for a in range(4) if norms[a] > 1e-15]
            ps_nz = [ps[a] for a in range(4) if norms[a] > 1e-15]
            collin_rhs = 0.5 * sum(
                ps_nz[a] * ps_nz[b] * (float(np.linalg.norm(es[a] - es[b])) ** 2)
                for a in range(len(es)) for b in range(len(es))
            )
            max_collin_err = max(max_collin_err, abs((1.0 - 1.0 / (tau_v ** 2)) - collin_rhs))
            q_max = max(nv * nv for nv in norms)
            lb = 1.0 / math.sqrt(q_max)
            assert tau_v >= lb - 1e-13
            taus.append(tau_v)
            lbs.append(lb)
        tv20_curve.append(float(np.mean(taus) ** 20))
        lb20_curve.append(float(np.mean(lbs) ** 20))

    assert max_collin_err < 1e-13
    assert max_cross_err < 1e-13
    assert tv20_curve[-1] > 1e5

    return {
        "ell2_trace_trichotomy_diff": 0,
        "mu_post_y1_asymp": mu_y1_asymp,
        "mu_post_y05_asymp": mu_y05_asymp,
        "mu_post_y2_asymp": mu_y2_asymp,
        "max_err_single_N5": max_err_single_N5,
        "max_err_rank3_N5": max_err_r3_N5,
        "asymp_rank3_post": asymp_r3,
        "N_cyl": N_cyl,
        "mu_cyl_y1": mu_cyl_y1,
        "err_cyl_N160": err_cyl_160,
        "kraus_max_collin_err": max_collin_err,
        "kraus_max_cross_err": max_cross_err,
        "thetas": thetas.tolist(),
        "kraus_mean_power_curve": tv20_curve,
        "symmetric_endpoint_uniform_TV20_lower": (2*math.sqrt(11/32)+.75)**20,
        "kraus_bound_proxy_curve": lb20_curve,
    }


def make_figure_2(dec_cert: dict, qsg_cert: dict) -> None:
    """Generate publication-grade 2-panel Figure 2 for Paper III."""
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

    # Panel (a): Empirical 4D Minkowski coherent sum collapse inside 2-layer resonance window
    ax = axes[0]
    eta_pi = dec_cert["eta_grid"] / math.pi
    ax.axvspan(2.0 / 3.0, 4.0 / 3.0, color="#c0392b", alpha=0.14, label=r"2-layer suppression window $(\frac{2\pi}{3},\frac{4\pi}{3})$")
    ax.plot(eta_pi, dec_cert["coh_curve"], color="#1f4e79", lw=1.6, label=r"Empirical 4D $\mathbb{M}^4$ coherent sum ($N=80$)")
    ax.axhline(dec_cert["random_phase_noise_floor"], color="#2e7d32", lw=1.3, ls="--",
               label=rf"Random-phase floor $M^{{-1/2}} = {dec_cert['random_phase_noise_floor']:.3f}$")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel(r"Resonance phase parameter $\eta_1 / \pi = \beta_p K_{\mathrm{BDG}}(0) / \pi$")
    ax.set_ylabel(r"Normalized coherent sum $|M^{-1}\sum e^{i\beta_p S_{\mathrm{BDG}}}|$")
    ax.set_title(r"(a) Empirical phase modulus at fixed sample size")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Noncommutative d=3 spin-1 Kraus TV blowup + inset finite-stage QSG post persistence
    ax = axes[1]
    th = np.array(qsg_cert["thetas"])
    ax.semilogy(th, qsg_cert["kraus_mean_power_curve"], color="#c0392b", lw=1.9, label=r"$\mathrm{mean}(\tau)^{20}$")
    ax.semilogy(th, qsg_cert["kraus_bound_proxy_curve"], color="#1f4e79", lw=1.5, ls="--", label=r"$\mathrm{mean}(q_{\max}^{-1/2})^{20}$")
    ax.set_xlabel(r"Noncommutativity parameter $\theta$ (rad)")
    ax.set_ylabel(r"Powers of sampled one-step averages")
    ax.set_title(r"(b) Local Kraus diagnostics and finite post")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # Inset: finite-stage cylinder post convergence at z = i
    ins = ax.inset_axes([0.14, 0.56, 0.44, 0.36])
    ins.plot(qsg_cert["N_cyl"], qsg_cert["mu_cyl_y1"], "o-", color="#2e7d32", lw=1.3, ms=3.5)
    ins.axhline(qsg_cert["mu_post_y1_asymp"], color="#333333", lw=0.9, ls="--")
    ins.set_title(r"$\mu_N(E_{N/2,N})$ at $z=\mathrm{i}$", fontsize=7.5)
    ins.set_xlabel(r"$N$", fontsize=7.2)
    ins.tick_params(labelsize=6.8)
    ins.grid(True, alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig2_decoherence_and_qsg.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dec = verify_lorentzian_decoherence_gap()
    qsg = verify_complex_qsg_and_kraus_trilemma()
    make_figure_2(dec, qsg)

    summary = {
        "decoherence_gap": {k: v for k, v in dec.items() if k not in ("eta_grid", "coh_curve")},
        "qsg_and_kraus": {k: v for k, v in qsg.items() if k not in ("thetas", "kraus_mean_power_curve", "kraus_bound_proxy_curve")},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_lorentzian_decoherence_and_qsg.py: ALL CHECKS PASSED")
    print(f"  Window coherent sum={dec['mean_coherent_sum_in_window']:.4f} (noise floor {dec['random_phase_noise_floor']:.4f}), Var_phase={dec['phase_var_at_eta_pi']:.2e}")
    print(f"  QSG N=5 errs: single={qsg['max_err_single_N5']:.2e}, rank3={qsg['max_err_rank3_N5']:.2e}; N=160 cyl err={qsg['err_cyl_N160']:.2e}")
    print(f"  Spin-1 Kraus: collin_err={qsg['kraus_max_collin_err']:.2e}, cross_err={qsg['kraus_max_cross_err']:.2e}")


if __name__ == "__main__":
    main()
