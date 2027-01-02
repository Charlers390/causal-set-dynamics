#!/usr/bin/env python3
"""Exploratory background calculations using a simplified score.
These separate experiments do not supply the paper's distance table or its
probability bounds. Finite samples do not determine exclusion significance.
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


def _load_background_module():
    p = Path(__file__).resolve().parent / "background_mcmc.py"
    spec = importlib.util.spec_from_file_location("background_model", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_batch_custom(
    background,
    u_grid: np.ndarray,
    omega_m_arr: np.ndarray,
    alpha_tilde: float,
    tau_c: float,
    z_noise: np.ndarray,
    frozen_c_arr: np.ndarray | None = None,
    bare_omL_arr: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Vectorized self-consistent Friedmann + 4-moment 4-volume solver using the exploratory scores."""
    M, K = z_noise.shape
    du = float(u_grid[1] - u_grid[0])
    a_grid = np.exp(u_grid)
    u_star = -math.log(1.0 + background.Z_STAR)
    u_z1000 = -math.log(1001.0)
    fp3 = 4.0 * math.pi / 3.0

    # Reference H0_ref = 67.4 for dimensionless internal integration (exact scale invariance in omega_m)
    H0_ref = 67.4
    h_ref = H0_ref / 100.0
    Om_prior_arr = omega_m_arr / (h_ref ** 2)
    Or_base = 4.183e-5 / (h_ref ** 2)
    sq_Or = math.sqrt(Or_base)

    a_tiny = 1.0e-8
    eta_cur = np.full(M, a_tiny / sq_Or, dtype=np.float64)
    M0 = np.full(M, fp3 * (a_tiny ** 5) / (5.0 * sq_Or), dtype=np.float64)
    M1 = np.full(M, fp3 * (a_tiny ** 6) / (6.0 * sq_Or ** 2), dtype=np.float64)
    M2 = np.full(M, fp3 * (a_tiny ** 7) / (7.0 * sq_Or ** 3), dtype=np.float64)
    M3 = np.full(M, fp3 * (a_tiny ** 8) / (8.0 * sq_Or ** 4), dtype=np.float64)

    u_pre = np.linspace(math.log(a_tiny), float(u_grid[0]), 33)
    du_pre = float(u_pre[1] - u_pre[0])
    ap_p = math.exp(u_pre[0])
    Hp_p = np.sqrt(Or_base / ap_p ** 4 + Om_prior_arr / ap_p ** 3)
    fe_p = 1.0 / (ap_p * Hp_p)
    wp_p = fp3 * ap_p ** 3 / Hp_p
    fm0_p, fm1_p, fm2_p, fm3_p = wp_p, wp_p * eta_cur, wp_p * eta_cur ** 2, wp_p * eta_cur ** 3
    for ip in range(1, 33):
        ap = math.exp(u_pre[ip])
        Hp = np.sqrt(Or_base / ap ** 4 + Om_prior_arr / ap ** 3)
        fe_c = 1.0 / (ap * Hp)
        eta_cur = eta_cur + 0.5 * du_pre * (fe_p + fe_c)
        wp_c = fp3 * ap ** 3 / Hp
        fm0_c, fm1_c, fm2_c, fm3_c = wp_c, wp_c * eta_cur, wp_c * eta_cur ** 2, wp_c * eta_cur ** 3
        M0 += 0.5 * du_pre * (fm0_p + fm0_c)
        M1 += 0.5 * du_pre * (fm1_p + fm1_c)
        M2 += 0.5 * du_pre * (fm2_p + fm2_c)
        M3 += 0.5 * du_pre * (fm3_p + fm3_c)
        fe_p, fm0_p, fm1_p, fm2_p, fm3_p = fe_c, fm0_c, fm1_c, fm2_c, fm3_c

    V_prev = np.maximum(eta_cur ** 3 * M0 - 3.0 * eta_cur ** 2 * M1 + 3.0 * eta_cur * M2 - M3, 1e-300)
    bare_term = bare_omL_arr if bare_omL_arr is not None else np.zeros(M, dtype=np.float64)
    if frozen_c_arr is not None:
        xi_cur = np.ones(M, dtype=np.float64)
        OmL_cur = bare_term + frozen_c_arr / np.sqrt(V_prev)
    else:
        xi_cur = z_noise[:, 0].copy()
        OmL_cur = bare_term + (alpha_tilde / np.sqrt(V_prev)) * xi_cur

    a0 = a_grid[0]
    H2_0 = Or_base / a0 ** 4 + Om_prior_arr / a0 ** 3 + OmL_cur
    alive = H2_0 > 0.0
    H_cur = np.where(alive, np.sqrt(np.maximum(H2_0, 1e-30)), 1.0)
    eta_hist = np.zeros((M, K), dtype=np.float64)
    H_hist = np.zeros((M, K), dtype=np.float64)
    eta_hist[:, 0] = eta_cur
    H_hist[:, 0] = H_cur
    f_eta_prev = 1.0 / (a0 * H_cur)
    w_prev = fp3 * a0 ** 3 / H_cur
    fm0_prev, fm1_prev, fm2_prev, fm3_prev = w_prev, w_prev * eta_cur, w_prev * eta_cur ** 2, w_prev * eta_cur ** 3
    max_ede = np.where(alive, np.abs(OmL_cur / np.maximum(H2_0, 1e-30)), 0.0)

    for k in range(1, K):
        ak = a_grid[k]
        uk = float(u_grid[k])
        # Predictor step
        eta_p = eta_cur + du * f_eta_prev
        M0_p = M0 + du * fm0_prev
        M1_p = M1 + du * fm1_prev
        M2_p = M2 + du * fm2_prev
        M3_p = M3 + du * fm3_prev
        V_p = np.maximum(eta_p ** 3 * M0_p - 3.0 * eta_p ** 2 * M1_p + 3.0 * eta_p * M2_p - M3_p, V_prev * 1.000001)

        if frozen_c_arr is not None:
            xi_next = xi_cur
            OmL_p = bare_term + frozen_c_arr / np.sqrt(V_p)
        else:
            d_ln_V = np.maximum(np.log(V_p / V_prev), 0.0)
            xi_next = background.ou_log_volume_step(xi_cur, d_ln_V, tau_c, z_noise[:, k])
            OmL_p = bare_term + (alpha_tilde / np.sqrt(V_p)) * xi_next

        H2_p = Or_base / ak ** 4 + Om_prior_arr / ak ** 3 + OmL_p
        alive = alive & (H2_p > 0.0)
        H_p = np.where(alive, np.sqrt(np.maximum(H2_p, 1e-30)), 1.0)

        # Corrector step
        f_eta_c = 1.0 / (ak * H_p)
        eta_c = eta_cur + 0.5 * du * (f_eta_prev + f_eta_c)
        w_c = fp3 * ak ** 3 / H_p
        fm0_c, fm1_c, fm2_c, fm3_c = w_c, w_c * eta_c, w_c * eta_c ** 2, w_c * eta_c ** 3
        M0_c = M0 + 0.5 * du * (fm0_prev + fm0_c)
        M1_c = M1 + 0.5 * du * (fm1_prev + fm1_c)
        M2_c = M2 + 0.5 * du * (fm2_prev + fm2_c)
        M3_c = M3 + 0.5 * du * (fm3_prev + fm3_c)
        V_c = np.maximum(eta_c ** 3 * M0_c - 3.0 * eta_c ** 2 * M1_c + 3.0 * eta_c * M2_c - M3_c, V_prev * 1.000001)

        if frozen_c_arr is not None:
            OmL_c = bare_term + frozen_c_arr / np.sqrt(V_c)
        else:
            OmL_c = bare_term + (alpha_tilde / np.sqrt(V_c)) * xi_next

        H2_c = Or_base / ak ** 4 + Om_prior_arr / ak ** 3 + OmL_c
        alive = alive & (H2_c > 0.0)
        H_c = np.where(alive, np.sqrt(np.maximum(H2_c, 1e-30)), 1.0)

        eta_cur, M0, M1, M2, M3, V_prev, xi_cur, H_cur = eta_c, M0_c, M1_c, M2_c, M3_c, V_c, xi_next, H_c
        f_eta_prev = 1.0 / (ak * H_cur)
        w_prev = fp3 * ak ** 3 / H_cur
        fm0_prev, fm1_prev, fm2_prev, fm3_prev = w_prev, w_prev * eta_cur, w_prev * eta_cur ** 2, w_prev * eta_cur ** 3
        eta_hist[:, k] = eta_cur
        H_hist[:, k] = H_cur
        if uk <= u_z1000:
            ede_now = np.abs(OmL_c / np.maximum(H2_c, 1e-30))
            max_ede = np.where(alive, np.maximum(max_ede, ede_now), max_ede)

    # Exact scale-invariant re-normalization to physical H0_eff, Om_eff preserving omega_m
    E0 = H_hist[:, -1]
    H0_eff = H0_ref * E0
    Om_eff = Om_prior_arr / np.maximum(E0 ** 2, 1e-30)
    completed = alive.copy()
    alive = alive & (E0 > 1e-6) & (Om_eff > 0.01) & (Om_eff < 2.0)

    # Evaluate Planck 2018 (R, l_A) + 12-pt DESI DR1 BAO + Pantheon+ q0
    def interp_at_u(u_val: float):
        pos = (u_val - float(u_grid[0])) / du
        idx = int(math.floor(pos))
        idx = max(0, min(K - 2, idx))
        frac = pos - idx
        eta_v = eta_hist[:, idx] * (1.0 - frac) + eta_hist[:, idx + 1] * frac
        H_v = H_hist[:, idx] * (1.0 - frac) + H_hist[:, idx + 1] * frac
        return eta_v, H_v

    eta_0 = eta_hist[:, -1]
    eta_star, _ = interp_at_u(u_star)
    chi_star_dim = (eta_0 - eta_star) * E0  # dimensionless D_M(z_*) * H0_eff / c
    # Physical r_d and r_* (exact same fitting formulas as main script)
    omh2 = omega_m_arr
    r_d = 147.09 * ((omh2 / 0.1430) ** -0.255)
    r_star = 144.43 * ((omh2 / 0.1430) ** -0.255)
    c_km = 299792.458
    DM_star_mpc = (c_km / np.maximum(H0_eff, 1e-6)) * chi_star_dim
    R_cmb = np.sqrt(np.maximum(Om_eff, 1e-12)) * chi_star_dim
    l_A = math.pi * DM_star_mpc / r_star

    def chi2_2x2(dx, sx, dy, sy, rho):
        inv = 1.0 / (1.0 - rho * rho)
        ux = dx / sx
        uy = dy / sy
        return inv * (ux * ux + uy * uy - 2.0 * rho * ux * uy)

    c_cmb = chi2_2x2(R_cmb - background.PLANCK_R, background.PLANCK_SR, l_A - background.PLANCK_LA, background.PLANCK_SLA, background.PLANCK_CORR)
    c_bao = np.zeros(M, dtype=np.float64)
    for zb, dm0, sdm, dh0, sdh, corr in zip(
        background.DESI_2D_Z, background.DESI_2D_DM, background.DESI_2D_SDM, background.DESI_2D_DH, background.DESI_2D_SDH, background.DESI_2D_CORR
    ):
        ub = -math.log(1.0 + float(zb))
        eta_b, H_b = interp_at_u(ub)
        dm_b = (c_km / np.maximum(H0_eff, 1e-6)) * (eta_0 - eta_b) * E0 / r_d
        dh_b = (c_km / np.maximum(H0_eff, 1e-6)) * (E0 / np.maximum(H_b, 1e-12)) / r_d
        c_bao += chi2_2x2(dm_b - float(dm0), float(sdm), dh_b - float(dh0), float(sdh), float(corr))
    for zb, dv0, sdv in zip(background.DESI_1D_Z, background.DESI_1D_DV, background.DESI_1D_SDV):
        ub = -math.log(1.0 + float(zb))
        eta_b, H_b = interp_at_u(ub)
        dm_b = (c_km / np.maximum(H0_eff, 1e-6)) * (eta_0 - eta_b) * E0 / r_d
        dh_b = (c_km / np.maximum(H0_eff, 1e-6)) * (E0 / np.maximum(H_b, 1e-12)) / r_d
        dv_b = np.cbrt(np.maximum(float(zb) * dm_b * dm_b * dh_b, 1e-30))
        c_bao += ((dv_b - float(dv0)) / float(sdv)) ** 2

    # Deceleration parameter q0 = -1 - d ln H / d ln a |_{a=1}
    # Same endpoint stencil as the main engine. A finite-resolution proxy only.
    if K < 3:
        raise ValueError("The endpoint stencil needs at least three samples")
    logs = np.log(np.maximum(H_hist[:, -3:], 1e-30))
    dlnH_du = (3*logs[:, 2] - 4*logs[:, 1] + logs[:, 0]) / (2*du)
    q0 = -1.0 - dlnH_du
    c_q0 = ((q0 - background.PANTHEON_Q0) / background.PANTHEON_SQ0) ** 2

    chi2_pure = np.where(alive, c_cmb + c_bao, np.inf)
    chi2_full = np.where(alive, c_cmb + c_bao + c_q0, np.inf)
    return {
        "completed": completed,
        "alive": alive,
        "chi2_pure": chi2_pure,
        "chi2_full": chi2_full,
        "H0_eff": H0_eff,
        "Om_eff": Om_eff,
        "max_ede": max_ede,
    }


def main() -> None:
    t0 = time.time()
    background = _load_background_module()
    u_grid = np.linspace(-math.log(10001.0), 0.0, 400)
    rng = np.random.default_rng(20261244)
    chi2_99_pure = 16.57 + 9.21  # 25.78
    chi2_99_full = 18.29 + 9.21  # 27.50

    # 1. Exact Deterministic Infinite-Memory (tau_c -> inf) Frozen-Noise Obstruction Scan
    print("[1/4] Scanning deterministic infinite-memory (tau_c -> inf) limit...")
    c_vals = np.linspace(-0.20, 0.120, 161)
    om_vals = np.linspace(0.115, 0.175, 61)
    CC, OO = np.meshgrid(c_vals, om_vals, indexing="ij")
    c_flat = CC.ravel()
    o_flat = OO.ravel()
    z_zero = np.zeros((len(c_flat), len(u_grid)), dtype=np.float64)
    res_det = _eval_batch_custom(background, u_grid, o_flat, 0.0, 1e9, z_zero, frozen_c_arr=c_flat)
    idx_bp = int(np.argmin(res_det["chi2_pure"]))
    idx_bf = int(np.argmin(res_det["chi2_full"]))
    det_summary = {
        "grid_points": int(len(c_flat)),
        "c_Lambda_range": [-0.20, 0.120],
        "omega_m_range": [0.115, 0.175],
        "analytic_rad_singularity_c_crit": round(math.sqrt(math.pi / 210.0), 10),
        "best_chi2_pure": round(float(res_det["chi2_pure"][idx_bp]), 4),
        "best_pure_c_Lambda": round(float(c_flat[idx_bp]), 5),
        "best_pure_omega_m": round(float(o_flat[idx_bp]), 5),
        "best_pure_H0_eff": round(float(res_det["H0_eff"][idx_bp]), 3),
        "best_pure_max_ede": round(float(res_det["max_ede"][idx_bp]), 5),
        "best_chi2_full": round(float(res_det["chi2_full"][idx_bf]), 4),
        "best_full_c_Lambda": round(float(c_flat[idx_bf]), 5),
        "best_full_omega_m": round(float(o_flat[idx_bf]), 5),
        "best_full_H0_eff": round(float(res_det["H0_eff"][idx_bf]), 3),
        "n_viable_99cl_pure": int(np.sum(res_det["chi2_pure"] <= chi2_99_pure)),
        "n_viable_99cl_full": int(np.sum(res_det["chi2_full"] <= chi2_99_full)),
    }
    print(f"      Deterministic tau_c->inf: min chi2_pure={det_summary['best_chi2_pure']} (c={det_summary['best_pure_c_Lambda']}, H0={det_summary['best_pure_H0_eff']}), min chi2_full={det_summary['best_chi2_full']}, passes={det_summary['n_viable_99cl_pure']}/{det_summary['n_viable_99cl_full']}")

    # 2. Wide-prior omega_m in [0.115, 0.175] (6x wider) for tau_c = 2.0 and tau_c = 16.0
    print("[2/4] Running 6x-wider omega_m prior sweep (tau_c=2.0, 16.0; M=10,000/cell)...")
    M = 10000
    wide_prior_results = []
    for tau_c in (2.0, 16.0):
        for alpha in (0.06, 0.08, 0.12):
            om_arr = rng.uniform(0.115, 0.175, size=M)
            z_g = rng.standard_normal(size=(M, len(u_grid)))
            r = _eval_batch_custom(background, u_grid, om_arr, alpha, tau_c, z_g)
            alive_frac = float(np.mean(r["alive"]))
            vp = int(np.sum(r["chi2_pure"] <= chi2_99_pure))
            vf = int(np.sum(r["chi2_full"] <= chi2_99_full))
            rec = {
                "prior": "wide_omega_m_[0.115,0.175]",
                "tau_c": tau_c,
                "alpha_tilde": alpha,
                "M": M,
                "survival_frac": round(float(r["completed"].mean()), 5), "scored_frac": round(alive_frac, 5),
                "viable_99cl_pure": vp,
                "viable_99cl_full": vf,
                "cp95_upper_pure": background.upper95(vp, M),
                "cp95_upper_full": background.upper95(vf, M),
                "best_chi2_pure": round(float(np.min(r["chi2_pure"])), 3) if alive_frac > 0 else None,
                "best_chi2_full": round(float(np.min(r["chi2_full"])), 3) if alive_frac > 0 else None,
            }
            wide_prior_results.append(rec)
            print(f"      wide tau_c={tau_c:4.1f}, alpha={alpha:.2f}: scored={alive_frac*100:5.1f}%, viable={vp}/{vf}, best_pure={rec['best_chi2_pure']}, best_full={rec['best_chi2_full']}")

    # 3. Non-Gaussian heavy-tailed innovations (unit-variance Laplace and Student-t_5)
    print("[3/4] Running non-Gaussian innovation robustness sweep (Laplace & Student-t_5; M=10,000/cell)...")
    nongauss_results = []
    for dist_name in ("laplace", "student_t5"):
        for tau_c in (2.0, 4.0):
            for alpha in (0.06, 0.08):
                om_arr = rng.uniform(0.138, 0.148, size=M)
                if dist_name == "laplace":
                    # Unit variance Laplace: scale = 1/sqrt(2)
                    z_ng = rng.laplace(0.0, 1.0 / math.sqrt(2.0), size=(M, len(u_grid)))
                else:
                    # Unit variance Student-t with df=5: var = df/(df-2) = 5/3 -> divide by sqrt(5/3)
                    z_ng = rng.standard_t(5.0, size=(M, len(u_grid))) / math.sqrt(5.0 / 3.0)
                r = _eval_batch_custom(background, u_grid, om_arr, alpha, tau_c, z_ng)
                alive_frac = float(np.mean(r["alive"]))
                vp = int(np.sum(r["chi2_pure"] <= chi2_99_pure))
                vf = int(np.sum(r["chi2_full"] <= chi2_99_full))
                rec = {
                    "innovation_dist": dist_name,
                    "tau_c": tau_c,
                    "alpha_tilde": alpha,
                    "M": M,
                    "survival_frac": round(float(r["completed"].mean()), 5), "scored_frac": round(alive_frac, 5),
                    "viable_99cl_pure": vp,
                    "viable_99cl_full": vf,
                    "best_chi2_pure": round(float(np.min(r["chi2_pure"])), 3) if alive_frac > 0 else None,
                    "best_chi2_full": round(float(np.min(r["chi2_full"])), 3) if alive_frac > 0 else None,
                }
                nongauss_results.append(rec)
                print(f"      {dist_name:10s} tau_c={tau_c:3.1f}, alpha={alpha:.2f}: scored={alive_frac*100:5.1f}%, viable={vp}/{vf}, best_pure={rec['best_chi2_pure']}, best_full={rec['best_chi2_full']}")

    # 4. Nonzero bare-constant control (Omega_Lambda_bare = 0.695 + tiny alpha=0.002 fluctuations)
    print("[4/4] Running nonzero bare-constant control (Lambda_0 != 0)...")
    M_ctrl = 2000
    om_ctrl = rng.uniform(0.138, 0.148, size=M_ctrl)
    bare_omL = np.full(M_ctrl, 0.695, dtype=np.float64)
    z_ctrl = rng.standard_normal(size=(M_ctrl, len(u_grid)))
    r_ctrl = _eval_batch_custom(background, u_grid, om_ctrl, 0.002, 4.0, z_ctrl, bare_omL_arr=bare_omL)
    ctrl_summary = {
        "bare_Omega_Lambda": 0.695,
        "alpha_tilde": 0.002,
        "tau_c": 4.0,
        "M": M_ctrl,
        "survival_frac": round(float(r_ctrl["completed"].mean()), 5), "scored_frac": round(float(r_ctrl["alive"].mean()), 5),
        "viable_99cl_pure": int(np.sum(r_ctrl["chi2_pure"] <= chi2_99_pure)),
        "viable_99cl_full": int(np.sum(r_ctrl["chi2_full"] <= chi2_99_full)),
        "best_chi2_pure": round(float(np.min(r_ctrl["chi2_pure"])), 4),
        "best_chi2_full": round(float(np.min(r_ctrl["chi2_full"])), 4),
    }
    print(f"      Bare Lambda_0!=0 control: viable_pure={ctrl_summary['viable_99cl_pure']}/{M_ctrl}, best_pure={ctrl_summary['best_chi2_pure']}, best_full={ctrl_summary['best_chi2_full']}")

    elapsed = round(time.time() - t0, 2)
    out = {
        "metadata": {
            "version": "sensitivity-v2",
            "seed": 20261244, "K": 400, "prehistory_panels": 32,
            "interpretation": "99cl fields are legacy names for fixed score cuts, not confidence statements. Full score adds a second-order endpoint proxy. Bare input uses H_ref units.",
            "elapsed_seconds": elapsed,
            "scope": "Prior, infinite-memory, non-Gaussian innovation, and bare-constant control robustness audit for zero-mean unimodular Everpresent Lambda",
            "chi2_99cl_pure_threshold": chi2_99_pure,
            "chi2_99cl_full_threshold": chi2_99_full,
        },
        "deterministic_infinite_memory_limit": det_summary,
        "wide_prior_sweep": wide_prior_results,
        "nongaussian_innovation_sweep": nongauss_results,
        "nonzero_bare_constant_control": ctrl_summary,
    }
    out_path = Path(__file__).resolve().parents[1] / "data" / "exploratory_sensitivity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes((json.dumps(out, indent=2, allow_nan=False) + "\n").encode('utf-8'))
    print(f"DONE in {elapsed}s -> {out_path.name}")


if __name__ == "__main__":
    main()
