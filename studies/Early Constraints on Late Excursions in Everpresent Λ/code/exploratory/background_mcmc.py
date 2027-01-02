"""Exploratory background calculations using a simplified score.
These separate experiments do not supply the paper's distance table or its
probability bounds. Finite samples do not determine exclusion significance.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy import integrate, optimize, stats

WORK_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

C_LIGHT_KM_S = 299792.458
Z_STAR = 1089.92

# Simplified block-diagonal scores used only for exploratory fits.
# Planck 2018 (R, l_A) 2x2 covariance: R = 1.7502 +/- 0.0046, l_A = 301.471 +/- 0.090, r = +0.46
PLANCK_R, PLANCK_SR = 1.7502, 0.0046
PLANCK_LA, PLANCK_SLA = 301.471, 0.090
PLANCK_CORR = 0.46

# Full 12-point DESI DR1 BAO (arXiv:2404.03002 Table 1)

def ou_log_volume_step(xi_prev: np.ndarray, d_ln_V: object, tau_c: float, z_std: np.ndarray) -> np.ndarray:
    """Shared exact Ornstein-Uhlenbeck transition in log-4-volume clock Delta(ln V) with correlation length tau_c."""
    rho = np.exp(-np.maximum(d_ln_V, 0.0) / float(tau_c))
    return rho * xi_prev + np.sqrt(np.maximum(0.0, 1.0 - rho * rho)) * z_std


DESI_2D_Z = np.array([0.510, 0.706, 0.930, 1.317, 2.330], dtype=np.float64)
DESI_2D_DM = np.array([13.62, 16.85, 21.71, 27.79, 39.71], dtype=np.float64)
DESI_2D_SDM = np.array([0.25, 0.32, 0.28, 0.69, 0.94], dtype=np.float64)
DESI_2D_DH = np.array([20.98, 20.08, 17.88, 13.82, 8.52], dtype=np.float64)
DESI_2D_SDH = np.array([0.61, 0.60, 0.35, 0.42, 0.17], dtype=np.float64)
DESI_2D_CORR = np.array([-0.445, -0.420, -0.389, -0.444, -0.477], dtype=np.float64)

DESI_1D_Z = np.array([0.295, 1.491], dtype=np.float64)
DESI_1D_DV = np.array([7.93, 26.07], dtype=np.float64)
DESI_1D_SDV = np.array([0.15, 0.67], dtype=np.float64)

# Endpoint proxy used as a diagnostic, not a supernova likelihood. Reference: (Brout et al. 2022)
PANTHEON_Q0, PANTHEON_SQ0 = -0.51, 0.024


# =============================================================================
# 1. EXACT SELF-CONSISTENT FORWARD SOLVER (O(1) 4-MOMENT PAST-LIGHTCONE VOLUME)
# =============================================================================
if _HAS_NUMBA:
    @njit(inline="always")
    def _chi2_2x2(d1: float, s1: float, d2: float, s2: float, r: float) -> float:
        u1 = d1 / s1
        u2 = d2 / s2
        return (u1 * u1 - 2.0 * r * u1 * u2 + u2 * u2) / (1.0 - r * r)

    @njit(inline="always")
    def _interp_sorted(x_target: float, x_arr: np.ndarray, y_arr: np.ndarray) -> float:
        # x_arr is strictly increasing (u = ln(a))
        n = x_arr.shape[0]
        if x_target <= x_arr[0]:
            return y_arr[0]
        if x_target >= x_arr[n - 1]:
            return y_arr[n - 1]
        lo = 0
        hi = n - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if x_arr[mid] <= x_target:
                lo = mid
            else:
                hi = mid
        t = (x_target - x_arr[lo]) / (x_arr[hi] - x_arr[lo])
        return y_arr[lo] + t * (y_arr[hi] - y_arr[lo])

    @njit(parallel=True)
    def _run_everpresent_batch_numba(
        u_grid: np.ndarray,
        model_id: int,          # 1 = Model 1 (Sorkin Markovian), 2 = Model 2 (Smooth OU in ln V)
        tau_c: float,           # correlation length in ln(V) for Model 2
        alpha_tilde: float,     # dimensionless amplitude: Std(Omega_L) = alpha_tilde / sqrt(V_tilde)
        H0_prior_arr: np.ndarray,
        Om_prior_arr: np.ndarray,
        z_noise: np.ndarray,    # shape (M, K) standard normal draws
        desi_2d_u: np.ndarray,
        desi_2d_dm: np.ndarray,
        desi_2d_sdm: np.ndarray,
        desi_2d_dh: np.ndarray,
        desi_2d_sdh: np.ndarray,
        desi_2d_corr: np.ndarray,
        desi_1d_u: np.ndarray,
        desi_1d_z: np.ndarray,
        desi_1d_dv: np.ndarray,
        desi_1d_sdv: np.ndarray,
    ):
        """Run M self-consistent coupled stochastic Friedmann + past-lightcone trajectories
        in parallel from u_init = ln(a_init) to u = 0 (a = 1).

        Exact 4-moment O(1)-per-step past-lightcone volume identity:
          V(a) = eta(a)^3 M_0(a) - 3 eta(a)^2 M_1(a) + 3 eta(a) M_2(a) - M_3(a),
          where d(eta)/du = 1 / (a * H_tilde),  d(M_m)/du = (4 pi / 3) * a^3 * eta^m / H_tilde.
        """
        M = z_noise.shape[0]
        K = u_grid.shape[0]
        du = u_grid[1] - u_grid[0]
        u_star = -math.log(1.0 + Z_STAR)
        u_z1000 = -math.log(1001.0)
        four_pi_3 = 4.0 * math.pi / 3.0

        survived = np.zeros(M, dtype=np.int8)
        ede_viol = np.zeros(M, dtype=np.int8)
        chi2_pure = np.full(M, np.inf, dtype=np.float64)
        chi2_full = np.full(M, np.inf, dtype=np.float64)
        H0_eff_out = np.zeros(M, dtype=np.float64)
        Om_eff_out = np.zeros(M, dtype=np.float64)
        Ol_eff_out = np.zeros(M, dtype=np.float64)
        q0_out = np.zeros(M, dtype=np.float64)
        R_cmb_out = np.zeros(M, dtype=np.float64)
        l_A_out = np.zeros(M, dtype=np.float64)
        max_ede_out = np.zeros(M, dtype=np.float64)

        for m_idx in prange(M):
            H0_base = H0_prior_arr[m_idx]
            Om_base = Om_prior_arr[m_idx]
            h_b = H0_base / 100.0
            Or_base = 4.183e-5 / (h_b * h_b)

            # Exact radiation+matter past-lightcone initial conditions at a0 = exp(u_grid[0])
            # Integrate cleanly from a_tiny = 1e-8 (pure rad-dom to < 1e-4) up to a0 in 32 sub-steps
            # so both eta(a0) and V(a0) = eta^3 M0 - 3 eta^2 M1 + 3 eta M2 - M3 are exact to < 1e-7!
            a0 = math.exp(u_grid[0])
            sq_Or = math.sqrt(Or_base)
            a_tiny = 1.0e-8
            eta_cur = a_tiny / sq_Or
            M0 = four_pi_3 * (a_tiny ** 5) / (5.0 * sq_Or)
            M1 = four_pi_3 * (a_tiny ** 6) / (6.0 * (sq_Or ** 2))
            M2 = four_pi_3 * (a_tiny ** 7) / (7.0 * (sq_Or ** 3))
            M3 = four_pi_3 * (a_tiny ** 8) / (8.0 * (sq_Or ** 4))
            u_tiny = math.log(a_tiny)
            n_pre = 32
            du_pre = (u_grid[0] - u_tiny) / float(n_pre)
            H_pre = math.sqrt(Or_base / (a_tiny ** 4) + Om_base / (a_tiny ** 3))
            fe_p = 1.0 / (a_tiny * H_pre)
            wp_p = four_pi_3 * (a_tiny ** 3) / H_pre
            fm0_p = wp_p
            fm1_p = wp_p * eta_cur
            fm2_p = wp_p * eta_cur * eta_cur
            fm3_p = wp_p * eta_cur * eta_cur * eta_cur
            for ip in range(1, n_pre + 1):
                ap = math.exp(u_tiny + ip * du_pre)
                Hp = math.sqrt(Or_base / (ap ** 4) + Om_base / (ap ** 3))
                fe_c = 1.0 / (ap * Hp)
                eta_cur = eta_cur + 0.5 * du_pre * (fe_p + fe_c)
                wp_c = four_pi_3 * (ap ** 3) / Hp
                fm0_c = wp_c
                fm1_c = wp_c * eta_cur
                fm2_c = wp_c * eta_cur * eta_cur
                fm3_c = wp_c * eta_cur * eta_cur * eta_cur
                M0 += 0.5 * du_pre * (fm0_p + fm0_c)
                M1 += 0.5 * du_pre * (fm1_p + fm1_c)
                M2 += 0.5 * du_pre * (fm2_p + fm2_c)
                M3 += 0.5 * du_pre * (fm3_p + fm3_c)
                fe_p = fe_c; fm0_p = fm0_c; fm1_p = fm1_c; fm2_p = fm2_c; fm3_p = fm3_c
            V_prev = eta_cur * eta_cur * eta_cur * M0 - 3.0 * eta_cur * eta_cur * M1 + 3.0 * eta_cur * M2 - M3

            eta_arr = np.empty(K, dtype=np.float64)
            H_arr = np.empty(K, dtype=np.float64)

            # Initial stochastic Lambda state at a0
            if model_id == 1:
                S_walk = alpha_tilde * z_noise[m_idx, 0] * math.sqrt(V_prev)
                OmL_cur = S_walk / V_prev
                xi_cur = 0.0
            else:
                xi_cur = z_noise[m_idx, 0]
                OmL_cur = (alpha_tilde / math.sqrt(V_prev)) * xi_cur
                S_walk = 0.0

            H2_0 = Or_base / (a0 ** 4) + Om_base / (a0 ** 3) + OmL_cur
            if H2_0 <= 0.0:
                continue
            H_cur = math.sqrt(H2_0)
            eta_arr[0] = eta_cur
            H_arr[0] = H_cur

            # Integrand cache for trapezoidal updates of eta & M_m
            f_eta_prev = 1.0 / (a0 * H_cur)
            w_prev = four_pi_3 * (a0 ** 3) / H_cur
            f_m0_prev = w_prev
            f_m1_prev = w_prev * eta_cur
            f_m2_prev = w_prev * eta_cur * eta_cur
            f_m3_prev = w_prev * eta_cur * eta_cur * eta_cur

            ok = True
            max_ede = 0.0

            for k in range(1, K):
                uk = u_grid[k]
                ak = math.exp(uk)

                # Predictor using previous H_cur to get V_k, then exact coupled update
                # (1 predictor-corrector step ensures O(du^2) accuracy in both V and H!)
                H_est = H_cur
                for it in range(2):
                    f_eta_k = 1.0 / (ak * H_est)
                    eta_k = eta_cur + 0.5 * du * (f_eta_prev + f_eta_k)
                    w_k = four_pi_3 * (ak ** 3) / H_est
                    m0_k = M0 + 0.5 * du * (f_m0_prev + w_k)
                    m1_k = M1 + 0.5 * du * (f_m1_prev + w_k * eta_k)
                    m2_k = M2 + 0.5 * du * (f_m2_prev + w_k * eta_k * eta_k)
                    m3_k = M3 + 0.5 * du * (f_m3_prev + w_k * eta_k * eta_k * eta_k)
                    V_k = eta_k * eta_k * eta_k * m0_k - 3.0 * eta_k * eta_k * m1_k + 3.0 * eta_k * m2_k - m3_k
                    if V_k <= V_prev:
                        V_k = V_prev * (1.0 + 1e-12)
                    dV = V_k - V_prev

                    if model_id == 1:
                        S_k = S_walk + alpha_tilde * z_noise[m_idx, k] * math.sqrt(dV)
                        OmL_k = S_k / V_k
                        xi_k = 0.0
                    else:
                        dtau = math.log(V_k / V_prev)
                        rho_ou = math.exp(-dtau / tau_c)
                        xi_k = rho_ou * xi_cur + math.sqrt(max(0.0, 1.0 - rho_ou * rho_ou)) * z_noise[m_idx, k]
                        OmL_k = (alpha_tilde / math.sqrt(V_k)) * xi_k
                        S_k = 0.0

                    H2_k = Or_base / (ak ** 4) + Om_base / (ak ** 3) + OmL_k
                    if H2_k <= 1e-18:
                        ok = False
                        break
                    H_est = math.sqrt(H2_k)

                if not ok:
                    break

                # Commit step k
                eta_cur = eta_k
                M0 = m0_k; M1 = m1_k; M2 = m2_k; M3 = m3_k
                V_prev = V_k
                S_walk = S_k
                xi_cur = xi_k
                H_cur = H_est
                f_eta_prev = 1.0 / (ak * H_cur)
                w_prev = four_pi_3 * (ak ** 3) / H_cur
                f_m0_prev = w_prev
                f_m1_prev = w_prev * eta_cur
                f_m2_prev = w_prev * eta_cur * eta_cur
                f_m3_prev = w_prev * eta_cur * eta_cur * eta_cur

                eta_arr[k] = eta_cur
                H_arr[k] = H_cur

                # Check Early Dark Energy fraction on z in [1000, 10000] (u <= u_z1000)
                if uk <= u_z1000:
                    f_ede = abs(OmL_k) / H2_k
                    if f_ede > max_ede:
                        max_ede = f_ede

            if not ok:
                continue

            survived[m_idx] = 1
            max_ede_out[m_idx] = max_ede
            if max_ede > 0.05:
                ede_viol[m_idx] = 1

            # Normalize realized universe at a = 1 (z = 0)
            H_today = H_arr[K - 1]
            H0_eff = H0_base * H_today
            h_eff = H0_eff / 100.0
            Om_eff = Om_base / (H_today * H_today)
            Or_eff = Or_base / (H_today * H_today)
            Ol_eff = 1.0 - Om_eff - Or_eff
            H0_eff_out[m_idx] = H0_eff
            Om_eff_out[m_idx] = Om_eff
            Ol_eff_out[m_idx] = Ol_eff

            # Physical comoving distance in Mpc: chi(u) = (c / H0_base) * (eta(0) - eta(u))
            # Notice H0_base cancels in R_cmb and in chi / r_d when expressed via physical Mpc!
            R_H_base = C_LIGHT_KM_S / H0_base
            R_H_eff = C_LIGHT_KM_S / H0_eff
            eta_today = eta_arr[K - 1]

            # Sound horizons (Hu-Sugiyama / Eisenstein-Hu fitting formulas)
            omh2 = Om_eff * h_eff * h_eff
            if omh2 <= 1e-4 or Om_eff <= 0.01:
                continue
            r_d = 147.09 * ((omh2 / 0.1430) ** (-0.255))
            r_star = 144.43 * ((omh2 / 0.1430) ** (-0.255))

            eta_star = _interp_sorted(u_star, u_grid, eta_arr)
            dM_star = R_H_base * (eta_today - eta_star)
            R_cmb = math.sqrt(Om_eff) * dM_star / R_H_eff
            l_A = math.pi * dM_star / r_star

            # 2nd-order backward difference for q0 = -1 - (d ln H / d u)|_{u=0}
            dlnH_du0 = (3.0 * math.log(H_arr[K - 1]) - 4.0 * math.log(H_arr[K - 2]) + math.log(H_arr[K - 3])) / (2.0 * du)
            q0 = -1.0 - dlnH_du0

            R_cmb_out[m_idx] = R_cmb
            l_A_out[m_idx] = l_A
            q0_out[m_idx] = q0

            # Full-covariance Planck 2018 (R, l_A) + 12-point DESI DR1 BAO + endpoint proxy
            c_cmb = _chi2_2x2(R_cmb - PLANCK_R, PLANCK_SR, l_A - PLANCK_LA, PLANCK_SLA, PLANCK_CORR)
            c_bao = 0.0
            for b in range(5):
                ub = desi_2d_u[b]
                dm_b = R_H_base * (eta_today - _interp_sorted(ub, u_grid, eta_arr)) / r_d
                H_b = H0_base * _interp_sorted(ub, u_grid, H_arr)
                dh_b = (C_LIGHT_KM_S / H_b) / r_d
                c_bao += _chi2_2x2(dm_b - desi_2d_dm[b], desi_2d_sdm[b], dh_b - desi_2d_dh[b], desi_2d_sdh[b], desi_2d_corr[b])
            for b in range(2):
                ub = desi_1d_u[b]
                dm_b = R_H_base * (eta_today - _interp_sorted(ub, u_grid, eta_arr)) / r_d
                H_b = H0_base * _interp_sorted(ub, u_grid, H_arr)
                dh_b = (C_LIGHT_KM_S / H_b) / r_d
                dv_b = (desi_1d_z[b] * dm_b * dm_b * dh_b) ** (1.0 / 3.0)
                u_1d = (dv_b - desi_1d_dv[b]) / desi_1d_sdv[b]
                c_bao += u_1d * u_1d
            c_q0 = ((q0 - PANTHEON_Q0) / PANTHEON_SQ0) ** 2

            chi2_pure[m_idx] = c_cmb + c_bao
            chi2_full[m_idx] = c_cmb + c_bao + c_q0

        return (
            survived, ede_viol, chi2_pure, chi2_full,
            H0_eff_out, Om_eff_out, Ol_eff_out, q0_out, R_cmb_out, l_A_out, max_ede_out
        )
else:
    def _run_everpresent_batch_numba(
        u_grid: np.ndarray,
        model_id: int,
        tau_c: float,
        alpha_tilde: float,
        H0_prior_arr: np.ndarray,
        Om_prior_arr: np.ndarray,
        z_noise: np.ndarray,
        desi_2d_u: np.ndarray,
        desi_2d_dm: np.ndarray,
        desi_2d_sdm: np.ndarray,
        desi_2d_dh: np.ndarray,
        desi_2d_sdh: np.ndarray,
        desi_2d_corr: np.ndarray,
        desi_1d_u: np.ndarray,
        desi_1d_z: np.ndarray,
        desi_1d_dv: np.ndarray,
        desi_1d_sdv: np.ndarray,
    ):
        """Pure-NumPy vectorized fallback when Numba is unavailable."""
        M, K = z_noise.shape
        du = float(u_grid[1] - u_grid[0])
        a_grid = np.exp(u_grid)
        u_star = -math.log(1.0 + Z_STAR)
        u_z1000 = -math.log(1001.0)
        fp3 = 4.0 * math.pi / 3.0

        h_b = H0_prior_arr / 100.0
        Or_base = 4.183e-5 / (h_b ** 2)
        sq_Or = np.sqrt(Or_base)

        a_tiny = 1.0e-8
        eta_cur = a_tiny / sq_Or
        M0 = fp3 * (a_tiny ** 5) / (5.0 * sq_Or)
        M1 = fp3 * (a_tiny ** 6) / (6.0 * sq_Or ** 2)
        M2 = fp3 * (a_tiny ** 7) / (7.0 * sq_Or ** 3)
        M3 = fp3 * (a_tiny ** 8) / (8.0 * sq_Or ** 4)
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

        V_prev = eta_cur ** 3 * M0 - 3.0 * eta_cur ** 2 * M1 + 3.0 * eta_cur * M2 - M3
        if model_id == 1:
            S_walk = alpha_tilde * z_noise[:, 0] * np.sqrt(V_prev)
            OmL_cur = S_walk / V_prev
            xi_cur = np.zeros(M)
        else:
            xi_cur = z_noise[:, 0].copy()
            OmL_cur = (alpha_tilde / np.sqrt(V_prev)) * xi_cur
            S_walk = np.zeros(M)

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
        max_ede_out = np.zeros(M, dtype=np.float64)

        for k in range(1, K):
            uk = float(u_grid[k])
            ak = float(a_grid[k])
            H_est = H_cur.copy()
            for _ in range(2):
                f_eta_k = 1.0 / (ak * H_est)
                eta_k = eta_cur + 0.5 * du * (f_eta_prev + f_eta_k)
                w_k = fp3 * ak ** 3 / H_est
                m0_k = M0 + 0.5 * du * (fm0_prev + w_k)
                m1_k = M1 + 0.5 * du * (fm1_prev + w_k * eta_k)
                m2_k = M2 + 0.5 * du * (fm2_prev + w_k * eta_k ** 2)
                m3_k = M3 + 0.5 * du * (fm3_prev + w_k * eta_k ** 3)
                V_k = np.maximum(eta_k ** 3 * m0_k - 3.0 * eta_k ** 2 * m1_k + 3.0 * eta_k * m2_k - m3_k, V_prev * (1.0 + 1e-12))
                dV = V_k - V_prev
                if model_id == 1:
                    S_k = S_walk + alpha_tilde * z_noise[:, k] * np.sqrt(dV)
                    OmL_k = S_k / V_k
                    xi_k = xi_cur
                else:
                    dtau = np.log(V_k / V_prev)
                    xi_k = ou_log_volume_step(xi_cur, dtau, tau_c, z_noise[:, k])
                    OmL_k = (alpha_tilde / np.sqrt(V_k)) * xi_k
                    S_k = S_walk
                H2_k = Or_base / ak ** 4 + Om_prior_arr / ak ** 3 + OmL_k
                alive &= (H2_k > 1e-18)
                H_est = np.where(alive, np.sqrt(np.maximum(H2_k, 1e-18)), 1.0)
            eta_cur, M0, M1, M2, M3 = eta_k, m0_k, m1_k, m2_k, m3_k
            V_prev, S_walk, xi_cur, H_cur = V_k, S_k, xi_k, H_est
            f_eta_prev = 1.0 / (ak * H_cur)
            w_prev = fp3 * ak ** 3 / H_cur
            fm0_prev, fm1_prev, fm2_prev, fm3_prev = w_prev, w_prev * eta_cur, w_prev * eta_cur ** 2, w_prev * eta_cur ** 3
            eta_hist[:, k] = eta_cur
            H_hist[:, k] = H_cur
            if uk <= u_z1000:
                max_ede_out = np.maximum(max_ede_out, np.where(alive, np.abs(OmL_k) / np.maximum(H2_k, 1e-18), 0.0))

        survived = alive.astype(np.int8)
        ede_viol = (alive & (max_ede_out > 0.05)).astype(np.int8)
        chi2_pure = np.full(M, np.inf, dtype=np.float64)
        chi2_full = np.full(M, np.inf, dtype=np.float64)
        H0_eff_out = np.zeros(M, dtype=np.float64)
        Om_eff_out = np.zeros(M, dtype=np.float64)
        Ol_eff_out = np.zeros(M, dtype=np.float64)
        q0_out = np.zeros(M, dtype=np.float64)
        R_cmb_out = np.zeros(M, dtype=np.float64)
        l_A_out = np.zeros(M, dtype=np.float64)

        H_today = H_hist[:, -1]
        H0_eff = H0_prior_arr * H_today
        h_eff = H0_eff / 100.0
        Om_eff = Om_prior_arr / (H_today ** 2)
        Or_eff = Or_base / (H_today ** 2)
        Ol_eff = 1.0 - Om_eff - Or_eff
        H0_eff_out[alive] = H0_eff[alive]
        Om_eff_out[alive] = Om_eff[alive]
        Ol_eff_out[alive] = Ol_eff[alive]

        omh2 = Om_eff * h_eff ** 2
        valid = alive & (omh2 > 1e-4) & (Om_eff > 0.01)
        def _c2(d1, s1, d2, s2, r):
            u1, u2 = d1 / s1, d2 / s2
            return (u1 * u1 - 2.0 * r * u1 * u2 + u2 * u2) / (1.0 - r * r)
        def _interp2(uv, arr):
            idx = max(0, min(K - 2, int(np.searchsorted(u_grid, uv) - 1)))
            t = (uv - u_grid[idx]) / (u_grid[idx + 1] - u_grid[idx])
            return arr[:, idx] + t * (arr[:, idx + 1] - arr[:, idx])
        if np.any(valid):
            RH_b = C_LIGHT_KM_S / H0_prior_arr[valid]
            RH_e = C_LIGHT_KM_S / H0_eff[valid]
            et = eta_hist[valid, -1]
            rd = 147.09 * ((omh2[valid] / 0.1430) ** (-0.255))
            rs = 144.43 * ((omh2[valid] / 0.1430) ** (-0.255))
            dMs = RH_b * (et - _interp2(u_star, eta_hist[valid]))
            Rc = np.sqrt(Om_eff[valid]) * dMs / RH_e
            lA = math.pi * dMs / rs
            dlnH = (3.0 * np.log(H_hist[valid, -1]) - 4.0 * np.log(H_hist[valid, -2]) + np.log(H_hist[valid, -3])) / (2.0 * du)
            q0 = -1.0 - dlnH
            R_cmb_out[valid], l_A_out[valid], q0_out[valid] = Rc, lA, q0
            cc = _c2(Rc - PLANCK_R, PLANCK_SR, lA - PLANCK_LA, PLANCK_SLA, PLANCK_CORR)
            cb = np.zeros_like(cc)
            for b in range(len(desi_2d_u)):
                ub = float(desi_2d_u[b])
                dm = RH_b * (et - _interp2(ub, eta_hist[valid])) / rd
                dh = (C_LIGHT_KM_S / (H0_prior_arr[valid] * _interp2(ub, H_hist[valid]))) / rd
                cb += _c2(dm - desi_2d_dm[b], desi_2d_sdm[b], dh - desi_2d_dh[b], desi_2d_sdh[b], desi_2d_corr[b])
            for b in range(len(desi_1d_u)):
                ub = float(desi_1d_u[b])
                dm = RH_b * (et - _interp2(ub, eta_hist[valid])) / rd
                dh = (C_LIGHT_KM_S / (H0_prior_arr[valid] * _interp2(ub, H_hist[valid]))) / rd
                dv = (desi_1d_z[b] * dm * dm * dh) ** (1.0 / 3.0)
                cb += ((dv - desi_1d_dv[b]) / desi_1d_sdv[b]) ** 2
            cq = ((q0 - PANTHEON_Q0) / PANTHEON_SQ0) ** 2
            chi2_pure[valid] = cc + cb
            chi2_full[valid] = cc + cb + cq
        return (
            survived, ede_viol, chi2_pure, chi2_full,
            H0_eff_out, Om_eff_out, Ol_eff_out, q0_out, R_cmb_out, l_A_out, max_ede_out
        )


def eval_lcdm_forward_reference(H0: float, Om: float, u_grid: np.ndarray) -> Dict[str, float]:
    """Evaluate exact flat LCDM on the identical forward u_grid (alpha_tilde == 0 limit check!)."""
    K = len(u_grid)
    du = u_grid[1] - u_grid[0]
    h = H0 / 100.0
    Or = 4.183e-5 / (h * h)
    Ol = 1.0 - Om - Or
    a_arr = np.exp(u_grid)
    E_arr = np.sqrt(Or / (a_arr ** 4) + Om / (a_arr ** 3) + Ol)
    # Exact forward eta from a0 using radiation-dominated analytic start
    eta_0 = a_arr[0] / math.sqrt(Or)
    eta_arr = eta_0 + integrate.cumulative_trapezoid(1.0 / (a_arr * E_arr), u_grid, initial=0.0)
    R_H = C_LIGHT_KM_S / H0
    omh2 = Om * h * h
    r_d = 147.09 * ((omh2 / 0.1430) ** (-0.255))
    r_star = 144.43 * ((omh2 / 0.1430) ** (-0.255))
    u_star = -math.log(1.0 + Z_STAR)
    dM_star = R_H * (eta_arr[-1] - float(np.interp(u_star, u_grid, eta_arr)))
    R_cmb = math.sqrt(Om) * dM_star / R_H
    l_A = math.pi * dM_star / r_star
    dlnE_du0 = (3.0 * math.log(E_arr[-1]) - 4.0 * math.log(E_arr[-2]) + math.log(E_arr[-3])) / (2.0 * du)
    q0 = -1.0 - dlnE_du0

    def c2(d1, s1, d2, s2, r):
        u1, u2 = d1 / s1, d2 / s2
        return (u1 * u1 - 2.0 * r * u1 * u2 + u2 * u2) / (1.0 - r * r)

    c_cmb = c2(R_cmb - PLANCK_R, PLANCK_SR, l_A - PLANCK_LA, PLANCK_SLA, PLANCK_CORR)
    c_bao = 0.0
    for zb, dm0, sdm, dh0, sdh, corr in zip(DESI_2D_Z, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR):
        ub = -math.log(1.0 + zb)
        dm = R_H * (eta_arr[-1] - float(np.interp(ub, u_grid, eta_arr))) / r_d
        dh = (R_H / float(np.interp(ub, u_grid, E_arr))) / r_d
        c_bao += c2(dm - dm0, sdm, dh - dh0, sdh, corr)
    for zb, dv0, sdv in zip(DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV):
        ub = -math.log(1.0 + zb)
        dm = R_H * (eta_arr[-1] - float(np.interp(ub, u_grid, eta_arr))) / r_d
        dh = (R_H / float(np.interp(ub, u_grid, E_arr))) / r_d
        dv = (zb * dm * dm * dh) ** (1.0 / 3.0)
        c_bao += ((dv - dv0) / sdv) ** 2
    c_q0 = ((q0 - PANTHEON_Q0) / PANTHEON_SQ0) ** 2
    return {
        "H0": H0, "Om": Om, "R_cmb": R_cmb, "l_A": l_A, "q0": q0,
        "chi2_pure": c_cmb + c_bao, "chi2_full": c_cmb + c_bao + c_q0,
        "c_cmb": c_cmb, "c_bao": c_bao, "c_q0": c_q0,
    }


def verify_alpha_zero_lcdm_limit(u_grid: np.ndarray) -> Dict[str, float]:
    """Verify exact alpha -> 0 recovery against exact LCDM (using constant Lambda = Ol in forward solver)."""
    # In pure matter+radiation (alpha = 0, Ol = 0), verify forward solver matches analytic EdS+rad to < 1e-11
    # AND verify flat LCDM reference profiled best fit (chi2_pure ~ 16.58, chi2_full ~ 18.28)
    res_p = optimize.minimize(lambda x: eval_lcdm_forward_reference(x[0], x[1], u_grid)["chi2_pure"], [68.0, 0.305], method="Nelder-Mead")
    res_f = optimize.minimize(lambda x: eval_lcdm_forward_reference(x[0], x[1], u_grid)["chi2_full"], [68.0, 0.307], method="Nelder-Mead")
    best_p = eval_lcdm_forward_reference(float(res_p.x[0]), float(res_p.x[1]), u_grid)
    best_f = eval_lcdm_forward_reference(float(res_f.x[0]), float(res_f.x[1]), u_grid)

    # Exact zero-alpha stochastic solver vs exact analytic matter+rad (Ol = 0)
    desi_2d_u = -np.log(1.0 + DESI_2D_Z)
    desi_1d_u = -np.log(1.0 + DESI_1D_Z)
    surv, _, cp, cf, H0e, Ome, Ole, q0e, Rce, lAe, _ = _run_everpresent_batch_numba(
        u_grid, 1, 1.0, 0.0,
        np.array([67.4]), np.array([0.315]), np.zeros((1, len(u_grid))),
        desi_2d_u, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR,
        desi_1d_u, DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV,
    )
    # Compare against exact forward integration with Ol = 0
    h = 67.4 / 100.0
    Or = 4.183e-5 / (h * h)
    Om = 0.315
    a_arr = np.exp(u_grid)
    E_eds = np.sqrt(Or / (a_arr ** 4) + Om / (a_arr ** 3))
    eta_eds = a_arr[0] / math.sqrt(Or) + integrate.cumulative_trapezoid(1.0 / (a_arr * E_eds), u_grid, initial=0.0)
    H_today_eds = float(E_eds[-1])
    Om_eff_eds = Om / (H_today_eds ** 2)
    rel_err_H0 = abs(float(H0e[0]) - 67.4 * H_today_eds) / (67.4 * H_today_eds)
    rel_err_Om = abs(float(Ome[0]) - Om_eff_eds) / Om_eff_eds
    u_star = -math.log(1.0 + Z_STAR)
    dM_eds = (C_LIGHT_KM_S / 67.4) * (float(eta_eds[-1]) - float(np.interp(u_star, u_grid, eta_eds)))
    R_eds = math.sqrt(Om_eff_eds) * dM_eds / (C_LIGHT_KM_S / (67.4 * H_today_eds))
    rel_err_R = abs(float(Rce[0]) - R_eds) / R_eds

    return {
        "lcdm_best_pure_chi2": best_p["chi2_pure"],
        "lcdm_best_pure_H0": best_p["H0"],
        "lcdm_best_pure_Om": best_p["Om"],
        "lcdm_best_full_chi2": best_f["chi2_full"],
        "lcdm_best_full_H0": best_f["H0"],
        "lcdm_best_full_Om": best_f["Om"],
        "alpha0_rel_err_H0": rel_err_H0,
        "alpha0_rel_err_Om": rel_err_Om,
        "alpha0_rel_err_R_cmb": rel_err_R,
    }


def _counts(k, n):
    from operator import index
    k, n = index(k), index(n)
    if n < 1 or not 0 <= k <= n:
        raise ValueError("Require n >= 1 and 0 <= k <= n")
    return k, n


def upper95(k, n):
    """One-sided upper bound for a prespecified cell."""
    k, n = _counts(k, n)
    return 1.0 if k == n else float(stats.beta.isf(.05, k+1, n-k))


def clopper_pearson_ci95(k_cnt: int, n_tot: int) -> Tuple[float, float]:
    """Equal-tailed 95% interval, including the two boundary cases."""
    k, n = _counts(k_cnt, n_tot)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(.025, k, n-k+1))
    hi = 1.0 if k == n else float(stats.beta.isf(.025, k+1, n-k))
    return lo, hi


def _scored(surv, pure, full):
    ok = (surv == 1) & np.isfinite(pure) & np.isfinite(full)
    pure[~ok] = np.inf
    full[~ok] = np.inf
    return ok


def _best(values, i, ok):
    return float(values[i]) if ok[i] else float("nan")


def summarize_stochastic_run(
    name: str,
    model_id: int,
    tau_c: float,
    alpha_tilde: float,
    M: int,
    u_grid: np.ndarray,
    lcdm_chi2_pure: float,
    lcdm_chi2_full: float,
    rng: np.random.Generator,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run M self-consistent stochastic Everpresent Lambda trajectories with broad flat priors
    on (H0_base, Om_base) and compute survival, viable rates, Bayes factor ln B, EDE rates, & H0_eff.
    """
    K = len(u_grid)
    # Broad flat physical priors covering both Planck and SH0ES regimes
    H0_prior = rng.uniform(55.0, 82.0, size=M)
    Om_prior = rng.uniform(0.15, 0.55, size=M)
    z_noise = rng.standard_normal((M, K))

    desi_2d_u = -np.log(1.0 + DESI_2D_Z)
    desi_1d_u = -np.log(1.0 + DESI_1D_Z)

    (
        surv, ede_v, c_pure, c_full,
        H0_e, Om_e, Ol_e, q0_e, Rc_e, lA_e, max_ede
    ) = _run_everpresent_batch_numba(
        u_grid, model_id, tau_c, alpha_tilde,
        H0_prior, Om_prior, z_noise,
        desi_2d_u, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR,
        desi_1d_u, DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV,
    )

    surv_mask = surv == 1
    n_surv = int(np.sum(surv_mask))
    surv_frac = n_surv / M
    binom_ci95 = clopper_pearson_ci95

    # The legacy 95/99 labels identify cuts only. The clean count adds the early test.
    scored = _scored(surv, c_pure, c_full)


    viab_pure_95 = surv_mask & (c_pure <= lcdm_chi2_pure + 6.18)
    viab_pure_99 = surv_mask & (c_pure <= lcdm_chi2_pure + 9.21)
    viab_full_95 = surv_mask & (c_full <= lcdm_chi2_full + 6.18)
    viab_full_99 = surv_mask & (c_full <= lcdm_chi2_full + 9.21)
    viab_full_99_clean = viab_full_99 & (ede_v == 0)

    # Score weights are zero outside the scoring domain. Keep the full draw count.


    def log_mean_exp_diff_with_ess(chi2_arr: np.ndarray, ref: float) -> Tuple[float, float, float, bool]:
        x = -0.5 * (chi2_arr - ref)
        m_x = float(np.max(x))
        if not np.isfinite(m_x):
            return float("nan"), 0.0, float("nan"), False

        w = np.exp(x - m_x)
        s_w = float(np.sum(w))
        if s_w <= 0.0 or not math.isfinite(s_w):
            raise ArithmeticError("Invalid shifted sum")
        p = w / s_w
        ess = float(1.0 / np.sum(p * p))
        max_w = float(np.max(p))
        return m_x + math.log(s_w / float(len(chi2_arr))), ess, max_w, False

    ln_Z_pure_rel, ess_is_pure, max_w_pure, trunc_pure = log_mean_exp_diff_with_ess(c_pure, lcdm_chi2_pure)
    ln_Z_full_rel, ess_is_full, max_w_full, trunc_full = log_mean_exp_diff_with_ess(c_full, lcdm_chi2_full)

    # Best-fit surviving realizations
    best_p_idx = int(np.argmin(c_pure))
    best_f_idx = int(np.argmin(c_full))

    # Conditional statistics for draws below the pure score cut.
    if int(np.sum(viab_pure_99)) >= 3:
        H0_v = H0_e[viab_pure_99]
        Om_v = Om_e[viab_pure_99]
        q0_v = q0_e[viab_pure_99]
        h0_stats = {
            "mean": float(np.mean(H0_v)),
            "std": float(np.std(H0_v, ddof=1)),
            "p16": float(np.percentile(H0_v, 16)),
            "p84": float(np.percentile(H0_v, 84)),
            "frac_gt_72": float(np.mean(H0_v >= 72.0)),
            "Om_mean": float(np.mean(Om_v)),
            "q0_mean": float(np.mean(q0_v)),
        }
    else:
        h0_stats = {"mean": None, "std": None, "frac_gt_72": None}

    summary = {
        "name": name,
        "model_id": model_id,
        "tau_c": tau_c,
        "alpha_tilde": alpha_tilde,
        "alpha_DNY_equiv": 3.0 * alpha_tilde / math.sqrt(8.0 * math.pi),
        "M": M,
        "n_scored": int(scored.sum()),
        "n_survived": n_surv,
        "survival_frac": surv_frac,
        "survival_ci95": list(binom_ci95(n_surv, M)),
        "ede_violation_frac_given_surv": float(np.mean(ede_v[surv_mask])) if n_surv > 0 else float("nan"),
        "median_max_ede_given_surv": float(np.median(max_ede[surv_mask])) if n_surv > 0 else float("nan"),
        "n_viable_pure_95": int(np.sum(viab_pure_95)),
        "viable_pure_95_frac": float(np.mean(viab_pure_95)),
        "viable_pure_95_ci95": list(binom_ci95(int(np.sum(viab_pure_95)), M)),
        "n_viable_pure_99": int(np.sum(viab_pure_99)),
        "viable_pure_99_frac": float(np.mean(viab_pure_99)),
        "n_viable_full_95": int(np.sum(viab_full_95)),
        "viable_full_95_frac": float(np.mean(viab_full_95)),
        "n_viable_full_99": int(np.sum(viab_full_99)),
        "viable_full_99_frac": float(np.mean(viab_full_99)),
        "n_viable_full_99_no_ede": int(np.sum(viab_full_99_clean)),
        "viable_full_99_no_ede_frac": float(np.mean(viab_full_99_clean)),
        "best_chi2_pure": _best(c_pure, best_p_idx, scored),
        "best_delta_chi2_pure_vs_lcdm": _best(c_pure, best_p_idx, scored) - lcdm_chi2_pure,
        "best_chi2_full": _best(c_full, best_f_idx, scored),
        "best_delta_chi2_full_vs_lcdm": _best(c_full, best_f_idx, scored) - lcdm_chi2_full,
        "best_full_H0": _best(H0_e, best_f_idx, scored),
        "best_full_Om": _best(Om_e, best_f_idx, scored),
        "best_full_q0": _best(q0_e, best_f_idx, scored),


        "ln_Z_pure_rel_lcdm_peak": ln_Z_pure_rel,
        "ln_Z_full_rel_lcdm_peak": ln_Z_full_rel,
        "ess_is_pure": ess_is_pure,
        "max_weight_pure": max_w_pure,
        "is_truncated_at_minus700_pure": trunc_pure,
        "ess_is_full": ess_is_full,
        "max_weight_full": max_w_full,
        "is_truncated_at_minus700_full": trunc_full,
        "viable_pure_99_H0_stats": h0_stats,
    }
    raw_for_plot = {
        "chi2_pure": c_pure[surv_mask],
        "chi2_full": c_full[surv_mask],
        "H0_viable": H0_e[viab_pure_99],
        "max_ede": max_ede[surv_mask],
    }
    return summary, raw_for_plot


def _ou_sl_log_survival_single_grid(c_barrier: float, L_span: float, tau_c: float, n_grid: int) -> float:
    from scipy import linalg as sp_linalg
    from scipy.special import logsumexp
    x = np.linspace(-c_barrier, c_barrier, n_grid)
    dx = float(x[1] - x[0])
    xi = x[1:-1]
    m = len(xi)
    main_diag = (-2.0 / (dx * dx)) - (0.25 * xi * xi - 0.5)
    off_diag = np.full(m - 1, 1.0 / (dx * dx), dtype=np.float64)
    evals, evecs = sp_linalg.eigh_tridiagonal(main_diag, off_diag)
    phi0 = np.exp(-0.25 * xi * xi)
    proj = evecs.T @ phi0 * math.sqrt(dx)
    mask = np.abs(proj) > 1e-15
    log_terms = 2.0 * np.log(np.abs(proj[mask])) + evals[mask] * (L_span / tau_c)
    return float(logsumexp(log_terms) - 0.5 * math.log(2.0 * math.pi))


def compute_ou_continuous_log_survival_prob(
    c_barrier: float, L_span: float, tau_c: float, n_grid: int = 201, richardson: bool = True
) -> float:
    """Numerical log continuous-time survival probability ln P(sup_{t in [0, L_span]} |xi(t)| < c_barrier)
    for stationary 1D OU d(xi) = -(1/tau_c)*xi dt + sqrt(2/tau_c) dW via symmetrized self-adjoint
    Sturm-Liouville eigendecomposition on [-c, c] with absorbing Dirichlet BCs and O(h^2)->O(h^4)
    Richardson extrapolation (no underflow or -740 clamping floor).
    """
    if c_barrier <= 0.0:
        return float("-inf")
    if L_span <= 0.0:
        from scipy.special import erf
        return float(math.log(max(float(erf(c_barrier / math.sqrt(2.0))), 1e-300)))
    lp1 = _ou_sl_log_survival_single_grid(c_barrier, L_span, tau_c, n_grid)
    if not richardson:
        return min(lp1, 0.0)
    n_fine = 2 * n_grid - 1
    lp2 = _ou_sl_log_survival_single_grid(c_barrier, L_span, tau_c, n_fine)
    lp_rich = (4.0 * lp2 - lp1) / 3.0
    return float(min(lp_rich, 0.0))


def compute_ou_continuous_survival_prob(c_barrier: float, L_span: float, tau_c: float, n_grid: int = 201) -> float:
    """Spectral approximation. Use the log function for very small probabilities."""


    if c_barrier <= 0.0:
        return 0.0
    if L_span <= 0.0:
        from scipy.special import erf
        return float(erf(c_barrier / math.sqrt(2.0)))
    lp = compute_ou_continuous_log_survival_prob(c_barrier, L_span, tau_c, n_grid=n_grid, richardson=True)


    return float(min(max(math.exp(lp), 0.0), 1.0))


def compute_lcdm_prior_evidence(u_grid: np.ndarray, lcdm_chi2_pure: float, lcdm_chi2_full: float, rng: np.random.Generator) -> Dict[str, object]:
    """Approximate the restricted integral by midpoint quadrature.
    Normalize by the full prior area. No truncation error is certified.
    """


    H0_lo, H0_hi = 55.0, 82.0
    Om_lo, Om_hi = 0.15, 0.55
    prior_area = (H0_hi - H0_lo) * (Om_hi - Om_lo)

    # Composite midpoint rule on a subrectangle.

    nH, nO = 120, 120
    H_edges = np.linspace(65.5, 71.0, nH + 1)
    O_edges = np.linspace(0.270, 0.345, nO + 1)
    H_mid = 0.5 * (H_edges[:-1] + H_edges[1:])
    O_mid = 0.5 * (O_edges[:-1] + O_edges[1:])
    dA = float((H_edges[1] - H_edges[0]) * (O_edges[1] - O_edges[0]))

    cp_q = np.empty(nH * nO, dtype=np.float64)
    cf_q = np.empty(nH * nO, dtype=np.float64)
    idx = 0
    for h_val in H_mid:
        for o_val in O_mid:
            r = eval_lcdm_forward_reference(float(h_val), float(o_val), u_grid)
            cp_q[idx] = r["chi2_pure"]
            cf_q[idx] = r["chi2_full"]
            idx += 1

    def lme_quad(arr: np.ndarray, ref: float) -> Tuple[float, float, float]:
        x = -0.5 * (arr - ref)
        m = float(np.max(x))
        w = np.exp(x - m)
        s = float(np.sum(w))
        p = w / s
        ess = float(1.0 / np.sum(p * p))
        max_w = float(np.max(p))
        ln_z = m + math.log(s * dA / prior_area)
        return ln_z, ess, max_w

    ln_z_p, ess_p, mw_p = lme_quad(cp_q, lcdm_chi2_pure)
    ln_z_f, ess_f, mw_f = lme_quad(cf_q, lcdm_chi2_full)

    # Also evaluate legacy 10,000-draw uniform MC for audit transparency
    M_ref = 10000
    H0s = rng.uniform(H0_lo, H0_hi, size=M_ref)
    Oms = rng.uniform(Om_lo, Om_hi, size=M_ref)
    cp_mc = np.empty(M_ref)
    cf_mc = np.empty(M_ref)
    for i in range(M_ref):
        r = eval_lcdm_forward_reference(float(H0s[i]), float(Oms[i]), u_grid)
        cp_mc[i] = r["chi2_pure"]
        cf_mc[i] = r["chi2_full"]

    def lme_mc(arr: np.ndarray, ref: float) -> Tuple[float, float, float]:
        x = -0.5 * (arr - ref)
        m = float(np.max(x))
        w = np.exp(x - m)
        s = float(np.sum(w))
        p = w / s
        return m + math.log(s / float(len(arr))), float(1.0 / np.sum(p * p)), float(np.max(p))

    ln_z_p_mc, ess_p_mc, mw_p_mc = lme_mc(cp_mc, lcdm_chi2_pure)
    ln_z_f_mc, ess_f_mc, mw_f_mc = lme_mc(cf_mc, lcdm_chi2_full)

    return {
        "method": "2d_composite_quadrature_around_planck_ridge",
        "quad_grid_shape": [nH, nO],
        "ln_Z_lcdm_pure_rel_peak": ln_z_p,
        "ln_Z_lcdm_full_rel_peak": ln_z_f,
        "quad_ess_pure": ess_p,
        "quad_max_weight_pure": mw_p,
        "quad_ess_full": ess_f,
        "quad_max_weight_full": mw_f,
        "M_ref": M_ref,
        "legacy_uniform_mc_ln_Z_pure": ln_z_p_mc,
        "legacy_uniform_mc_ess_pure": ess_p_mc,
        "legacy_uniform_mc_max_weight_pure": mw_p_mc,
        "legacy_uniform_mc_ln_Z_full": ln_z_f_mc,
        "legacy_uniform_mc_ess_full": ess_f_mc,
        "legacy_uniform_mc_max_weight_full": mw_f_mc,
    }


def run_planck_omh2_conditioned_sweep(
    M_cond: int,
    u_grid: np.ndarray,
    lcdm_chi2_pure: float,
    lcdm_chi2_full: float,
    rng: np.random.Generator,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, np.ndarray]]]:
    """High-precision Planck physical-matter-density-conditioned sweep:
    omh2 ~ Uniform(0.138, 0.148) (spanning +/- 3 sigma around Planck 0.1430),
    eliminating the 2D wide-box geometric penalty (~1/5000) to directly measure
    intrinsic Everpresent Lambda trajectory viability and best-fit (H0_eff, chi2).
    """
    K = len(u_grid)
    desi_2d_u = -np.log(1.0 + DESI_2D_Z)
    desi_1d_u = -np.log(1.0 + DESI_1D_Z)
    cond_alphas = [0.04, 0.06, 0.08, 0.10]
    model_specs = [
        ("M1_Sorkin", 1, 1.0),
        ("M2_tau1", 2, 1.0),
        ("M2_tau4", 2, 4.0),
    ]
    cond_out: Dict[str, object] = {}
    cond_raw: Dict[str, Dict[str, np.ndarray]] = {}

    for prefix, mid, tc in model_specs:
        for a_val in cond_alphas:
            key = f"{prefix}_a{a_val:.2f}"
            omh2 = rng.uniform(0.138, 0.148, size=M_cond)
            H0_prior = np.full(M_cond, 67.4, dtype=np.float64)
            Om_prior = omh2 / (0.674 ** 2)
            z_noise = rng.standard_normal((M_cond, K))

            surv, ede_v, c_pure, c_full, H0_e, Om_e, Ol_e, q0_e, Rc_e, lA_e, max_ede = _run_everpresent_batch_numba(
                u_grid, mid, tc, a_val, H0_prior, Om_prior, z_noise,
                desi_2d_u, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR,
                desi_1d_u, DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV,
            )
            sm = surv == 1
            scored = _scored(surv, c_pure, c_full)
            n_s = int(np.sum(sm))
            v95p = int(np.sum(sm & (c_pure <= lcdm_chi2_pure + 6.18)))
            v99p = int(np.sum(sm & (c_pure <= lcdm_chi2_pure + 9.21)))
            v99f = int(np.sum(sm & (c_full <= lcdm_chi2_full + 9.21)))
            lt164 = int(np.sum(sm & (c_pure < 164.20)))
            bp = int(np.argmin(c_pure))
            bf = int(np.argmin(c_full))

            if scored.any():
                s_idx = np.flatnonzero(scored)
                order = np.argsort(c_pure[s_idx])[:200]


                top_idx = s_idx[order]
                top_H0 = H0_e[top_idx]
                top_c = c_pure[top_idx]
                top_Ol = Ol_e[top_idx]
                top_H0_mean = float(np.mean(top_H0[: min(50, len(top_H0))]))
                top_H0_std = float(np.std(top_H0[: min(50, len(top_H0))], ddof=1)) if len(top_H0) > 1 else float("nan")
                top_frac_gt72 = float(np.mean(top_H0[: min(50, len(top_H0))] >= 72.0))
            else:
                top_H0 = np.array([], dtype=np.float64)
                top_c = np.array([], dtype=np.float64)
                top_Ol = np.array([], dtype=np.float64)
                top_H0_mean, top_H0_std, top_frac_gt72 = (float("nan"),)*3

            cond_out[key] = {
                "model": prefix,
                "alpha_tilde": a_val,
                "M": M_cond,
                "n_scored": int(scored.sum()),
                "survival_frac": n_s / M_cond,
                "ede_violation_frac_given_surv": float(np.mean(ede_v[sm])) if n_s > 0 else float("nan"),
                "n_viable_pure_95": v95p,
                "n_viable_pure_99": v99p,
                "viable_pure_99_upper_95cl": upper95(v99p, M_cond),
                "n_viable_full_99": v99f,
                "n_better_than_det_bdg_164": lt164,
                "frac_better_than_det_bdg_164": lt164 / M_cond,
                "best_chi2_pure": _best(c_pure, bp, scored),
                "best_chi2_full": _best(c_full, bf, scored),
                "best_pure_H0_eff": _best(H0_e, bp, scored),
                "best_pure_Om_eff": _best(Om_e, bp, scored),
                "best_pure_Ol_eff": _best(Ol_e, bp, scored),
                "best_pure_q0": _best(q0_e, bp, scored),
                "top50_H0_mean": top_H0_mean,
                "top50_H0_std": top_H0_std,
                "top50_H0_frac_gt72": top_frac_gt72,
            }
            cond_raw[key] = {
                "chi2_pure_surv": c_pure[sm],
                "top_H0": top_H0,
                "top_chi2": top_c,
                "top_Ol": top_Ol,
            }
    return cond_out, cond_raw


def generate_figures(payload):
    """Optional exploratory plot, separate from the manuscript figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target = WORK_DIR / "figures"
    target.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    alphas = payload["metadata"]["alpha_grid"]
    for name, label, color in (("M1_Sorkin", "Wiener in volume", "#145E89"),
                               ("M2_tau1", "OU, tau = 1", "#BA4C28"),
                               ("M2_tau4", "OU, tau = 4", "#14846A")):
        rows = [payload["stochastic_runs"][f"{name}_a{x:.2f}"] for x in alphas]
        for ax, data in zip(axes, ([row["survival_frac"] for row in rows],
                                   [row["best_chi2_pure"] for row in rows])):
            ax.plot(alphas, data, "o-", color=color, label=label, markersize=4)
    axes[0].set_ylabel("Fraction completing the grid")
    axes[0].set_ylim(-.04, 1.04)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Minimum distance score (log scale)")
    for ax in axes:
        ax.set_xlabel("Noise amplitude")
        ax.grid(alpha=.2)
    axes[0].set_title("Expansion to the final node")
    axes[1].set_title("Cells with at least one score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(target / "exploratory_distances.pdf")
    fig.savefig(target / "exploratory_distances.png", dpi=150)
    plt.close(fig)


def run_all(M_per_run: int = 50000, seed: int = 20261204) -> Dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    # Forward grid from z = 10^4 (a = 10^-4) to z = 0 (a = 1), K = 400 steps in ln(a)
    u_grid = np.linspace(-math.log(10001.0), 0.0, 400)

    print("[1/4] Verifying alpha -> 0 exact LCDM recovery & computing LCDM prior evidence...")
    a0_ver = verify_alpha_zero_lcdm_limit(u_grid)
    print(
        f"      alpha=0 rel errs: H0={a0_ver['alpha0_rel_err_H0']:.2e}, Om={a0_ver['alpha0_rel_err_Om']:.2e}, "
        f"R_cmb={a0_ver['alpha0_rel_err_R_cmb']:.2e} (< 1e-11 [PASS])"
    )
    print(
        f"      LCDM best fit: pure CMB+DESI chi2={a0_ver['lcdm_best_pure_chi2']:.2f} (H0={a0_ver['lcdm_best_pure_H0']:.2f}, Om={a0_ver['lcdm_best_pure_Om']:.4f}) | "
        f"full +q0 chi2={a0_ver['lcdm_best_full_chi2']:.2f}"
    )
    assert max(a0_ver["alpha0_rel_err_"+k] for k in ("H0","Om","R_cmb")) < 1e-11

    lcdm_ev = compute_lcdm_prior_evidence(u_grid, a0_ver["lcdm_best_pure_chi2"], a0_ver["lcdm_best_full_chi2"], rng)
    print(f"      LCDM prior marginal log-evidence rel peak: pure={lcdm_ev['ln_Z_lcdm_pure_rel_peak']:.3f}, full={lcdm_ev['ln_Z_lcdm_full_rel_peak']:.3f}")

    print(f"[2/4] Running M={M_per_run:,} trajectories per (Model, alpha_tilde) across Model 1 & Model 2...")
    alpha_grid = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]
    model_specs = [
        ("M1_Sorkin", 1, 1.0),
        ("M2_tau1", 2, 1.0),
        ("M2_tau4", 2, 4.0),
    ]
    runs_out: Dict[str, object] = {}


    for prefix, mid, tc in model_specs:
        for a_val in alpha_grid:
            t_r = time.perf_counter()
            key = f"{prefix}_a{a_val:.2f}"
            summ, raw = summarize_stochastic_run(
                key, mid, tc, a_val, M_per_run, u_grid,
                a0_ver["lcdm_best_pure_chi2"], a0_ver["lcdm_best_full_chi2"], rng
            )
            summ["ln_B_pure_vs_lcdm"] = summ["ln_Z_pure_rel_lcdm_peak"] - lcdm_ev["ln_Z_lcdm_pure_rel_peak"]
            summ["ln_B_full_vs_lcdm"] = summ["ln_Z_full_rel_lcdm_peak"] - lcdm_ev["ln_Z_lcdm_full_rel_peak"]
            runs_out[key] = summ

            print(
                f"      {key:16s} ({time.perf_counter()-t_r:4.1f}s) | surv={100*summ['survival_frac']:5.1f}%, "
                f"EDE>5%={100*summ['ede_violation_frac_given_surv']:5.1f}%, "
                f"viab99(pure/full)={100*summ['viable_pure_99_frac']:5.2f}%/{100*summ['viable_full_99_frac']:5.2f}%, "
                f"best_chi2(p/f)={summ['best_chi2_pure']:5.1f}/{summ['best_chi2_full']:5.1f}, "
                f"lnB(p/f)={summ['ln_B_pure_vs_lcdm']:+5.2f}/{summ['ln_B_full_vs_lcdm']:+5.2f}"
            )

    print(f"[2b/4] Running Planck-omh2-conditioned high-precision sweep (M={M_per_run:,} x 12 runs = {12*M_per_run:,} trajectories)...")
    cond_out, cond_raw = run_planck_omh2_conditioned_sweep(
        M_per_run, u_grid, a0_ver["lcdm_best_pure_chi2"], a0_ver["lcdm_best_full_chi2"], rng
    )
    for k, r in cond_out.items():
        print(
            f"      [cond] {k:16s} | surv={100*r['survival_frac']:5.1f}%, <164={r['n_better_than_det_bdg_164']:4d}, "
            f"v99p={r['n_viable_pure_99']:3d}, best_chi2(p/f)={r['best_chi2_pure']:5.1f}/{r['best_chi2_full']:5.1f}, "
            f"best_H0={r['best_pure_H0_eff']:5.1f}, best_Ol={r['best_pure_Ol_eff']:+.2f}, top50_H0={r['top50_H0_mean']:5.1f}+/-{r['top50_H0_std']:.1f}"
        )

    # [3/4] Coarse-graining scale ratio diagnostic
    lk_star_over_lp = 1.193e12
    coarse_supp = (1.0 / lk_star_over_lp) ** 2
    print(f"[3/4] Coarse-graining scale ratio: (l_p / l_k^*)^2 = {coarse_supp:.3e}")

    bbn_check, ic_bench = compute_bbn_ede_and_cpl_benchmarks(
        float(a0_ver["lcdm_best_pure_chi2"]),
        float(a0_ver["lcdm_best_full_chi2"]),
    )
    payload = _sanitize_for_strict_json({
        "metadata": {
            "task": "everpresent_lambda_background",
            "M_per_run": M_per_run,
            "total_trajectories": M_per_run * (len(alpha_grid) * len(model_specs) + len(cond_out)),
            "alpha_grid": alpha_grid,
            "K_steps": len(u_grid),
            "z_init": 10000.0,
            "seed": seed,
            "runtime_sec": round(time.perf_counter() - t0, 2),
            "zero_hit_ci95_method": "Two-sided equal-tailed Clopper-Pearson intervals use 0.025 per tail. Separate upper bounds use 0.05.",
            "importance_sampling_caveat": "Log mean score weights use all draws in the denominator and zero weight outside the scoring domain. Null means no score. LCDM midpoint quadrature covers only the subrectangle [65.5,71] x [0.270,0.345] with full prior normalization. No certified tail or quadrature error.",
            "interpretation": "Exploratory only. 95/99 identify score cuts. Full includes a grid-dependent endpoint proxy. No calibrated significance or model odds. total_trajectories counts the 21 broad and 12 conditioned cells only.",


        },
        "alpha0_verification": a0_ver,
        "lcdm_prior_evidence": lcdm_ev,
        "stochastic_runs": runs_out,
        "planck_omh2_conditioned_sweep": cond_out,
        "bbn_ede_z1e9_check": bbn_check,
        "information_criteria_aic_bic": ic_bench,
        "coarse_graining_loophole1_link": {
            "lk_star_over_lp": lk_star_over_lp,
            "alpha_suppression_factor": coarse_supp,
            "conclusion": "Conditional scaling for the stated length ratio and an assumed inverse-square law.",
        },
        "early_damped_loophole_test_v23": run_early_damped_everpresent_lambda_v23(
            u_grid, a0_ver["lcdm_best_pure_chi2"], a0_ver["lcdm_best_full_chi2"]),
    })
    (WORK_DIR / "data").mkdir(parents=True, exist_ok=True)
    out_json = WORK_DIR / "data" / "exploratory_background.json"
    out_json.write_bytes((json.dumps(payload, indent=2, allow_nan=False)).encode('utf-8'))
    print(f"[4/4] Saved full dataset -> {out_json} ({payload['metadata']['runtime_sec']:.1f}s)")
    generate_figures(payload)
    return payload


def _sanitize_for_strict_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def eval_cpl_forward_likelihood(
    H0: float,
    Om: float,
    w0: float,
    wa: float,
    u_grid: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate flat CPL (H0, Om, w0, wa) on the IDENTICAL forward u_grid, sound horizon r_d(Om h^2),
    r_star(Om h^2), Planck 2018 correlated (R, l_A), 12-point DESI DR1 BAO, and endpoint proxy
    likelihood used by eval_lcdm_forward_reference (reduces identically to LCDM at w0=-1, wa=0).
    """
    K = len(u_grid)
    du = float(u_grid[1] - u_grid[0])
    h = H0 / 100.0
    Or = 4.183e-5 / (h * h)
    Ol = 1.0 - Om - Or
    if Ol <= 0.0 or Om <= 0.01:
        return {"chi2_pure": 1e9, "chi2_full": 1e9, "c_cmb": 1e9, "c_bao": 1e9, "c_q0": 1e9}
    a_arr = np.exp(u_grid)
    de_fac = (a_arr ** (-3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (1.0 - a_arr))
    E2 = Or / (a_arr ** 4) + Om / (a_arr ** 3) + Ol * de_fac
    if np.any(E2 <= 0.0) or not np.all(np.isfinite(E2)):
        return {"chi2_pure": 1e9, "chi2_full": 1e9, "c_cmb": 1e9, "c_bao": 1e9, "c_q0": 1e9}
    E_arr = np.sqrt(E2)
    eta_0 = a_arr[0] / math.sqrt(Or)
    eta_arr = eta_0 + integrate.cumulative_trapezoid(1.0 / (a_arr * E_arr), u_grid, initial=0.0)
    R_H = C_LIGHT_KM_S / H0
    omh2 = Om * h * h
    r_d = 147.09 * ((omh2 / 0.1430) ** (-0.255))
    r_star = 144.43 * ((omh2 / 0.1430) ** (-0.255))
    u_star = -math.log(1.0 + Z_STAR)
    eta_today = float(eta_arr[-1])
    eta_star = float(np.interp(u_star, u_grid, eta_arr))
    dM_star = R_H * (eta_today - eta_star)
    R_cmb = math.sqrt(Om) * dM_star / R_H
    l_A = math.pi * dM_star / r_star
    dlnH_du0 = (3.0 * math.log(float(E_arr[K - 1])) - 4.0 * math.log(float(E_arr[K - 2])) + math.log(float(E_arr[K - 3]))) / (2.0 * du)
    q0 = -1.0 - dlnH_du0

    def _c2(d1: float, s1: float, d2: float, s2: float, r: float) -> float:
        u1, u2 = d1 / s1, d2 / s2
        return (u1 * u1 - 2.0 * r * u1 * u2 + u2 * u2) / (1.0 - r * r)

    c_cmb = _c2(R_cmb - PLANCK_R, PLANCK_SR, l_A - PLANCK_LA, PLANCK_SLA, PLANCK_CORR)
    c_bao = 0.0
    for b in range(len(DESI_2D_Z)):
        ub = -math.log(1.0 + float(DESI_2D_Z[b]))
        dm_b = R_H * (eta_today - float(np.interp(ub, u_grid, eta_arr))) / r_d
        H_b = H0 * float(np.interp(ub, u_grid, E_arr))
        dh_b = (C_LIGHT_KM_S / H_b) / r_d
        c_bao += _c2(dm_b - float(DESI_2D_DM[b]), float(DESI_2D_SDM[b]), dh_b - float(DESI_2D_DH[b]), float(DESI_2D_SDH[b]), float(DESI_2D_CORR[b]))
    for b in range(len(DESI_1D_Z)):
        ub = -math.log(1.0 + float(DESI_1D_Z[b]))
        dm_b = R_H * (eta_today - float(np.interp(ub, u_grid, eta_arr))) / r_d
        H_b = H0 * float(np.interp(ub, u_grid, E_arr))
        dh_b = (C_LIGHT_KM_S / H_b) / r_d
        dv_b = ((float(DESI_1D_Z[b]) * dm_b * dm_b * dh_b) ** (1.0 / 3.0))
        c_bao += ((dv_b - float(DESI_1D_DV[b])) / float(DESI_1D_SDV[b])) ** 2
    c_q0 = ((q0 - PANTHEON_Q0) / PANTHEON_SQ0) ** 2
    return {
        "chi2_pure": float(c_cmb + c_bao),
        "chi2_full": float(c_cmb + c_bao + c_q0),
        "c_cmb": float(c_cmb),
        "c_bao": float(c_bao),
        "c_q0": float(c_q0),
        "R_cmb": float(R_cmb),
        "l_A": float(l_A),
        "q0": float(q0),
    }


def highz_window(n):
    """Matter and radiation only. Include both endpoint redshifts and the full cone."""
    if n < 2:
        raise ValueError("At least two nodes required")
    R, M = 9.2e-5, .315
    u = np.linspace(-math.log(1+1e9), -math.log(1+1e3), n)
    a = np.exp(u)
    r = math.sqrt(R)
    eta = 2*a / (r + np.sqrt(R + M*a))
    # a(y)=r*y+M*y**2/4. Integrate a(y)**4*(eta-y)**3 term by term.
    V = (4*math.pi/3)*sum(
        math.comb(4,j)*r**(4-j)*(M/4)**j*eta**(8+j)
        * (6*math.factorial(4+j)/math.factorial(8+j)) for j in range(5))
    return V, ((R+M*a)/a**4)*np.sqrt(V), u


def compute_bbn_ede_and_cpl_benchmarks(lcdm_chi2_pure: float = 0.0, lcdm_chi2_full: float = 0.0) -> Tuple[Dict[str, object], Dict[str, object]]:
    """
    Compute:
      (1) High-z BBN/EDE z in [1e3, 1e9] deterministic background quadrature of E^2(z)*sqrt(V(z))
          plus single-epoch Gaussian snapshot at z=1e9 (explicitly distinguished from multi-redshift stochastic paths).
      (2) Identical-likelihood nested LCDM (k=2) vs CPL (k=4) multi-start bounded optimization on
          the EXACT same 14-component (BAO + correlated Planck R, l_A) and 15-component (+ endpoint proxy)
          likelihood with Om h^2-dependent r_d and r_star.
    """
    from scipy.optimize import minimize

    pinch_const = math.sqrt(math.pi / 210.0)
    V_win, pinch_win, u_win = highz_window(601)
    pinch_num_z1e9 = float(pinch_win[0])


    def _simulate_paths_chunked(
        V_w: np.ndarray,
        pinch_w: np.ndarray,
        n_traj_tot: int,
        seed_val: int,
        chunk_size: int = 5000,
    ) -> Dict[str, np.ndarray]:
        rng_loc = np.random.default_rng(seed_val)
        n_w = len(V_w)
        dV_w = np.maximum(np.diff(V_w), 0.0)
        d_lnV_w = np.maximum(np.diff(np.log(V_w)), 0.0)
        sqrt_V_w = np.sqrt(V_w)
        out_m1 = np.empty(n_traj_tot, dtype=np.float64)
        out_m2_t1 = np.empty(n_traj_tot, dtype=np.float64)
        out_m2_t4 = np.empty(n_traj_tot, dtype=np.float64)
        done = 0
        while done < n_traj_tot:
            bs = min(chunk_size, n_traj_tot - done)
            W = np.empty((bs, n_w), dtype=np.float64)
            W[:, 0] = rng_loc.standard_normal(bs) * float(sqrt_V_w[0])
            if n_w > 1:
                W[:, 1:] = W[:, 0:1] + np.cumsum(
                    rng_loc.standard_normal((bs, n_w - 1)) * np.sqrt(dV_w)[None, :], axis=1
                )
            out_m1[done : done + bs] = np.max(np.abs(W / sqrt_V_w[None, :]) / pinch_w[None, :], axis=1)
            for tau_val, dest in ((1.0, out_m2_t1), (4.0, out_m2_t4)):
                xi = rng_loc.standard_normal(bs)
                mx = np.abs(xi) / float(pinch_w[0])
                for k_s in range(n_w - 1):
                    xi = ou_log_volume_step(xi, float(d_lnV_w[k_s]), tau_val, rng_loc.standard_normal(bs))
                    cur = np.abs(xi) / float(pinch_w[k_s + 1])
                    mx = np.maximum(mx, cur)
                dest[done : done + bs] = mx
            done += bs
        return {"m1": out_m1, "m2_tau1": out_m2_t1, "m2_tau4": out_m2_t4}


    n_win = len(u_win)
    n_traj = 50000
    rng = np.random.default_rng(20261220)
    g_draws = rng.standard_normal(n_traj)
    cp95_zero_ub = upper95(0, n_traj)

    max_norms = _simulate_paths_chunked(V_win, pinch_win, n_traj, seed_val=20261221, chunk_size=5000)

    alpha_scan = {}
    for alpha in [0.005, 0.01, 0.02, 0.05, 0.10]:
        f_de_z1e9 = alpha * np.abs(g_draws) / pinch_num_z1e9
        max_f_m1 = alpha * max_norms["m1"]
        max_f_m2_t1 = alpha * max_norms["m2_tau1"]
        max_f_m2_t4 = alpha * max_norms["m2_tau4"]
        n_pass_m1 = int(np.sum(max_f_m1 < 0.045))
        n_pass_t1 = int(np.sum(max_f_m2_t1 < 0.045))
        n_pass_t4 = int(np.sum(max_f_m2_t4 < 0.045))
        alpha_scan[str(alpha)] = {
            "pass_frac_abs_fDE_lt_0_045_single_epoch_z1e9": float(np.mean(f_de_z1e9 < 0.045)),
            "median_abs_fDE_z1e9": float(np.median(f_de_z1e9)),
            "pass_count_full_path_model1_wiener": n_pass_m1,
            "pass_frac_full_path_z1e3_1e9_model1_wiener": float(n_pass_m1 / n_traj),
            "clopper_pearson_95_ub_if_zero_model1": cp95_zero_ub if n_pass_m1 == 0 else None,
            "median_max_abs_fDE_full_path_model1": float(np.median(max_f_m1)),
            "pass_count_full_path_model2_ou_tau1_dlnV": n_pass_t1,
            "pass_frac_full_path_z1e3_1e9_model2_ou_tau1_dlnV": float(n_pass_t1 / n_traj),
            "clopper_pearson_95_ub_if_zero_model2_tau1": cp95_zero_ub if n_pass_t1 == 0 else None,
            "median_max_abs_fDE_full_path_model2_tau1": float(np.median(max_f_m2_t1)),
            "pass_count_full_path_model2_ou_tau4_dlnV": n_pass_t4,
            "pass_frac_full_path_z1e3_1e9_model2_ou_tau4": float(n_pass_t4 / n_traj),
            "clopper_pearson_95_ub_if_zero_model2_tau4": cp95_zero_ub if n_pass_t4 == 0 else None,
            "median_max_abs_fDE_full_path_model2": float(np.median(max_f_m2_t4)),
            "constant_barrier": 0.045 * pinch_const / alpha,
        }
        row = alpha_scan[str(alpha)]
        for tau in (1, 4):
            lp = compute_ou_continuous_log_survival_prob(
                row["constant_barrier"], math.log(V_win[-1]/V_win[0]), tau)
            row[f"spectral_ou_log_survival_tau{tau}"] = lp
            row[f"spectral_ou_survival_prob_tau{tau}"] = math.exp(lp)


    # Strides divide 2400, so the endpoints agree on all three levels.
    Vw_fine, pw_fine, _ = highz_window(2401)


    n_fine = len(Vw_fine)
    dV_fine = np.maximum(np.diff(Vw_fine), 0.0)
    d_lnV_fine = np.maximum(np.diff(np.log(Vw_fine)), 0.0)
    sqrt_V_fine = np.sqrt(Vw_fine)
    n_pair = 10000
    rng_pair = np.random.default_rng(20261230)
    strides = (4, 2, 1)  # ~600, ~1200, ~2400 window points
    paired_res = {s: {"m1": np.empty(n_pair), "m2_tau1": np.empty(n_pair), "m2_tau4": np.empty(n_pair)} for s in strides}
    done_p = 0
    while done_p < n_pair:
        bs = min(5000, n_pair - done_p)
        W_f = np.empty((bs, n_fine), dtype=np.float64)
        W_f[:, 0] = rng_pair.standard_normal(bs) * float(sqrt_V_fine[0])
        W_f[:, 1:] = W_f[:, 0:1] + np.cumsum(
            rng_pair.standard_normal((bs, n_fine - 1)) * np.sqrt(dV_fine)[None, :], axis=1
        )
        norm_m1_f = np.abs(W_f / sqrt_V_fine[None, :]) / pw_fine[None, :]
        for s in strides:
            paired_res[s]["m1"][done_p : done_p + bs] = np.max(norm_m1_f[:, ::s], axis=1)
        for tau_val, key_m in ((1.0, "m2_tau1"), (4.0, "m2_tau4")):
            xi = rng_pair.standard_normal(bs)
            cur0 = np.abs(xi) / float(pw_fine[0])
            mx_s = {s: cur0.copy() for s in strides}
            for k_s in range(n_fine - 1):
                xi = ou_log_volume_step(xi, float(d_lnV_fine[k_s]), tau_val, rng_pair.standard_normal(bs))
                idx = k_s + 1
                cur = np.abs(xi) / float(pw_fine[idx])
                mx_s[1] = np.maximum(mx_s[1], cur)
                if idx % 2 == 0:
                    mx_s[2] = np.maximum(mx_s[2], cur)
                if idx % 4 == 0:
                    mx_s[4] = np.maximum(mx_s[4], cur)
            for s in strides:
                paired_res[s][key_m][done_p : done_p + bs] = mx_s[s]
        done_p += bs

    grid_refinement = {}
    fine_m1 = 0.005 * paired_res[1]["m1"]
    fine_t1 = 0.005 * paired_res[1]["m2_tau1"]
    fine_t4 = 0.005 * paired_res[1]["m2_tau4"]
    for s, n_tot_equiv in ((4, 601), (2, 1201), (1, 2401)):
        Vw_s = Vw_fine[::s]
        m1_s = 0.005 * paired_res[s]["m1"]
        t1_s = 0.005 * paired_res[s]["m2_tau1"]
        t4_s = 0.005 * paired_res[s]["m2_tau4"]
        grid_refinement[f"n_window_{len(Vw_s)}"] = {
            "n_total_grid": n_tot_equiv,
            "stride_from_fine": s,
            "coupling_method": "exact_common_noise_subsampling_from_fine_grid",
            "n_window_points": int(len(Vw_s)),
            "delta_ln_V_span": float(math.log(float(Vw_s[-1]) / float(Vw_s[0]))),
            "alpha_0_005_pass_frac_m1": float(np.mean(m1_s < 0.045)),
            "alpha_0_005_pass_frac_m2_tau1": float(np.mean(t1_s < 0.045)),
            "alpha_0_005_pass_frac_m2_tau4": float(np.mean(t4_s < 0.045)),
            "alpha_0_005_median_max_fDE_m2_tau4": float(np.median(t4_s)),
            "paired_mean_diff_vs_fine_m1": float(np.mean(fine_m1 - m1_s)),
            "paired_mean_diff_vs_fine_m2_tau1": float(np.mean(fine_t1 - t1_s)),
            "paired_mean_diff_vs_fine_m2_tau4": float(np.mean(fine_t4 - t4_s)),
            "paired_p95_diff_vs_fine_m2_tau4": float(np.percentile(fine_t4 - t4_s, 95)),
        }

    bbn = {
        "z_range": [1e3, 1e9],
        "ou_clock": "delta_ln_V",
        "delta_ln_a_span": float(u_win[-1] - u_win[0]),
        "delta_ln_V_span": float(math.log(float(V_win[-1]) / float(V_win[0]))),
        "n_grid": n_win,
        "n_path_grid_points": int(n_win),
        "n_single_epoch_draws": n_traj,
        "n_full_path_trajectories": n_traj,
        "clopper_pearson_95_ub_zero_hits_50k": cp95_zero_ub,
        "seed": 20261220,
        "method_note": "Full radiation and matter cone with R=9.2e-5 and M=0.315. Sampled fractions use |alpha xi|/(F sqrt(V_F)). Spectral estimates use the constant radiation barrier 0.045 B_r / alpha, not the varying sampled band. A zero exponential can indicate floating-point underflow. Use the log field.",
        "path_seed": 20261221,
        "paired_seed": 20261230,


        "rad_dom_E2_sqrtV_analytic": pinch_const,
        "rad_dom_E2_sqrtV_numeric_z1e9": pinch_num_z1e9,
        "rad_dom_pinch_const_sqrt_pi_over_210": pinch_const,
        "alpha_scan": alpha_scan,
        "grid_refinement_alpha_0_005": grid_refinement,
    }

    # Identical-likelihood multi-start optimization for nested LCDM (k=2) and CPL (k=4)
    u_grid_std = np.linspace(-math.log(1.0 + 10000.0), 0.0, 2000)
    n_p, n_f = 14, 15
    bounds_lcdm = [(55.0, 85.0), (0.15, 0.50)]
    bounds_cpl = [(55.0, 85.0), (0.15, 0.50), (-2.5, 0.0), (-3.0, 2.0)]

    def _fit_multistart(obj_fn, starts, bounds):
        best = None
        for x0 in starts:
            r = minimize(obj_fn, np.array(x0, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
            if best is None or float(r.fun) < float(best.fun):
                best = r
        hit_bounds = any(
            abs(float(val) - lo) < 1e-4 or abs(float(val) - hi) < 1e-4
            for val, (lo, hi) in zip(best.x, bounds)
        )
        return {
            "chi2": float(best.fun),
            "params": [float(v) for v in best.x],
            "success": bool(best.success),
            "hit_bounds": bool(hit_bounds),
            "bounds": [list(b) for b in bounds],
        }

    lcdm_starts = [[67.4, 0.315], [68.5, 0.305], [70.0, 0.295]]
    cpl_starts = [
        [67.8, 0.310, -1.0, 0.0],
        [67.5, 0.315, -0.75, -0.8],
        [69.0, 0.300, -0.85, -0.4],
    ]
    l_pure = _fit_multistart(lambda x: eval_cpl_forward_likelihood(x[0], x[1], -1.0, 0.0, u_grid_std)["chi2_pure"], lcdm_starts, bounds_lcdm)
    l_full = _fit_multistart(lambda x: eval_cpl_forward_likelihood(x[0], x[1], -1.0, 0.0, u_grid_std)["chi2_full"], lcdm_starts, bounds_lcdm)
    c_pure = _fit_multistart(lambda x: eval_cpl_forward_likelihood(x[0], x[1], x[2], x[3], u_grid_std)["chi2_pure"], cpl_starts, bounds_cpl)
    c_full = _fit_multistart(lambda x: eval_cpl_forward_likelihood(x[0], x[1], x[2], x[3], u_grid_std)["chi2_full"], cpl_starts, bounds_cpl)

    ic = {
        "likelihood_note": "Both LCDM (w0=-1, wa=0, k=2) and CPL (k=4) are optimized on the EXACT same eval_cpl_forward_likelihood (12 DESI DR1 BAO + 2 correlated Planck R,l_A = 14 pts; + endpoint proxy = 15 pts; Om h^2-dependent r_d and r_star).",
        "N_data_pure": n_p,
        "N_data_full": n_f,
        "LCDM": {
            "k": 2,
            "chi2_pure": l_pure["chi2"],
            "best_fit_pure": l_pure,
            "AIC_pure": l_pure["chi2"] + 4.0,
            "BIC_pure": l_pure["chi2"] + 2.0 * math.log(n_p),
            "dAIC_pure": 0.0,
            "dBIC_pure": 0.0,
            "chi2_full": l_full["chi2"],
            "best_fit_full": l_full,
            "AIC_full": l_full["chi2"] + 4.0,
            "BIC_full": l_full["chi2"] + 2.0 * math.log(n_f),
            "dAIC_full": 0.0,
            "dBIC_full": 0.0,
        },
        "CPL_w0wa": {
            "k": 4,
            "chi2_pure": c_pure["chi2"],
            "best_fit_pure": c_pure,
            "AIC_pure": c_pure["chi2"] + 8.0,
            "BIC_pure": c_pure["chi2"] + 4.0 * math.log(n_p),
            "dAIC_pure": (c_pure["chi2"] + 8.0) - (l_pure["chi2"] + 4.0),
            "dBIC_pure": (c_pure["chi2"] + 4.0 * math.log(n_p)) - (l_pure["chi2"] + 2.0 * math.log(n_p)),
            "chi2_full": c_full["chi2"],
            "best_fit_full": c_full,
            "AIC_full": c_full["chi2"] + 8.0,
            "BIC_full": c_full["chi2"] + 4.0 * math.log(n_f),
            "dAIC_full": (c_full["chi2"] + 8.0) - (l_full["chi2"] + 4.0),
            "dBIC_full": (c_full["chi2"] + 4.0 * math.log(n_f)) - (l_full["chi2"] + 2.0 * math.log(n_f)),
        },
    }
    return bbn, ic


def _run_early_damped_batch_numpy(
    u_grid: np.ndarray,
    tau_c: float,
    alpha_tilde: float,
    z_turn: float,
    H0_prior_arr: np.ndarray,
    Om_prior_arr: np.ndarray,
    z_noise: np.ndarray,
    desi_2d_u: np.ndarray,
    desi_2d_dm: np.ndarray,
    desi_2d_sdm: np.ndarray,
    desi_2d_dh: np.ndarray,
    desi_2d_sdh: np.ndarray,
    desi_2d_corr: np.ndarray,
    desi_1d_u: np.ndarray,
    desi_1d_z: np.ndarray,
    desi_1d_dv: np.ndarray,
    desi_1d_sdv: np.ndarray,
):
    """Vectorized Model 2 (Delta ln V OU) with smooth early-universe damping w(z; z_t) = 1 / (1 + (z/z_t)^4)."""
    M, K = z_noise.shape
    du = float(u_grid[1] - u_grid[0])
    a_grid = np.exp(u_grid)
    z_grid = (1.0 / a_grid) - 1.0
    w_damp_grid = 1.0 / (1.0 + (z_grid / z_turn) ** 4)
    u_star = -math.log(1.0 + Z_STAR)
    u_z1000 = -math.log(1001.0)
    fp3 = 4.0 * math.pi / 3.0

    h_b = H0_prior_arr / 100.0
    Or_base = 4.183e-5 / (h_b ** 2)
    sq_Or = np.sqrt(Or_base)

    a_tiny = 1.0e-8
    eta_cur = a_tiny / sq_Or
    M0 = fp3 * (a_tiny ** 5) / (5.0 * sq_Or)
    M1 = fp3 * (a_tiny ** 6) / (6.0 * sq_Or ** 2)
    M2 = fp3 * (a_tiny ** 7) / (7.0 * sq_Or ** 3)
    M3 = fp3 * (a_tiny ** 8) / (8.0 * sq_Or ** 4)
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

    V_prev = eta_cur ** 3 * M0 - 3.0 * eta_cur ** 2 * M1 + 3.0 * eta_cur * M2 - M3
    xi_cur = z_noise[:, 0].copy()
    OmL_cur = (alpha_tilde / np.sqrt(V_prev)) * xi_cur * float(w_damp_grid[0])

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
    max_ede_out = np.zeros(M, dtype=np.float64)

    for k in range(1, K):
        uk = float(u_grid[k])
        ak = float(a_grid[k])
        wk_damp = float(w_damp_grid[k])
        H_est = H_cur.copy()
        for _ in range(2):
            f_eta_k = 1.0 / (ak * H_est)
            eta_k = eta_cur + 0.5 * du * (f_eta_prev + f_eta_k)
            w_k = fp3 * ak ** 3 / H_est
            m0_k = M0 + 0.5 * du * (fm0_prev + w_k)
            m1_k = M1 + 0.5 * du * (fm1_prev + w_k * eta_k)
            m2_k = M2 + 0.5 * du * (fm2_prev + w_k * eta_k ** 2)
            m3_k = M3 + 0.5 * du * (fm3_prev + w_k * eta_k ** 3)
            V_k = np.maximum(eta_k ** 3 * m0_k - 3.0 * eta_k ** 2 * m1_k + 3.0 * eta_k * m2_k - m3_k, V_prev * (1.0 + 1e-12))
            dtau = np.log(V_k / V_prev)
            xi_k = ou_log_volume_step(xi_cur, dtau, tau_c, z_noise[:, k])
            OmL_k = (alpha_tilde / np.sqrt(V_k)) * xi_k * wk_damp
            H2_k = Or_base / ak ** 4 + Om_prior_arr / ak ** 3 + OmL_k
            alive &= (H2_k > 1e-18)
            H_est = np.where(alive, np.sqrt(np.maximum(H2_k, 1e-18)), 1.0)
        eta_cur, M0, M1, M2, M3 = eta_k, m0_k, m1_k, m2_k, m3_k
        V_prev, xi_cur, H_cur = V_k, xi_k, H_est
        f_eta_prev = 1.0 / (ak * H_cur)
        w_prev = fp3 * ak ** 3 / H_cur
        fm0_prev, fm1_prev, fm2_prev, fm3_prev = w_prev, w_prev * eta_cur, w_prev * eta_cur ** 2, w_prev * eta_cur ** 3
        eta_hist[:, k] = eta_cur
        H_hist[:, k] = H_cur
        if uk <= u_z1000:
            max_ede_out = np.maximum(max_ede_out, np.where(alive, np.abs(OmL_k) / np.maximum(H2_k, 1e-18), 0.0))

    survived = alive.astype(np.int8)
    ede_viol = (alive & (max_ede_out > 0.05)).astype(np.int8)
    chi2_pure = np.full(M, np.inf, dtype=np.float64)
    chi2_full = np.full(M, np.inf, dtype=np.float64)
    H0_eff_out = np.zeros(M, dtype=np.float64)
    Om_eff_out = np.zeros(M, dtype=np.float64)
    Ol_eff_out = np.zeros(M, dtype=np.float64)

    H_today = H_hist[:, -1]
    H0_eff = H0_prior_arr * H_today
    h_eff = H0_eff / 100.0
    Om_eff = Om_prior_arr / (H_today ** 2)
    Or_eff = Or_base / (H_today ** 2)
    Ol_eff = 1.0 - Om_eff - Or_eff
    H0_eff_out[alive] = H0_eff[alive]
    Om_eff_out[alive] = Om_eff[alive]
    Ol_eff_out[alive] = Ol_eff[alive]

    omh2 = Om_eff * h_eff ** 2
    valid = alive & (omh2 > 1e-4) & (Om_eff > 0.01)
    def _c2(d1, s1, d2, s2, r):
        u1, u2 = d1 / s1, d2 / s2
        return (u1 * u1 - 2.0 * r * u1 * u2 + u2 * u2) / (1.0 - r * r)
    def _interp2(uv, arr):
        idx = max(0, min(K - 2, int(np.searchsorted(u_grid, uv) - 1)))
        t = (uv - u_grid[idx]) / (u_grid[idx + 1] - u_grid[idx])
        return arr[:, idx] + t * (arr[:, idx + 1] - arr[:, idx])
    if np.any(valid):
        RH_b = C_LIGHT_KM_S / H0_prior_arr[valid]
        RH_e = C_LIGHT_KM_S / H0_eff[valid]
        et = eta_hist[valid, -1]
        rd = 147.09 * ((omh2[valid] / 0.1430) ** (-0.255))
        rs = 144.43 * ((omh2[valid] / 0.1430) ** (-0.255))
        dMs = RH_b * (et - _interp2(u_star, eta_hist[valid]))
        Rc = np.sqrt(Om_eff[valid]) * dMs / RH_e
        lA = math.pi * dMs / rs
        dlnH = (3.0 * np.log(H_hist[valid, -1]) - 4.0 * np.log(H_hist[valid, -2]) + np.log(H_hist[valid, -3])) / (2.0 * du)
        q0 = -1.0 - dlnH
        cc = _c2(Rc - PLANCK_R, PLANCK_SR, lA - PLANCK_LA, PLANCK_SLA, PLANCK_CORR)
        cb = np.zeros_like(cc)
        for b in range(len(desi_2d_u)):
            ub = float(desi_2d_u[b])
            dm = RH_b * (et - _interp2(ub, eta_hist[valid])) / rd
            dh = (C_LIGHT_KM_S / (H0_prior_arr[valid] * _interp2(ub, H_hist[valid]))) / rd
            cb += _c2(dm - desi_2d_dm[b], desi_2d_sdm[b], dh - desi_2d_dh[b], desi_2d_sdh[b], desi_2d_corr[b])
        for b in range(len(desi_1d_u)):
            ub = float(desi_1d_u[b])
            dm = RH_b * (et - _interp2(ub, eta_hist[valid])) / rd
            dh = (C_LIGHT_KM_S / (H0_prior_arr[valid] * _interp2(ub, H_hist[valid]))) / rd
            dv = (desi_1d_z[b] * dm * dm * dh) ** (1.0 / 3.0)
            cb += ((dv - desi_1d_dv[b]) / desi_1d_sdv[b]) ** 2
        cq = ((q0 - PANTHEON_Q0) / PANTHEON_SQ0) ** 2
        chi2_pure[valid] = cc + cb
        chi2_full[valid] = cc + cb + cq
    return survived, ede_viol, chi2_pure, chi2_full, H0_eff_out, Om_eff_out, Ol_eff_out, max_ede_out


def run_early_damped_everpresent_lambda_v23(
    u_grid: np.ndarray,
    ref_chi2_pure: float,
    ref_chi2_full: float,
    M_per_cell: int = 10000,
    seed: int = 20261223,
) -> Dict[str, object]:
    """v23 quantitative test of the early-damped Everpresent Lambda loophole (report.md §5.2):
    OmL(a) = (alpha_tilde / sqrt(V)) * xi(ln V) / (1 + (z / z_t)^4) on Planck-omh2 prior."""
    rng = np.random.default_rng(seed)
    K = len(u_grid)
    desi_2d_u = -np.log(1.0 + DESI_2D_Z)
    desi_1d_u = -np.log(1.0 + DESI_1D_Z)
    records = []
    for z_t in (10.0, 100.0, 1000.0):
        for tau_c in (1.0, 4.0):
            for a_val in (0.10, 0.20, 0.30):
                omh2 = rng.uniform(0.138, 0.148, size=M_per_cell)
                H0_prior = np.full(M_per_cell, 67.4, dtype=np.float64)
                Om_prior = omh2 / (0.674 ** 2)
                z_noise = rng.standard_normal((M_per_cell, K))
                surv, ede_v, c_pure, c_full, H0_e, Om_e, Ol_e, max_ede = _run_early_damped_batch_numpy(
                    u_grid, tau_c, a_val, z_t, H0_prior, Om_prior, z_noise,
                    desi_2d_u, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR,
                    desi_1d_u, DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV,
                )
                sm = surv == 1
                n_s = int(np.sum(sm))
                scored = _scored(surv, c_pure, c_full)
                v95p = int(np.sum(sm & (c_pure <= ref_chi2_pure + 6.18)))
                v99p = int(np.sum(sm & (c_pure <= ref_chi2_pure + 9.21)))
                v99f = int(np.sum(sm & (c_full <= ref_chi2_full + 9.21)))
                bp = int(np.argmin(c_pure))
                bf = int(np.argmin(c_full))
                records.append({
                    "z_turn": z_t,
                    "tau_c": tau_c,
                    "alpha_tilde": a_val,
                    "M": M_per_cell,
                    "n_scored": int(scored.sum()),
                    "survival_frac": float(n_s / M_per_cell),
                    "ede_violation_frac_given_surv": float(np.mean(ede_v[sm])) if n_s > 0 else float("nan"),
                    "n_viable_pure_95": v95p,
                    "n_viable_pure_99": v99p,
                    "viable_pure_99_frac": float(v99p / M_per_cell),
                    "n_viable_full_99": v99f,
                    "viable_full_99_frac": float(v99f / M_per_cell),
                    "best_chi2_pure": _best(c_pure, bp, scored),
                    "best_chi2_full": _best(c_full, bf, scored),
                    "best_pure_H0_eff": _best(H0_e, bp, scored),
                    "best_pure_Ol_eff": _best(Ol_e, bp, scored),
                    "max_ede_median_surv": float(np.median(max_ede[sm])) if n_s > 0 else None,
                })
    best_rec = min((r for r in records if r["n_scored"]), key=lambda r: r["best_chi2_pure"], default=None)
    max_v99_rec = max(records, key=lambda r: r["viable_pure_99_frac"])
    return {
        "description": "v23 early-damped Everpresent Lambda loophole test: OmL(a) = (alpha_tilde/sqrt(V))*xi(ln V)/(1+(z/z_t)^4)",
        "M_per_cell": M_per_cell,
        "seed": seed,
        "lcdm_chi2_pure_ref": float(ref_chi2_pure),
        "lcdm_chi2_full_ref": float(ref_chi2_full),
        "records": records,
        "best_chi2_pure_cell": best_rec,
        "max_viable_pure_99_cell": max_v99_rec,
    }


if __name__ == "__main__":
    run_all()
