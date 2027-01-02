#!/usr/bin/env python3
"""Everpresent Lambda compressed distance diagnostic scores and OU bounds. See paper and audit for assumptions."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate, optimize

# Physical constants
C_KMS = 299792.458
T_CMB = 2.7255
OMEGA_GAMMA_H2 = 2.469e-5 * (T_CMB / 2.7255) ** 4
N_EFF = 3.044
OMEGA_RAD_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.22710731766 * N_EFF)
OMEGA_B_PLANCK = 0.02237

# ---------------------------------------------------------------------------
# 1. Compressed observables (derivative-free)
# ---------------------------------------------------------------------------
# Planck 2018 compressed CMB distance priors (Zhai & Wang 2019 JCAP 07 005)
CMB_MEAN = np.array([1.74963, 301.80845, 0.02237], dtype=np.float64)
CMB_COV = 1e-8 * np.array(
    [
        [1598.9554, 17112.007, -36.311179],
        [17112.007, 811208.45, -494.79813],
        [-36.311179, -494.79813, 2.1242182],
    ],
    dtype=np.float64,
)
CMB_INV_COV = np.linalg.inv(CMB_COV)

# DESI DR1 BAO (DESI 2024 VI, arXiv:2404.03002 Table 1)
DESI_2D_BLOCKS = [
    # (z_eff, DM/rd, err_DM, DH/rd, err_DH, corr)
    (0.510, 13.62, 0.25, 20.98, 0.61, -0.445),
    (0.706, 16.85, 0.32, 20.08, 0.60, -0.420),
    (0.930, 21.71, 0.28, 17.88, 0.35, -0.389),
    (1.317, 27.79, 0.69, 13.82, 0.42, -0.444),
    (2.330, 39.71, 0.94, 8.52, 0.17, -0.477),
]
DESI_DV_POINTS = [
    # (z_eff, DV/rd, err_DV)
    (0.295, 7.93, 0.15),
    (1.491, 26.07, 0.67),
]

# Pantheon + MCT compressed Type Ia SN inverse E(z) (Riess et al. 2018 ApJ 853 126)
SN_Z = np.array([0.07, 0.20, 0.35, 0.55, 0.90, 1.50], dtype=np.float64)
SN_INV_E_OBS = np.array([1.003, .901, .887, .732, .656, .342])
SN_INV_E_ERR = np.array([.023, .017, .029, .033, .052, .079])

SN_CORR = np.array(
    [
        [1.00, 0.39, 0.53, 0.37, 0.01, -0.02],
        [0.39, 1.00, -0.14, 0.37, -0.08, -0.08],
        [0.53, -0.14, 1.00, -0.16, 0.17, -0.07],
        [0.37, 0.37, -0.16, 1.00, -0.39, 0.15],
        [0.01, -0.08, 0.17, -0.39, 1.00, -0.19],
        [-0.02, -0.08, -0.07, 0.15, -0.19, 1.00],
    ],
    dtype=np.float64,
)
SN_COV = np.outer(SN_INV_E_ERR, SN_INV_E_ERR) * SN_CORR
SN_INV_COV = np.linalg.inv(SN_COV)

# Precompute 16-point Gauss-Legendre nodes/weights on [-1, 1]
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)


def hu_sugiyama_z_star(omega_b: np.ndarray, omega_m: np.ndarray) -> np.ndarray:
    """Hu & Sugiyama (1996) recombination redshift z_*, anchored to Planck 2018 fiducial (1089.92)."""
    def _raw(ob, om):
        g1 = 0.0783 * (ob ** -0.238) / (1.0 + 39.5 * (ob ** 0.763))
        g2 = 0.560 / (1.0 + 21.1 * (ob ** 1.81))
        return 1048.0 * (1.0 + 0.00124 * (ob ** -0.738)) * (1.0 + g1 * (om ** g2))
    return _raw(omega_b, omega_m) + (1089.92 - _raw(0.02237, 0.1430))


def eisenstein_hu_z_drag(omega_b: np.ndarray, omega_m: np.ndarray) -> np.ndarray:
    """Eisenstein & Hu (1998) drag-epoch redshift z_d, anchored to Planck 2018 fiducial (1059.94)."""
    def _raw(ob, om):
        b1 = 0.313 * (om ** -0.419) * (1.0 + 0.607 * (om ** 0.674))
        b2 = 0.238 * (om ** 0.223)
        return 1291.0 * (om ** 0.251) / (1.0 + 0.659 * (om ** 0.828)) * (1.0 + b1 * (ob ** b2))
    return _raw(omega_b, omega_m) + (1059.94 - _raw(0.02237, 0.1430))


def _density_rows(matter, baryons, count):
    om, ob = np.asarray(matter, dtype=float), np.asarray(baryons, dtype=float)
    if om.shape != (count,) or ob.shape != (count,):
        raise ValueError("Each history requires one matter density and one baryon density.")
    if (not np.all(np.isfinite(om)) or not np.all(np.isfinite(ob)) or
            np.any(om <= 0) or np.any(ob <= 0) or np.any(ob > om)):
        raise ValueError("Expected finite densities with 0 < omega_b <= omega_m.")
    return om, ob


def compute_screen_observables(
    u_grid: np.ndarray,
    H_phys: np.ndarray,
    omega_m: np.ndarray,
    omega_b: np.ndarray,
    pregrid_scale=1.0,
) -> dict[str, np.ndarray]:
    """
    Approximate trajectory-by-trajectory physical sound horizons r_s(z_*), r_s(z_d)
    and derivative-free CMB + DESI DR1 BAO + Pantheon inverse E(z) chi^2.
    """
    M, K = H_phys.shape
    omega_m, omega_b = _density_rows(omega_m, omega_b, M)
    if (u_grid.shape != (K,) or K < 2 or not np.all(np.isfinite(u_grid))
            or not np.all(np.diff(u_grid) > 0) or u_grid[-1] != 0):
        raise ValueError("Distance grid must increase to ln(a)=0.")
    if not np.all(np.isfinite(H_phys)) or np.any(H_phys <= 0):
        raise ValueError("Score only completed expanding histories.")
    a_grid = np.exp(u_grid)
    du = np.diff(u_grid)  # (K-1,)

    # Physical sound speed c_s(a) / c = 1 / sqrt(3 * (1 + R_b(a)))
    R_b_grid = (0.75 * omega_b[:, None] / OMEGA_GAMMA_H2) * a_grid[None, :]
    cs_over_c = 1.0 / np.sqrt(3.0 * (1.0 + R_b_grid))

    # 16-point Gauss-Legendre pre-grid sound horizon over [0, a_0]
    a0 = a_grid[0]
    R0 = 0.75 * omega_b / OMEGA_GAMMA_H2
    a_gl = 0.5 * a0 * (_GL16_X + 1.0)
    w_gl = 0.5 * a0 * _GL16_W
    # Match the prescribed history used by the causal-volume initializer.
    scale0 = np.broadcast_to(np.asarray(pregrid_scale, dtype=float), (M,))
    if np.any(scale0 <= 0) or not np.all(np.isfinite(scale0)):
        raise ValueError("invalid pre-grid H^2/F")

    a2H_gl = 100.0 * np.sqrt(
        scale0[:, None] * (OMEGA_RAD_H2 + omega_m[:, None] * a_gl[None, :])
    )
    cs_gl = 1.0 / np.sqrt(3.0 * (1.0 + R0[:, None] * a_gl[None, :]))
    rs_pre = np.sum((C_KMS * cs_gl / a2H_gl) * w_gl[None, :], axis=1)

    integrand_rs = C_KMS * cs_over_c / (a_grid[None, :] * H_phys)
    rs_cum = np.zeros((M, K), dtype=np.float64)
    rs_cum[:, 0] = rs_pre
    rs_cum[:, 1:] = rs_pre[:, None] + np.cumsum(
        0.5 * (integrand_rs[:, :-1] + integrand_rs[:, 1:]) * du[None, :], axis=1
    )

    integrand_dm = C_KMS / (a_grid[None, :] * H_phys)
    seg_dm = 0.5 * (integrand_dm[:, :-1] + integrand_dm[:, 1:]) * du[None, :]
    dm_from_today = np.zeros((M, K), dtype=np.float64)
    dm_from_today[:, :-1] = np.cumsum(seg_dm[:, ::-1], axis=1)[:, ::-1]

    def at_target(u, arr, integrand=None, reverse=False):
        # Integrate a linear integrand on the actual final subinterval.
        # Distances to today accumulate from the upper node, avoiding cancellation.
        if np.any((u < u_grid[0]) | (u > u_grid[-1]) | ~np.isfinite(u)):
            raise ValueError("Distance target outside the sampled history.")
        j = np.clip(np.searchsorted(u_grid, u) - 1, 0, K - 2)
        rows = np.arange(M)
        left, right = u_grid[j], u_grid[j + 1]
        t = (u - left)/(right - left)
        f = arr if integrand is None else integrand
        fu = (1 - t)*f[rows, j] + t*f[rows, j+1]
        if integrand is None:
            return fu
        if reverse:
            return arr[rows, j+1] + (right-u)*0.5*(fu + f[rows, j+1])
        return arr[rows, j] + (u-left)*0.5*(f[rows, j] + fu)

    def interp_scalar_batch(z_val, arr):
        u = -math.log1p(z_val)
        if arr is dm_from_today:
            return at_target(u, arr, integrand_dm, reverse=True)
        return at_target(u, arr)

    z_star = hu_sugiyama_z_star(omega_b, omega_m)
    z_drag = eisenstein_hu_z_drag(omega_b, omega_m)
    u_star = -np.log(1.0 + z_star)
    u_drag = -np.log(1.0 + z_drag)

    rs_star = at_target(u_star, rs_cum, integrand_rs)
    rs_drag = at_target(u_drag, rs_cum, integrand_rs)
    dm_star = at_target(u_star, dm_from_today, integrand_dm, reverse=True)

    R_th = (100.0 * np.sqrt(omega_m) / C_KMS) * dm_star
    lA_th = math.pi * dm_star / rs_star

    diff_cmb = np.stack([R_th - CMB_MEAN[0], lA_th - CMB_MEAN[1], omega_b - CMB_MEAN[2]], axis=1)
    chi2_cmb = np.einsum("mi,ij,mj->m", diff_cmb, CMB_INV_COV, diff_cmb)

    chi2_bao = np.zeros(M, dtype=np.float64)
    for z_eff, dm_obs, s_dm, dh_obs, s_dh, rho in DESI_2D_BLOCKS:
        dm_z = interp_scalar_batch(z_eff, dm_from_today)
        h_z = interp_scalar_batch(z_eff, H_phys)
        dh_z = C_KMS / h_z
        d1 = (dm_z / rs_drag - dm_obs) / s_dm
        d2 = (dh_z / rs_drag - dh_obs) / s_dh
        chi2_bao += (d1 * d1 + d2 * d2 - 2.0 * rho * d1 * d2) / (1.0 - rho * rho)

    for z_eff, dv_obs, s_dv in DESI_DV_POINTS:
        dm_z = interp_scalar_batch(z_eff, dm_from_today)
        h_z = interp_scalar_batch(z_eff, H_phys)
        dh_z = C_KMS / h_z
        dv_z = (z_eff * dm_z * dm_z * dh_z) ** (1.0 / 3.0)
        chi2_bao += ((dv_z / rs_drag - dv_obs) / s_dv) ** 2

    H0_eff = H_phys[:, -1]
    E_th = np.stack([interp_scalar_batch(float(z), H_phys) / H0_eff for z in SN_Z], axis=1)
    diff_sn = 1.0 / E_th - SN_INV_E_OBS[None, :]
    chi2_sn = np.einsum("mi,ij,mj->m", diff_sn, SN_INV_COV, diff_sn)

    return {
        "chi2_cmb": chi2_cmb,
        "chi2_bao": chi2_bao,
        "chi2_sn": chi2_sn,
        "chi2_cmb_bao": chi2_cmb + chi2_bao,
        "chi2_total": chi2_cmb + chi2_bao + chi2_sn,
        "rs_star": rs_star,
        "rs_drag": rs_drag,
        "H0_eff": H0_eff,
        "R_th": R_th,
        "lA_th": lA_th,
    }


def _init_pregrid_volume_gl16(a0: float, omega_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    16-point Gauss-Legendre pre-grid initialization of (eta0, I0, I1, I2, I3, V0)
    over [0, a0] for exact radiation + matter H_F(b) = sqrt(OMEGA_RAD_H2/b^4 + omega_m/b^3).
    Uses the exact closed-form antiderivative:
      eta_F(b) = int_0^b ds / sqrt(r + m s) = (2 / m) * (sqrt(r + m b) - sqrt(r)).
    """
    b_gl = 0.5 * a0 * (_GL16_X + 1.0)  # (16,)
    w_gl = 0.5 * a0 * _GL16_W  # (16,)
    om = omega_m[:, None]  # (M, 1)
    sq_r = math.sqrt(OMEGA_RAD_H2)
    eta0 = 2*a0 / (np.sqrt(OMEGA_RAD_H2 + omega_m*a0) + sq_r)
    eta_b = 2*b_gl / (np.sqrt(OMEGA_RAD_H2 + om*b_gl) + sq_r)

    b2H = np.sqrt(OMEGA_RAD_H2 + om * b_gl[None, :])  # (M, 16)
    wt = ((b_gl[None, :] ** 4) / b2H) * w_gl[None, :]  # (M, 16)
    I0 = np.sum(wt, axis=1)
    I1 = np.sum(wt * eta_b, axis=1)
    I2 = np.sum(wt * (eta_b ** 2), axis=1)
    I3 = np.sum(wt * (eta_b ** 3), axis=1)
    V0 = (4.0 * math.pi / 3.0) * (
        eta0 ** 3 * I0 - 3.0 * eta0 ** 2 * I1 + 3.0 * eta0 * I2 - I3
    )
    if not np.all(np.isfinite(V0) & (V0 > 0)):
        raise FloatingPointError("invalid initial volume")
    return eta0, I0, I1, I2, I3, V0


def simulate_coupled_batch(
    u_grid: np.ndarray,
    omega_m: np.ndarray,
    omega_b: np.ndarray,
    alpha_tilde: float,
    tau_c: float,
    mode: str,
    rng: np.random.Generator,
    bare_omega_lambda: float = 0.0,
    tilt_mu: float = 0.0,
    return_volume: bool = False,
    diagnostics=None,
    predictable=None,
    *, conditional_endpoint=False,
) -> tuple:
    """
    Two predictable trapezoidal volume rules (scaled or conditional endpoint)
    on u_grid = ln(a) with 16-point Gauss-Legendre pre-grid initialization.

    Supports:
      - mode='M1_Sorkin' (volume Brownian walk, tau_c=2)
      - mode='M2_OU' (stationary OU in ln V, with optional discrete normal tilt_mu on steps ending at z <= 10)
      - bare_omega_lambda (0.0 for zero-mean Everpresent Lambda; >0 for control)

    Returns (H_phys, alive_mask, Omega_DE_final, log_is_weights)
    (plus final V array if return_volume=True). From the first failed
    node onward H_phys is NaN. Failed rows have no final volume or fraction.
    Use the alive mask before scoring. Log weights are stopped at failure.
    """
    if mode not in ("M1_Sorkin", "M2_OU"):
        raise ValueError("Unknown stochastic driver")
    if not math.isfinite(tau_c) or tau_c <= 0:
        raise ValueError("Memory time must be finite and positive")
    if mode == "M1_Sorkin" and tau_c != 2:
        raise ValueError("Brownian increments in volume require tau_c=2")
    if not math.isfinite(alpha_tilde) or alpha_tilde < 0:
        raise ValueError("Amplitude must be finite and nonnegative")
    if (np.ndim(u_grid) != 1 or not len(u_grid) or
            not np.isfinite(u_grid).all() or not (np.diff(u_grid) > 0).all()):
        raise ValueError("Expected a finite increasing log-scale grid")
    # Legacy "predictable=False" selects the repaired second scheme.
    if predictable is not None:
        conditional_endpoint = not predictable
    M = np.asarray(omega_m).size
    omega_m, omega_b = _density_rows(omega_m, omega_b, M)
    if not math.isfinite(tilt_mu) or not math.isfinite(bare_omega_lambda):
        raise ValueError("Non-finite shift or bare contribution.")
    K = len(u_grid)
    a_grid = np.exp(u_grid)
    du = np.diff(u_grid)
    h_ref = 0.674

    # Dimensionless matter+radiation F(a) in units of (100 km/s/Mpc)^2
    F_grid = (OMEGA_RAD_H2 / (a_grid[None, :] ** 4)) + (omega_m[:, None] / (a_grid[None, :] ** 3))
    bare_term = bare_omega_lambda * (h_ref ** 2)

    a0 = a_grid[0]
    eta, I0, I1, I2, I3, V = _init_pregrid_volume_gl16(a0, omega_m)

    H_dimless = np.zeros((M, K), dtype=np.float64)
    alive = np.ones(M, dtype=bool)
    log_w = np.zeros(M, dtype=np.float64)

    z0 = rng.standard_normal(M)
    if mode == "M1_Sorkin":
        S_walk = alpha_tilde * z0 * np.sqrt(V)
        lam_term = S_walk / V
    else:
        xi = z0.copy()
        lam_term = alpha_tilde * xi / np.sqrt(V)

    H2_0 = F_grid[:, 0] + bare_term + lam_term
    alive &= np.isfinite(H2_0) & (H2_0 > 0)
    first_invalid = np.where(alive, K, 0)
    initial_failed = int((~alive).sum())
    predictor_failed = corrector_failed = 0
    H_dimless[:, 0] = np.sqrt(np.where(alive, H2_0, 1.0))
    V_prev = V.copy()

    # Tilt only on the final ~25% of steps (endpoint z <= 10) for rare-event importance sampling
    tilt_start_idx = int(np.searchsorted(u_grid, -math.log(11.0)))

    def _trap_volume_step(
        du_k: float,
        a_prev: float,
        a_curr: float,
        H_prev: np.ndarray,
        H_curr: np.ndarray,
        eta_p: np.ndarray,
        i0_p: np.ndarray,
        i1_p: np.ndarray,
        i2_p: np.ndarray,
        i3_p: np.ndarray,
        v_p: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        deta = 0.5 * du_k * (1.0 / (a_prev * H_prev) + 1.0 / (a_curr * H_curr))
        eta_n = eta_p + deta
        wp = 0.5 * du_k * (a_prev ** 3) / H_prev
        wc = 0.5 * du_k * (a_curr ** 3) / H_curr
        i0_n = i0_p + wp + wc
        i1_n = i1_p + wp * eta_p + wc * eta_n
        i2_n = i2_p + wp * (eta_p ** 2) + wc * (eta_n ** 2)
        i3_n = i3_p + wp * (eta_p ** 3) + wc * (eta_n ** 3)
        v_n = (4.0 * math.pi / 3.0) * (
            eta_n ** 3 * i0_n
            - 3.0 * eta_n ** 2 * i1_n
            + 3.0 * eta_n * i2_n
            - i3_n
        )
        if np.any(alive & (~np.isfinite(v_n) | (v_n <= v_p))):
            raise FloatingPointError("non-increasing active volume")
        v_n = np.where(alive, v_n, v_p)
        return eta_n, i0_n, i1_n, i2_n, i3_n, v_n

    for k in range(1, K):
        du_k = du[k - 1]
        a_prev = a_grid[k - 1]
        a_curr = a_grid[k]
        H_prev = H_dimless[:, k - 1]

        # Predictor H_pred scaled by exact F_k / F_{k-1} + bare_term ratio
        ratio_F = np.sqrt(
            (F_grid[:, k] + bare_term) / (F_grid[:, k - 1] + bare_term)
        )
        H_pred = H_prev * ratio_F
        e_p, j0, j1, j2, j3, V_pred = _trap_volume_step(
            du_k, a_prev, a_curr, H_prev, H_pred, eta, I0, I1, I2, I3, V_prev
        )

        # Freeze the chosen clock increment before drawing the innovation.
        # The optional second pass uses the conditional mean of the *term*
        # under the original law on the pilot clock, even for tilted draws.
        if conditional_endpoint:
            if mode == "M1_Sorkin":
                lam_mean = S_walk / V_pred
            else:
                lam_mean = alpha_tilde * xi * np.exp(-np.log(V_pred / V_prev)/tau_c) / np.sqrt(V_pred)
            mean_h2 = F_grid[:, k] + bare_term + lam_mean
            if np.any(alive & ~np.isfinite(mean_h2)):
                raise FloatingPointError("non-finite pilot mean")
            # Near a boundary the conditional pilot need not be expanding.
            # Retain the positive first predictor in that case.
            h_bar = np.sqrt(np.where(mean_h2 > 0, mean_h2, H_pred**2))
            e_p, j0, j1, j2, j3, V_pred = _trap_volume_step(
                du_k, a_prev, a_curr, H_prev, h_bar, eta, I0, I1, I2, I3, V_prev
            )
        mu_k = tilt_mu if (tilt_mu != 0.0 and k >= tilt_start_idx) else 0.0
        eps = rng.standard_normal(M) + mu_k
        if mu_k != 0.0:
            log_w += np.where(alive, -mu_k * eps + 0.5 * mu_k * mu_k, 0.0)

        # Predictor evaluation of H_1
        dV_p = V_pred - V_prev
        dlnV_p = np.log(V_pred / V_prev)
        if mode == "M1_Sorkin":
            S_pred = S_walk + alpha_tilde * eps * np.sqrt(dV_p)
            lam_pred = S_pred / V_pred
        else:
            rho_p = np.exp(-dlnV_p / tau_c)
            # 1-rho**2 rounds to zero when memory greatly exceeds the step.
            xi_pred = rho_p * xi + np.sqrt(-np.expm1(-2.0*dlnV_p/tau_c)) * eps
            lam_pred = alpha_tilde * xi_pred / np.sqrt(V_pred)
        # No continuation via a fictitious very small H. Count unresolved steps separately.
        h1_sq = F_grid[:, k] + bare_term + lam_pred
        invalid = alive & (~np.isfinite(h1_sq) | (h1_sq <= 0))
        first_invalid[invalid] = k
        predictor_failed += int(invalid.sum())
        alive &= ~invalid
        H1 = np.sqrt(np.where(alive, h1_sq, 1.0))

        H_dimless[:, k] = H1
        eta, I0, I1, I2, I3, V_prev = e_p, j0, j1, j2, j3, V_pred
        lam_term = lam_pred
        if mode == "M1_Sorkin":
            S_walk = S_pred
        else:
            xi = xi_pred

    H_phys = 100.0 * H_dimless  # km/s/Mpc
    omega_de_final = (bare_term + lam_term) / (H_dimless[:, -1] ** 2)
    if diagnostics is not None:
        diagnostics.update(initial_failed=initial_failed, predictor_failed=predictor_failed,
                           corrector_failed=corrector_failed, completed=int(alive.sum()))
    # Internal placeholders keep vectorized arithmetic defined after failure.
    # Never expose them as a positive history to the distance evaluator.
    for stop in np.unique(first_invalid[~alive]):
        H_phys[first_invalid == stop, stop:] = np.nan
    omega_de_final[~alive] = np.nan
    V_prev[~alive] = np.nan
    if return_volume:
        return H_phys, alive, omega_de_final, log_w, V_prev
    return H_phys, alive, omega_de_final, log_w


# ---------------------------------------------------------------------------
# 2. Pure 55-digit outward-rounded mpmath.iv certification of auxiliary minimax bounds
# ---------------------------------------------------------------------------
def _c_a_lower_iv(a_iv: mp.iv.mpf, n_pairs: int = 25) -> mp.iv.mpf:
    """
    Rigorous outward-rounded mpmath.iv lower bound on c_a = int_0^a exp(-z^2/2) dz
    via odd-truncated alternating Taylor series sum_{k=0}^{2*n_pairs-1} (-1)^k a^{2k+1}/(2^k k! (2k+1)).
    Valid for any a in (0, 2] since |term_{k+1}| < |term_k| for all k >= 2.
    """
    total = mp.iv.mpf(0)
    term = a_iv
    for k in range(2 * n_pairs):
        if k > 0:
            term = -term * (a_iv ** 2) / (2 * k)
        total = total + term / (2 * k + 1)
    return total


def _outward_json(value, upper=True):
    """Enclose both the binary float and its serialized decimal."""
    interval = mp.iv.mpf(value)
    endpoint = interval.b if upper else interval.a
    direction = math.inf if upper else -math.inf
    candidate = float(endpoint)
    for _ in range(8):
        candidate = math.nextafter(candidate, direction)
        if not math.isfinite(candidate):
            break
        decimal = mp.iv.mpf(json.dumps(candidate, allow_nan=False))
        binary = mp.iv.mpf(candidate)
        if upper and decimal.a >= endpoint and binary.a >= endpoint:
            return candidate
        if not upper and decimal.b <= endpoint and binary.b <= endpoint:
            return candidate
    raise ArithmeticError("Cannot enclose JSON endpoint")


def _preserve_precision(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(*args, **kwargs):
        old = mp.mp.dps, mp.iv.dps
        try:
            return fn(*args, **kwargs)
        finally:
            mp.mp.dps, mp.iv.dps = old
    return wrapped


@_preserve_precision
def _certify_minimax_scenario_iv(
    f_early_str: str,
    f_minus_str: str,
    omega_req_str: str,
    z_early_hi: int,
    tau_c_list: list[int],
    include_exact_quad_comparison: bool = False,
) -> dict:
    """
    Interval-based 55-digit mpmath.iv certification of the auxiliary bounds using
    ZERO numerical quadrature (elementary closed-form Mills-ratio & alternating-series bounds).
    """
    mp.iv.dps = 55
    mp.mp.dps = 55

    B_r_iv = mp.iv.sqrt(mp.iv.pi / 210)
    B_m_iv = mp.iv.sqrt(16 * mp.iv.pi / 1485)
    f_iv = mp.iv.mpf(f_early_str)
    fm_iv = mp.iv.mpf(f_minus_str)
    oreq_iv = mp.iv.mpf(omega_req_str)
    a2_a1_iv = mp.iv.mpf(z_early_hi + 1) / mp.iv.mpf(1001)
    a0_a1_iv = mp.iv.mpf(z_early_hi + 1)
    T_iv = 6 * mp.iv.log(a2_a1_iv) + 2 * mp.iv.log((1 - f_iv) / (1 + f_iv))
    L_iv = 8 * mp.iv.log(a0_a1_iv) + 2 * mp.iv.log((1 + fm_iv) / (1 - f_iv))

    c1_iv = _c_a_lower_iv(mp.iv.mpf(1))
    c2_iv = _c_a_lower_iv(mp.iv.mpf(2))
    e_half_iv = mp.iv.exp(mp.iv.mpf("0.5"))
    e_two_iv = mp.iv.exp(mp.iv.mpf("2.0"))
    sqrt_2pi_iv = mp.iv.sqrt(2 * mp.iv.pi)

    def P_early_iv_ub(alpha_iv: mp.iv.mpf, tc_iv: mp.iv.mpf) -> mp.iv.mpf:
        B_iv = f_iv * B_m_iv * (1 + f_iv) / ((1 - f_iv) * alpha_iv)
        rate_iv = (mp.iv.pi ** 2) / (4 * B_iv ** 2) - mp.iv.mpf("0.5")
        if not (rate_iv.a > 0):
            return mp.iv.mpf(1)
        return mp.iv.exp(-(T_iv / tc_iv) * rate_iv)

    def P_late_iv_ub(alpha_iv: mp.iv.mpf, tc_iv: mp.iv.mpf) -> mp.iv.mpf:
        u_iv = oreq_iv * B_r_iv / alpha_iv
        if not (u_iv.a > 1):
            return mp.iv.mpf(1)
        # Mills-ratio upper bound: P(xi_0 >= u) <= exp(-u^2/2) / (sqrt(2*pi)*u)
        tail_ub = mp.iv.exp(-(u_iv ** 2) / 2) / (sqrt_2pi_iv * u_iv)
        # Elementary zero-quadrature upper bound: E[psi_+(xi_0) 1_{0<xi_0<u}] <= (e^{1/2}-1)/2 + (1/2) ln(u)
        ep_ub = (e_half_iv - 1) / 2 + mp.iv.log(u_iv) / 2
        # Elementary zero-quadrature lower bound on psi_+(u):
        # For u > 2: c_2 * (e^{u^2/2} - e^2) / u; for 1 < u <= 2: c_1 * (e^{u^2/2} - e^{1/2}) / u
        if u_iv.a > mp.iv.mpf("2.05"):
            pp_lb = c2_iv * (mp.iv.exp((u_iv ** 2) / 2) - e_two_iv) / u_iv
        else:
            pp_lb = c1_iv * (mp.iv.exp((u_iv ** 2) / 2) - e_half_iv) / u_iv
        # Phi(u) <= 1 strictly
        val = tail_ub + (ep_ub + L_iv / tc_iv) / pp_lb
        return val if float(val.b) < 1.0 else mp.iv.mpf(1)

    # Optional 55-digit mp.quad comparison (purely diagnostic to verify tightness)
    B_r_mp = mp.sqrt(mp.pi / 210)
    B_m_mp = mp.sqrt(16 * mp.pi / 1485)
    f_mp = mp.mpf(f_early_str)
    fm_mp = mp.mpf(f_minus_str)
    oreq_mp = mp.mpf(omega_req_str)
    T_mp = 6 * mp.log(mp.mpf(z_early_hi + 1) / mp.mpf(1001)) + 2 * mp.log((1 - f_mp) / (1 + f_mp))
    L_mp = 8 * mp.log(mp.mpf(z_early_hi + 1)) + 2 * mp.log((1 + fm_mp) / (1 - f_mp))

    def _psi_plus_quad(u):
        return mp.quad(lambda y: mp.exp(y * y / 2) * mp.sqrt(mp.pi / 2) * mp.erf(y / mp.sqrt(2)), [0, u])

    def _E_psi_plus_quad(u):
        s2 = mp.sqrt(2)
        eu = mp.erf(u / s2)
        return mp.sqrt(mp.pi / 8) * mp.quad(
            lambda y: mp.exp(y * y / 2) * mp.erf(y / s2) * (eu - mp.erf(y / s2)), [0, u]
        )

    rows = []
    for tc_val in tau_c_list:
        tc_iv = mp.iv.mpf(tc_val)
        # Bisect on float/mpf to locate near-optimal crossover alpha_*, then certify
        # at the EXACT rational point alpha_* in outward-rounded mp.iv!
        # The early strip shrinks and the late threshold decreases with amplitude.
        # Any fixed witness works by nesting of threshold events.

        lo, hi = mp.mpf("0.0020"), mp.mpf("0.05")
        for _ in range(70):
            mid = (lo + hi) / 2
            mid_iv = mp.iv.mpf(mid)
            pe_b = float(P_early_iv_ub(mid_iv, tc_iv).b)
            pl_b = float(P_late_iv_ub(mid_iv, tc_iv).b)
            if pe_b > pl_b:
                lo = mid
            else:
                hi = mid
        witness = mp.nstr((lo + hi) / 2, 32)
        a_star = mp.mpf(witness)
        a_star_iv = mp.iv.mpf(witness)

        pe_iv = P_early_iv_ub(a_star_iv, tc_iv)
        pl_iv = P_late_iv_ub(a_star_iv, tc_iv)
        # Rigorous certified upper endpoint (.b) of max(pe_iv, pl_iv)
        p_iv_ub = max(mp.mpf(pe_iv.b), mp.mpf(pl_iv.b))
        u_star_iv = oreq_iv * B_r_iv / a_star_iv

        rec = {
            "tau_c": tc_val,
            "alpha_star": float(a_star),
            "alpha_decimal_witness": witness,
            "u_star": float(u_star_iv.mid),
            "P_minimax_iv_certified_upper": _outward_json(p_iv_ub),
            "log10_P_minimax_iv_certified_upper": _outward_json(mp.iv.log(mp.iv.mpf(p_iv_ub))/mp.iv.log(10)),

            "iv_interval_width_max": float(max(pe_iv.delta, pl_iv.delta)),
        }
        if include_exact_quad_comparison:
            u_q = oreq_mp * B_r_mp / a_star
            tail_q = mp.erfc(u_q / mp.sqrt(2)) / 2
            pl_q = tail_q + (_E_psi_plus_quad(u_q) + (1 - tail_q) * L_mp / mp.mpf(tc_val)) / _psi_plus_quad(u_q)
            B_q = f_mp * B_m_mp * (1 + f_mp) / ((1 - f_mp) * a_star)
            pe_q = mp.exp(-(T_mp / mp.mpf(tc_val)) * (mp.pi ** 2 / (4 * B_q ** 2) - mp.mpf("0.5")))
            p_q = max(pe_q, pl_q)
            assert p_iv_ub >= p_q, f"IV bound violated exact quad: {p_iv_ub} < {p_q}"
            rec["P_at_witness_quad_diagnostic"] = float(p_q)
            rec["ratio_iv_over_quad"] = round(float(p_iv_ub / p_q), 4)
        rows.append(rec)

    return {
        "parameters": {
            "f_early": float(f_early_str),
            "f_minus_late": float(f_minus_str),
            "Omega_req_late": float(omega_req_str),
            "z_early_range": [1000.0, float(z_early_hi)],
            "z_total_range": [0.0, float(z_early_hi)],
            "T_deterministic_iv_lower": _outward_json(T_iv, False),
            "L_tot_deterministic_iv_upper": _outward_json(L_iv),

        },
        "minimax_table_by_tau_c": rows,
    }


@_preserve_precision
def compute_auxiliary_bounds() -> dict:
    """
    Certify fixed-parameter minimax bounds and sensitivity matrix in pure 55-digit
    outward-rounded mpmath.iv interval arithmetic (zero quadrature) + 40,000-path MC check
    of the auxiliary one-sided crossing statistic (not the main event).
    """
    baseline = _certify_minimax_scenario_iv(
        "0.045", "0.50", "0.50", 10**9, [1, 2, 4, 8, 16, 32, 64],
        include_exact_quad_comparison=True,
    )

    sensitivity_specs = [
        ("baseline_Oreq050_fm050_z1e9", "0.045", "0.50", "0.50", 10**9),
        ("relaxed_Oreq040_fm050_z1e9", "0.045", "0.50", "0.40", 10**9),
        ("extreme_fm099_Oreq050_z1e9", "0.045", "0.99", "0.50", 10**9),
        ("shorter_early_z1e6_Oreq050", "0.045", "0.50", "0.50", 10**6),
        ("all_relaxed_Oreq040_fm099_z1e6", "0.045", "0.99", "0.40", 10**6),
    ]
    sensitivity_matrix = {}
    for name, fe, fm, oreq, zhi in sensitivity_specs:
        sensitivity_matrix[name] = _certify_minimax_scenario_iv(
            fe, fm, oreq, zhi, [1, 4, 16], include_exact_quad_comparison=False
        )

    # Finite-grid regression for stationary one-sided crossings.
    mp.mp.dps = 55
    mp.iv.dps = 55
    rng = np.random.default_rng(45001)
    c2_iv = _c_a_lower_iv(mp.iv.mpf(2))
    e_half_iv = mp.iv.exp(mp.iv.mpf("0.5"))
    e_two_iv = mp.iv.exp(mp.iv.mpf("2.0"))
    sqrt_2pi_iv = mp.iv.sqrt(2 * mp.iv.pi)
    mc_checks = []
    for u_val, L_val, tc_val in [(2.5, 4.0, 1.0), (3.0, 10.0, 2.0), (3.5, 20.0, 4.0)]:
        u_iv = mp.iv.mpf(str(u_val))
        L_iv = mp.iv.mpf(str(L_val))
        tc_iv = mp.iv.mpf(str(tc_val))
        tail_iv = mp.iv.exp(-(u_iv ** 2) / 2) / (sqrt_2pi_iv * u_iv)
        ep_iv = (e_half_iv - 1) / 2 + mp.iv.log(u_iv) / 2
        pp_iv = c2_iv * (mp.iv.exp((u_iv ** 2) / 2) - e_two_iv) / u_iv
        stationary = tail_iv + (ep_iv + L_iv / tc_iv) / pp_iv
        ub_iv = float(stationary.b)

        n_paths, n_steps = 40000, 400
        dt = L_val / n_steps
        rho = math.exp(-dt / tc_val)
        sig = math.sqrt(1.0 - rho * rho)
        x = rng.standard_normal(n_paths)
        hit = x >= u_val
        for _ in range(n_steps):
            x = rho * x + sig * rng.standard_normal(n_paths)
            hit |= x >= u_val
        p_emp = float(np.mean(hit))
        assert p_emp <= ub_iv + 1e-4, f"One-sided simulation outside the seeded regression margin: emp={p_emp} > ub_iv={ub_iv}"
        mc_checks.append(
            {
                "u": u_val,
                "L": L_val,
                "tau_c": tc_val,
                "empirical_sup_prob": round(p_emp, 6),
                "one_sided_iv_upper_bound": _outward_json(stationary),
                "ratio_ub_over_emp": round(ub_iv / max(p_emp, 1e-12), 3),
            }
        )

    baseline["scope"] = ("Fixed candidates with Omega >= -f_minus_late until first positive hit. "
                         "One-sided diagnostics do not certify the unrestricted late event J.")
    baseline["sensitivity_bounds"] = sensitivity_matrix
    baseline["one_sided_grid_diagnostic"] = mc_checks
    return baseline


# ---------------------------------------------------------------------------
# 3. Verification of Theorem 3.3 (frozen c < 0) & Theorem 7.1 (sound horizon)
# ---------------------------------------------------------------------------
def check_frozen_branch(nodes=800, *, raw=False) -> dict:
    """Finite-grid diagnostics for Theorems 3.3 and 7.1. The ratios refer to grid nodes."""
    if not isinstance(nodes,int) or nodes<2:
        raise ValueError("Expected at least two grid nodes")
    display = (lambda value, digits: value) if raw else round
    B_r = math.sqrt(math.pi / 210.0)
    B_m = math.sqrt(16.0 * math.pi / 1485.0)
    u_grid = np.linspace(-math.log(10001.0), 0.0, nodes)
    a_grid = np.exp(u_grid)
    du = np.diff(u_grid)
    om = np.array([0.1430], dtype=np.float64)
    ob = np.array([OMEGA_B_PLANCK], dtype=np.float64)
    F_grid = OMEGA_RAD_H2 / (a_grid ** 4) + om[0] / (a_grid ** 3)

    # Baseline F-only (c=0) reference V_F and r_{s,F}
    H_F_dimless = np.sqrt(F_grid)[None, :]
    obs_F = compute_screen_observables(u_grid, 100.0 * H_F_dimless, om, ob)
    rs_star_F = float(obs_F["rs_star"][0])
    rs_drag_F = float(obs_F["rs_drag"][0])

    # Compute V_F(a) on u_grid
    eta_F, I0_F, I1_F, I2_F, I3_F, V_F0 = _init_pregrid_volume_gl16(a_grid[0], om)
    eta_F, I0_F, I1_F, I2_F, I3_F = float(eta_F[0]), float(I0_F[0]), float(I1_F[0]), float(I2_F[0]), float(I3_F[0])
    V_F_arr = np.zeros(len(u_grid), dtype=np.float64)
    V_F_arr[0] = float(V_F0[0])
    for k in range(1, len(u_grid)):
        du_k = du[k - 1]
        a_p, a_c = a_grid[k - 1], a_grid[k]
        H_p, H_c = math.sqrt(F_grid[k - 1]), math.sqrt(F_grid[k])
        deta = 0.5 * du_k * (1.0 / (a_p * H_p) + 1.0 / (a_c * H_c))
        eta_n = eta_F + deta
        wp = 0.5 * du_k * (a_p ** 3) / H_p
        wc = 0.5 * du_k * (a_c ** 3) / H_c
        I0_F += wp + wc
        I1_F += wp * eta_F + wc * eta_n
        I2_F += wp * (eta_F ** 2) + wc * (eta_n ** 2)
        I3_F += wp * (eta_F ** 3) + wc * (eta_n ** 3)
        eta_F = eta_n
        V_F_arr[k] = (4.0 * math.pi / 3.0) * (
            eta_F ** 3 * I0_F - 3.0 * eta_F ** 2 * I1_F + 3.0 * eta_F * I2_F - I3_F
        )

    frozen_rows = []
    for c_val in [-0.02, -0.05, -0.10, -0.25]:
        # Scaled reference prehistory, followed by a fresh constraint at the first node: H^2(a) = F(a) / (1 + |c|/B_r)
        # Then propagate coupled H^2(a) = F(a) + c / sqrt(V(a)) via 2nd-order trapezoidal solver
        scale_r = 1.0 / (1.0 + abs(c_val) / B_r)
        eta, I0, I1, I2, I3, V0 = _init_pregrid_volume_gl16(a_grid[0], om)
        # Scale pre-grid for H = sqrt(scale_r) * H_F: eta -> eta/sqrt(scale_r), I_k -> I_k / scale_r^{(k+1)/2}, V -> V / scale_r^2
        sr = math.sqrt(scale_r)
        eta = float(eta[0]) / sr
        I0 = float(I0[0]) / sr
        I1 = float(I1[0]) / (sr ** 2)
        I2 = float(I2[0]) / (sr ** 3)
        I3 = float(I3[0]) / (sr ** 4)
        V_arr = np.zeros(len(u_grid), dtype=np.float64)
        V_arr[0] = float(V0[0]) / (scale_r ** 2)
        H_arr = np.zeros(len(u_grid), dtype=np.float64)
        H_arr[0] = math.sqrt(F_grid[0] + c_val / math.sqrt(V_arr[0]))

        for k in range(1, len(u_grid)):
            du_k = du[k - 1]
            a_p, a_c = a_grid[k - 1], a_grid[k]
            H_p = H_arr[k - 1]
            H_c = H_p * math.sqrt(F_grid[k] / F_grid[k - 1])
            for _ in range(3):  # fixed-point trapezoidal corrector
                deta = 0.5 * du_k * (1.0 / (a_p * H_p) + 1.0 / (a_c * H_c))
                eta_n = eta + deta
                wp = 0.5 * du_k * (a_p ** 3) / H_p
                wc = 0.5 * du_k * (a_c ** 3) / H_c
                i0_n = I0 + wp + wc
                i1_n = I1 + wp * eta + wc * eta_n
                i2_n = I2 + wp * (eta ** 2) + wc * (eta_n ** 2)
                i3_n = I3 + wp * (eta ** 3) + wc * (eta_n ** 3)
                V_n = (4.0 * math.pi / 3.0) * (
                    eta_n ** 3 * i0_n - 3.0 * eta_n ** 2 * i1_n + 3.0 * eta_n * i2_n - i3_n
                )
                H2_c = F_grid[k] + c_val / math.sqrt(V_n)
                assert H2_c > 0.0, f"Theorem 3.3 positivity failed for c={c_val}"
                H_c = math.sqrt(H2_c)
            eta, I0, I1, I2, I3 = eta_n, i0_n, i1_n, i2_n, i3_n
            V_arr[k] = V_n
            H_arr[k] = H_c

        omega_lam_final = (c_val / math.sqrt(V_arr[-1])) / (H_arr[-1] ** 2)
        omega_lam_mat_exact = c_val / B_m
        assert bool(np.all(H_arr ** 2 < F_grid)), "Theorem 3.3: H^2 < F failed"
        assert bool(np.all(V_arr > V_F_arr)), "Theorem 3.3: V > V_F failed"

        # Discrete sound-horizon check using the prehistory and all contributing grid nodes
        obs_c = compute_screen_observables(u_grid, 100.0 * H_arr[None, :], om, ob, pregrid_scale=scale_r)
        rs_drag_c = float(obs_c["rs_drag"][0])
        u_drag = -math.log(1.0 + float(eisenstein_hu_z_drag(ob, om)[0]))
        stop = int(np.searchsorted(u_grid, u_drag)) + 1
        ratio_H2 = np.r_[scale_r, (H_arr[:stop] ** 2) / F_grid[:stop]]

        f_minus_emp = max(0.0, 1.0 - float(np.min(ratio_H2)))
        f_plus_emp = max(0.0, float(np.max(ratio_H2)) - 1.0)
        rs_lb = rs_drag_F / math.sqrt(1.0 + f_plus_emp)
        rs_ub = rs_drag_F / math.sqrt(1.0 - f_minus_emp)
        assert rs_lb <= rs_drag_c <= rs_ub, (
            f"Grid bracket failed: {rs_lb} <= {rs_drag_c} <= {rs_ub}"
        )
        frozen_rows.append(
            {
                "c": c_val,
                "all_H2_lt_F": True,
                "all_V_gt_VF": True,
                "Omega_Lambda_final": display(float(omega_lam_final), 5),
                "Omega_Lambda_matter_fixed_point_exact": display(float(omega_lam_mat_exact), 5),
                "rs_drag_Mpc": display(rs_drag_c, 4),
                "rs_drag_F_Mpc": display(rs_drag_F, 4),
                "grid_drag_lower_Mpc": display(rs_lb, 4),
                "grid_drag_upper_Mpc": display(rs_ub, 4),
                "grid_bracket_satisfied": True,
            }
        )

    return {
        "rs_star_F_only_Mpc": round(rs_star_F, 4),
        "rs_drag_F_only_Mpc": round(rs_drag_F, 4),
        "frozen_negative_branch_checks": frozen_rows,
    }


def benchmark_volume_against_quad() -> dict:
    """
    Compare with direct quadrature for the very same piecewise history.
    The constant term switches on only at the start of the numerical grid.
    """
    om_val, h_val = 0.1430, 0.674
    ol_h2 = h_val ** 2 - om_val - OMEGA_RAD_H2
    a0 = 1.0 / 10001.0
    rad = OMEGA_RAD_H2
    factor = 4.0 * math.pi / 3.0

    def q(b):
        return 1.0 / math.sqrt(rad + om_val*b + ol_h2*b**4)

    def remaining(b):
        # Integrate the separation directly, without subtracting two ages.
        return integrate.quad(q, b, 1.0, epsabs=0.0, epsrel=1e-12)[0]

    def past(offset):
        # b = a0*x. Rationalize eta(a0)-eta(b) even for b close to a0.
        def integrand(x):
            b = a0*x
            root = math.sqrt(rad + om_val*b)
            delta = 2*a0*(1-x) / (math.sqrt(rad + om_val*a0) + root)
            return x**4 * (offset + delta)**3 / root
        return a0**5 * integrate.quad(integrand, 0., 1., epsabs=0., epsrel=1e-12)[0]

    V0_q = factor * past(0.0)
    V1_q = factor * (past(remaining(a0)) + integrate.quad(
        lambda b: b**4*q(b)*remaining(b)**3, a0, 1.,
        epsabs=0., epsrel=1e-12)[0])
    V0_gl = float(_init_pregrid_volume_gl16(a0, np.array([om_val]))[-1][0])
    out = {"V1_quad_reference": V1_q, "V0_quad_reference": V0_q,
           "V0_gl16": V0_gl, "rel_err_V0_vs_quad": abs(V0_gl - V0_q)/V0_q,
           "grid_errors": {}}
    rng = np.random.default_rng(46000)
    om_arr = np.array([om_val], dtype=np.float64)
    ob_arr = np.array([OMEGA_B_PLANCK], dtype=np.float64)
    bare_ol = ol_h2 / (h_val ** 2)

    for K in [400, 800, 1600]:
        u_grid = np.linspace(-math.log(10001.0), 0.0, K)
        _, _, _, _, V_fin = simulate_coupled_batch(
            u_grid, om_arr, ob_arr, 0.0, 4.0, "M2_OU", rng,
            bare_omega_lambda=bare_ol, return_volume=True,
        )
        rel_err = abs(float(V_fin[0]) - V1_q) / V1_q
        out["grid_errors"][str(K)] = {
            "V1_numeric": float(V_fin[0]),
            "rel_err_V1_vs_quad": float(f"{rel_err:.3e}"),
        }
    return out


def optimize_flat_lcdm_reference(u_grid: np.ndarray) -> dict:
    """Optimize flat LCDM over (h, omega_m, omega_b) on the compressed score."""
    a_grid = np.exp(u_grid)

    def _eval_vec(x, mode="total"):
        h_v, om_v, ob_v = float(x[0]), float(x[1]), float(x[2])
        if not (0.55 < h_v < 0.85 and 0.10 < om_v < 0.20 and 0.019 < ob_v < 0.026):
            return 1e9
        ol_h2 = h_v ** 2 - om_v - OMEGA_RAD_H2
        if ol_h2 <= 0.0:
            return 1e9
        H_p = 100.0 * np.sqrt(
            OMEGA_RAD_H2 / (a_grid[None, :] ** 4)
            + om_v / (a_grid[None, :] ** 3)
            + ol_h2
        )
        obs = compute_screen_observables(
            u_grid, H_p, np.array([om_v]), np.array([ob_v])
        )
        return float(obs["chi2_total"][0] if mode == "total" else obs["chi2_cmb_bao"][0])

    res_tot = optimize.minimize(
        _eval_vec, [0.680, 0.141, 0.0224], args=("total",),
        method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 600},
    )
    res_cb = optimize.minimize(_eval_vec, res_tot.x, args=("cmb_bao",), method="Nelder-Mead",
                               options={"xatol":1e-8, "fatol":1e-8, "maxiter":600})
    if not res_cb.success or not res_tot.success:
        raise RuntimeError("LCDM optimization failed")
    h_opt, om_opt, ob_opt = [float(v) for v in res_tot.x]
    ol_opt = h_opt ** 2 - om_opt - OMEGA_RAD_H2
    H_opt = 100.0 * np.sqrt(
        OMEGA_RAD_H2 / (a_grid[None, :] ** 4) + om_opt / (a_grid[None, :] ** 3) + ol_opt
    )
    obs_opt = compute_screen_observables(
        u_grid, H_opt, np.array([om_opt]), np.array([ob_opt])
    )
    return {
        "h_bestfit": round(h_opt, 5),
        "omega_m_bestfit": round(om_opt, 5),
        "omega_b_bestfit": round(ob_opt, 6),
        "Omega_m_bestfit": round(om_opt / (h_opt ** 2), 5),
        "rs_star_Mpc": round(float(obs_opt["rs_star"][0]), 4),
        "rs_drag_Mpc": round(float(obs_opt["rs_drag"][0]), 4),
        "chi2_cmb": round(float(obs_opt["chi2_cmb"][0]), 4),
        "chi2_bao": round(float(obs_opt["chi2_bao"][0]), 4),
        "chi2_sn": round(float(obs_opt["chi2_sn"][0]), 4),
        "chi2_cmb_bao": round(float(obs_opt["chi2_cmb_bao"][0]), 4),
        "cmb_bao_separate_min": float(res_cb.fun),
        "cmb_bao_point": list(map(float, res_cb.x)),
        "chi2_total": float(res_tot.fun),
    }


def _completed_observables(grid, rates, mask, matter, baryons, label):
    """The published screen requires finite minima for every reported cell."""
    if not mask.any():
        raise ValueError(f"{label}: no completed paths, score minimum undefined")
    obs = compute_screen_observables(grid, rates[mask], matter[mask], baryons[mask])
    for name in ("chi2_cmb_bao", "chi2_total", "H0_eff", "rs_drag"):
        if not np.isfinite(obs[name]).all():
            raise FloatingPointError(f"{label}: non-finite {name} on completed paths")
    return obs


def main(predictable=True) -> None:
    t0 = time.time()
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Certifying auxiliary minimax bounds in 55-digit outward-rounded mpmath.iv (zero quadrature)...")
    minimax = compute_auxiliary_bounds()
    for r in minimax["minimax_table_by_tau_c"]:
        print(
            f"      tau_c={r['tau_c']:2d}: alpha_*={r['alpha_star']:.6f}, "
            f"log10(P_iv_ub)={r['log10_P_minimax_iv_certified_upper']:.3f} "
            f"(iv/quad={r['ratio_iv_over_quad']:.3f})"
        )

    print("[2/6] Verifying Theorem 3.3 (frozen c<0), Theorem 7.1 (r_s bracket), and quad volume accuracy...")
    frozen_diagnostics = check_frozen_branch()
    vol_bench = benchmark_volume_against_quad()
    for K_s, vrec in vol_bench["grid_errors"].items():
        print(f"      Volume quad benchmark K={K_s:>4s}: rel_err(V(1))={vrec['rel_err_V1_vs_quad']:.3e}")

    print("[3/6] Computing Planck-fiducial & optimized flat LCDM references (K=400, 800, 1600)...")
    res_check = {}
    for K in [400, 800, 1600]:
        u_grid = np.linspace(-math.log(10001.0), 0.0, K)
        a_grid = np.exp(u_grid)
        om = np.array([0.1430], dtype=np.float64)
        ob = np.array([OMEGA_B_PLANCK], dtype=np.float64)
        h_ref = 0.674
        H_lcdm = 100.0 * np.sqrt(
            OMEGA_RAD_H2 / (a_grid[None, :] ** 4)
            + om[:, None] / (a_grid[None, :] ** 3)
            + (h_ref ** 2 - om[:, None] - OMEGA_RAD_H2)
        )
        obs = compute_screen_observables(u_grid, H_lcdm, om, ob)
        res_check[str(K)] = {
            "rs_star_Mpc": round(float(obs["rs_star"][0]), 4),
            "rs_drag_Mpc": round(float(obs["rs_drag"][0]), 4),
            "R_th": round(float(obs["R_th"][0]), 5),
            "lA_th": round(float(obs["lA_th"][0]), 4),
            "chi2_cmb": round(float(obs["chi2_cmb"][0]), 4),
            "chi2_bao": round(float(obs["chi2_bao"][0]), 4),
            "chi2_sn": round(float(obs["chi2_sn"][0]), 4),
            "chi2_cmb_bao": round(float(obs["chi2_cmb_bao"][0]), 4),
            "chi2_total": round(float(obs["chi2_total"][0]), 4),
        }

    u400 = np.linspace(-math.log(10001.0), 0.0, 400)
    u800 = np.linspace(-math.log(10001.0), 0.0, 800)
    lcdm_opt = optimize_flat_lcdm_reference(u400)
    print(
        f"      Optimized flat LCDM: h={lcdm_opt['h_bestfit']:.4f}, om={lcdm_opt['omega_m_bestfit']:.4f}, "
        f"chi2_cmb={lcdm_opt['chi2_cmb']:.3f}, chi2_bao={lcdm_opt['chi2_bao']:.3f}, "
        f"chi2_sn={lcdm_opt['chi2_sn']:.3f}, chi2_tot={lcdm_opt['chi2_total']:.3f}"
    )

    # Two distinct reference optimizations. 9.21 is a diagnostic offset.
    lcdm_cmb_bao_ref = lcdm_opt["cmb_bao_separate_min"]

    lcdm_total_ref = lcdm_opt["chi2_total"]
    cut_cmb_bao = lcdm_cmb_bao_ref + 9.21
    cut_total = lcdm_total_ref + 9.21

    # Independent ensembles at K=400 and 800. No pathwise convergence inference.
    rng_res = np.random.default_rng(45002)
    H_s400, al400, _, _ = simulate_coupled_batch(
        u400, np.full(2000, 0.1430), np.full(2000, OMEGA_B_PLANCK), 0.06, 4.0, "M2_OU", rng_res, conditional_endpoint=not predictable
    )
    H_s800, al800, _, _ = simulate_coupled_batch(
        u800, np.full(2000, 0.1430), np.full(2000, OMEGA_B_PLANCK), 0.06, 4.0, "M2_OU", rng_res, conditional_endpoint=not predictable
    )
    obs400 = compute_screen_observables(
        u400, H_s400[al400], np.full(int(al400.sum()), 0.1430), np.full(int(al400.sum()), OMEGA_B_PLANCK)
    )
    obs800 = compute_screen_observables(
        u800, H_s800[al800], np.full(int(al800.sum()), 0.1430), np.full(int(al800.sum()), OMEGA_B_PLANCK)
    )
    ou_res_stability = {
        "K400_surv_frac": round(float(np.mean(al400)), 4),
        "K800_surv_frac": round(float(np.mean(al800)), 4),
        "K400_median_chi2_sn": round(float(np.median(obs400["chi2_sn"])), 3),
        "K800_median_chi2_sn": round(float(np.median(obs800["chi2_sn"])), 3),
        "K400_median_rs_drag": round(float(np.median(obs400["rs_drag"])), 3),
        "K800_median_rs_drag": round(float(np.median(obs800["rs_drag"])), 3),
    }

    print("[4/6] Running finite-grid distance screen (trapezoid volume; 240,000 paths)...")
    rng = np.random.default_rng(45003)
    M_cell = 20000
    baseline_phys = []
    for mode, tc in [("M1_Sorkin", 2.0), ("M2_OU", 1.0), ("M2_OU", 4.0)]:
        for alpha in [0.04, 0.06, 0.08, 0.10]:
            om = rng.uniform(0.138, 0.148, M_cell)
            ob = np.clip(rng.normal(OMEGA_B_PLANCK, 0.00015, M_cell), 0.0215, 0.0232)
            counts = {}
            H_p, al, ode_f, _ = simulate_coupled_batch(u400, om, ob, alpha, tc, mode, rng, diagnostics=counts, conditional_endpoint=not predictable)
            n_al = int(np.sum(al))
            obs = _completed_observables(u400, H_p, al, om, ob,
                                         f"baseline tau={tc} alpha={alpha}")
            c_cb = obs["chi2_cmb_bao"]
            c_tot = obs["chi2_total"]
            n_v_cb = int(np.sum(c_cb <= cut_cmb_bao))
            n_v_tot = int(np.sum(c_tot <= cut_total))
            best_cb = float(np.min(c_cb))
            best_tot = float(np.min(c_tot))
            top_idx = np.argsort(c_tot)[: min(50, n_al)]
            top50_H0 = float(np.mean(obs["H0_eff"][top_idx]))
            top50_rd = float(np.mean(obs["rs_drag"][top_idx]))
            rec = {
                "model": f"{mode}_tau{int(tc)}" if mode == "M2_OU" else "M1_Sorkin",
                "alpha_tilde": alpha,
                "M": M_cell,
                "survival_frac": round(n_al / M_cell, 4),
                "integration_counts": counts,
                "viable_cmb_bao": n_v_cb,
                "viable_total": n_v_tot,
                "best_chi2_cmb_bao": round(best_cb, 3),
                "best_chi2_total": round(best_tot, 3),
                "top50_H0_mean": round(top50_H0, 3),
                "top50_rs_drag_mean_Mpc": round(top50_rd, 3),
            }
            baseline_phys.append(rec)
            print(
                f"      {rec['model']:10s} a={alpha:.2f}: surv={100*rec['survival_frac']:5.1f}%, "
                f"viable={n_v_cb}/{n_v_tot}, best_cb={best_cb:7.2f}, best_tot={best_tot:7.2f}, "
                f"top50_H0={top50_H0:5.2f}, r_d={top50_rd:6.2f}"
            )

    print("[5/6] Running tilted rare-event importance sampling (ESS diagnostics; 60,000 paths)...")
    is_results = []
    for alpha, tilt_mu in [(0.04, 0.12), (0.06, 0.10), (0.08, 0.08)]:
        M_is = 20000
        om = rng.uniform(0.138, 0.148, M_is)
        ob = np.clip(rng.normal(OMEGA_B_PLANCK, 0.00015, M_is), 0.0215, 0.0232)
        counts = {}
        H_p, al, ode_f, log_w = simulate_coupled_batch(
            u400, om, ob, alpha, 4.0, "M2_OU", rng, tilt_mu=tilt_mu, diagnostics=counts, conditional_endpoint=not predictable)


        n_al = int(np.sum(al))
        obs = _completed_observables(u400, H_p, al, om, ob, f"tilt alpha={alpha}")
        lw_al = log_w[al]
        lw_shift = lw_al - np.max(lw_al)
        w_norm = np.exp(lw_shift)
        ess = float((np.sum(w_norm) ** 2) / np.sum(w_norm ** 2))
        n_v_cb = int(np.sum(obs["chi2_cmb_bao"] <= cut_cmb_bao))
        n_v_tot = int(np.sum(obs["chi2_total"] <= cut_total))
        p_is_tot = (
            float(np.sum(np.exp(lw_al[obs["chi2_total"] <= cut_total])) / M_is)
            if n_v_tot > 0
            else 0.0
        )
        frac_pos_de = float(np.mean(ode_f[al] >= 0.50))
        is_rec = {
            "alpha_tilde": alpha,
            "tau_c": 4.0,
            "tilt_mu": tilt_mu,
            "M": M_is,
            "survival_frac": round(n_al / M_is, 4),
            "integration_counts": counts,
            "frac_survivors_with_OmegaDE_ge_050": round(frac_pos_de, 4),
            "ess_survivors": round(ess, 2),
            "viable_cmb_bao": n_v_cb,
            "viable_total": n_v_tot,
            "is_prob_estimate_total": p_is_tot,
            "best_chi2_cmb_bao": round(float(np.min(obs["chi2_cmb_bao"])), 3),
            "best_chi2_total": round(float(np.min(obs["chi2_total"])), 3),
        }
        is_results.append(is_rec)
        print(
            f"      IS a={alpha:.2f} tilt={tilt_mu:.2f}: OmegaDE>=0.50 frac={100*frac_pos_de:5.1f}%, "
            f"ESS={ess:7.1f}, viable={n_v_cb}/{n_v_tot}, best_tot={is_rec['best_chi2_total']:.2f}"
        )

    print("[6/6] Running nonzero bare-Lambda_0 control under compressed screen (M=2,000)...")
    M_ctrl = 2000
    om_c = rng.uniform(0.138, 0.148, M_ctrl)
    ob_c = np.clip(rng.normal(OMEGA_B_PLANCK, 0.00015, M_ctrl), 0.0215, 0.0232)
    counts = {}
    H_c, al_c, _, _ = simulate_coupled_batch(
        u400, om_c, ob_c, 0.002, 4.0, "M2_OU", rng, bare_omega_lambda=0.685, diagnostics=counts, conditional_endpoint=not predictable)


    obs_c = _completed_observables(u400, H_c, al_c, om_c, ob_c, "control")
    ctrl_rec = {
        "bare_Omega_Lambda": 0.685,
        "alpha_tilde": 0.002,
        "tau_c": 4.0,
        "M": M_ctrl,
        "survival_frac": round(float(np.mean(al_c)), 4),
        "integration_counts": counts,
        "viable_cmb_bao": int(np.sum(obs_c["chi2_cmb_bao"] <= cut_cmb_bao)),
        "viable_total": int(np.sum(obs_c["chi2_total"] <= cut_total)),
        "best_chi2_cmb_bao": round(float(np.min(obs_c["chi2_cmb_bao"])), 4),
        "best_chi2_total": round(float(np.min(obs_c["chi2_total"])), 4),
        "mean_rs_drag_Mpc": round(float(np.mean(obs_c["rs_drag"])), 3),
    }
    print(
        f"      Control bare Lambda_0=0.685: viable_cb={ctrl_rec['viable_cmb_bao']}/{M_ctrl}, "
        f"viable_tot={ctrl_rec['viable_total']}/{M_ctrl}, best_tot={ctrl_rec['best_chi2_total']:.3f}"
    )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "metadata": {
            "version": "distance-screen-v2",
            "omega_gamma": OMEGA_GAMMA_H2,
            "integration": "GL16 prehistory and partial trapezoids in log(a)",
            "predictable_clock": True,
            "conditional_endpoint": not predictable,
            "scope": "Finite-grid diagnostic only. Counts exclude unresolved paths. No calibrated confidence level.",
            "elapsed_seconds": elapsed,
            "volume_integrator": "GL16 + predicted endpoint" if predictable else "GL16 + conditional-mean endpoint",
            "datasets": [
                "Planck 2018 compressed CMB (R, l_A, omega_b) 3x3 covariance (Zhai & Wang 2019 JCAP 07 005)",
                "DESI DR1 BAO 12-point dataset (arXiv:2404.03002) with trajectory-recomputed r_s(z_d)",
                "Pantheon + MCT compressed SN inverse E(z) 6-point correlated dataset (Riess et al. 2018 ApJ 853 126; derivative-free)",
            ],
            "lcdm_fiducial_K400_chi2_cmb_bao": res_check["400"]["chi2_cmb_bao"],
            "lcdm_fiducial_K400_chi2_total": res_check["400"]["chi2_total"],
            "lcdm_ref_K400_chi2_cmb_bao": lcdm_cmb_bao_ref,
            "lcdm_ref_K400_chi2_total": lcdm_total_ref,
            "cut_cmb_bao": cut_cmb_bao,
            "cut_total": cut_total,
        },
        "auxiliary_minimax_bounds": minimax,
        "frozen_branch_diagnostics": frozen_diagnostics,
        "volume_quad_accuracy_benchmark": vol_bench,
        "lcdm_optimized_bestfit_K400": lcdm_opt,
        "lcdm_resolution_convergence": res_check,
        "ou_derivative_free_resolution_stability": ou_res_stability,
        "baseline_physical_likelihood_sweep": baseline_phys,
        "tilted_rare_event_importance_sampling": is_results,
        "nonzero_bare_constant_physical_control": ctrl_rec,
    }
    out_path = out_dir / ("distances_scaled.json" if predictable else "distances_mean.json")
    out_path.write_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode('utf-8'))
    print(f"DONE in {elapsed}s -> {out_path.name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", choices=("scaled", "mean"), default="scaled", help="Predict the volume using the scaled rate or the conditional mean.")
    parser.add_argument("--corrector", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    main(not args.corrector and args.endpoint == "scaled")
