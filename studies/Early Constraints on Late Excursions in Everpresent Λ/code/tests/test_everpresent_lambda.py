"""Unit & statistical verification suite for Everpresent Lambda."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
from scipy import integrate

WORK_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parent
for p in (str(REPO_ROOT), str(WORK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exploratory.background_mcmc import (
    DESI_1D_DV,
    DESI_1D_SDV,
    DESI_1D_Z,
    DESI_2D_CORR,
    DESI_2D_DH,
    DESI_2D_DM,
    DESI_2D_SDH,
    DESI_2D_SDM,
    DESI_2D_Z,
    _run_everpresent_batch_numba,
    verify_alpha_zero_lcdm_limit,
)


def test_alpha_zero_exact_recovery_and_lcdm_benchmark() -> None:
    """Alpha -> 0 forward solver must recover EdS+rad to < 1e-11 and flat LCDM reference matches benchmark."""
    u_grid = np.linspace(-math.log(10001.0), 0.0, 400)
    res = verify_alpha_zero_lcdm_limit(u_grid)
    assert res["alpha0_rel_err_H0"] < 1e-11
    assert res["alpha0_rel_err_Om"] < 1e-11
    assert res["alpha0_rel_err_R_cmb"] < 1e-11
    # Flat LCDM benchmark: pure CMB+DESI chi2 ~ 16.58, full +q0 chi2 ~ 18.28
    assert 16.0 < res["lcdm_best_pure_chi2"] < 17.2
    assert 17.6 < res["lcdm_best_full_chi2"] < 19.0


def test_4moment_past_lightcone_volume_identity() -> None:
    """Exact 4-moment O(1) volume formula matches direct double integral and reference past-volume range."""
    u_grid = np.linspace(-math.log(10001.0), 0.0, 800)
    a = np.exp(u_grid)
    Or = 4.183e-5 / (0.68 ** 2)
    Om = 0.305
    Ol = 1.0 - Om - Or
    E = np.sqrt(Or / (a ** 4) + Om / (a ** 3) + Ol)
    eta = a[0] / math.sqrt(Or) + integrate.cumulative_trapezoid(1.0 / (a * E), u_grid, initial=0.0)
    w = (4.0 * math.pi / 3.0) * (a ** 3) / E
    M = [
        (4.0 * math.pi / 3.0) * (a[0] ** (5 + m)) / ((5 + m) * (math.sqrt(Or) ** (1 + m)))
        + integrate.cumulative_trapezoid(w * (eta ** m), u_grid, initial=0.0)
        for m in range(4)
    ]
    V_4mom = (eta[-1] ** 3) * M[0][-1] - 3.0 * (eta[-1] ** 2) * M[1][-1] + 3.0 * eta[-1] * M[2][-1] - M[3][-1]
    # Direct integration at a = 1: int (4 pi / 3) a'^3 (eta(1) - eta(a'))^3 / E(a') du'
    V_direct = float(integrate.trapezoid(w * ((eta[-1] - eta) ** 3), u_grid))
    assert abs(V_4mom - V_direct) / V_direct < 1e-4
    # Reference flat LCDM range: V_0 H_0^4 in [0.109, 0.138]
    assert 0.115 < V_4mom < 0.135


def test_stochastic_models_exact_variance_scaling() -> None:
    """In the weak-backreaction limit (alpha_tilde = 0.005), both Model 1 and Model 2 satisfy Std(OmL) ~ alpha / sqrt(V0)."""
    rng = np.random.default_rng(10401)
    u_grid = np.linspace(-math.log(10001.0), 0.0, 300)
    M = 2000
    a_small = 0.005
    # Pure EdS+rad background V_0 H_0^4: compute numerically for H0=68, Om=0.315
    a = np.exp(u_grid)
    Or = 4.183e-5 / (0.68 ** 2)
    Om = 0.315
    E_eds = np.sqrt(Or / (a ** 4) + Om / (a ** 3))
    eta_eds = a[0] / math.sqrt(Or) + integrate.cumulative_trapezoid(1.0 / (a * E_eds), u_grid, initial=0.0)
    V0_eds = float(integrate.trapezoid((4.0 * math.pi / 3.0) * (a ** 3) * ((eta_eds[-1] - eta_eds) ** 3) / E_eds, u_grid))
    expected_std_OmL = a_small / math.sqrt(V0_eds)

    desi_2d_u = -np.log(1.0 + DESI_2D_Z)
    desi_1d_u = -np.log(1.0 + DESI_1D_Z)
    H0_arr = np.full(M, 68.0)
    Om_arr = np.full(M, 0.315)
    for model_id in (1, 2):
        z_noise = rng.standard_normal((M, len(u_grid)))
        surv, _, _, _, H0e, Ome, Ole, _, _, _, _ = _run_everpresent_batch_numba(
            u_grid, model_id, 1.0, a_small, H0_arr, Om_arr, z_noise,
            desi_2d_u, DESI_2D_DM, DESI_2D_SDM, DESI_2D_DH, DESI_2D_SDH, DESI_2D_CORR,
            desi_1d_u, DESI_1D_Z, DESI_1D_DV, DESI_1D_SDV,
        )
        assert float(np.mean(surv)) > 0.99
        # Recover realized OmL_today = (H_today^2) - Om - Or
        H_today = H0e[surv == 1] / 68.0
        OmL_today = H_today ** 2 - Om - Or
        emp_std = float(np.std(OmL_today, ddof=1))
        assert abs(emp_std - expected_std_OmL) / expected_std_OmL < 0.15


def test_saved_dataset_and_figure_complete() -> None:
    """Saved JSON dataset (M >= 50,000 per run) and figures must exist and pass consistency checks."""
    data_path = WORK_DIR / "data" / "exploratory_background.json"
    fig_pdf = REPO_ROOT / "figures" / "bounds_and_survival.pdf"
    assert data_path.exists()
    assert fig_pdf.exists() and fig_pdf.stat().st_size > 10_000
    assert fig_pdf.read_bytes().startswith(b"%PDF-")

    d = json.loads(data_path.read_text(encoding="utf-8"))
    assert d["metadata"]["M_per_run"] >= 50000
    assert d["metadata"]["total_trajectories"] >= 1_000_000
    assert 6.9e-25 < d["coarse_graining_loophole1_link"]["alpha_suppression_factor"] < 7.2e-25
    runs = d["stochastic_runs"]
    assert len(runs) == 21
    for k, r in runs.items():
        assert 0.0 <= r["survival_frac"] <= 1.0
        if r["n_survived"]:
            assert 0.0 <= r["ede_violation_frac_given_surv"] <= 1.0
        else:
            assert r["ede_violation_frac_given_surv"] is None
        assert 0.0 <= r["viable_pure_99_frac"] <= r["survival_frac"] + 1e-12


def test_bbn_z1e9_and_aic_bic_present():
    d = json.loads((WORK_DIR / "data" / "exploratory_background.json").read_text(encoding="utf-8"))
    assert "bbn_ede_z1e9_check" in d
    assert d["bbn_ede_z1e9_check"]["z_range"] == [1e3, 1e9]
    assert abs(d["bbn_ede_z1e9_check"]["rad_dom_E2_sqrtV_numeric_z1e9"] - d["bbn_ede_z1e9_check"]["rad_dom_E2_sqrtV_analytic"]) < 1e-4
    assert "information_criteria_aic_bic" in d
    ic = d["information_criteria_aic_bic"]
    assert "CPL_w0wa" in ic and "LCDM" in ic
    assert ic["CPL_w0wa"]["chi2_pure"] <= ic["LCDM"]["chi2_pure"] + 0.05


def test_cpl_reduces_identically_to_lcdm_likelihood():
    """Verify nested model identity: CPL(w0=-1, wa=0) matches eval_lcdm_forward_reference component-by-component."""
    import math
    import numpy as np
    from exploratory import background_mcmc as background

    u_grid = np.linspace(-math.log(1.0 + 10000.0), 0.0, 2000)
    for H0, Om in [(67.4, 0.315), (69.5, 0.300)]:
        ref = background.eval_lcdm_forward_reference(H0, Om, u_grid)
        cpl = background.eval_cpl_forward_likelihood(H0, Om, -1.0, 0.0, u_grid)
        assert abs(ref["chi2_pure"] - cpl["chi2_pure"]) < 1e-9
        assert abs(ref["chi2_full"] - cpl["chi2_full"]) < 1e-9
        assert abs(ref["R_cmb"] - cpl["R_cmb"]) < 1e-12
        assert abs(ref["l_A"] - cpl["l_A"]) < 1e-10
        assert abs(ref["q0"] - cpl["q0"]) < 1e-12


def test_bbn_full_multi_redshift_stochastic_paths() -> None:
    """Verify 50,000-trajectory unified Delta(ln V) z in [1e3, 1e9] stochastic path check and grid refinement in JSON."""
    d = json.loads((WORK_DIR / "data" / "exploratory_background.json").read_text(encoding="utf-8"))
    bbn = d["bbn_ede_z1e9_check"]
    assert bbn["ou_clock"] == "delta_ln_V"
    assert bbn["n_full_path_trajectories"] == 50000
    assert bbn["n_path_grid_points"] >= 500
    assert 100.0 < bbn["delta_ln_V_span"] < 120.0
    for a in ("0.005", "0.01", "0.02", "0.05", "0.1"):
        row = bbn["alpha_scan"][a]
        for suffix in ("model1_wiener", "model2_ou_tau1_dlnV", "model2_ou_tau4"):
            p = row["pass_frac_full_path_z1e3_1e9_" + suffix]
            assert 0 <= p <= 1
            count_key = "pass_count_full_path_" + suffix
            if suffix == "model2_ou_tau4":
                count_key += "_dlnV"
            assert p == row[count_key] / bbn["n_full_path_trajectories"]
    assert bbn["alpha_scan"]["0.005"]["pass_count_full_path_model2_ou_tau4_dlnV"] == 0
    assert abs(bbn["alpha_scan"]["0.005"]["clopper_pearson_95_ub_if_zero_model2_tau4"] - (1.0 - 0.05 ** (1.0 / 50000.0))) < 1e-9
    gr = bbn["grid_refinement_alpha_0_005"]
    assert len(gr) == 3
    for rec in gr.values():
        assert rec["alpha_0_005_pass_frac_m2_tau4"] == 0.0


def test_ou_log_volume_empirical_covariance() -> None:
    """Verify shared ou_log_volume_step matches exact theoretical autocovariance exp(-Delta_ln_V / tau_c) across multiple lags."""
    from exploratory.background_mcmc import ou_log_volume_step
    rng = np.random.default_rng(10499)
    n_samples = 40000
    for tau_c in (1.0, 4.0):
        xi = rng.standard_normal(n_samples)
        xi0 = xi.copy()
        cum_dlnV = 0.0
        for step_dlnV in (0.5, 1.0, 2.5):
            xi = ou_log_volume_step(xi, step_dlnV, tau_c, rng.standard_normal(n_samples))
            cum_dlnV += step_dlnV
            emp_cov = float(np.mean(xi0 * xi))
            exact_cov = math.exp(-cum_dlnV / tau_c)
            assert abs(emp_cov - exact_cov) < 0.02, f"OU covariance mismatch at tau={tau_c}, dlnV={cum_dlnV}: {emp_cov} vs {exact_cov}"

def test_run_all_no_undefined_lcdm_vars():
    """Regression guard: verify run_all() passes a0_ver keys instead of undefined lcdm_chi2_pure/full."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "exploratory" / "background_mcmc.py").read_text(encoding="utf-8")
    assert "float(lcdm_chi2_pure)" not in src, "Undefined lcdm_chi2_pure found in run_all()!"
    assert "float(lcdm_chi2_full)" not in src, "Undefined lcdm_chi2_full found in run_all()!"
    assert 'a0_ver["lcdm_best_pure_chi2"]' in src
    assert 'a0_ver["lcdm_best_full_chi2"]' in src


def test_clopper_pearson_boundary_endpoints_and_live_json() -> None:
    """Verify exact Clopper-Pearson 95% CI at k=0, 1, n-1, n and confirm live JSON has no degenerate [1, 1] survival_ci95."""
    from scipy.stats import beta as sp_beta
    from exploratory.background_mcmc import clopper_pearson_ci95

    n = 50000
    lo0, hi0 = clopper_pearson_ci95(0, n)
    assert lo0 == 0.0
    assert abs(hi0 - (1.0 - 0.025 ** (1.0 / n))) < 1e-12

    lo1, hi1 = clopper_pearson_ci95(1, n)
    assert abs(lo1 - float(sp_beta.ppf(0.025, 1, n))) < 1e-12
    assert abs(hi1 - float(sp_beta.ppf(0.975, 2, n - 1))) < 1e-12
    assert 0.0 < lo1 < 1.0 / n < hi1

    lo_nm1, hi_nm1 = clopper_pearson_ci95(n - 1, n)
    assert abs(lo_nm1 - float(sp_beta.ppf(0.025, n - 1, 2))) < 1e-12
    assert abs(hi_nm1 - float(sp_beta.ppf(0.975, n, 1))) < 1e-12
    assert lo_nm1 < (n - 1) / n < hi_nm1 < 1.0

    lon, hin = clopper_pearson_ci95(n, n)
    assert abs(lon - (0.025 ** (1.0 / n))) < 1e-12
    assert hin == 1.0
    assert lon < 1.0

    d = json.loads((WORK_DIR / "data" / "exploratory_background.json").read_text(encoding="utf-8"))
    assert "importance_sampling_caveat" in d["metadata"]
    assert "zero_hit_ci95_method" in d["metadata"]
    for k, r in d["stochastic_runs"].items():
        lo, hi = r["survival_ci95"]
        assert not (lo == 1.0 and hi == 1.0), f"Degenerate [1, 1] survival_ci95 in {k}"
        assert "ess_is_pure" in r and "max_weight_pure" in r
        assert r["ess_is_pure"] >= 0.0
        if r["n_scored"]:
            assert 0.0 < r["max_weight_pure"] <= 1.0 + 1e-12
        else:
            assert r["max_weight_pure"] is None and r["ess_is_pure"] == 0.0
        np.testing.assert_allclose(r["survival_ci95"], clopper_pearson_ci95(r["n_survived"], r["M"]), rtol=1e-12, atol=2e-15)
    gr = d["bbn_ede_z1e9_check"]["grid_refinement_alpha_0_005"]
    for rec in gr.values():
        assert rec["coupling_method"] == "exact_common_noise_subsampling_from_fine_grid"
        assert rec["paired_mean_diff_vs_fine_m2_tau4"] >= -1e-15


def test_spectral_ou_fokker_planck_survival_vs_mc() -> None:
    """Compare numerical Sturm-Liouville OU continuous-time survival probability against fine-grid MC and live JSON."""
    from exploratory.background_mcmc import (
        compute_ou_continuous_survival_prob,
        ou_log_volume_step,
    )
    c_b, L_s, tau_c = 2.0, 4.0, 1.0
    p_spectral = compute_ou_continuous_survival_prob(c_b, L_s, tau_c, n_grid=161)
    # Fine-grid MC (dt = 0.004, 1000 steps, 20000 paths)
    rng = np.random.default_rng(20401)
    n_paths, n_steps = 20000, 1000
    dt = L_s / n_steps
    var_step = 2.0 * dt / tau_c
    xi = rng.standard_normal(n_paths)
    alive = np.abs(xi) < c_b
    for _ in range(n_steps):
        x_prev = xi
        xi = ou_log_volume_step(xi, dt, tau_c, rng.standard_normal(n_paths))
        alive &= (np.abs(xi) < c_b)
        p_cross_hi = np.exp(-2.0 * (c_b - x_prev) * (c_b - xi) / var_step)
        p_cross_lo = np.exp(-2.0 * (c_b + x_prev) * (c_b + xi) / var_step)
        alive &= (rng.random(n_paths) > np.minimum(1.0, p_cross_hi + p_cross_lo))
    p_mc = float(np.mean(alive))
    # Brownian-bridge-corrected MC compared with numerical continuous-time Sturm-Liouville survival to < 0.015
    assert abs(p_mc - p_spectral) < 0.015, f"OU FP mismatch: spectral={p_spectral}, mc={p_mc}"

    d = json.loads((WORK_DIR / "data" / "exploratory_background.json").read_text(encoding="utf-8"))
    assert d["lcdm_prior_evidence"]["quad_ess_pure"] > 50.0
    assert d["lcdm_prior_evidence"]["quad_ess_full"] > 50.0
    a005 = d["bbn_ede_z1e9_check"]["alpha_scan"]["0.005"]
    assert 0.0 < a005["spectral_ou_survival_prob_tau4"] < 1e-18
    assert 0.0 < a005["spectral_ou_survival_prob_tau1"] < 1e-70


def test_log_space_ou_survival_no_floor_and_richardson() -> None:
    """Verify log-space Richardson Sturm-Liouville OU survival has no -740 floor and converges to <1e-4."""
    from exploratory.background_mcmc import (
        compute_ou_continuous_log_survival_prob,
        compute_ou_continuous_survival_prob,
    )
    L_span = 108.053997
    c_deep = 0.045 * math.sqrt(math.pi / 210.0) / 0.05
    lp_deep = compute_ou_continuous_log_survival_prob(c_deep, L_span, 1.0, n_grid=201, richardson=True)
    assert lp_deep < -20000.0, f"Expected deep barrier ln P < -20000, got {lp_deep}"
    assert compute_ou_continuous_survival_prob(c_deep, L_span, 1.0, n_grid=201) == 0.0

    c_005 = 0.045 * math.sqrt(math.pi / 210.0) / 0.005
    lp_rich = compute_ou_continuous_log_survival_prob(c_005, L_span, 1.0, n_grid=201, richardson=True)
    lp_fine = compute_ou_continuous_log_survival_prob(c_005, L_span, 1.0, n_grid=801, richardson=False)
    assert abs(lp_rich - lp_fine) < 5e-4, f"Richardson vs fine mismatch: {lp_rich} vs {lp_fine}"

    d = json.loads((WORK_DIR / "data" / "exploratory_background.json").read_text(encoding="utf-8"))
    for ak, rec in d["bbn_ede_z1e9_check"]["alpha_scan"].items():
        assert "spectral_ou_log_survival_tau1" in rec
        assert "spectral_ou_log_survival_tau4" in rec
        assert rec["spectral_ou_log_survival_tau1"] < rec["spectral_ou_log_survival_tau4"] < 0.0


def test_early_damped_loophole_test():
    """Verify v23 early-damped Everpresent Lambda loophole test archive and live smoke execution."""
    import json
    from pathlib import Path
    from exploratory.background_mcmc import run_early_damped_everpresent_lambda_v23
    jpath = Path(__file__).resolve().parents[1] / "data" / "exploratory_background.json"
    d = json.loads(jpath.read_text(encoding="utf-8"))
    ed = d["early_damped_loophole_test_v23"]
    assert ed["M_per_cell"] == 10000
    assert len(ed["records"]) == 18
    zt10 = [r for r in ed["records"] if r["z_turn"] == 10.0]
    assert len(zt10) == 6
    assert all(r["ede_violation_frac_given_surv"] == 0.0 for r in zt10)
    assert all(r["n_viable_pure_99"] == 0 for r in ed["records"])
    assert ed["best_chi2_pure_cell"]["best_chi2_pure"] > 90.0

    u_grid = np.linspace(-np.log(10001.0), 0.0, 400)
    smoke = run_early_damped_everpresent_lambda_v23(
        u_grid, ed["lcdm_chi2_pure_ref"], ed["lcdm_chi2_full_ref"], M_per_cell=64, seed=12345
    )
    assert len(smoke["records"]) == 18
    assert all(r["ede_violation_frac_given_surv"] == 0.0 for r in smoke["records"] if r["z_turn"] == 10.0 and r["survival_frac"] > 0)


def test_sturm_liouville_richardson_order():
    """v30: Verify O(h^2) single-grid convergence and O(h^4) Richardson cancellation on OU Sturm-Liouville solver."""
    from exploratory import background_mcmc as background
    c_bar, L_span, tau_c = 2.0, 20.0, 2.0
    lp_101 = background._ou_sl_log_survival_single_grid(c_bar, L_span, tau_c, 101)
    lp_201 = background._ou_sl_log_survival_single_grid(c_bar, L_span, tau_c, 201)
    lp_401 = background._ou_sl_log_survival_single_grid(c_bar, L_span, tau_c, 401)
    lp_801 = background._ou_sl_log_survival_single_grid(c_bar, L_span, tau_c, 801)
    # Single-grid error ratio (lp_101 - lp_201) / (lp_201 - lp_401) should be ~ 4.0 (O(h^2))
    r_single = (lp_101 - lp_201) / (lp_201 - lp_401)
    assert 3.9 < r_single < 4.1, f"Expected O(h^2) ratio ~4, got {r_single}"
    # Richardson extrapolated values at n=101->201 and n=201->401 should agree with n=401->801 to O(h^4)
    rich_201 = (4.0 * lp_201 - lp_101) / 3.0
    rich_401 = (4.0 * lp_401 - lp_201) / 3.0
    rich_801 = (4.0 * lp_801 - lp_401) / 3.0
    assert abs(rich_401 - rich_801) < 1e-7, f"Richardson residual too large: {abs(rich_401 - rich_801)}"
    assert abs(rich_401 - rich_801) < 0.05 * abs(lp_401 - lp_801)


def test_exploratory_sensitivity() -> None:
    """Verify deterministic tau_c->inf obstruction, wide-prior, non-Gaussian, and bare-Lambda_0 control audit."""
    jpath = WORK_DIR / "data" / "exploratory_sensitivity.json"
    d = json.loads(jpath.read_text(encoding="utf-8"))

    # 1. Deterministic infinite-memory (tau_c -> inf) analytic & grid obstruction
    det = d["deterministic_infinite_memory_limit"]
    assert det["grid_points"] == 9821
    assert abs(det["analytic_rad_singularity_c_crit"] - math.sqrt(math.pi / 210.0)) < 1e-9
    assert det["n_viable_99cl_pure"] == 0
    assert det["n_viable_99cl_full"] == 0
    assert det["best_chi2_pure"] > 2000.0
    assert det["best_chi2_full"] > 3500.0

    # 2. 6x-wider omega_m prior sweep (60,000 trajectories)
    wide = d["wide_prior_sweep"]
    assert len(wide) == 6
    assert sum(r["M"] for r in wide) == 60000
    assert all(r["viable_99cl_pure"] == 0 and r["viable_99cl_full"] == 0 for r in wide)
    assert min(r["best_chi2_pure"] for r in wide) > 80.0

    # 3. Non-Gaussian heavy-tailed innovation sweep (Laplace & Student-t5, 80,000 trajectories)
    ng = d["nongaussian_innovation_sweep"]
    assert len(ng) == 8
    assert sum(r["M"] for r in ng) == 80000
    assert {r["innovation_dist"] for r in ng} == {"laplace", "student_t5"}
    assert all(r["viable_99cl_pure"] == 0 and r["viable_99cl_full"] == 0 for r in ng)
    assert min(r["best_chi2_pure"] for r in ng) > 45.0

    # 4. Nonzero bare-constant control (pipeline calibration + scope boundary)
    ctrl = d["nonzero_bare_constant_control"]
    assert ctrl["M"] == 2000
    assert ctrl["viable_99cl_pure"] >= 100
    assert ctrl["viable_99cl_full"] >= 100
    assert ctrl["best_chi2_pure"] < 16.57
    assert ctrl["best_chi2_full"] < 18.29

    table = (REPO_ROOT/"reference/table_values.txt").read_text(encoding="utf8")
    rows = [line for line in table.splitlines() if line.startswith(('$(1,', '$(4,'))]
    assert len(rows) == 4
    vc = json.loads((WORK_DIR / "data" / "volume_clock.json").read_text(encoding="utf-8"))
    assert vc["floors"][1] == 0.01 and vc["grid"][-1] == 2**-10
    def integer(n):
        return '$'+format(n,',').replace(',',r'{,}')+'$'
    for run in vc["runs"]:
        rr = run["rows"][-1]
        initial, stopped, reached, *other = rr["counts"]
        assert not any(other)
        key = f"$({run['tau']:g}," + r"\, " + f"{run['alpha']:.2f})$"
        bridge = '$' + f"{rr['bridge_mean']:.5f} " + r"\pm " + f"{rr['bridge_se']:.5f}$"
        if rr['bridge_mean']==rr['bridge_se']==0:
            bridge = r'$0\pm 0$'
        row = ' & '.join((key, integer(initial), integer(stopped),
            integer(reached) + " ($" + format(reached/vc["n"],'.5f') + "$)",
            bridge, integer(rr["reach_above_floor"][1]))) + r"\\"
        assert row in rows, row


def test_minimax_and_distance_screen() -> None:
    """Verify fixed-tau minimax certification, innovation MC check, and physical-sound-horizon likelihood."""
    jpath = WORK_DIR / "data" / "distances_scaled.json"
    d = json.loads(jpath.read_text(encoding="utf-8"))

    # 1. Auxiliary global all-alpha minimax bounds & one-sided grid diagnostic
    minimax = d["auxiliary_minimax_bounds"]
    rows = {r["tau_c"]: r for r in minimax["minimax_table_by_tau_c"]}
    assert set(rows.keys()) == {1, 2, 4, 8, 16, 32, 64}
    assert rows[1]["log10_P_minimax_iv_certified_upper"] < -19.9
    assert rows[2]["log10_P_minimax_iv_certified_upper"] < -15.2
    assert rows[4]["log10_P_minimax_iv_certified_upper"] < -11.3
    assert rows[16]["log10_P_minimax_iv_certified_upper"] < -5.9
    for chk in minimax["one_sided_grid_diagnostic"]:
        assert chk["empirical_sup_prob"] <= chk["one_sided_iv_upper_bound"]

    # 2. LCDM exact physical sound horizon & derivative-free resolution convergence
    rc = d["lcdm_resolution_convergence"]
    assert abs(rc["400"]["rs_star_Mpc"] - 144.35) < 0.2
    assert abs(rc["400"]["rs_drag_Mpc"] - 147.00) < 0.2
    assert rc["400"]["chi2_cmb"] < 1.0
    assert abs(rc["400"]["rs_drag_Mpc"] - rc["1600"]["rs_drag_Mpc"]) < 0.01
    assert abs(rc["400"]["chi2_sn"] - rc["1600"]["chi2_sn"]) < 0.01

    # 3. Baseline physical sweep (240,000 trajectories): 0 viable across all 12 cells
    bp = d["baseline_physical_likelihood_sweep"]
    assert len(bp) == 12
    assert sum(r["M"] for r in bp) == 240000
    assert all(r["viable_cmb_bao"] == 0 and r["viable_total"] == 0 for r in bp)
    assert min(r["best_chi2_cmb_bao"] for r in bp) > d["metadata"]["cut_cmb_bao"]
    assert min(r["best_chi2_total"] for r in bp) > d["metadata"]["cut_total"]

    # 4. Tilted rare-event IS with healthy ESS: 0 viable across 60,000 steered trajectories
    isr = d["tilted_rare_event_importance_sampling"]
    assert len(isr) == 3
    assert sum(r["M"] for r in isr) == 60000
    assert all(r["ess_survivors"] > 1000.0 for r in isr)
    assert all(r["viable_cmb_bao"] == 0 and r["viable_total"] == 0 for r in isr)

    # 5. Nonzero bare-Lambda_0 physical control passes cleanly under optimized LCDM cut
    ctrl = d["nonzero_bare_constant_physical_control"]
    assert ctrl["viable_cmb_bao"] >= 50 and ctrl["viable_total"] >= 50
    assert ctrl["best_chi2_total"] < d["metadata"]["cut_total"]


def test_iv_minimax_2nd_order_volume_and_sound_horizon_bounds() -> None:
    """Verify pure 55-digit mp.iv certification, sound-horizon bounds, O(du^2) volume, and optimized LCDM."""
    jpath = WORK_DIR / "data" / "distances_scaled.json"
    d = json.loads(jpath.read_text(encoding="utf-8"))
    assert d["metadata"]["version"] == "distance-screen-v2"

    # 1. Pure 55-digit mp.iv certification tightness & sensitivity matrix
    minimax = d["auxiliary_minimax_bounds"]
    for row in minimax["minimax_table_by_tau_c"]:
        assert row["P_minimax_iv_certified_upper"] >= row["P_at_witness_quad_diagnostic"]
        assert row["ratio_iv_over_quad"] <= 1.01
        assert row["iv_interval_width_max"] < 1e-50
    sens = minimax["sensitivity_bounds"]
    assert len(sens) == 5
    all_rel = {r["tau_c"]: r for r in sens["all_relaxed_Oreq040_fm099_z1e6"]["minimax_table_by_tau_c"]}
    assert all_rel[1]["log10_P_minimax_iv_certified_upper"] < -11.0
    assert all_rel[4]["log10_P_minimax_iv_certified_upper"] < -6.1
    assert all_rel[16]["log10_P_minimax_iv_certified_upper"] < -3.1

    # 2. Theorem 3.3 (frozen c < 0) & Theorem 7.1 (exact sound-horizon bracket)
    frozen_results = d["frozen_branch_diagnostics"]
    assert len(frozen_results["frozen_negative_branch_checks"]) == 4
    for row in frozen_results["frozen_negative_branch_checks"]:
        assert row["all_H2_lt_F"] is True
        assert row["all_V_gt_VF"] is True
        assert row["grid_bracket_satisfied"] is True
        assert abs(row["Omega_Lambda_final"] - row["Omega_Lambda_matter_fixed_point_exact"]) < 5e-4
        assert row["grid_drag_lower_Mpc"] <= row["rs_drag_Mpc"] <= row["grid_drag_upper_Mpc"]

    # 3. 16-pt GL pre-grid + 2nd-order trapezoidal volume O(du^2) accuracy vs scipy.integrate.quad
    vb = d["volume_quad_accuracy_benchmark"]["grid_errors"]
    e400 = vb["400"]["rel_err_V1_vs_quad"]
    e800 = vb["800"]["rel_err_V1_vs_quad"]
    e1600 = vb["1600"]["rel_err_V1_vs_quad"]
    assert e400 < 2e-4 and e800 < 4e-5 and e1600 < 1e-5
    assert 3.8 < (e400 / e800) < 4.2
    assert 3.8 < (e800 / e1600) < 4.2

    # 4. Optimized flat LCDM best-fit strictly improves over Planck-fiducial point
    opt = d["lcdm_optimized_bestfit_K400"]
    assert opt["chi2_total"] < d["metadata"]["lcdm_fiducial_K400_chi2_total"]
    assert opt["chi2_bao"] < 16.0 and opt["chi2_total"] < 24.0


def test_floor_free_enclosures():
    from certificates.fixed_memory_interval import certify
    data = json.loads((WORK_DIR / "data/fixed_memory_bounds.json").read_text())
    assert json.loads(json.dumps(certify())) == data
    for name, cap in [('baseline',181), ('relaxed',537)]:
        assert data[name]['uniform_tau']*100000 < cap*data['divisor']
    assert data['baseline']['fixed_tau']['4']*10**25 < 363*data['divisor']


def test_no_revival_and_counts():
    from simulations import distance_screen as sim
    class Forced:
        def __init__(self):
            self.it = iter([0., -40., 40.])
        def standard_normal(self, size):
            return np.full(size, next(self.it))
    for predictable in (True, False):
        diag = {}
        _, alive, de, _ = sim.simulate_coupled_batch(
            np.array([-9., -8., -7.]), np.array([.143]), np.array([.02237]),
            .1, 1., 'M2_OU', Forced(), diagnostics=diag, predictable=predictable)
        assert not alive.any() and np.isnan(de[0]) and diag['predictor_failed'] == 1
    for file in ['distances_mean.json','distances_scaled.json']:
        d = json.loads((WORK_DIR/'data'/file).read_text())
        rows = d['baseline_physical_likelihood_sweep']+d['tilted_rare_event_importance_sampling']
        for row in rows:
            counts = row['integration_counts']
            assert sum(counts.values()) == row['M']
            assert abs(counts['completed']/row['M'] - row['survival_frac']) <= .0000500001
            assert row['best_chi2_total'] > d['metadata']['cut_total']
            assert row['best_chi2_cmb_bao'] > d['metadata']['cut_cmb_bao']


def test_sn_inverse_and_pregrid():
    from simulations import distance_screen as sim
    std = np.array([23,17,29,33,52,79])/1000
    means = np.array([1003,901,887,732,656,342])/1000
    np.testing.assert_allclose(sim.SN_COV[-1], std[-1]*std*np.array([-.02,-.08,-.07,.15,-.19,1.]))
    u = np.linspace(-np.log(10001.),0,400)
    H = np.array([70*(1-u)])
    args = (u,H,np.array([.143]),np.array([.02237]))
    obs = sim.compute_screen_observables(*args)
    res = 1/(1+np.log1p(sim.SN_Z))-means
    np.testing.assert_allclose(obs['chi2_sn'],res@np.linalg.solve(sim.SN_COV,res))
    scaled = sim.compute_screen_observables(*args,pregrid_scale=0.25)
    a = np.exp(u[0])
    pre = integrate.quad(lambda b: sim.C_KMS/(100*np.sqrt(
        3*(1+3*.02237/(4*sim.OMEGA_GAMMA_H2)*b)*(sim.OMEGA_RAD_H2+.143*b))),0,a)[0]
    np.testing.assert_allclose(scaled['rs_drag']-obs['rs_drag'],pre,rtol=1e-10)


def test_brownian_is_ou_tau_two():
    from simulations import distance_screen as sim
    for scheme in [False,True]:
        def run(mode):
            return sim.simulate_coupled_batch(np.linspace(-9.,0.,180),np.full(64,.143),
                np.full(64,.02237),.02,2.,mode,np.random.default_rng(317),predictable=scheme)
        a,b = run('M1_Sorkin'),run('M2_OU')
        assert np.array_equal(a[1],b[1]) and a[1].any()
        np.testing.assert_allclose(a[0][a[1]],b[0][b[1]],rtol=1e-9)


def test_replay_interval_witnesses():
    from simulations import distance_screen as sim
    saved = json.loads((WORK_DIR/'data/distances_scaled.json').read_text())
    table = saved["auxiliary_minimax_bounds"]
    for entry in [table]+list(table["sensitivity_bounds"].values()):
        par = entry["parameters"]
        rows = entry['minimax_table_by_tau_c']
        fresh = sim._certify_minimax_scenario_iv(str(par['f_early']),str(par['f_minus_late']),
            str(par['Omega_req_late']),int(par['z_early_range'][1]),[r['tau_c'] for r in rows],
            include_exact_quad_comparison=False)
        assert fresh['parameters']==par
        for a,b in zip(rows, fresh['minimax_table_by_tau_c']):
            for key in ['tau_c','alpha_decimal_witness','P_minimax_iv_certified_upper','log10_P_minimax_iv_certified_upper']:
                assert a[key] == b[key]



def test_volume_clock_json_and_arcsin_bounds() -> None:
    """Verify volume_clock.json nested-grid invariants and clock_bounds.py arcsin survival bounds."""
    from certificates import reference_cone as clock_bounds

    vc_data = json.loads((WORK_DIR / "data" / "volume_clock.json").read_text(encoding="utf-8"))
    cb_data = json.loads((WORK_DIR / "data" / "reference_cone.json").read_text(encoding="utf-8"))
    assert vc_data["n"] == 4096
    assert vc_data["horizon"] == 96
    assert len(vc_data["runs"]) == 4
    for run in vc_data["runs"]:
        assert len(run["rows"]) == 8
        for row in run["rows"]:
            assert sum(row["counts"]) == 4096
            assert row["counts"][4] == 0  # zero scheme_error across all meshes
        # Finest mesh has zero both-triggered ambiguity and zero horizon overflow
        finest = run["rows"][-1]
        assert finest["counts"][3] == 0 and finest["counts"][5] == 0

    live_cb = clock_bounds.bounds()
    assert abs(live_cb["S_ref"] - cb_data["S_ref"]) < 1e-10
    assert abs(live_cb["p_i"] - cb_data["p_i"]) < 1e-10
    assert 58.65 < live_cb["S_ref"] < 58.67
    assert 1.0e-26 < live_cb["survival_lower_by_tau"]["1"] < 1.1e-26
    assert 1.3e-7 < live_cb["survival_lower_by_tau"]["4"] < 1.4e-7


def test_rational_common_background_bounds() -> None:
    """Verify exact Fraction bounds from fixed_parameters.py (Theorem 4.4)."""
    from fractions import Fraction as F
    from certificates import fixed_parameters as rational

    rational.run()
    assert rational.laplace_bound(82, 65, F(568, 100)) < F(13, 10 ** 6)
    assert rational.laplace_bound(41, 58, F(44, 10)) < F(112, 10 ** 5)
    rational.common_background()


def test_adaptive_amplitude_outer_bounds() -> None:
    """Verify exact Fraction outer probability bounds from certificates/adaptive_amplitude.py."""
    from fractions import Fraction as F
    from certificates import adaptive_amplitude as amplitude_bounds

    amplitude_bounds.bound(82, 52, F(905, 100), F(95, 100), F(3, 10 ** 7))
    amplitude_bounds.bound(41, 45, F(712, 100), F(92, 100), F(301, 10 ** 6))


def test_simultaneous_uniform_ou_bounds() -> None:
    """Verify exact Fraction simultaneous (alpha, tau) bounds from certificates/joint_parameter_scan.py."""
    from fractions import Fraction as F
    from certificates import joint_parameter_scan as ou_uniform

    one = ou_uniform.check(10 ** 9, F(1, 2), 50, F("82.7"), F("50.23"), F("9.955"), F(".95"))
    two = ou_uniform.check(10 ** 6, F(2, 5), 2, F("41.26"), F("44.56"), F("8.123"), F(".92"))
    assert one == (11291876, 1241347694)
    assert two == (20711602531, 1430619719144)
    assert one[0] < 11300000 and one[1] < 1250000000
    assert two[0] < 20800000000 and two[1] < 1440000000000


def test_independent_decimal_and_hyp1f1_cross_checks() -> None:
    """Verify 80-digit Decimal + 55-digit mpmath hyp1f1 cross-checks pass."""
    from certificates import high_precision_checks as decimal_checks

    decimal_checks.check_ou_joint_and_screen_decimal()
    assert decimal_checks.check_ou_uniform_hyp1f1("82.7", "50.23", "9.955", ".95") == (11291876, 1202864945)
    assert decimal_checks.check_ou_uniform_hyp1f1("41.26", "44.56", "8.123", ".92") == (20711602531, 1415076298831)


def test_links_and_data_format() -> None:
    """Verify all Markdown relative links resolve and all JSON artifacts are strict RFC-8259."""
    import re

    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for md in sorted(REPO_ROOT.rglob("*.md")):
        txt = md.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            assert (md.parent / target.split("#")[0]).resolve().exists(), f"Broken link {target} in {md}"

    def _reject(c: str) -> None:
        raise ValueError(f"Non-RFC8259 constant: {c}")

    for jf in sorted((WORK_DIR / "data").glob("*.json")):
        json.loads(jf.read_text(encoding="utf-8"), parse_constant=_reject)


def test_independent_symbolic_and_sampling_checks() -> None:
    """Second-pass zero-shared-code symbolic, covariance, and discrete stopping-time MC audit."""
    from certificates import independent_checks as independent_checks

    independent_checks.main()


def test_consistent_acoustic_density():
    from simulations import distance_screen as sim, volume_clock as vc
    np.testing.assert_allclose(vc.RB * 4 * sim.OMEGA_GAMMA_H2, 3 * .02237, rtol=2e-15)
    np.testing.assert_allclose(vc.R, sim.OMEGA_RAD_H2, rtol=2e-15)
    # Independent integral for the reference sound horizon, including prehistory.
    u = np.linspace(-math.log(10001.), 0, 8001)
    a = np.exp(u)
    H = 100 * np.sqrt(sim.OMEGA_RAD_H2 + .143*a)/a**2
    d = sim.compute_screen_observables(u,H[None,:],np.array([.143]),np.array([.02237]))
    def integrand(x):
        return sim.C_KMS/(100*math.sqrt(3*(1+vc.RB*x)*(vc.R+.143*x)))
    for key,z in [('rs_star',1089.92),('rs_drag',1059.94)]:
        exact = integrate.quad(integrand,0,1/(1+z),epsabs=1e-11,epsrel=1e-12)[0]
        np.testing.assert_allclose(d[key],exact,rtol=1e-7)


def test_partial_cell_and_invalid_inputs():
    from simulations import distance_screen as sim
    u = np.array([-10., -8.5, -6.3, -2., 0.])
    # c/(aH)=2-u is affine, so any partial trapezoid must be exact.
    H = sim.C_KMS*np.exp(-u)/(2-u)
    def obs(grid,h):
        return sim.compute_screen_observables(grid,h[None,:],np.array([.143]),np.array([.02237]))
    z = math.log1p(1089.92)
    dm = obs(u,H)['R_th']*sim.C_KMS/(100*math.sqrt(.143))
    np.testing.assert_allclose(dm,2*z+.5*z*z,rtol=1e-13)
    with np.testing.assert_raises(ValueError):
        obs(u[::-1],H[::-1])
    with np.testing.assert_raises(ValueError):
        obs(u,-H)
    with np.testing.assert_raises(ValueError):
        obs(u[2:],H[2:])


def test_distance_table_and_cut_precision():
    src=(REPO_ROOT/"reference/table_values.txt").read_text(encoding="utf8")
    for name,scheme in [('distances_scaled.json','Scaled endpoint'),
                        ('distances_mean.json','Mean endpoint')]:
        d=json.loads((WORK_DIR/'data'/name).read_text(encoding='utf8'))
        meta=d['metadata']
        for metric in ('cmb_bao','total'):
            ref=meta['lcdm_ref_K400_chi2_'+metric]
            assert meta['cut_'+metric] == ref+9.21
            assert format(ref,'.4f') == {'cmb_bao':'17.5218','total':'23.1868'}[metric]
        base=d['baseline_physical_likelihood_sweep']
        tilt=d['tilted_rare_event_importance_sampling']
        assert all(x['viable_total']==x['viable_cmb_bao']==0 for x in base+tilt)
        def completed(rows):
            return format(sum(x['integration_counts']['completed'] for x in rows),',').replace(',',r'{,}')
        data=[completed(base),format(min(x['best_chi2_cmb_bao'] for x in base),'.3f'),
              format(min(x['best_chi2_total'] for x in base),'.3f'),completed(tilt),
              str(d['nonzero_bare_constant_physical_control']['viable_total'])]
        assert scheme+' & '+' & '.join('$'+value+'$' for value in data)+' passed' in src


def test_published_bounds_round_outwards():
    from fractions import Fraction
    import re
    src=(REPO_ROOT/"reference/table_values.txt").read_text(encoding="utf8")
    data=json.loads((WORK_DIR/'data/fixed_memory_bounds.json').read_text(encoding='utf8'))
    def numbers(row):
        return [Fraction(v)*Fraction(10)**int(e) for v,e in
                re.findall(r'(\d+\.\d+)\\times 10\^\{(-\d+)\}',row)]
    for key in ['baseline','relaxed']:
        rows=[x for x in src.splitlines() if x.startswith(key.title()+' ($z=')]
        assert len(rows)==2
        vals=numbers(rows[0])
        expected=[Fraction(data[key]['fixed_tau'][str(2**j)], data['divisor']) for j in range(7)]
        assert len(vals)==7 and all(y<=x<y*Fraction(101,100) for x,y in zip(vals,expected))
        ints=[int(z) for z in re.findall(r'(\d+)/10\^\{16\}',rows[1])]
        assert ints==([11291876,1241347694] if key=='baseline' else [20711602531,1430619719144])
        vals=numbers(rows[1])
        assert len(vals)==2 and all(Fraction(n,10**16)<=b for n,b in zip(ints,vals))


def test_innovation_cannot_change_current_clock():
    from simulations import distance_screen as sim
    class Paired:
        def __init__(self):
            self.it=iter([np.full(3,.2),np.array([-1.,0.,1.])])
        def standard_normal(self,n):
            assert n==3
            return next(self.it)
    for conditional in (False,True):
        for mode,tau in (("M1_Sorkin",2.),("M2_OU",1.),("M2_OU",4.)):
            H,ok,frac,_,V=sim.simulate_coupled_batch(
                np.array([-9.,-8.99]),np.full(3,.143),np.full(3,.02237),
                .06,tau,mode,Paired(),return_volume=True,conditional_endpoint=conditional)
            assert ok.all() and np.all(V==V[0])
            assert np.all(np.diff(H[:,-1])>0)
            assert abs(np.diff(H[:,-1]**2,n=2)[0]) < 1e-13*H[1,-1]**2


def test_local_drift_and_diffusion():
    from simulations import distance_screen as sim
    # Integrate the first two moments using symmetric Gaussian quadrature.
    z,w = np.polynomial.hermite.hermgauss(20)
    z,w = z*np.sqrt(2),w/np.sqrt(np.pi)
    om,ob=np.full_like(z,.143),np.full_like(z,.02237)
    a=1/10001
    eta,j0,j1,j2,_,vi=[v[0] for v in sim._init_pregrid_volume_gl16(a,om)]
    step=2.**-17
    for tau,alpha,x in ((4.,.1,0.),(1.,.06,-.25),(2.,.06,.30)):
        H0=np.sqrt((sim.OMEGA_RAD_H2+.143*a)/a**4+alpha*x/np.sqrt(vi))
        ell=4*np.pi*(eta*eta*j0-2*eta*j1+j2)/(a*H0*vi)
        for conditional in (True,False):
            class Fixed:
                def __init__(self):
                    self.it=iter([np.full_like(z,x),z])
                def standard_normal(self,n):
                    return next(self.it)
            H,ok,frac,_,V=sim.simulate_coupled_batch(
                np.log(a)+np.array([0.,step]),om,ob,alpha,tau,
                "M1_Sorkin" if tau==2 else "M2_OU",Fixed(),
                return_volume=True,conditional_endpoint=conditional)
            assert ok.all()
            dx=frac*(H[:,-1]/100)**2*np.sqrt(V)/alpha-x
            assert abs(w@dx/step + x*ell/tau)<.0002
            np.testing.assert_allclose(w@(dx**2)/step,2*ell/tau,rtol=.0002)


def test_driver_arguments():
    from simulations import distance_screen as sim
    for mode,tau in [("M1_Sorkin",1.),("M2_OU",0.),("M2_OU",np.inf),("M2_0U",2.)]:
        with np.testing.assert_raises(ValueError):
            sim.simulate_coupled_batch(np.array([-9.,-8.]), np.array([.143]),
                np.array([.02237]),.06,tau,mode,None)


def test_nested_innovation_identity():
    from checks.grid_refinement import split
    rng = np.random.default_rng(57131)
    z = rng.normal(size=(8,33))
    e = rng.normal(size=(8,32))
    for tau in (1.,4.):
        h = 2.**-12
        rho = math.exp(-h/tau)
        fine = split(z,rho,e)
        np.testing.assert_array_equal(fine[:,0],z[:,0])
        recovered = (rho*fine[:,1::2]+fine[:,2::2])/math.hypot(1.,rho)
        np.testing.assert_allclose(recovered,z[:,1:],rtol=0,atol=2e-15)
        # Replay the OU states rather than only comparing distributions.
        x = y = z[:,0]
        for j in range(1,z.shape[1]):
            x = math.exp(-2*h/tau)*x+math.sqrt(-math.expm1(-4*h/tau))*z[:,j]
            for k in (2*j-1,2*j):
                y = rho*y+math.sqrt(-math.expm1(-2*h/tau))*fine[:,k]
            np.testing.assert_allclose(y,x,rtol=0,atol=4e-14)


def test_bao_matrix_score():
    from simulations import distance_screen as sim
    from scipy.linalg import block_diag
    u = np.linspace(-math.log(10001.),0.,400)
    h = 100*np.sqrt(sim.OMEGA_RAD_H2*np.exp(-4*u)+.143*np.exp(-3*u)+.31)
    out = sim.compute_screen_observables(u,h[None,:],np.array([.143]),np.array([.02237]))
    rd = out['rs_drag'][0]
    # Integrate the entire linear spline on each requested interval.
    from scipy.interpolate import make_interp_spline
    spline = make_interp_spline(u,sim.C_KMS*np.exp(-u)/h,k=1)
    def distances(z):
        a = -math.log1p(z)
        return spline.integrate(a,0.)/rd,sim.C_KMS/np.interp(a,u,h)/rd
    residual,blocks = [],[]
    for z,m,sm,b,sb,rho in sim.DESI_2D_BLOCKS:
        dm,dh = distances(z)
        residual.extend([dm-m,dh-b])
        blocks.append([[sm*sm,rho*sm*sb],[rho*sm*sb,sb*sb]])
    for z,d,sd in sim.DESI_DV_POINTS:
        dm,dh = distances(z)
        residual.append((z*dm**2*dh)**(1/3)-d)
        blocks.append([[sd**2]])
    covariance = block_diag(*blocks)
    assert covariance.shape==(12,12)
    white = np.linalg.solve(np.linalg.cholesky(covariance), residual)
    np.testing.assert_allclose(white@white,out['chi2_bao'][0],rtol=2e-12)


def test_auxiliary_precision_and_scope():
    import mpmath as mp
    from simulations import distance_screen as sim
    initial = mp.mp.dps,mp.iv.dps
    try:
        mp.mp.dps,mp.iv.dps = 31,33
        sim._certify_minimax_scenario_iv("0.045","0.50","0.50",10**9,[2])
        assert (mp.mp.dps,mp.iv.dps)==(31,33)
        with np.testing.assert_raises(ValueError):
            sim._certify_minimax_scenario_iv("invalid","0.50","0.50",10**9,[2])
        assert (mp.mp.dps,mp.iv.dps)==(31,33)
    finally:
        mp.mp.dps,mp.iv.dps = initial
    for tag in ("mean","scaled"):
        data = json.loads((WORK_DIR/"data"/("distances_"+tag+".json")).read_bytes())
        assert data["metadata"]["version"]=="distance-screen-v2"
        aux = data["auxiliary_minimax_bounds"]
        assert "Omega >= -f_minus_late" in aux["scope"]
        assert len(aux["one_sided_grid_diagnostic"])==3


def test_clock_cutoff_inequalities():
    from fractions import Fraction as Q
    from certificates.fixed_memory_integer import exp_bounds
    from simulations import volume_clock as vc
    R = Q("0.00002469")*(1+Q("0.22710731766")*Q("3.044"))
    M = Q("0.143")
    assert math.isclose(float(R),vc.R,rel_tol=1e-15)
    assert float(M)==vc.M and vc.A==1/10001
    assert R < Q(5,100000)
    Fmax = Q(5,100000)*10001**4+M*10001**3
    assert Fmax < 10**12 and Q(3,210)/Fmax**2 > Q(1,10**26)
    assert exp_bounds(80)[0] > 10**34
    assert Q(10,10**4)<M/2 and 8/M < 8**2
    assert Q(4,3)*16**4 < 10**8 and exp_bounds(16)[0]>9
    assert exp_bounds(2)[1]<8
    assert Q(100**2,2*8)==625 and 64*10**250 < exp_bounds(625)[0]


def test_failure_reports_attempted_endpoint():
    from simulations import volume_clock as vc
    # With dt=tau=1, row 0 violates the predictor, row 1 the corrector.
    draws = np.array([[100.,0.],[0.,100.],[0.,0.],[-100.,0.],[0.,-100.]])
    ini = vc.initial()
    V,k0,k1,k2,_ = ini
    y = np.array([vc.B0,k0,k1,k2])
    for i,(x,z) in enumerate(draws[:2]):
        f = np.array(vc.field(*y,V**.25,x,.1)[:4])
        pred = y+f
        if i==0:
            assert min(pred[1:])<=0
        else:
            assert min(pred[1:])>0
            x1 = math.exp(-1)*x+math.sqrt(-math.expm1(-2))*z
            g = np.array(vc.field(*pred,V**.25*math.exp(.25),x1,.1)[:4])
            assert min((y+(f+g)/2)[1:])<=0
    out = vc.sample(draws,1.,1.,np.array([1]),np.array([.1]),ini)[0,0]
    np.testing.assert_array_equal(out[:,0],[4,4,-1,0,1])
    np.testing.assert_array_equal(out[:,1],[1,1,1,0,1])
    np.testing.assert_array_equal(out[:,5],np.zeros(len(draws)))


def test_matched_cone_benchmark():
    """Independent beta moments at a_i and a centered-moment IVP up to 1."""
    from simulations.distance_screen import benchmark_volume_against_quad
    bench = benchmark_volume_against_quad()
    M, R, ai = .143, 2.469e-5*(1+.22710731766*3.044), 1/10001
    eta = 2*ai/(math.sqrt(R+M*ai)+math.sqrt(R))
    fact = math.factorial
    J = [math.fsum(math.comb(4,k)*R**((4-k)/2)*(M/4)**k
                   * eta**(5+k+j)*fact(4+k)*fact(j)/fact(5+k+j)
                   for k in range(5)) for j in range(4)]
    v0 = 4*math.pi*J[3]/3
    assert abs(bench["V0_quad_reference"]/v0-1) < 2e-14
    assert abs(bench["V0_gl16"]/v0-1) < 2e-13
    def rhs(a, y):
        q = 1/math.sqrt(R+M*a+(.674**2-R-M)*a**4)
        return q*np.array([a**4, y[0], 2*y[1], 3*y[2]])
    sol = integrate.solve_ivp(rhs, (ai, 1.), J, method="DOP853",
                              atol=1e-32, rtol=2e-13)
    assert sol.success
    v1 = 4*math.pi*sol.y[3,-1]/3
    assert abs(bench["V1_quad_reference"]/v1-1) < 2e-12
    for tag in ("mean", "scaled"):
        data = json.loads((WORK_DIR/"data"/("distances_"+tag+".json")).read_bytes())
        saved = data["volume_quad_accuracy_benchmark"]
        for key in ("V0_quad_reference", "V1_quad_reference", "V0_gl16"):
            assert abs(saved[key]/bench[key]-1) < 2e-13
        assert 0 <= saved["rel_err_V0_vs_quad"] < 2e-13
        for n, row in bench["grid_errors"].items():
            other = saved["grid_errors"][n]
            assert abs(other["V1_numeric"]/row["V1_numeric"]-1) < 1e-10
            for sample in (row, other):
                error = abs(sample["V1_numeric"]/v1-1)
                assert math.isclose(sample["rel_err_V1_vs_quad"], error, rel_tol=5e-4)


def test_long_memory_nonzero_innovation():
    """An almost unit OU correlation must not erase the two opposite draws."""
    from simulations import distance_screen as sim
    class TwoSteps:
        def __init__(self):
            self.seq = iter([np.zeros(2), np.array([-1., 1.])])
        def standard_normal(self, n):
            assert n == 2
            return next(self.seq)
    u = -math.log(10001.) + np.array([0., .02])
    om, ob = np.full(2, .143), np.full(2, .02237)
    initial = sim._init_pregrid_volume_gl16(np.exp(u[0]), om)[-1]
    for second in (False, True):
        for tau in (4., 1e17):
            H, ok, frac, _, volume = sim.simulate_coupled_batch(
                u, om, ob, .1, tau, 'M2_OU', TwoSteps(),
                conditional_endpoint=second, return_volume=True)
            assert ok.all()
            d = math.log(volume[0]/initial[0])
            scale = math.sqrt(-math.expm1(-2*d/tau))
            assert scale > 0
            x = frac*(H[:,-1]/100)**2*np.sqrt(volume)/.1
            np.testing.assert_allclose(x, [-scale, scale], rtol=2e-14, atol=0.)


def test_empty_screen_has_no_minimum():
    from simulations import distance_screen as sim
    with np.testing.assert_raises_regex(ValueError, "no completed paths"):
        sim._completed_observables(None, None, np.zeros(3, dtype=bool),
                                   None, None, "empty")


def test_refinement_rejects_path_permutation():
    from checks.grid_refinement import check_overlap
    z = np.array([[[1., 2., -.01, 0., 0., 0.], [2., 4., .04, 0., 0., 0.]]])
    check_overlap(z, z.copy())
    with np.testing.assert_raises_regex(AssertionError, "outcome"):
        check_overlap(z, z[:, ::-1])
    for col, message in ((1, "reported time"), (2, "floor")):
        bad = z.copy()
        bad[..., col] = bad[:, ::-1, col]
        with np.testing.assert_raises_regex(AssertionError, message):
            check_overlap(z, bad)


def test_dirichlet_ou_polynomial_modes():
    """Exact eigen-equation for the positive examples on two intervals."""
    import sympy as sp
    x = sp.symbols("x", real=True)
    for f, rate, radius in [(1-x**2, 2, sp.Integer(1)),
                            (x**4-6*x**2+3, 4, sp.sqrt(3-sp.sqrt(6)))]:
        assert sp.expand(sp.diff(f,x,2)-x*sp.diff(f,x)+rate*f) == 0
        assert sp.expand(f.subs(x,radius)) == sp.expand(f.subs(x,-radius)) == 0
        assert f.subs(x,0)>0
        assert sp.simplify(min(abs(y) for y in sp.solve(f,x))-radius)==0
        u = sp.exp(-x*x/4)*f
        assert sp.simplify(-sp.diff(u,x,2)+(x*x/4-sp.Rational(1,2)-rate)*u) == 0


def test_binomial_interval_conventions():
    from exploratory.background_mcmc import upper95, clopper_pearson_ci95
    from scipy.stats import binom
    for n in (1, 4, 10, 71):
        for k in range(n+1):
            lo, hi = clopper_pearson_ci95(k, n)
            assert lo <= k/n <= hi <= 1
            if k:
                assert abs(binom.sf(k-1, n, lo)-.025) < 2e-14
            if k < n:
                assert abs(binom.cdf(k, n, hi)-.025) < 2e-14
                assert abs(binom.cdf(k, n, upper95(k,n))-.05) < 2e-14
            else:
                assert upper95(k,n) == 1.0
    for pair in [(0,0), (-1,7), (5,4)]:
        with np.testing.assert_raises(ValueError):
            clopper_pearson_ci95(*pair)


def test_exploratory_empty_scores_and_domains():
    from exploratory.background_mcmc import _scored, _best
    x = np.array([2., np.inf, 2.e9])
    y = np.array([3., 4., 3.e9])
    ok = _scored(np.array([0,1,1]), x, y)
    assert list(ok) == [False,False,True] and _best(x, x.argmin(), ok) == 2.e9
    assert math.isnan(_best(y, 0, ok))
    d = json.loads((WORK_DIR/"data/exploratory_background.json").read_text())
    for row in d["stochastic_runs"].values():
        assert 0 <= row["n_scored"] <= row["n_survived"] <= row["M"]
        for f in ["best_chi2_full","best_chi2_pure","best_full_H0","best_full_q0",
                  "ln_B_pure_vs_lcdm","ln_B_full_vs_lcdm"]:
            assert (row[f] is None) == (row["n_scored"] == 0)
    aux = json.loads((WORK_DIR/"data/exploratory_sensitivity.json").read_text())
    from exploratory.background_mcmc import upper95
    for row in aux["wide_prior_sweep"]:
        for name in ("pure","full"):
            assert math.isclose(row["cp95_upper_"+name], upper95(row["viable_99cl_"+name],row["M"]), rel_tol=2e-13)
    for row in aux["wide_prior_sweep"] + aux["nongaussian_innovation_sweep"] + [aux["nonzero_bare_constant_control"]]:
        assert 0 <= row["scored_frac"] <= row["survival_frac"] <= 1


def test_highz_endpoints_and_cone():
    from exploratory.background_mcmc import highz_window
    V, P, u = highz_window(2401)
    R, M = 9.2e-5, .315
    for j in (0, 25, 401, 1750, 2400):
        a = np.exp(u[j])
        # Integrate in scale factor rather than conformal time.
        def integrand(x):
            d = 2*(1-x)/(math.sqrt(R+M*a)+math.sqrt(R+M*a*x))
            return x**4*d**3/math.sqrt(R+M*a*x)
        q2 = (4*math.pi/3)*integrate.quad(integrand, 0, 1, epsrel=2e-13)[0]
        assert abs(P[j]/((R+M*a)*math.sqrt(q2))-1) < 2e-13
    assert np.all(np.diff(V) > 0)
    np.testing.assert_allclose(np.exp(-u[[0,-1]])-1,[1e9,1e3],rtol=1e-14)
    d = json.loads((WORK_DIR/"data/exploratory_background.json").read_text())["bbn_ede_z1e9_check"]
    for rec in d["grid_refinement_alpha_0_005"].values():
        stride = rec["stride_from_fine"]
        assert rec["n_window_points"] == 2400//stride+1
        assert abs(rec["delta_ln_V_span"] - d["delta_ln_V_span"]) < 2e-13
        np.testing.assert_allclose(highz_window(2400//stride+1)[0], V[::stride], rtol=2e-13)


def test_spectral_barrier_reproduction():
    from exploratory.background_mcmc import compute_ou_continuous_log_survival_prob
    d = json.loads((WORK_DIR/"data/exploratory_background.json").read_text())["bbn_ede_z1e9_check"]
    for a, row in d["alpha_scan"].items():
        radius = .045*math.sqrt(math.pi/210)/float(a)
        assert abs(row["constant_barrier"] - radius) < 1e-15
        for tau in (1,4):
            lp = row[f"spectral_ou_log_survival_tau{tau}"]
            assert math.isclose(lp,compute_ou_continuous_log_survival_prob(radius,d["delta_ln_V_span"],tau),rel_tol=5e-10)
            assert math.isclose(math.exp(lp),row[f"spectral_ou_survival_prob_tau{tau}"],rel_tol=1e-12)
