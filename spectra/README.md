# Spectra computations

Run `python reproduce.py --topic spectra` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_spectral_obstructions_and_mvt.py](code/verify_spectral_obstructions_and_mvt.py) | [JSON](../reference/spectra/cert_spectral_obstructions_and_mvt.json) |
| 2 | [verify_quasianalytic_threshold_and_discrete_gap.py](code/verify_quasianalytic_threshold_and_discrete_gap.py) | [JSON](../reference/spectra/cert_quasianalytic_threshold_and_discrete_gap.json) |
| 3 | [verify_sprinkling_covariance_and_unaveraged_matrices.py](code/verify_sprinkling_covariance_and_unaveraged_matrices.py) | [JSON](../reference/spectra/cert_sprinkling_covariance_and_matrices.json) |
| 4 | [verify_quantization_interacting_qft_and_kms.py](code/verify_quantization_interacting_qft_and_kms.py) | [JSON](../reference/spectra/cert_quantization_interacting_qft_and_kms.json) |

[Stability certificate](code/certify_stability.py) · [Interval covers](../reference/spectra/rim_cover.json)

## Correction to the archived temperature label

The v1.0.1 field `kms_I_K_over_T2_at_T80` contained the final grid sample at T = 100. The development version evaluates both temperatures and selects each result by its temperature. The formal signed integral divided by T squared is approximately 0.573636 at T = 80 and 0.575865 at T = 100. These are finite-grid estimates. Run `python tests/verify_temperatures.py` from the repository root to check the labels and reference values.
