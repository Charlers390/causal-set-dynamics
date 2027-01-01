# Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory

Run `python reproduce.py --study "Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory"` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_spectral_obstructions_and_mvt.py](code/verify_spectral_obstructions_and_mvt.py) | [JSON](reference/cert_spectral_obstructions_and_mvt.json) |
| 2 | [verify_quasianalytic_threshold_and_discrete_gap.py](code/verify_quasianalytic_threshold_and_discrete_gap.py) | [JSON](reference/cert_quasianalytic_threshold_and_discrete_gap.json) |
| 3 | [verify_sprinkling_covariance_and_unaveraged_matrices.py](code/verify_sprinkling_covariance_and_unaveraged_matrices.py) | [JSON](reference/cert_sprinkling_covariance_and_matrices.json) |
| 4 | [verify_quantization_interacting_qft_and_kms.py](code/verify_quantization_interacting_qft_and_kms.py) | [JSON](reference/cert_quantization_interacting_qft_and_kms.json) |

[Stability certificate](code/certify_stability.py) | [Interval covers](reference/rim_cover.json)

## Correction to the archived temperature label

The v1.0.1 field `kms_I_K_over_T2_at_T80` contained the final grid sample at T = 100. The development version evaluates both temperatures and selects each result by its temperature. The formal signed integral divided by T squared is approximately 0.573636 at T = 80 and 0.575865 at T = 100. These are finite-grid estimates. Run `python tests/verify_temperatures.py` from the repository root to check the labels and reference values.

## Interval covers

Run `python tests/verify_repairs.py` from the collection root to inspect the cover structure and algebraic regressions. The test checks a generated code/rim_cover.json first and otherwise uses the versioned reference. Run `python tests/verify_certificate_paths.py` for missing, invalid and unresolved cases. To regenerate the inequalities with 768-bit Arb arithmetic use the study command above. An existing reference file alone cannot establish the inequalities.

[Software release v1.2.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.2.0) · [Study manifest](figures.json) · [Collection index](../../README.md) · [MIT license](../../LICENSE)
