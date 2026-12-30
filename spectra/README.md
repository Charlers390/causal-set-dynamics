# Spectra computations

Run `python reproduce.py --topic spectra` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_spectral_obstructions_and_mvt.py](code/verify_spectral_obstructions_and_mvt.py) | [JSON](../reference/spectra/cert_spectral_obstructions_and_mvt.json) |
| 2 | [verify_quasianalytic_threshold_and_discrete_gap.py](code/verify_quasianalytic_threshold_and_discrete_gap.py) | [JSON](../reference/spectra/cert_quasianalytic_threshold_and_discrete_gap.json) |
| 3 | [verify_sprinkling_covariance_and_unaveraged_matrices.py](code/verify_sprinkling_covariance_and_unaveraged_matrices.py) | [JSON](../reference/spectra/cert_sprinkling_covariance_and_matrices.json) |
| 4 | [verify_quantization_interacting_qft_and_kms.py](code/verify_quantization_interacting_qft_and_kms.py) | [JSON](../reference/spectra/cert_quantization_interacting_qft_and_kms.json) |

[Stability certificate](code/certify_stability.py) · [Interval covers](../reference/spectra/rim_cover.json)
