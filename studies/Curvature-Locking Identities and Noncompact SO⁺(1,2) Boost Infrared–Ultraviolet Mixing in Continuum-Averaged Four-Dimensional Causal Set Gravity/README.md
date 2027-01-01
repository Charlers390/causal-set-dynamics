# Curvature-Locking Identities and Noncompact SO⁺(1,2) Boost Infrared–Ultraviolet Mixing in Continuum-Averaged Four-Dimensional Causal Set Gravity

Run `python reproduce.py --study "Curvature-Locking Identities and Noncompact SO⁺(1,2) Boost Infrared–Ultraviolet Mixing in Continuum-Averaged Four-Dimensional Causal Set Gravity"` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_curvature_locking_and_quadratic_gravity.py](code/verify_curvature_locking_and_quadratic_gravity.py) | [JSON](reference/cert_curvature_locking_and_quadratic_gravity.json) |
| 2 | [verify_conformal_boost_iruv_and_ds4.py](code/verify_conformal_boost_iruv_and_ds4.py) | [JSON](reference/cert_conformal_boost_iruv_and_ds4.json) |
| 3 | [verify_static_potential_spin2_and_synge.py](code/verify_static_potential_spin2_and_synge.py) | [JSON](reference/cert_static_potential_spin2_and_synge.json) |

[Theorem J](code/recompute_J.py) | [Quadratures](reference/theorem_J_recalculation.json). Figure 3 uses the original manuscript filename. The force zero and potential zero differ.

The fixed-scale ratio is conditional on the local truncation. The static force calculation uses the specified reduced model. See the shared [root enclosures](../../scripts/root_brackets.py) and [tensor calculations](../../scripts/tensor_exact.py).

[Software release v1.2.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.2.0) · [Study manifest](figures.json) · [Collection index](../../README.md) · [MIT license](../../LICENSE)
