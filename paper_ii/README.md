# Paper II computations

Run `python reproduce.py --paper II` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_curvature_locking_and_quadratic_gravity.py](code/verify_curvature_locking_and_quadratic_gravity.py) | [JSON](../reference/II/cert_curvature_locking_and_quadratic_gravity.json) |
| 2 | [verify_conformal_boost_iruv_and_ds4.py](code/verify_conformal_boost_iruv_and_ds4.py) | [JSON](../reference/II/cert_conformal_boost_iruv_and_ds4.json) |
| 3 | [verify_static_potential_spin2_and_synge.py](code/verify_static_potential_spin2_and_synge.py) | [JSON](../reference/II/cert_static_potential_spin2_and_synge.json) |

[Theorem J](code/recompute_J.py) · [Quadratures](../reference/II/theorem_J_recalculation.json). Figure 3 uses the original manuscript filename. The force zero and potential zero differ.
