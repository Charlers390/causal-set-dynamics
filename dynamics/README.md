# Dynamics computations

Run `python reproduce.py --topic dynamics` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_poset_phase_obstructions.py](code/verify_poset_phase_obstructions.py) | [JSON](../reference/dynamics/cert_poset_phase_obstructions.json) |
| 2 | [verify_lorentzian_decoherence_and_qsg.py](code/verify_lorentzian_decoherence_and_qsg.py) | [JSON](../reference/dynamics/cert_lorentzian_decoherence_and_qsg.json) |
| 3 | [verify_chaos_mellin_and_boost_cutoff.py](code/verify_chaos_mellin_and_boost_cutoff.py) | [JSON](../reference/dynamics/cert_chaos_mellin_and_boost_cutoff.json) |

The bulk multiplier applies to the translation-invariant profile. The full finite-diamond variance involves additional contributions.
