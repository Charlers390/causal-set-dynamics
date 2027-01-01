# Nonperturbative Path-Integral Obstructions, Leading Poisson Variance, and Boost-Cutoff Transitions in Four-Dimensional Causal Set Dynamics

Run `python reproduce.py --study "Nonperturbative Path-Integral Obstructions, Leading Poisson Variance, and Boost-Cutoff Transitions in Four-Dimensional Causal Set Dynamics"` from the repository root. Each run writes figures and JSON into a new subdirectory of `results/`.

| Figure | Generator | Reference data |
|---|---|---|
| 1 | [verify_poset_phase_obstructions.py](code/verify_poset_phase_obstructions.py) | [JSON](reference/cert_poset_phase_obstructions.json) |
| 2 | [verify_lorentzian_decoherence_and_qsg.py](code/verify_lorentzian_decoherence_and_qsg.py) | [JSON](reference/cert_lorentzian_decoherence_and_qsg.json) |
| 3 | [verify_chaos_mellin_and_boost_cutoff.py](code/verify_chaos_mellin_and_boost_cutoff.py) | [JSON](reference/cert_chaos_mellin_and_boost_cutoff.json) |

The bulk multiplier applies to the translation-invariant profile. The full finite-diamond variance involves additional contributions.

The finite order sums can exhibit cancellations across ranks. Fixed-separation geometric overlap is only one input to the variance calculation. See the [angular check](../../scripts/band_limit.py).

[Software release v1.2.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.2.0) · [Study manifest](figures.json) · [Collection index](../../README.md) · [MIT license](../../LICENSE)
