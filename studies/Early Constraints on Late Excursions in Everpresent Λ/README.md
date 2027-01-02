# Early Constraints on Late Excursions in Everpresent Λ

This study tests whether a stationary Ornstein–Uhlenbeck driver in log four-volume can stay confined early and later produce a large excursion. The analytic certificates bound a joint event on one standardized path. A distance score is a finite-grid diagnostic without a calibrated confidence level.

## Run from the repository root

Use Python 3.9.7 with assertions enabled for the reference environment. The study can be installed without the other studies' interval arithmetic dependencies.

~~~sh
python -m pip install -r "studies/Early Constraints on Late Excursions in Everpresent Λ/requirements-reference.txt"
python reproduce.py --study "Early Constraints on Late Excursions in Everpresent Λ"
python reproduce.py --topic everpresent-lambda --full
~~~

The first run copies the eight JSON files from [reference](reference/) into a fresh results directory, regenerates the figure, recomputes rational bounds and runs diagnostics, 50 tests and negative controls. The full run adds a deterministic volume-clock trace, both distance simulations and the exploratory experiments. It compares parsed simulation summaries excluding elapsed time. These strict floating-point comparisons may differ across platforms. The program prints the path of the working copy. Its figure is figures/bounds_and_survival.pdf.

The full run checks stored stochastic grid summaries. To regenerate all ten nested grids, change into the study directory inside that **results copy** and run the following commands in order. These replace files in the copy. The refinement pass can take several minutes.

~~~sh
python -B code/simulations/volume_clock.py
python -B code/checks/grid_refinement.py
python -B code/simulations/plot_bounds_and_survival.py
python -B code/verify_all.py
~~~

## Where to check each result

| Result | Implementation |
| --- | --- |
| Frozen forcing and radiation threshold | [Positive branch](code/checks/frozen_origin.py), [negative branch](code/checks/negative_conformal.py), [threshold and inputs](code/checks/threshold_and_inputs.py) |
| Fixed parameters and memory times | [Uniform bounds](code/certificates/fixed_parameters.py), [integer enclosures](code/certificates/fixed_memory_integer.py) |
| Selection of amplitude and memory | [Amplitude](code/certificates/adaptive_amplitude.py), [joint scan](code/certificates/joint_parameter_scan.py), [independent recomputation](code/certificates/check_printed_bounds.py) |
| Distance scores | [Simulation](code/simulations/distance_screen.py), [isolated replay](code/checks/replay_distances.py) |
| Volume clock and resolution | [Clock](code/simulations/volume_clock.py), [paired grids](code/checks/grid_refinement.py), [figure](code/simulations/plot_bounds_and_survival.py) |
| Auxiliary experiments | [Background](code/exploratory/background_mcmc.py), [sensitivity](code/exploratory/sensitivity_study.py), [isolated replay](code/checks/replay_exploratory.py) |

The joint baseline numerator is 1,241,347,694 in units of 10^-16, below the stated cap of 1.25 × 10^-7. This does not give a conditional probability among early survivors. The distance replays should complete 163,996 and 157,233 baseline histories out of 240,000 for the scaled and mean rules respectively. Completion, eligibility for a score and passing the score cut are separate events. The two schemes use shared seeds.

The high-redshift auxiliary check uses the radiation and matter cone polynomial on 601, 1,201 and 2,401 nodes including both endpoints. The spectral estimates use a constant radiation barrier. Log probabilities remain available when exponentials underflow. Empty score sets have null minima. The auxiliary experiments do not enter the analytic certificates.

## Sources and citation

The compressed observables are transcribed from [Zhai and Wang, Eq. (31)](https://arxiv.org/pdf/1811.07425#page=7), [DESI DR1, Table 1](https://arxiv.org/pdf/2404.03002#page=13) and [Riess et al., Table 6](https://arxiv.org/pdf/1710.00844#page=8). The [numerical table values](reference/table_values.txt) preserve the precision used for comparison. The checks run independently of any manuscript files.

Shiling Yan, Causal-set dynamics, software release [v1.4.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.4.0). See [citation metadata](../../CITATION.cff) and the [MIT license](../../LICENSE).
