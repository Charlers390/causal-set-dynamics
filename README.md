# Causal-set dynamics

Research software and numerical reference data for causal-set theory by Shiling Yan. Each directory under [studies](studies/) corresponds to one manuscript. It contains the code, numerical inputs or reference outputs, and a guide to the relevant results. Manuscripts and submission files are kept separately.

## Studies

| Manuscript title and instructions | Calculations |
| --- | --- |
| [Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action](studies/Unconditional%20Variance%20Bounds%20and%20Quantitative%20Central%20Limit%20Theorems%20for%20the%204D%20Smeared%20Benincasa%E2%80%93Dowker%E2%80%93Glaser%20Action/README.md) | Variance bounds, crossing certificates and quantitative central limit theorems for the smeared BDG action |
| [Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory](studies/Spectral%20Obstructions%2C%20Sharp%20Quasianalytic%20Thresholds%2C%20and%20Discrete%20Gapped%20d%27Alembertians%20in%20Four-Dimensional%20Causal%20Set%20Quantum%20Field%20Theory/README.md) | Retarded operators, quasianalytic thresholds and discrete gapped d'Alembertians |
| [Curvature-Locking Identities and Noncompact SO⁺(1,2) Boost Infrared–Ultraviolet Mixing in Continuum-Averaged Four-Dimensional Causal Set Gravity](studies/Curvature-Locking%20Identities%20and%20Noncompact%20SO%E2%81%BA%281%2C2%29%20Boost%20Infrared%E2%80%93Ultraviolet%20Mixing%20in%20Continuum-Averaged%20Four-Dimensional%20Causal%20Set%20Gravity/README.md) | Local identities, boost integrals and static response |
| [Nonperturbative Path-Integral Obstructions, Leading Poisson Variance, and Boost-Cutoff Transitions in Four-Dimensional Causal Set Dynamics](studies/Nonperturbative%20Path-Integral%20Obstructions%2C%20Leading%20Poisson%20Variance%2C%20and%20Boost-Cutoff%20Transitions%20in%20Four-Dimensional%20Causal%20Set%20Dynamics/README.md) | Layered orders, Poisson variance, boost cutoffs and growth histories |

## Getting started

Use a virtual environment with assertions enabled. The reference environment uses CPython 3.9.7 and [pinned dependencies](requirements.txt). The interval calculations need an installation of python-flint 0.6.0 compatible with the interpreter and operating system.

~~~sh
python -m venv .venv
# PowerShell
.venv\Scripts\Activate.ps1
# On Linux or macOS use source .venv/bin/activate instead
python -m pip install --upgrade "pip>=23"
python -m pip install -r requirements.txt
python reproduce.py --list
~~~

Open a title above for its exact command. Pass the full title in double quotes after `--study`. On Windows use a short checkout path such as `D:\cst` to leave room for the full titles. The BDG command runs seven checks, including a replay of archived crossing factors. Add `--full` for all 16 checks including live recomputation at L = 95 and 100. The other three commands regenerate each study's figures and numerical outputs.

| Command | Scope |
| --- | --- |
| `python reproduce.py` | BDG fast checks, interval covers, algebraic regressions, Theorem J and independent diagnostics |
| `python reproduce.py --full` | Core checks, live BDG calculations and all ten figure programs |
| `python scripts/check_proofs.py` | Supplementary interval, tensor, angular and algebra checks |
| `python tests/verify_layout.py` | Study manifests, reference paths and documentation links |

Outputs go to a new `results/run-*/` directory. Each study writes below `studies/<full-title>/` inside that run. The BDG summary is in `code/data/`. Figure PDFs are in `figures/` and the corresponding JSON files are in `code/`. The figure runner checks that each PDF has a PDF header and each JSON file parses. Compare numerical values with the study's `reference/` directory. Floating-point quadratures can vary by platform.

## Verification

The [shared checks](scripts/) span several studies. They cover [root enclosures](scripts/root_brackets.py), the [tensor profile](scripts/tensor_exact.py), the [angular limit](scripts/band_limit.py) and [finite identities](scripts/check_identities.py). The [independent calculations](scripts/independent.py) have a [text reference](reference/independent.txt). The active interval tests need Arb. Floating-point samples alone cannot certify interval bounds or asymptotic statements.

The proof suite also checks [moment transforms and pressure](scripts/moment_checks.py), [Poisson covariance and curvature identities](scripts/covariance_curvature.py), [labelled layer polynomials](scripts/layer_polynomials.py) and [finite resonant amplitudes](scripts/resonance.py). The last two tests compare exact coefficients through six vertices and check 18 normalized log amplitudes against the archived data using integers and 512-bit ball arithmetic. These finite checks do not determine the asymptotic growth of a sum with cancellations.

The per-study guides document additional tests, mathematical assumptions and the connection between each calculation and the manuscript. The [layout guide](CONTRIBUTING.md) explains how to add a study without renumbering existing directories.

## Citation and license

S. Yan. Causal-set dynamics: research software and numerical certificates. Software, version 1.2.0. [https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.2.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.2.0)

[Citation metadata](CITATION.cff) | [MIT license](LICENSE)
