# Causal-set dynamics

Research software and numerical reference data for causal-set theory by Shiling Yan. Each directory under [studies](studies/) corresponds to one manuscript. It contains the code, numerical inputs or reference outputs, and a guide to the relevant results. Manuscripts and submission files are kept separately.

## Studies

| Manuscript title and instructions | Calculations |
| --- | --- |
| [Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action](studies/Unconditional%20Variance%20Bounds%20and%20Quantitative%20Central%20Limit%20Theorems%20for%20the%204D%20Smeared%20Benincasa%E2%80%93Dowker%E2%80%93Glaser%20Action/README.md) | Variance bounds, crossing certificates and quantitative central limit theorems for the smeared BDG action |
| [Spectral Positivity and Gaps in Causal Set Field Theory](studies/Spectral%20Positivity%20and%20Gaps%20in%20Causal%20Set%20Field%20Theory/README.md) | Retarded operators, quasianalytic thresholds and discrete gapped d'Alembertians |
| [Boost-Induced Infrared Sensitivity in Causal Set Gravity](studies/Boost-Induced%20Infrared%20Sensitivity%20in%20Causal%20Set%20Gravity/README.md) | Local identities, boost integrals and static response |
| [Phase Transitions and Action Fluctuations in Causal Set Dynamics](studies/Phase%20Transitions%20and%20Action%20Fluctuations%20in%20Causal%20Set%20Dynamics/README.md) | Layered orders, Poisson variance, boost cutoffs and growth histories |
| [Early Constraints on Late Excursions in Everpresent Λ](studies/Early%20Constraints%20on%20Late%20Excursions%20in%20Everpresent%20%CE%9B/README.md) | OU confinement, expansion on the volume clock and acoustic distance diagnostics |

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

Run `python reproduce.py --topic everpresent-lambda` for the new study. Use a stable topic command such as `python reproduce.py --topic spectra`, `--topic gravity` or `--topic dynamics`. Open a title above for its full command. Pass the full title in double quotes after `--study`. On Windows use a short checkout path such as `D:\cst` to leave room for the full titles. The BDG command runs seven checks, including a replay of archived crossing factors. Add `--full` for all 16 checks including live recomputation at L = 95 and 100. The spectra, gravity and dynamics commands regenerate each study's figures and numerical outputs.

| Command | Scope |
| --- | --- |
| `python reproduce.py` | Everpresent Lambda certificates, BDG fast checks, interval covers, algebraic regressions, Theorem J and independent diagnostics |
| `python reproduce.py --full` | Core checks, live BDG calculations all figure programs and the Lambda distance and exploratory replays |
| `python scripts/check_proofs.py` | Supplementary interval, tensor, angular and algebra checks |
| `python tests/verify_layout.py` | Study manifests, reference paths and documentation links |

Outputs go to a new `results/run-*/` directory. Each study writes below `studies/<full-title>/` inside that run. The Lambda study writes a PDF under its figures directory and copies reference data to code/data/. The BDG summary is in `code/data/`. For spectra, gravity and dynamics, figure PDFs are in `figures/` and the corresponding JSON files are in `code/`. The figure runner checks that each PDF has a PDF header and each JSON file parses. Compare numerical values with the study's `reference/` directory. Floating-point quadratures can vary by platform.

## Verification

The [shared checks](scripts/) span several studies. They cover [root enclosures](scripts/root_brackets.py), the [tensor profile](scripts/tensor_exact.py), the [angular limit](scripts/band_limit.py) and [finite identities](scripts/check_identities.py). The [independent calculations](scripts/independent.py) have a [text reference](reference/independent.txt). The active interval tests need Arb. Floating-point samples alone cannot certify interval bounds or asymptotic statements.

The proof suite also checks [moment transforms and pressure](scripts/moment_checks.py), [Poisson covariance and curvature identities](scripts/covariance_curvature.py), [labelled layer polynomials](scripts/layer_polynomials.py) and [finite resonant amplitudes](scripts/resonance.py). The last two tests compare exact coefficients through six vertices and check 18 normalized log amplitudes against the archived data using integers and 512-bit ball arithmetic. These finite checks do not determine the asymptotic growth of a sum with cancellations.

The per-study guides document additional tests, mathematical assumptions and the connection between each calculation and the manuscript. The [layout guide](CONTRIBUTING.md) explains how to add a study without renumbering existing directories.

## Citation and license

Release [v1.4.0](https://github.com/Charlers390/causal-set-dynamics/releases/tag/v1.4.0) adds the Everpresent Lambda study.

The following earlier archive covers the four studies preceding Everpresent Lambda.

S. Yan. Causal-set dynamics: research software and numerical certificates. Zenodo, software, version 1.2.0, 2027. [https://doi.org/10.5281/zenodo.25855819](https://doi.org/10.5281/zenodo.25855819)

[Citation metadata](CITATION.cff) | [MIT license](LICENSE)
