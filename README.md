# Causal-set dynamics

Reproduction code and numerical reference results for three studies by Shiling Yan. Each study links its figures to the Python programs and corresponding JSON data.

| Study | Computations | Command |
| --- | --- | --- |
| [Spectra](spectra/README.md) | Retarded operators, spectral gaps, sprinkling covariance and scalar fields | `python reproduce.py --topic spectra` |
| [Gravity](gravity/README.md) | Curvature locking, conformal boost integrals and static response | `python reproduce.py --topic gravity` |
| [Dynamics](dynamics/README.md) | Layered orders, Poisson fluctuations and quantum sequential growth | `python reproduce.py --topic dynamics` |

## Reproduce all ten figures

Use a virtual environment. The reference environment is CPython 3.9.7 on Windows. No TeX installation or manuscript files are required.

~~~sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# On Linux or macOS use source .venv/bin/activate instead
python -m pip install -r requirements.txt
python reproduce.py --full
~~~

The runner prints a new results directory for each invocation. Within it, each study has a figures directory for PDFs and a code directory for scripts and JSON. The [figure manifest](figures.json) records the exact filenames. The runner checks PDF headers and parses the numerical outputs. The scripts use assertions, so keep Python optimization disabled.

## Core checks

Run `python reproduce.py` for the two interval covers, [regression checks](tests/verify_repairs.py), Theorem J and [independent calculations](scripts/independent.py). The full run includes these checks. The regression suite also enumerates naturally labelled directed acyclic graphs through five vertices and groups them by transitive closure.

Compare generated files with the [reference results](reference). Floating-point quadratures can vary across platforms. The Arb checks use 768-bit arithmetic for two specified kernels. The static response uses a reduced model. The timelike bulk calculations do not determine the complete finite-volume variance.

## Additional proof checks

Run `python scripts/check_proofs.py` with the same requirements and assertions enabled. These scripts are additions to the development branch and are separate from the v1.0.1 archive.

- [Root enclosures](scripts/root_brackets.py) verifies all four reported sign intervals for the static model using 128-bit Arb arithmetic with analytic quadrature and tail bounds.
- [Tensor coefficient](scripts/tensor_exact.py) compares symbolic beta integrals with quadrature for the conditional tensor profile.
- [Angular limit](scripts/band_limit.py) samples the first-component angular calculation at fixed coordinates.
- [Identity checks](scripts/check_identities.py) tests moment arrays, spectral scaling examples, thermal reflection, conformal transfer, naturally labelled orders through six elements, the two transition equations and height-two amplitudes.

The finite examples and floating-point diagnostics do not certify the asymptotic theorems. The archived figure code is unchanged in this update.

## Citation and license

[Archived version 1.0.1](https://doi.org/10.5281/zenodo.25785357) | [Citation metadata](CITATION.cff) | [MIT license](LICENSE)

For the additional checks, also identify the exact Git commit used.
