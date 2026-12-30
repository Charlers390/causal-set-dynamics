# Causal-set dynamics

Reproduction code and numerical reference results for three studies by Shiling Yan. Each study links its figures to the Python programs and corresponding JSON data.

| Study | Computations | Command |
| --- | --- | --- |
| [Paper I](paper_i/README.md) | Retarded operators, spectral gaps, sprinkling covariance and scalar fields | `python reproduce.py --paper I` |
| [Paper II](paper_ii/README.md) | Curvature locking, conformal boost integrals and static response | `python reproduce.py --paper II` |
| [Paper III](paper_iii/README.md) | Layered orders, Poisson fluctuations and quantum sequential growth | `python reproduce.py --paper III` |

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

## Citation and license

[Zenodo archive](https://doi.org/10.5281/zenodo.25784822) · [Citation metadata](CITATION.cff) · [MIT license](LICENSE)

Include the exact Git commit when citing a checkout. The archived release may differ from the current main branch.
