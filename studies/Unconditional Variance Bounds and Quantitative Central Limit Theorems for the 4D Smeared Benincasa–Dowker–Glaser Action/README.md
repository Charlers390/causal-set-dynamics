# Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action

Numerical companion by Shiling Yan. The [kernel package](code/bdg_fluctuations/) and [certificates](code/certificates/) evaluate bounds for Poisson sprinklings in Minkowski diamonds and cosmological past cones. The manuscript supplies the geometric arguments, asymptotic estimates and proof of uniqueness.

## Run from the collection root

~~~sh
python reproduce.py --study "Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action"
python reproduce.py --study "Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action" --full
~~~

The first command runs seven checks, including arithmetic replay of the [crossing factors](reference/crossing_logs/) at L = 95 and 100. The second runs 16 checks, including live recomputation. The L = 95 calculation uses projection orders 23 and 19 with truncation 560. Keep Python assertions enabled. The root runner isolates each run under `results/`.

## Standalone use

From this study directory install the [reference dependencies](requirements-reference.txt) and the package. Then run inside [code](code/).

~~~sh
python -m pip install --upgrade "pip>=23"
python -m pip install -r requirements-reference.txt -e .
cd code
python reproduce.py --mode fast
python -m unittest discover -s tests -v
python reproduce.py --mode full
~~~

The 54 unit tests cover identities, arithmetic and regressions. The runner writes `data/step1_verification_summary.json` inside the code directory. Keep the sibling reference directory when copying this study. Optional Numba support is available for the sparse kernels.

## Crossing certificate

The corrected certificate uses degree 72 and bounds the exponential remainder with 2R because U + V − eps v can exceed one for partially retained overlaps. The polynomial still uses R. Run `python -m certificates.cert_thm4_crossing_negative` inside the code directory. Its upper bound is −3302213/1000000.

## Provenance and citation

Imported from [bdg-fluctuations-math v1.0.1](https://github.com/Charlers390/bdg-fluctuations-math/tree/384e6437440008a0978fba4d3de1f0d0d9777a87). The collection relocates the modules, tests and crossing inputs, renames the runner and adapts the workflow. The 13 archived logs are preserved. Cite the [corrected software archive](https://doi.org/10.5281/zenodo.25523306) and identify the collection commit for this layout. The [v1.0.0 baseline](https://doi.org/10.5281/zenodo.25451705) predates the correction.

[Citation metadata](CITATION.cff) · [MIT license](LICENSE) · [Collection index](../../README.md)

## Theorem-to-certificate map



| Manuscript Result | Script(s) |
| --- | --- |
| Proposition 2.1 (BDG kernel identities) | `code/certificates/verify_identities.py` |
| Theorem 3.1 (Uniform flat lower bound, `c_flat >= 3.9e-5`) | `code/certificates/_certify_timelike.py`, `code/certificates/cert_thm1_flat_uniform.py` |
| Theorem 4.2 (Global negativity `kappa_1(L) < 0` for all `L > 0`) | `code/certificates/cert_thm2_kappa1_{origin,bridge,tail}.py` |
| Theorem 4.3 (Spacelike second-chaos constant `c_2`) | `code/certificates/cert_thm3_spacelike_c2.py`, `code/certificates/cert_thm3_plancherel_helper.py` |
| Lemma 4.4 & Theorem 4.5 (Finite crossing window `7 < L_0(1) < 95`) | `code/certificates/cert_thm4_crossing_{negative,endpoint,bulk,midpoint,combine}.py` |
| Theorem 4.6 (Numerical inputs to uniqueness, `K_* = 16/c_2^2`) | `code/certificates/cert_thm5_small_eps_uniqueness.py` |
| Lemma 5.2, Theorem 5.3 & Theorem 5.11 (Planck 2018 `LambdaCDM` & Region III CLT) | `code/certificates/cert_thm7_curved_clt.py` |
| Lemmas 5.1, 5.5--5.7, Theorem 5.4 & Theorem 5.8 (`dS_4` & general 4D GH bounds) | `code/certificates/cert_thm8_ds4_and_gh_bounds.py` |
