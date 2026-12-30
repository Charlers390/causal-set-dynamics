# Causal-set dynamics

Computational companion to three studies of four-dimensional causal sets by Shiling Yan.

| Study | Calculations |
| --- | --- |
| [I](output/Papers/Paper_I_Retarded_Operators_and_Scalar_QFT/code) | Retarded scalar operators, spectral gaps and sprinkling covariance |
| [II](output/Papers/Paper_II_Causal_Set_Gravity_Boost_Mixing/code) | Conformal boost integrals, curvature coefficients and reduced static response |
| [III](output/Papers/Paper_III_Nonperturbative_Path_Integral_and_QSG/code) | Layered orders, Poisson chaos, boost cutoffs and sequential growth |

## Reproduce

Tested on Windows with CPython 3.9.7. Create a virtual environment and activate it before installing the pinned dependencies.

~~~sh
python -m pip install -r requirements.txt
python -B reproduce.py
python -B reproduce.py --full
~~~

The default run rebuilds the [Arb interval covers](output/Core/rim_cover.json), runs [algebra and finite-order tests](output/verify_repairs.py), recomputes [Theorem J](output/Core/theorem_J_recalculation.json) and writes [independent diagnostics](evidence/independent.txt). The full run also executes ten figure generators. Both commands overwrite the corresponding reference outputs. Generated PDF figures are local. Keep assertions enabled.

## Interpretation

The interval program checks the cut boundary and exterior estimates for two specific polynomial kernels at 768-bit precision. The proof connecting those checks to stability requires the analytic continuation and tail bounds in the accompanying work. For Theorem J, L6star uses coefficients 4.4 and -0.3. Its reported root depends on the subtraction convention.

Static force curves use a reduced point-source model. The timelike bulk multiplier does not give the complete variance in a finite diamond. Finite growth histories are grouped by transitive closure. Their variation and trace do not establish a measure on infinite histories.

The repository contains computational material only. Cite the commit used when reporting results.
