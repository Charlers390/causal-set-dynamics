"""Regression checks for the sharp frozen threshold and distance inputs."""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulations'))
import distance_screen as sim


def frozen_envelopes():
    x, v, d = sp.symbols('x v d', positive=True)
    # A nonconstant test family sqrt(Y(ax)) = b + d*x.
    b, r, m, c, s, br = sp.symbols('b R M c S B_r', positive=True)
    interior = sp.integrate(b+d*v, (v,x,1))
    # Q^2 / B_r^2, using B_r^2 = pi/210.
    normalized = sp.expand(280*sp.integrate(x**4*(b+d*x)*interior**3,(x,0,1)))
    assert normalized.subs(d,0) == b**4
    for gap in (normalized-b**4, (b+d)**4-normalized):
        assert all(z > 0 for z in sp.Poly(gap,b,d).coeffs())
    # The rational map is increasing in Q and decreasing in the background.
    q = sp.Symbol('Q', positive=True)
    f = q/((r+m)*q+c)
    assert sp.simplify(f.diff(q)-c/((r+m)*q+c)**2) == 0
    assert sp.simplify(f.diff(m)+f**2) == 0
    # At the critical coefficient the upper-envelope deficit is strictly positive.
    diff = s-f.subs({q: br*s, c: br, m: 0})
    assert sp.simplify(diff-r*s*s/(1+r*s)) == 0
    print("Normalized cone polynomial", normalized)
    print("Critical deficit", sp.factor(diff))


def observations():
    # Zhai & Wang, arXiv:1811.07425, Eq. (31) and covariance just below it.
    # Start with the full flat-universe covariance before marginalizing n_s.
    flat = np.array([
        [1598.9554,17112.007,-36.311179,-1122.4683],
        [17112.007,811208.45,-494.79813,-11925.120],
        [-36.311179,-494.79813,2.1242182,23.779841],
        [-1122.4683,-11925.120,23.779841,1725.4040]])*1e-8
    np.testing.assert_array_equal(sim.CMB_MEAN,[1.74963,301.80845,.02237])
    np.testing.assert_array_equal(sim.CMB_COV, flat[:3,:3])
    precision = np.linalg.solve(flat,np.eye(4))
    marginal = precision[:3,:3]-np.outer(precision[:3,3],precision[3,:3])/precision[3,3]
    np.testing.assert_allclose(marginal,sim.CMB_INV_COV,rtol=2e-12,atol=1e-10)
    # DESI 2024 VI, arXiv:2404.03002, Table 1. Each tuple is keyed by redshift.
    paired = {
        .510: (13.62,.25,20.98,.61,-.445), .706: (16.85,.32,20.08,.60,-.420),
        .930: (21.71,.28,17.88,.35,-.389), 1.317: (27.79,.69,13.82,.42,-.444),
        2.330: (39.71,.94,8.52,.17,-.477)}
    assert len(sim.DESI_2D_BLOCKS)==5 and {z:tuple(row) for z,*row in sim.DESI_2D_BLOCKS}==paired
    assert sorted(sim.DESI_DV_POINTS)==[(.295,7.93,.15),(1.491,26.07,.67)]
    # Riess et al., arXiv:1710.00844, Table 6. Use the inverse-rate column.
    np.testing.assert_array_equal(sim.SN_Z,[.07,.2,.35,.55,.9,1.5])
    np.testing.assert_array_equal(sim.SN_INV_E_OBS,[1.003,.901,.887,.732,.656,.342])
    err = np.array([.023,.017,.029,.033,.052,.079])
    lower = np.eye(6)
    lower[np.tril_indices(6,-1)]=[.39,.53,-.14,.37,.37,-.16,.01,-.08,.17,-.39,-.02,-.08,-.07,.15,-.19]
    cov = np.outer(err,err)*(lower+lower.T-np.eye(6))
    np.testing.assert_array_equal(sim.SN_COV,cov)
    np.testing.assert_allclose(sim.SN_INV_COV@cov,np.eye(6),atol=2e-14)
    print("Flat CMB marginal, seven BAO blocks and six correlated inverse rates matched.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    frozen_envelopes()
    observations()
