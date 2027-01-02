"""Two deterministic diagnostics for the frozen equation, independent of saved data.

Use y=Ma/R in [0,1], so y=1 is matter-radiation equality. These diagnostics do not certify continuum error.
The iteration here only tests a subset of the range of Theorem 3.5.
"""
import math
from fractions import Fraction as Q

import numpy as np
from scipy.integrate import solve_ivp


BR = math.sqrt(math.pi / 210)


def barrier(k):
    """A dimensionless lower bound delta for |c|/B_r=k>0, in exact arithmetic."""
    k = Q(k)
    assert k > 0
    delta = min(Q(1, 4), 1 / (2 * (1 + k)), (Q(3, 32) / k**2)**2)
    assert 0 < delta < min(Q(1, 2), 1 / (1 + k))
    assert 36 > 32**2 * k**4 * delta
    return delta


def integral_iteration(k, n):
    """Signed k=c/B_r. Interpolate log(H^2/F), using two positive quadrature rules."""
    assert -.5 < k < 1
    y = np.linspace(0., 1., n + 1)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    x, w = (nodes + 1) / 2, weights / 2
    t = x[:, None] + (1 - x[:, None]) * x[None, :]
    yx = y[:, None] * x
    yt = y[:, None, None] * t
    # U_a(t)/t^2 = sqrt((1+y)/(1+yt)). Include x^4 in the outer rule.
    inner = np.sqrt((1+y[:, None, None]) / (1+yt)) * (1-x[:, None]) * w
    outer = np.sqrt((1+y[:, None]) / (1+yx)) * x**4 * w
    z = np.full_like(y, -math.log1p(-k))
    rate = k if k >= 0 else -k/(1+k)
    last = math.inf
    for _ in range(300):
        radius = (inner * np.exp(-.5*np.interp(yt, y, z))).sum(axis=2)
        cone = np.sqrt((4*math.pi/3)*(outer*np.exp(-.5*np.interp(yx, y, z))*radius**3).sum(axis=1))
        new = np.log1p(k*BR/cone)
        step = np.max(np.abs(new-z))
        assert math.isinf(last) or step <= rate*last + 2e-14
        assert abs(new[0]+math.log1p(-k)) < 1e-12
        if k >= 0:
            assert new.min() >= -1e-14 and new.max() <= -math.log1p(-k)+1e-12
        else:
            assert new.max() <= 1e-14 and new.min() >= math.log1p(k)-1e-12
        z, last = new, step
        if step < 1e-13:
            return -math.expm1(-z[-1])
    raise AssertionError("integral iteration did not settle")


def moments(k, start):
    """Start at log(y)=start with the limiting radiation moments, integrate to equality."""
    initial = [math.factorial(4)*math.factorial(j)/math.factorial(5+j)
               * (1-k)**((j+1)/2) for j in range(4)]

    def rhs(u, p):
        slope = 3 + 1/(1+math.exp(u))
        ratio = 1 + k*BR/math.sqrt(4*math.pi*p[3]/3)
        assert ratio > 0
        return [(1 if j == 0 else j*p[j-1])/math.sqrt(ratio)
                - (3-j+(j+1)*slope/2)*p[j] for j in range(4)]

    sol = solve_ivp(rhs, (start, 0.), initial, method="DOP853", first_step=.01, max_step=.1,
                    rtol=2e-12, atol=1e-15)
    assert sol.success
    ratio = 1 + k*BR/math.sqrt(4*math.pi*sol.y[3,-1]/3)
    return 1-1/ratio


def run():
    for k in (Q(1, 100), Q(49, 100), Q(1, 2), Q(1), Q(3), Q(100)):
        print("negative |c|/Br", k, "delta", barrier(k))
    for k in (-.45, -.1, 0., .045, .5, .9):
        coarse, fine = (integral_iteration(k, n) for n in (160, 640))
        first, second = (moments(k, start) for start in (-18., -26.))
        print("c/Br", k, "Omega at equality", coarse, fine, first, second,
              "fine discrepancy", abs(fine-second))
        assert abs(first-second) < 1e-9
        assert abs(fine-second) < 2e-6
        assert abs(fine-second) <= abs(coarse-second) + 1e-11


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
