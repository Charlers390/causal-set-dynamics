"""Independent conformal-clock checks for Theorem 3.5.

R=M=1 fixes units, and equality occurs at A=1. The sign convention
is k=|c|/B_r>0. These finite calculations do not prove uniqueness.
"""
from math import exp, sqrt, pi
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

if __package__:
    from .frozen_origin import moments
else:
    from frozen_origin import moments


def identities():
    y, p, h, t = sp.symbols("y p h t", real=True)
    cone = 4*sp.pi/3 * sp.integrate(p**4*(y-h)**4*(t-y)**3, (y, h, t))
    assert sp.expand(cone - sp.pi*p**4*(t-h)**8/210) == 0
    r, m, b, lam, n = sp.symbols("R M b lambda noise", positive=True)
    # At a running maximum of A1/A2 the magnitude of the first
    # negative term is at least lam**2 times the second.
    diff = r + m*lam*b - lam**2*n - lam**2*(r + m*b - n)
    assert sp.expand(diff + (lam**2-1)*r + lam*(lam-1)*m*b) == 0
    print("shifted cone and running-maximum residuals = 0")


def conformal(k, start):
    # Independent variable u=log(eta), state z=A/eta and
    # G_j=eta^(-5-j) integral A(y)^4 (eta-y)^j dy.
    p0 = (1+k)**(-.5)
    c0 = k*sqrt(pi/210)
    y0 = [p0, p0**4/5, p0**4/30, p0**4/105, p0**4/280]

    def speed_sq(u, z, g3):
        return 1 + exp(u)*z - c0*z**4/sqrt(4*pi*g3/3)

    def rhs(u, y):
        z, g0, g1, g2, g3 = y
        return [sqrt(speed_sq(u,z,g3))-z, z**4-5*g0, g0-6*g1,
                2*g1-7*g2, 3*g2-8*g3]

    def at_equality(u, y):
        return exp(u)*y[0]-1

    at_equality.terminal = True
    at_equality.direction = 1
    sol = solve_ivp(rhs, (start, 4.), y0, events=at_equality,
                    method="Radau", first_step=.001, max_step=.08,
                    rtol=2e-11, atol=1e-15)
    assert sol.success and sol.status == 1 and np.all(sol.y > 0)
    z = sol.y[0]
    a = np.exp(sol.t)*z
    assert abs(a[-1]-1) < 2e-12 and np.all(np.diff(a)>0)
    # Numerical margins include the finite starting time.
    assert np.min(z-p0) >= -1e-10
    assert np.max(z-p0*np.sqrt(1+a)) <= 1e-10
    return 1-(1+a[-1])/speed_sq(sol.t[-1], z[-1], sol.y[-1,-1])


def run():
    identities()
    for k in (.045, .5, 1., 2., 4., 10.):
        x, y = [conformal(k,s) for s in (-16.,-23.)]
        z = moments(-k,-24.)
        print("k",k,"Omega at equality",x,y,z,"abs difference",abs(y-z))
        assert abs(x-y) < 2e-8 and abs(y-z) < 2e-8


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
