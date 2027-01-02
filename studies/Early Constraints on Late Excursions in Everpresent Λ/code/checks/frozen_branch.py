"""Independent fixed negative coefficient check. No new stochastic draws.
Compare an adaptive centered-moment solver with the production trapezoidal grid.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'code/simulations'))
import distance_screen as sim

R = 2.469e-5*(1 + .22710731766*3.044)
M = .143
ai = 1/10001
Br, Bm = math.sqrt(math.pi/210), math.sqrt(16*math.pi/1485)


def initial(c):
    # Expand (sqrt(R)*eta*t + M*eta**2*t**2/4)^4. This evaluates the
    # prehistory in dimensionless variables with no production quadrature.
    eta = 2*ai/(math.sqrt(R+M*ai)+math.sqrt(R))
    w = math.sqrt(R)*eta/ai
    z = M*eta**2/(4*ai)
    assert abs(w+z-1)<1e-14
    hpre = 1/(1+abs(c)/Br)
    A = eta*math.sqrt(R+M*ai)/(ai*math.sqrt(hpre))
    return np.array([A**(j+1)*math.fsum(
        math.comb(4,k)*w**(4-k)*z**k*math.factorial(4+k)*math.factorial(j)
        /math.factorial(5+j+k) for k in range(5)) for j in range(4)])


def integrate(c, tol):
    def rhs(u, y):
        a = math.exp(u)
        slope = 3+R/(R+M*a)
        h = 1+c/math.sqrt(4*math.pi*y[3]/3)
        assert h>0
        inv = h**(-.5)
        return [(j*y[j-1] if j else 1)*inv - (3-j+(j+1)*slope/2)*y[j]
                for j in range(4)]
    sol = solve_ivp(rhs,(math.log(ai),0.),initial(c),method='DOP853',
                    rtol=tol, atol=tol*1e-4)
    assert sol.success and np.all(sol.y>0)
    h = 1+c/math.sqrt(4*math.pi*sol.y[3,-1]/3)
    return 1-1/h


def run():
    data = [json.loads((root/'code/data'/p).read_text())['frozen_branch_diagnostics']
            for p in ('distances_scaled.json','distances_mean.json')]
    outputs = [sim.check_frozen_branch(n,raw=True) for n in (800,1600,3200)]
    assert sim.check_frozen_branch()==data[0]==data[1]
    print('c       Omega800        Omega1600       Omega3200       DOP853        pure_matter   grid800-adaptive  adaptive-matter  tolerance_shift')
    for i,c in enumerate((-.02,-.05,-.10,-.25)):
        raw = [block['frozen_negative_branch_checks'][i] for block in outputs]
        assert all(rec['c']==c for rec in raw)
        x,y,z = [rec['Omega_Lambda_final'] for rec in raw]
        a,b = integrate(c,1e-10),integrate(c,1e-12)
        print('%5.2f'%c, *(f'{t: .11f}' for t in (x,y,z,b,c/Bm)), *(f'{t: .4g}' for t in (x-b,b-c/Bm,a-b)))
        assert abs(a-b)<1e-8
        assert abs(x-c/Bm)<5e-4 and abs(b-c/Bm)<5e-4
        assert abs(z-b)<abs(y-b)<abs(x-b)
        for rec in raw:
            assert rec['grid_drag_lower_Mpc']<=rec['rs_drag_Mpc']<=rec['grid_drag_upper_Mpc']
    assert abs(integrate(0.,1e-12))<1e-13


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    run()
