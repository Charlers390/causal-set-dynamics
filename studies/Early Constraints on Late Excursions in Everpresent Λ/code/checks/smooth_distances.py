"""Independent scalar quadrature at a smooth fiducial point for comparison with the screen.
Uses the same public compressed inputs. No stochastic path is fitted here.
Run from the revision root with python -B code/checks/smooth_distances.py.
"""
from pathlib import Path
import sys
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import block_diag

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "code" / "simulations"))
import distance_screen as data

h, m, b = .674, .143, .02237
gamma = 2.469e-5
rad = gamma*(1+.22710731766*3.044)
lam = h*h-m-rad
light = 299792.458
a0 = 1/10001
ast, ad = 1/1090.92, 1/1060.94

def HH(a):
    return 100*math.sqrt(rad+m*a+lam*a**4)/(a*a)

def optical(a):
    return light/(100*math.sqrt(rad+m*a+lam*a**4))

def integrate(f, lo, hi):
    return quad(f, lo, hi, epsabs=1e-11, epsrel=2e-13)[0]

def sound(a):
    def c(x):
        return 1/math.sqrt(3*(1+3*b*x/(4*gamma)))
    pre = integrate(lambda x: c(x)*light/(100*math.sqrt(rad+m*x)), 0, a0)
    return pre + integrate(lambda x: c(x)*optical(x), a0, a)

def distance(a):
    return integrate(optical,a,1)

def quadratic(delta, cov):
    y = np.linalg.solve(np.linalg.cholesky(cov), delta)
    return float(y@y)

rs, rd, dm = sound(ast), sound(ad), distance(ast)
cmb = [100*math.sqrt(m)*dm/light, math.pi*dm/rs,b]
cmb_score = quadratic(cmb-data.CMB_MEAN, data.CMB_COV)
res, blocks = [], []
for z, x, sx, y, sy, corr in data.DESI_2D_BLOCKS:
    a = 1/(1+z)
    res += [distance(a)/rd-x, light/HH(a)/rd-y]
    blocks.append([[sx*sx,sx*sy*corr],[sx*sy*corr,sy*sy]])
for z, x, sx in data.DESI_DV_POINTS:
    a = 1/(1+z)
    res.append((z*distance(a)**2*light/HH(a))**(1/3)/rd-x)
    blocks.append([[sx*sx]])
bao_score = quadratic(res,block_diag(*blocks))
sn = np.array([HH(1)/HH(1/(1+z)) for z in data.SN_Z])
sn_score = quadratic(sn-data.SN_INV_E_OBS,data.SN_COV)
joint = cmb_score+bao_score+sn_score
ref = np.array([rs,rd,cmb_score,bao_score,sn_score,joint])
print("nodes rs_star rs_drag CMB BAO SN joint")
print("quad",*(f"{t:.10f}" for t in ref))
for n in (400,800,1600,6401,25601):
    u = np.linspace(-math.log(10001),0,n)
    history = np.array([[HH(math.exp(x)) for x in u]])
    row = data.compute_screen_observables(u,history,np.array([m]),np.array([b]))
    vals = np.array([row[k][0] for k in ('rs_star','rs_drag','chi2_cmb','chi2_bao','chi2_sn','chi2_total')])
    print(n,*(f"{t:.10f}" for t in vals))
    if n==25601:
        np.testing.assert_allclose(vals,ref,rtol=0,atol=0.0001)
print("PASS")
