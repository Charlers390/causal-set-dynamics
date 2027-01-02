"""Reference clock and survival bounds. Integration here uses ordinary floating point."""
from pathlib import Path
from math import asin, erfc, exp, log, pi, sqrt
import json
from scipy.integrate import quad
import sys
_SIM_DIR = str(Path(__file__).resolve().parents[1] / "simulations")
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
import volume_clock as vc

def reference(a):
    def eta(y):
        return 2*y/(sqrt(vc.R+vc.M*y)+sqrt(vc.R))
    def integrand(u):
        y=u*a
        return a*y**4*(eta(a)-eta(y))**3/sqrt(vc.R+vc.M*y)
    return 4*pi/3*quad(integrand,0,1,epsabs=0,epsrel=2e-13)[0]

def bounds():
    v0=reference(vc.A)
    v1=reference(1.)
    S=log(v1/v0)
    p=sqrt(v0)*(vc.R+vc.M*vc.A)/vc.A**4
    return dict(V_i=v0,V_target=v1,S_ref=S,p_i=p,
                survival_lower_by_tau={str(t):asin(exp(-S/t))/pi for t in (1,4)},
                initial_failure_by_alpha={str(a):.5*erfc(p/a/sqrt(2)) for a in (.06,.1)})

if __name__=='__main__':
    out=bounds()
    print(out)
    (Path(__file__).resolve().parents[1] / 'data' / 'reference_cone.json').write_bytes((json.dumps(out,indent=2,allow_nan=False)+'\n').encode('utf-8'))
