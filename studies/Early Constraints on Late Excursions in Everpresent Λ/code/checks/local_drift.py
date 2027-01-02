"""Node-level drift diagnostic for the fixed initial cone. No fitted parameters."""
import sys, math
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code/simulations'))
import distance_screen as sim
z,w = hermgauss(40)
z *= math.sqrt(2)
w /= math.sqrt(math.pi)
class Innovations:
    def __init__(self,x):
        self.stream=iter([np.full_like(z,x),z])
    def standard_normal(self,n):
        assert n==len(z)
        return next(self.stream)
def evaluate(tau,alpha,x,step,second):
    a=1/10001
    m=np.full_like(z,.143)
    eta,j0,j1,j2,_,V=[v[0] for v in sim._init_pregrid_volume_gl16(a,m)]
    D=(sim.OMEGA_RAD_H2+.143*a)/a**4*math.sqrt(V)+alpha*x
    H=math.sqrt(D/math.sqrt(V))
    ell=4*math.pi*(eta*eta*j0-2*eta*j1+j2)/(a*H*V)
    u=math.log(a)+np.array([0,step])
    hh,ok,frac,_,vol=sim.simulate_coupled_batch(u,m,np.full_like(z,.02237),
        alpha,tau,'M1_Sorkin' if tau==2 else 'M2_OU',Innovations(x),return_volume=True,predictable=not second)
    assert ok.all()
    Xend=frac*(hh[:,-1]/100)**2*np.sqrt(vol)/alpha
    return float(w@(Xend-x)/step),-x*ell/tau,-alpha*ell/(4*tau*D)

import json
import mpmath as mp

def moment(a,j):
    """Integral of a(y)^4 (eta-y)^j dy on the reference cone."""
    eta=2*a/(mp.sqrt(R+M*a)+mp.sqrt(R))
    return mp.fsum(mp.binomial(4,k)*mp.sqrt(R)**(4-k)*(M/4)**k
                   *eta**(5+k+j)*mp.beta(5+k,j+1) for k in range(5))

def check_reference():
    data=json.loads((Path(__file__).resolve().parents[2]/'code/data/reference_cone.json').read_text())
    S=mp.log(moment(1,3)/J[3])
    p=mp.sqrt(V)*F(A)
    def agree(y,x):
        assert abs(y-x)<mp.mpf('5e-13')*abs(y), (y,x)
    agree(V,data["V_i"])
    agree(mp.exp(S)*V,data["V_target"])
    agree(S,data["S_ref"])
    agree(p,data["p_i"])
    for t in (1,4):
        agree(mp.asin(mp.exp(-S/t))/mp.pi,data["survival_lower_by_tau"][str(t)])
    for a in ('0.06','0.1'):
        agree(mp.erfc(p/mp.mpf(a)/mp.sqrt(2))/2,data["initial_failure_by_alpha"][a])
    print('reference V_i V_target S_ref p_i',*(mp.nstr(x,18) for x in (V,V*mp.exp(S),S,p)))

def independent(tau,alpha,x,n):
    """Localized 40-point diagnostic. Check all quadrature nodes are interior."""
    tau,alpha,x=(mp.mpf(str(u)) for u in (tau,alpha,x))
    h=mp.mpf(2)**(-n)
    b=A*mp.exp(h)
    H=mp.sqrt(F(A)+alpha*x/mp.sqrt(V))
    D=mp.sqrt(V)*H**2
    ell=4*mp.pi*J[2]/(A*H*V)
    def clock(end):
        d=h*(1/(A*H)+1/(b*end))/2
        dv=4*mp.pi/3*(3*J[2]*d+3*J[1]*d**2+(J[0]+h*A**3/(2*H))*d**3)
        return mp.log1p(dv/V)
    pilot=clock(H*mp.sqrt(F(b)/F(A)))
    def endpoint(z):
        value=F(b)+alpha*(x*mp.exp(-pilot/tau)+mp.sqrt(-mp.expm1(-2*pilot/tau))*z)/mp.sqrt(V*mp.exp(pilot))
        assert value>0
        return mp.sqrt(value)
    mean=clock(endpoint(0))
    def inc(d,z):
        return x*mp.expm1(-d/tau)+mp.sqrt(-mp.expm1(-2*d/tau))*z
    old=mp.fsum(weight*inc(clock(endpoint(z)),z) for z,weight in nodes)/h
    return tuple(float(t) for t in (inc(pilot,0)/h,inc(mean,0)/h,old,-x*ell/tau,-alpha*ell/(4*tau*D)))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    mp.mp.dps=70
    M=mp.mpf('.143')
    R=mp.mpf('2.469e-5')*(1+mp.mpf('0.22710731766')*mp.mpf('3.044'))
    A=mp.mpf(1)/10001
    F=lambda a:(R+M*a)/a**4
    J=[moment(A,j) for j in range(4)]
    V=4*mp.pi*J[3]/3
    check_reference()
    xx,ww=mp.gauss_quadrature(40,'hermite')
    nodes=[(mp.sqrt(2)*u,w/mp.sqrt(mp.pi)) for u,w in zip(xx,ww)]
    print('tau alpha x log2invstep scaled mean feedback target extra max_solver_error')
    for t,alpha,x in [(4.,.1,0.),(1.,.06,-.25),(2.,.06,.30)]:
        for n in [13,15,17,19,30]:
            p,m,f,target,extra=independent(t,alpha,x,n)
            error='-'
            if n<=19:
                a,u,v=evaluate(t,alpha,x,2.**-n,False)
                b,_,_=evaluate(t,alpha,x,2.**-n,True)
                diff=max(abs(p-a),abs(m-b),abs(u-target),abs(v-extra))
                assert diff<2e-7, (t,n,diff)
                error=f'{diff:.3g}'
            else:
                assert max(abs(p-target),abs(m-target),abs(f-target-extra)) < 2e-8
            print(t,alpha,x,n,*(f'{v:.10f}' for v in (p,m,f,target,extra)),error)
