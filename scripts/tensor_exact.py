"""Exact tensor coefficient for the conditional profiles in the gravity study."""
from math import comb, factorial
from scipy.integrate import quad
import sympy as S
if not __debug__:
    raise RuntimeError("Enable assertions")
R=S.Rational
def scale(j):
    return R(6*(-1)**j,4**j*factorial(j)*factorial(j+1))
def terms(j):
    for k in range(j+2):
        n=2-j+k
        w=(-1)**k*comb(j+1,k)
        if n:
            yield 2*j,0,R(w,n)
            yield 2*j+n,0,-R(w,n)
        else:
            yield 2*j,1,-w

def moment(a,b,r,s):
    # Partial derivatives of B(a+1,b+1) in the polynomial exponents.
    beta=R(factorial(a)*factorial(b),factorial(a+b+1))
    H=S.harmonic
    x=H(a)-H(a+b+1)
    y=H(b)-H(a+b+1)
    if r+s==0:return beta
    if r+s==1:return beta*(x if r else y)
    return beta*(x*y-S.pi**2/6+H(a+b+1,2))
def pair(i,j):
    value=0
    for a,r,u in terms(i):
        for b,s,v in terms(j):
            same=R((-1)**(r+s)*factorial(r+s),(a+b+1)**(r+s+1))
            value+=u*v*(same+moment(a,b,r,s))
    return 2*scale(i)*scale(j)*value
a9=S.factor(4*S.pi*sum(pair(i,5-i) for i in range(1,5)))
b9=S.pi/162363801600
W9=-2*b9+3*a9
def profile(j,t):
    def D(x):
        return x**(2*j)*quad(lambda y:y**(1-j)*(1-y)**(1+j),x,1,
                          epsabs=1e-12,epsrel=1e-12)[0]
    return float(scale(j))*(D(t)+D(1-t))
direct=4*float(S.pi)*sum(quad(lambda t:profile(i,t)*profile(5-i,t),0,1,
                 epsabs=1e-23,epsrel=1e-10)[0] for i in range(1,5))
assert abs(direct/float(a9)-1)<1e-9 and float(W9)<0
for k,w in [('a9',a9),('W9',W9),('kappa',-1536*W9)]:
    print(k,S.factor(w),w.evalf(18))
print('quadrature a9',direct,'relative difference',abs(direct/float(a9)-1))
