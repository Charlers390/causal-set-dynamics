"""Rigorous enclosures of the two point-source response roots (python-flint)."""
from flint import arb,ctx
from fractions import Fraction as Q
if not __debug__:raise RuntimeError("Assertions required")
ctx.prec=160
# Exact elementary comparisons used in the all-radius proof
l=Q(314,100); u=Q(22,7)
x=2*l/7
assert x-x**3/6+x**5/120-x**7/5040>Q(39,50)>Q(54,25)**2/6
x=Q(89,50)
assert x**3/9-x**5/150>Q(1,2)
assert l/2-1-Q(5,2)/(2*l)**2>Q(1,2)
assert u*(1+Q(89,108)**7)<4
# Analytic in the complex disk |z-x|<=2/25 around every x>=0.
# |1+z^7| >= [2-(1+2/25)^7]*(1+x^7).  For rho<=1.5,
# |sin(rho*z)/z|+rho*|cos(rho*z)| <= 3 exp(3/25).
radius=arb(2)/25
assert 3*(3*radius/2).exp()/(2-(1+radius)**7)<13
A=24
N=131072
step=arb(A)/N
# Composite Simpson with fourth derivative from Cauchy's inequality.
quad_err=A*step**4*24*13/(180*radius**4)
def sign_at(n,force,lo,hi):
    rho=arb(n)/10000000
    assert 0<rho<arb(3)/2
    # Positive sign means 4I-1 or 4Q-1 is positive.
    total=arb(0) if force else rho
    for j in range(1,N+1):
        v=step*j
        s,c=(rho*v).sin_cos()
        val=s/v
        if force: val-=rho*c
        total+=(1 if j==N else (4 if j%2 else 2))*val/(1+v**7)
    tail=arb(1)/(7*A**7)+(rho/(6*A**6) if force else 0)
    assert 8*10**6*(quad_err+tail)/arb.pi() < (arb("0.0063") if force else arb("0.0030"))
    result=8*(step*total/3+arb(0,quad_err+tail))/arb.pi()-1
    print("force" if force else "potential",n,"/10^7",result,flush=True)
    assert lo < 10**7*result < hi and lo*hi > 0
# Signed bounds in units of 10^(-7), including both error contributions.
for args in [(3838035,False,-13,-11),(3838045,False,12,15),
             (14855755,True,-7,-5),(14855765,True,9,13)]:
    sign_at(*args)
print("Arb root brackets PASS")
