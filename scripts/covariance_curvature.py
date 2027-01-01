"""Local algebra for the covariance and curvature proofs. Needs SymPy."""
import sympy as s
if not __debug__: raise RuntimeError("Run without -O")
print("SymPy",s.__version__)
u,v,t,e,b=s.symbols("u v t e b")
# Poisson moments evaluated on generating variables u,v for the polynomial indices.
# N shared mean b/e, independent means (x-b)/e and (y-b)/e.
x,y=s.symbols('x y')
f=1+e*(u-1)
g=1+e*(v-1)
exponent=s.cancel((b*(f*g-1)+(x-b)*(f-1)+(y-b)*(g-1))/e)
assert s.expand(exponent-x*(u-1)-y*(v-1)-e*b*(u-1)*(v-1))==0
for i,j in [(0,0),(1,0),(0,1)]:
    p=f**i*g**j
    assert s.expand(p-1-e*(i*(u-1)+j*(v-1)))==0
    exact=p*s.exp(e*b*(u-1)*(v-1))
    series=exact.series(e,0,6).removeO()
    for k in range(1,6):
        z=b*(u-1)*(v-1)
        assert s.expand(series.coeff(e,k)-z**k/s.factorial(k)-
                        (i*(u-1)+j*(v-1))*z**(k-1)/s.factorial(k-1))==0
print("Covariance generating identity, all admissible shifts to order five OK")
# At equal endpoints the mean generating function apart from the constant exponential is
# exp(x*(1-e)*(u+v)+x*e*u*v). Compare the falling-factorial formula.
from math import comb,factorial as fac
for i in range(7):
    for j in range(7):
        derived=s.expand((x*(1-e)+x*e*v)**i*sum((x*(1-e)*v)**k/fac(k) for k in range(j+1))).coeff(v,j)*fac(j)
        stated=sum(fac(r)*comb(i,r)*comb(j,r)*e**r*(1-e)**(i+j-2*r)*x**(i+j-r) for r in range(min(i,j)+1))
        assert s.expand(derived-stated)==0
print("Diagonal moments: 49 coefficient pairs OK")
a=s.symbols('a',positive=True)
q=s.integrate((t-1)**3/t**4,(t,1,(1+a)/2))+s.integrate((a-t)**3/t**4,(t,(1+a)/2,a))
assert s.factor(a*s.diff(q,a)-((a-1)/(a+1))**3)==0 and s.simplify(q.subs(a,1))==0
z=s.symbols('z')
w=z-z**2/3
assert (-2*(s.log(1-w)+w)-z**2).series(z,0,4).removeO()==0
assert (3/(1-w)**3).series(z,0,3).removeO()==3+9*z+15*z**2
assert s.simplify(-18*s.sqrt(3/(2*s.pi))*(-4*s.sqrt(s.pi)/(3*s.sqrt(6))))==12
assert s.simplify(8*15*3/(2*s.pi)*(4*s.pi/3))==240
R,C,G=s.symbols('R C G')
ric=(C+2*R/3-G)/2
quad=s.expand(116*R/75+12*ric/25-2*C/5)
assert s.expand(quad-(128*R/75-4*C/25-6*G/25))==0
assert -3*quad.coeff(R)/quad.coeff(C)==32
print("de Sitter volume integral, inversion, coefficients 12 and 240, conditional quadratic basis and ratio OK")
