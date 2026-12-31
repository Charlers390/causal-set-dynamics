"""Independent algebra and diagnostic quadratures. Does not import archive code."""
from pathlib import Path
import sympy as S
from math import pi,sin,cos,log,sqrt,exp
from scipy.integrate import quad
from scipy.optimize import brentq
from itertools import product
from collections import defaultdict
logfile=[]
def out(*args):logfile.append(' '.join(map(str,args)))
p,x,t=S.symbols('p x t', real=True)
R=S.Rational
P=(p+R(1,2))*p**2*(p-R(1,2))
Q=P
for j in range(4,-1,-1):
 b=S.expand(Q).coeff(p,j)
 out('spectral-obstructions polynomial q_'+str(j+1)+'/C =',b)
 Q=S.expand(Q-b*S.rf(p+2,j))
assert Q==0
out('P(-2)',P.subs(p,-2),'Pprime(1/2)',P.diff(p).subs(p,R(1,2)))
out('4D Euclidean Bessel integral int u^6 K1 =',2**5*S.gamma(4)*S.gamma(3))
out('curvature-locking Kerr M=1 a=.5')
rp=1+sqrt(.75)
for c in [0,1]:out('cos theta',c,'C^2',48*((rp-0.5j*c)**-6).real)
for m in range(6):
 f=S.factorial
 h=lambda j:1/(f(j)*S.rf(3,j))
 cm=72*(-R(1,4))**m*f(m+2)**2/f(2*m+5)*sum(h(j)*h(m-j) for j in range(m+1))
 out('curvature-locking uJ3 / pi term',m,cm)
 if m>=3:
  a=R(m-1,2)
  out('ratio after restoring missing length, divided by pi',-8*cm*(a+2)*(a+1)*2**(2*m)*f(m-1)*f(m))
for B in [40,80]:
 def vals(rho):
  def q(g):return 2/pi*quad(lambda u:g(u)/(1+u**7),0,B,epsabs=2e-13,epsrel=2e-13,limit=500)[0]
  return q(lambda u:sin(u*rho)/u if u else rho),q(lambda u:cos(u*rho))
 for i in [0,1]:
  def obj(r):
   a,b=vals(r)
   return a-i*r*b-.25
  root=brentq(obj,.05,3)
  out('curvature-locking cutoff',B,'potential/force'[10*i:10*i+9],'root',root,'I,Iprime',vals(root))
out('path-integral-obstructions floor',log(1+exp(-1))/4,log(2)/4)
a=-R(3,4)+S.I*t
F=lambda z:-3/((z+1)*(2*z+1)*(2*z+3))
M=1+2*F(a)+F(a)*F(a+1)
v=S.factor(S.cancel(M*M.conjugate()-1)).subs(t**2,x/16)
v=S.factor(v)
out('path-integral-obstructions excess',v,'peak',v.subs(x,0)+1)
out('derivative',S.factor(v.diff(x)))
assert v.subs(x,0)+1==R(808201,1225)
for b in [0.1,.01,.001]:out('path-integral-obstructions retained upper fraction',b,6*b*b-8*b**3+3*b**4)
for z in [1j,1+1j,1]:
 p=z/(1+z);q=1/(1+z)
 amps=defaultdict(complex)
 for i,j,k in product([0,1],repeat=3):
  amps[i,j,k or (i and j)]+=p**(i+j+k)*q**(3-i-j-k)
 for power in [1,2]:
  out('path-integral-obstructions N=3 z',z,'p-norm power',power,'edge',(abs(p)**power+abs(q)**power)**3,'poset',sum(abs(m)**power for m in amps.values()))
for n in [10,100,1000,10000]:
 ratio=exp(sum(log((1+j)/sqrt(1+j*j)) for j in range(1,n)))
 out('path-integral-obstructions tau product N',n,ratio,'product/N',ratio/n)
out('limit',sqrt(pi/((exp(pi)-exp(-pi))/2)))
s='\n'.join(logfile)+'\n'
(Path(__file__).resolve().parents[1]/'evidence/independent.txt').write_text(s,encoding='utf8')
print(s)
