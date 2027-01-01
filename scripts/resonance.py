"""Check the six finite sizes in Fig. 1(b). Requires python-flint 0.6.0."""
from pathlib import Path
from math import comb, factorial
import json
import flint
from flint import arb, acb, ctx
if not __debug__: raise RuntimeError("Run without -O")
ctx.prec=512
print("python-flint",flint.__version__,ctx.prec,"bits")
root=Path(__file__).resolve().parents[1]
reference,=(root/"studies").glob("*/reference/cert_poset_phase_obstructions.json")
data=json.loads(reference.read_text(encoding="utf8"))["origin_h3_bpr_csg"]
assert data["N_vals"] == [50,100,180,280,400,500]
def polynomial(p):
    p=arb(p)
    return (p+arb(1)/2)*p*(p-arb(1)/2)*(-16/(3*arb(6).sqrt())-2*(p-arb(1)/2)/5-3*(p-arb(1)/2)**2/10)
# P(-1-i) = sum_{j=0}^i (-1)^j binom(i,j) f_1(j); the map is involutive.
weights=[sum((-1)**i*comb(j,i)*polynomial(-1-i) for i in range(j+1)) for j in range(6)]
assert weights[5].contains(-36)
assert (weights[0]-4/arb(6).sqrt()-arb(9)/160).contains(0)
phases=[acb(0,-arb.pi()*f/weights[0]).exp() for f in weights]
def h(m):
    return -1+sum(comb(m,j)*(-1)**j*(phases[j]-1) for j in range(1,min(5,m)+1))
columns=[h(m) for m in range(max(data["N_vals"]))]
for k,n in enumerate(data["N_vals"]):
    pure=n*(-1)**(n-1)*(2**(n-1)-2)
    bdg=[n*comb(n-1,m)*(-1)**m*(2*m-1)**(n-1-m) for m in range(1,n-1)]
    six=sum(n*comb(n-1,m)*(-1)**m*columns[m]**(n-1-m) for m in range(1,n-1))
    loss=(arb(sum(map(abs,bdg)))/abs(sum(bdg))).log()/arb(10).log()
    print("N =",n,"BDG log10(sum|terms|/|sum|)",loss.str(9))
    for key,value in [('logZ_link',arb(abs(pure))),('logZ_BDG_pi',arb(abs(sum(bdg)))),('logZ_L6s_pi',abs(six))]:
        assert value>0
        y=value.log()/arb(factorial(n)).log()
        ref=arb(str(data[key][k]))/arb(str(data['log_Nfact'][k]))
        print(" ",key,y.str(16),"abs. difference",abs(y-ref).upper().str(5))
        assert y.rad()<arb('1e-70')
        assert abs(y-ref)<arb('1e-12')
print("All 18 normalized amplitudes agree within 1e-12.")
