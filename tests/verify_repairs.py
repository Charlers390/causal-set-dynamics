"""Regression tests independent of the figure generators. Run without -O."""
import sympy as S
from math import comb,pi,sin
from pathlib import Path
from collections import defaultdict
import json
if not __debug__:raise RuntimeError("Do not disable assertions")
root=Path(__file__).resolve().parent
p=S.Symbol('p')
R=S.Rational
for u,v in [(R(14,5),-R(1,5)),(R(22,5),-R(3,10))]:
    P=(p+R(1,2))*p*(p-R(1,2))*(-16/(3*S.sqrt(6))+(u+16*v)*(p-R(1,2))+v*(p-R(1,2))**2)
    assert all(P.subs(p,t)==0 for t in [-R(1,2),0,R(1,2)])
    assert S.simplify(P.diff(p).subs(p,R(1,2))+8/(3*S.sqrt(6)))==0
    Q=S.expand(P)
    for n in range(5,-1,-1):
        d=Q.coeff(p,n)
        if n>3:assert d==(u if n==4 else v)
        Q=S.expand(Q-d*S.rf(p+1,n))
    assert Q==0
    assert -3*P.diff(p).subs(p,0)<0
# The runner copies this file alongside a newly generated certificate.
# A standalone checkout contains only the archived reference by default.
generated = root.parent / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/code/rim_cover.json"
reference = root.parent / "studies/Spectral Obstructions, Sharp Quasianalytic Thresholds, and Discrete Gapped d'Alembertians in Four-Dimensional Causal Set Quantum Field Theory/reference/rim_cover.json"
rim_path = generated if generated.exists() else reference
if not rim_path.is_file():
    raise FileNotFoundError(f"Missing interval cover. Checked {generated} and {reference}")
print('Checking interval cover:', rim_path.relative_to(root.parent))
covers = json.loads(rim_path.read_text(encoding='utf8'))
assert set(covers) == {'L6', 'L6star'}, 'Missing or unexpected kernels'
for name,row in covers.items():
    assert row['radius'] == {'L6': 64, 'L6star': 80}[name]
    assert row['first_omitted'] >= 320 and row['intervals']
    last=0
    for l,r,kind,end in row['intervals']:
        assert l==last and l<r and kind in ('B>0','B<0','Re/s<0')
        assert kind!='Re/s<0' or l>0
        last=r
    assert last==row['radius']
    print(name,'closed interval cover',len(row['intervals']),last)
f=S.factorial
def beta(a,b):return f(a-1)*f(b-1)/f(a+b-1)
h=lambda j:1/(f(j)*S.rf(3,j))
for m in range(6):
    a=72*(-R(1,4))**m*beta(m+3,m+3)*sum(h(j)*h(m-j) for j in range(m+1))
    b=sum(comb(m+1,j)*beta(j+1,7-j)*beta(m+2-j,m+3) for j in range(m+2))/beta(m+3,m+3)
    assert a==[R(12,5),-R(3,35),R(1,720),-R(1,73920),R(1,11182080),-R(1,2322432000)][m]
    if m<5:assert a*b==[R(10,7),-R(3,35),R(1,320),-R(11,100800),R(131,25804800)][m]
    print('window',m,a,b)
assert 2/(21*sin(3*pi/7))<.25<2/7*(1/sin(pi/7)-.5/sin(3*pi/7))
A=lambda a:-3/((a+1)*(2*a+1)*(2*a+3))
B=R(3,8)*(1/(p+R(1,2))-8/(p+1)+6/(p+R(3,2))**2+8/(p+2)-1/(p+R(5,2)))
assert S.cancel(B-A(p)*A(p+1))==0
assert (1+2*A(-R(3,4))+B.subs(p,-R(3,4)))**2==R(808201,1225)
x,y=S.symbols('x y',positive=True)
assert 24*S.integrate((y-x)**2*(x*y)**2,(x,0,y),(y,0,1))==R(1,10)
assert S.expand_log(S.integrate(x/y**4,(x,0,y**2))+S.integrate(1/x,(x,y**2,1)))==R(1,2)-2*S.log(y)
print("Mellin multiplier, 4-mark expectation and integrable cap verified")
for N in range(2,6):
    edges=[(i,j) for j in range(N) for i in range(j)]
    m=len(edges)
    groups=defaultdict(list)
    for mask in range(1<<m):
        E={e for b,e in enumerate(edges) if (mask>>b)&1}
        raw=len(E)
        for k in range(N):
            E.update({(i,j) for i,j in edges if (i,k) in E and (k,j) in E})
        groups[frozenset(E)].append(raw)
    assert len(groups)==[2,7,40,357][N-2]
    for z in (0,1,1j,1+1j,-.5,-1+1j):
        p,q=z/(1+z),1/(1+z)
        amplitudes=[]
        for E,ks in groups.items():
            l=sum(not any((i,k) in E and (k,j) in E for k in range(N)) for i,j in E)
            j=m-len(E)
            assert N-1<=l+j<=m
            v=sum(p**k*q**(m-k) for k in ks)
            assert abs(v-p**l*q**j)<1e-10
            amplitudes.append((v,l,j))
        assert abs(sum(v for v,l,j in amplitudes)-1)<1e-10
        for a in [1,2]:
            u=abs(p)**a+abs(q)**a
            r,t=abs(p)**a/u,abs(q)**a/u
            direct=sum(abs(v)**a for v,l,j in amplitudes)
            tilt=sum(r**l*t**j*u**(l+j) for v,l,j in amplitudes)
            assert abs(direct-tilt)<1e-10*max(1,direct)
            assert min(u**(N-1),u**m)-1e-8<=direct<=max(u**(N-1),u**m)+1e-8
    print('N',N,'DAGs',2**m,'closures',len(groups),'six couplings, both powers')
print("All repair regression checks passed")
