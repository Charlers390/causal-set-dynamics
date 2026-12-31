"""Independent spectral, gravity and order checks, including finite controls. No asymptotics certified by sampling."""
from math import comb, exp, factorial as fac, log, pi, sqrt
from fractions import Fraction as F

import numpy as np
from scipy.special import j0, hyp0f1, roots_legendre


if not __debug__:
    raise RuntimeError("Enable assertions")

# Compact moment arrays. Direct Taylor coefficients for 1, 2-1/(z+1), 1+z.
def row(m,n):
    return [comb(n,k)*sum((-1)**i*comb(n-k,i)*m[k+i] for i in range(n-k+1))
            for k in range(n+1)]
for n in range(1,26):
    first = row([1]+[0]*n,n)
    second = row([2*(i==0)-F(1,2**(i+1)) for i in range(n+1)],n)
    third = row([2,-1]+[0]*(n-1),n)
    assert first == [1]+[0]*n
    assert second == [2*(k==0)-F(comb(n,k),2**(n+1)) for k in range(n+1)]
    assert min(second)<0 and sum(map(abs,second))<=F(5,2)
    assert sum(map(abs,third))==2+2*n
print("compact moment I/II/III controls: 25 exact rows each. IV: H(1)=0 for 1-z")
# Atomic spectrum: integral test bounds on both omitted tails for gamma=1/2.
for x in (10,100,1000):
    a=np.arange(1,200001,dtype=float)
    val=sqrt(x)*np.sum(1/(np.sqrt(a)*(x+a)))
    lower=val+pi-2*np.arctan(sqrt((len(a)+1)/x))
    upper=val+pi-2*np.arctan(sqrt(len(a)/x))
    assert pi-2*np.arctan(1/sqrt(x))<=lower<=upper<=pi
    print("atomic scaled transform",x,lower,upper)
for beta in (.01,1,5):
    om=np.arange(1,6)
    pos=om**2/(-np.expm1(-beta*om))
    neg=np.exp(-beta*om)*pos
    assert np.allclose(pos-neg,om**2)
print("thermal pairs PASS")

# Gravity: Taylor coefficients from the original Parseval expression vs dilations.
for m in range(20):
    lhs=72*F(-1,4)**m*F(fac(m+2)**2,fac(2*m+5))*sum(
        F(4,fac(j)*fac(j+2)*fac(m-j)*fac(m-j+2)) for j in range(m+1))
    rhs=F(12,5)*F(-1,4)**m/F(fac(m)**2)
    for a in (2,4,5,6,8):
        rhs*=F(a,a+2*m)
    assert lhs==rhs
print("gravity angular series 20 exact coefficients PASS")
def grid(n):
    x,w=roots_legendre(n)
    return (x+1)/2,w/2
def compare(n,k):
    t,wt=grid(n)
    v,wv=grid(44)
    t=6*t
    wt=6*wt
    a=v*(1-v)
    c=pi/24
    xi=c*t**4
    # Test kernel e^-xi isolates the transfer, independent of recovery.
    # Scale ell=1. Nonzero negative half moment tests G(0) separately.
    K=np.exp(-xi)
    profile=72*pi*(hyp0f1(3,-np.outer((k*t)**2,a)/4)**2)@(wv*a*a)
    direct=-32*pi*np.dot(wt*t*xi**2*K,profile)
    # Partial fractions of 4*5*8/[(D+4)(D+5)(D+8)]
    density=40*v**3-160/3*v**4+40/3*v**7
    projected=-288*pi*pi/5*np.dot(wt*t*K,j0(np.outer(k*t,v))@(wv*density))
    assert abs(direct-projected)<1e-9*max(1,abs(direct))
    return direct,projected
for k in (.2,1.5,4.,9.):
    print("k and two transfer integrals",k,*compare(180,k))

# Count naturally ordered posets independently by filtering all edge masks
# for transitivity, and by growing pairs in order of increasing separation.
def audit(n):
    pairs=[(i,i+d) for d in range(1,n) for i in range(n-d)]
    bit={pair:1<<k for k,pair in enumerate(pairs)}
    paths=[[bit[i,k]|bit[k,j] for k in range(i+1,j)] for i,j in pairs]
    def count(mask,l):
        return sum(mask&path==path for path in paths[l])
    valid={mask for mask in range(1<<len(pairs)) if all(mask>>l&1 or not count(mask,l)
           for l in range(len(pairs)))}
    out={}
    def grow(mask,l,profile):
        if l==len(pairs):
            assert mask not in out
            out[mask]=profile
            return
        m=count(mask,l)
        if m==0:
            grow(mask,l+1,profile)
        grow(mask|(1<<l),l+1,profile+(m,))
    grow(0,0,())
    assert out.keys()==valid
    for mask,profile in out.items():
        assert profile==tuple(count(mask,l) for l in range(len(pairs)) if mask>>l&1)
        for M in (0,1,2):
            G={pairs[l] for l in range(len(pairs)) if mask>>l&1 and count(mask,l)<=M}
            triangles=sum((i,k) in G and (k,j) in G for i,j in G for k in range(i+1,j))
            assert triangles<=M*len(G)
            deg=[sum(i in e for e in G) for i in range(n)]
            assert 3*triangles>=sum(q*q for q in deg)-n*len(G)
    print("natural orders",n,len(valid))
    return len(valid)
assert [audit(n) for n in range(2,7)]==[2,7,40,357,4824]
# Exact sign using exp(y)=q>1. Positive ray q^16=q+1, negative q^10=q+1.
for degree in (16,10):
    lo,hi=F(1),F(2)
    for i in range(65):
        mid=(lo+hi)/2
        if mid**degree>1+mid:hi=mid
        else:lo=mid
    assert lo**degree-lo-1<0<hi**degree-hi-1
    print("BDG degree",degree,"exact q bracket",lo,hi,"y approx",log(float(lo)))
# Independent direct binomial sum and theta sums for both parity classes.
import mpmath as mp
mp.mp.dps=60
cexp=mp.exp
for angle in (0., 0.71, 1.85):
    Q=1+cexp(-1j*angle)
    q=1/Q
    for a in (0,1):
        theta=sum(q**(l*l+a*l) for l in range(-48,49))
        def poly(x):
            P=1
            for m in range(1,181):
                P*=(1+x*q**(2*m-1))*(1+q**(2*m-1)/x)
            return P
        even=sum(q**(l*l) for l in range(-48,49))
        assert abs(theta-even*poly(q**a)/poly(1))<1.e-11
        def direct(N):
            return sum(comb(N,k)*(Q**k-1)**(N-k) for k in range(1,N))/(comb(N,N//2)*Q**(N*N//4))
        # Keep the small-N diagnostic. No monotonicity or error rate is claimed.
        print("small N",36+a,60+a,*[float(abs(direct(n+a)-theta)) for n in (36,60)])
        err=[abs(direct(n+a)-theta) for n in (140,280)]
        # Test the finite recentering identity independently of convergence.
        for n in (36, 60, 140, 280):
            N=n+a
            center=(N+1)//2
            normalized=mp.fsum(
                comb(N,k)*q**((k-center)*(k-center+a))*(1-q**k)**(N-k)
                for k in range(1,N)
            )/comb(N,N//2)
            assert abs(normalized-direct(N)) < mp.mpf("1e-45")
        assert all(mp.isfinite(t) for t in err)
        print('height two angle, parity, finite errors',angle,a,*map(float,err))
for N in range(2,31):
    assert sum(comb(N,k)*(-1)**(N-k) for k in range(1,N))==-(1+(-1)**N)
print('Identity checks PASS')
