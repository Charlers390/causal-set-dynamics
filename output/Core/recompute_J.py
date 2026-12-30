"""Independent recomputation of J, from compact Fourier densities and rational moments.
Python 3.9+, mpmath, scipy, numpy. No import from the original numerical program.
"""
import json, sys, platform
from fractions import Fraction as Q
from math import comb, factorial as fac
from functools import lru_cache
from pathlib import Path
import mpmath as mp
import numpy as np
import scipy
from scipy import special
root = Path(__file__).resolve().parent

mp.mp.dps = 85
pi = mp.pi
c = pi/24
N = 38
def num(x):
    return mp.mpf(x.numerator)/x.denominator if isinstance(x,Q) else mp.mpf(x)
def fmt(x):
    return mp.nstr(x,26)
@lru_cache(None)
def H(n):
    return sum((Q(1,i) for i in range(1,n+1)),Q(0))
@lru_cache(None)
def beta(a,b):
    return Q(fac(a-1)*fac(b-1),fac(a+b-1))
def b(n):
    return Q(12,(-4)**n*fac(n)*fac(n+2))
@lru_cache(None)
def g(n):
    # autocorrelation on 0 <= p <= 1 in powers of 1-p
    dct={}
    for i in range(n+1):
        j=n-i
        for l in range(i+2):
            for r in range(j+2):
                d=n+3+l+r
                val=b(i)*b(j)*(-1)**(l+r)*comb(i+1,l)*comb(j+1,r)*beta(i+2+l,j+2+r)
                dct[d]=dct.get(d,Q(0))+val
    assert sum(d*v for d,v in dct.items())==0
    assert sum(dct.values())==sum(b(i)*b(n-i) for i in range(n+1))*beta(n+3,n+3)
    return dct
@lru_cache(None)
def angular(j,r):
    # coefficient pair multiplying 1, log(u/2)+Euler in front of u^(2j)
    A,B=Q(0),Q(0)
    if r==0 and j==0: A=Q(2)
    if r==1: A=2*b(j)*beta(j,j+2) if j else Q(-12)
    if r==2: A=4*sum(d*H(d-1)*v for d,v in g(j).items())
    for m in range(1,j+1):
        n=j-m
        z=2*m-1
        D=Q(4,4**m*fac(m-1)*fac(m))
        if r==0:
            if n: continue
            I,J=Q(1),Q(0)
        if r==1:
            I=b(n)*beta(z+n+1,n+2)
            J=I*(H(z+n)-H(z+2*n+2))
        if r==2:
            I=2*sum(v*beta(z,d+1) for d,v in g(n).items())
            J=2*sum(v*beta(z,d+1)*(H(z-1)-H(z+d)) for d,v in g(n).items())
        A+=D*(J-I*(H(m-1)+H(m))/2)
        B+=D*I
    return A,B

def kernel(name):
    if name=='M7':
        rates=list(map(mp.mpf,['0.1','0.25','0.6','1','2','4','8']))
        free=list(map(mp.mpf,['-79.53','61.04']))
    else:
        free=[] if name=='BDG' else [mp.mpf('4.4'),mp.mpf('-0.3')]
        rates=None
    def basis(n,s):
        return mp.gamma(s+1)/rates[n]**(s+1) if rates else mp.gamma(s+n+1)
    def pair(n,s):
        return basis(n,s),basis(n,s)*(mp.digamma(s+1)-mp.log(rates[n]) if rates else mp.digamma(s+n+1))
    def row(n):
        return [basis(n,-.5),basis(n,0),basis(n,.5),pair(n,.5)[1]]+([basis(n,1)] if rates else [])
    rhs=mp.matrix([0,0,0,-4*mp.sqrt(pi)/(3*mp.sqrt(6))]+([0] if rates else []))
    m=len(rhs)
    for i,v in enumerate(free): rhs-=v*mp.matrix(row(i+m))
    coeff=list(mp.lu_solve(mp.matrix([row(n) for n in range(m)]).T,rhs))+free
    @lru_cache(None)
    def M(s):
        a=list(zip(*(pair(i,s) for i in range(len(coeff)))))
        return tuple(mp.fdot(coeff,h) for h in a)
    return coeff, rates, M

def run(name):
    coeff,rates,M=kernel(name)
    c4=3*M(1)[0]/(4*pi)
    c6=pi*M(1.5)[0]/(256*6*24*c**mp.mpf('2.5'))
    C=[]; L=[]; R=[]
    for j in range(N+1):
        s=mp.mpf(j-1)/2
        mom,dmom=M(s)
        pref=c**(-s-1)/4
        C.append(-64*pi**2 * num(sum(g(j).values()))*pref*(s+1)*(s+2)*mom)
        L.append([mp.mpf(0)]*2); R.append([mp.mpf(0)]*2)
        for r in range(3):
            A,B=map(num,angular(j,r))
            P=[1,-(s+1),(s+1)*(s+2)][r]
            dP=[0,-1,2*s+3][r]
            I=pref*P*mom
            J=pref*((dP-P*mp.log(c))*mom+P*dmom)/4
            term=[(A+B*(mp.euler-mp.log(2)))*I+B*J,B*I]
            for ix in (0,1):
                L[j][ix]+=-32*pi*[2,4,1][r]*term[ix]
                R[j][ix]+=-16*pi*[1,1,0][r]*term[ix]
    assert max(map(abs,C[:3]))<mp.mpf('1e-66')
    assert abs(C[3]-192*pi*c4/385)<mp.mpf('1e-66')
    assert abs(C[4]+3*pi*c6/13)<mp.mpf('1e-66')
    assert abs(L[2][0]-6)<mp.mpf('1e-66') and abs(R[2][0]-6)<mp.mpf('1e-66')
    def boost(k,n=N):
        return mp.polyval(C[n::-1],k*k)/k
    def F(k,series=L,sign=1,n=N):
        z=sign*k*k
        return mp.fsum((a+d*mp.log(k))*z**j for j,(a,d) in enumerate(series[:n+1]))/(6*z*z)
    def zero(n):
        return mp.findroot(lambda x:F(x,n=n),(.45,.55))
    scale=mp.mpf('1.22089e19')*(6*mp.mpf('1e-61')/abs(C[4 if rates else 3]))**(mp.mpf(1)/(5 if rates else 3))
    Kpp=(mp.fsum(v*t**2*mp.exp(-t) for v,t in zip(coeff,rates)) if rates else
         mp.exp(-1)*mp.fsum(v*(n*n-3*n+1) for n,v in enumerate(coeff)))
    out=dict(coeff=list(map(fmt,coeff)),a0=fmt(-3*M(0)[1]),c4=fmt(c4),c6=fmt(c6),Kpp_at_1=fmt(Kpp),
             boost_geV=fmt(scale),C_powers_minus1_to_11=list(map(fmt,C[:7])),
             F_k2log1overk2=fmt(-L[3][1]/12),R_k2log1overk2=fmt(-R[3][1]/12))
    out['boost']={str(k):fmt(boost(mp.mpf(str(k)))) for k in [.08,.15,.25,.4,.6,.8,1,1.5,2,3]}
    if not rates:
        ks=list(map(mp.mpf,['.15','.25','.35','.45','.5','.55','.65','.7','.8','1']))
        out['finite']={str(k):dict(SL=fmt(F(k)),TL=fmt(F(k,sign=-1)),R=fmt(F(k,R))) for k in ks}
        out['roots_by_order']={str(n):fmt(zero(n)) for n in (8,12,18,26,N)}
        out['bracket']={str(k):fmt(F(mp.mpf(str(k)))) for k in [.45,.5]}
        out['max_order_change_16_38']=fmt(max(abs(F(k,sign=t,n=16)-F(k,sign=t)) for k in ks for t in (1,-1)))
    return out


def quad_nodes(a,b,count):
    x,w=special.roots_legendre(count)
    return (a+b)/2+x*((b-a)/2),w*((b-a)/2)

def check_diamond():
    rows=[]
    for timelike in (False,True):
        for u,X in [('.07','0'),('1.17','2.3'),('2','1'),('5','3')]:
            u,X=map(mp.mpf,(u,X))
            w=u*u*(-1 if timelike else 1)
            y=u*(mp.sqrt(1+X*X) if timelike else X)
            q=u*(X if timelike else mp.sqrt(1+X*X))
            def shell(t):
                r=mp.mpf('.5')-t
                return mp.cos(y*t)*((mp.sin(q*r)-q*r*mp.cos(q*r))/q**3 if q else r**3/3)
            direct=192*mp.quad(shell,[0,.5])
            closed=384*(mp.cos(y/2)-mp.cos(q/2)-w*(mp.sin(q/2)/q if q else mp.mpf('.5'))/4)/w**2
            h=lambda p: 6*p*(1-p)*mp.hyp0f1(3,-w*p*(1-p)/4)
            fourier=mp.quad(lambda p:h(p)*mp.cos(y*(p-mp.mpf('.5'))),[0,1])
            error=max(abs(direct-closed),abs(fourier-closed))
            assert error<mp.mpf('1e-67')
            rows.append([timelike,fmt(u),fmt(X),fmt(closed),fmt(error)])
    return rows

def direct(k,sign,n,models):
    # No power series. Double precision K1 transform with finite regulator
    # and endpoint-subtracted limit. Flat spatial or timelike-rest section.
    T,W=quad_nodes(0,6,n)
    t=T[:,None]
    u=k*t
    X=float(c)*T**4
    z=u if sign==1 else 1j*u
    t0,v=quad_nodes(0,1,24)
    def h(p):
        a=p*(1-p)
        return 6*a*special.hyp0f1(3, -sign*(u**2)*a/4)
    g0=(h(t0)**2*v).sum(1)
    def corr(p):
        return (1-p)*(h(t0*(1-p))*h(t0*(1-p)+p)*v).sum(1)
    grid=[0,0.0000001,0.000003,0.00003,0.0003,0.003,0.03,0.3,1]
    p,wp=[np.concatenate(a) for a in zip(*(quad_nodes(l,r,26) for l,r in zip(grid,grid[1:])))]
    hp=h(p)
    gp=np.column_stack([corr(s) for s in p])
    G=2*np.real(z*special.kv(1,z*p)/p)
    g1=2*np.real(z*special.kv(1,z)).ravel()
    # Combine radial weights before integration of the subtractions.
    rows={}
    for model in models:
        a,rates,_=kernel(model)
        a=np.array(list(map(float,a)))
        if rates:
            rates=np.array(list(map(float,rates)))
            vals=[np.exp(-X[:,None]*rates)@(a*(-rates)**r) for r in range(3)]
        else:
            vals=[]
            for r in range(3):
                vals.append(np.exp(-X)*np.polynomial.polynomial.polyval(X,a))
                a=np.r_[np.polynomial.polynomial.polyder(a),0.]-a
        h0,h1,h2=[W*T*X**r*m for r,m in enumerate(vals)]
        boost=-64*np.pi**2*np.dot(h2,g0)/k
        def norm(A,B,C):
            return [-16*np.pi*(A+B)/(6*k**4),-32*np.pi*(2*A+4*B+C)/(6*k**4)]
        # The g-g0 cancellation at tiny p is stabilized by the analytic
        # identity with a translated L2 difference.
        diff=gp-g0[:,None]
        for i,s in enumerate(p):
            if s<.01:
                diff[:,i]=(-.5*(1-s)*((h(t0*(1-s)+s)-h(t0*(1-s)))**2*v).sum(1)
                          -s*(h(t0*s)**2*v).sum(1))
        # Use the regular part evaluated without loss at small arguments.
        regular=G-2/p**2
        small=np.abs(z*p)<1.e-4
        zz=z*p
        # local expansion through O(z^4 p^2 log(zp))
        approx=np.real(z**2*(np.log(zz/2)+np.euler_gamma-.5)
                       +z**4*p**2/8*(np.log(zz/2)+np.euler_gamma-1.25))
        regular[small]=approx[small]
        A=h0@g1
        B=h1@((hp*regular+2*(hp-6*p)/p**2)@wp)
        C=h2@(-4*g0+2*((gp*regular+2*diff/p**2)@wp))
        row={'limit_R_F':norm(A,B,C),'boost':boost if sign==1 else None}
        if model=='L6star' and n==128:
            row['regulated']={}
            for L in ([55,110,220,440,880] if k==.15 else [35,70,140,280,560] if sign==1 else [30,60,120,240,480]):
                delta=1/(k*L)
                def trans(p):
                    r=np.sqrt(p*p+delta**2) if sign==1 else delta-1j*p
                    return sign*2*np.real(u*special.kv(1,u*r)/r)
                H=trans(p)
                R,F=norm(h0@trans(1.).ravel(),h1@((hp*H)@wp),2*h2@((gp*H)@wp))
                row['regulated'][L]=[R,F-(L*boost/(6*k*k) if sign==1 else 0)]
        rows[model]=row
    return rows


def intervals(name):
    from mpmath import iv
    iv.dps=62
    def iq(a):
        return iv.mpf(a.numerator)/a.denominator
    ell=iv.log(2)
    c0=iv.pi/24
    def gamma_pair(d): # argument d/2
        if d%2: G,D,j=iv.sqrt(iv.pi),-iv.euler-2*ell,1
        else: G,D,j=iv.mpf(1),-iv.euler,2
        for z in range(j,d,2):
            G*=iv.mpf(z)/2
            D+=iv.mpf(2)/z
        return G,G*D
    q=[4/iv.sqrt(6)*iq(a) for a in (1,-9,8,Q(-4,3),0,0)]
    if name=='L6star':
        q=[x+iv.mpf(y) for x,y in zip(q,['.05625','-6.50625','23.325','-18.3','4.4','-.3'])]
    cs=[]
    for j in range(39):
        nu=iv.mpf(j+1)/2
        D=1/(4*iv.sqrt(c0**(j+1)))
        M,Mp=[sum(a*b for a,b in zip(q,terms)) for terms in zip(*(gamma_pair(j+1+2*i) for i in range(6)))]
        A0=B0=iv.mpf(0)
        for r in range(3):
            A,B=map(iq,angular(j,r))
            P=[1,-nu,nu*(nu+1)][r]
            P1=[0,-1,2*nu+1][r]
            I=D*P*M
            J=D*((P1-iv.log(c0)*P)*M+P*Mp)/4
            weight=-32*iv.pi*[2,4,1][r]/6
            A0+=weight*((A+B*(iv.euler-ell))*I+B*J)
            B0+=weight*B*I
        cs.append((A0,B0))
    def evaluate(k,sign=1):
        return sum((sign*k**2)**(i-2)*(a+b*iv.log(k)) for i,(a,b) in enumerate(cs))
    T39=Q(10**13*41**2*fac(27),fac(39)**2)*Q(27,4)**39
    assert 2*T39<Q(1,10**15)
    err=iv.mpf(['-1e-15','1e-15'])
    lo,hi=('0.46836519883','0.46836519885') if name=='L6star' else ('0.49316970970','0.49316970972')
    a=evaluate(iv.mpf(lo))+err
    b=evaluate(iv.mpf(hi))+err
    assert a>0 and b<0
    def enclosure(x):
        return [float(x.a)-1e-14,float(x.b)+1e-14]
    return dict(bracket=[lo,hi],left=enclosure(a),right=enclosure(b),
                SL_015=enclosure(evaluate(iv.mpf('.15'))+err),
                SL_100=enclosure(evaluate(iv.mpf('1'))+err),
                TL_025=enclosure(evaluate(iv.mpf('.25'),-1)+err))

def main():
    ans=dict(
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,mpmath=mp.__version__,
        J4_over_pi=[str(2*sum(g(i).values())) for i in range(7)],diamond=check_diamond())
    ans['series']={name:run(name) for name in ('L6star','BDG','M7')}
    ans['intervals']={name:intervals(name) for name in ['BDG','L6star']}
    print(ans['intervals'])
    ans['quadrature']={}
    for k,sign in [(.15,1),(.45,1),(.5,1),(1.,1),(.25,-1),(.5,-1),(1.,-1)]:
        table={n:direct(k,sign,n,['L6star','BDG']) for n in [96,128]}
        ans['quadrature'][str(k*sign)]=table
        print(k*sign, table[128]['L6star'])
        for model in ['L6star','BDG']:
            s=ans['series'][model]['finite'][str(k)]
            ref=float(s['SL' if sign==1 else 'TL'])
            for n in table:
                assert abs(ref-table[n][model]['limit_R_F'][1])<2e-6
    (root/'theorem_J_recalculation.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':
    main()

