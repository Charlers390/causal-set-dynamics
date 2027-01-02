"""Nested OU paths in log four-volume. Output codes are grid observations."""
from pathlib import Path
import json, math
import numpy as np
try:
    from numba import njit, prange
except ImportError:
    def njit(**kw):
        return lambda f:f
    prange=range

R=2.469e-5*(1+0.22710731766*3.044)
M=.143
A=1/10001
C=4*math.pi
B0=math.log(A)
BD=-math.log(1060.94)
RB=.75*.02237/2.469e-5
def initial(a=A,r=R,m=M):
    x,w=np.polynomial.legendre.leggauss(64)
    y=(x+1)*a/2
    eta=lambda b:2*b/(np.sqrt(r+m*b)+math.sqrt(r))
    d=eta(a)-eta(y)
    j=[np.dot(w*a/2,y**4*d**i/np.sqrt(r+m*y)) for i in range(4)]
    V=C*j[3]/3
    rs=np.dot(w*a/2,1/np.sqrt(3*(1+RB*y)*(r+m*y)))
    return (V,*(j[i]/(a**(3-i)*V**((i+1)/4)) for i in range(3)),rs)

@njit(inline='always')
def field(b,k0,k1,k2,v,x,alpha):
    a=math.exp(b)
    p=(R+M*a)*(v/(a*a))**2
    d=p+alpha*x
    den=1/(C*k2)
    speed=math.sqrt(max(0.,d))*den
    return (speed,den-(.25+3*speed)*k0,k0*den-(.5+2*speed)*k1,
            2*k1*den-(.75+speed)*k2,v*den/(a*math.sqrt(3*(1+RB*a))),d/p,d)

@njit(parallel=True)
def sample(innov,dt,tau,strides,amps,ini):
    """Return code, reported clock, minimum D/p, sound horizon, b, bridge score.
    For a failed stage the time is its attempted endpoint. Discard state
    diagnostics on failed steps. Code -1 records the last observed grid time.
    """
    n,m=innov.shape
    V,k00,k10,k20,rs0=ini
    rho=math.exp(-dt/tau)
    noise=math.sqrt(-math.expm1(-2*dt/tau))
    out=np.empty((len(amps),len(strides),n,6))
    for i in prange(n):
        xs=np.empty(m)
        xs[0]=innov[i,0]
        for l in range(1,m):
            xs[l]=rho*xs[l-1]+noise*innov[i,l]
        for ia in range(len(amps)):
            alpha=amps[ia]
            for j in range(len(strides)):
                step=strides[j]
                h=step*dt
                b,k0,k1,k2,rs=B0,k00,k10,k20,rs0
                v=V**.25
                f=field(b,k0,k1,k2,v,xs[0],alpha)
                code=-1
                event=0.
                low=f[5]
                monitor=1.
                if low<=0:
                    code=0
                else:
                    for l in range(step,m,step):
                        # The attempted endpoint is also the report time on stage failure.
                        event=l*dt
                        v=V**.25*math.exp(l*dt/4)
                        bp=b+h*f[0]
                        k0p,k1p,k2p=k0+h*f[1],k1+h*f[2],k2+h*f[3]
                        if min(k0p,k1p,k2p)<=0 or not math.isfinite(bp+k0p+k1p+k2p):
                            code=4
                            break
                        g=field(bp,k0p,k1p,k2p,v,xs[l],alpha)
                        b1=b+.5*h*(f[0]+g[0])
                        k0+=.5*h*(f[1]+g[1])
                        k1+=.5*h*(f[2]+g[2])
                        k2+=.5*h*(f[3]+g[3])
                        if min(k0,k1,k2)<=0 or not math.isfinite(b1+k0+k1+k2):
                            code=4
                            break
                        if b<BD:
                            frac=1. if b1<=BD else (BD-b)/(b1-b)
                            rs+=h*frac*(f[4]+.5*frac*(g[4]-f[4]))
                        b=b1
                        old=f[6]
                        f=field(b,k0,k1,k2,v,xs[l],alpha)
                        if alpha>0 and f[6]>0:
                            monitor*=-math.expm1(-old*f[6]*tau/(alpha*alpha*h))
                        low=min(low,f[5])
                        if b>=0 or f[5]<=0:
                            code=3 if b>=0 and f[5]<=0 else (2 if b>=0 else 1)
                            break
                out[ia,j,i,0]=code
                out[ia,j,i,1]=event
                out[ia,j,i,2]=low
                out[ia,j,i,3]=rs*2997.92458
                out[ia,j,i,4]=b
                out[ia,j,i,5]=monitor if code==2 else 0.
    return out

def stats(z):
    fine=z[-1]
    rows=[]
    for a in z:
        ok=a[:,0]==2
        pair=ok & (fine[:,0]==2)
        vals=np.abs(a[pair,3]-fine[pair,3])
        rows.append(dict(bridge_mean=float(a[:,5].mean()),bridge_se=float(a[:,5].std(ddof=1)/math.sqrt(len(a))),
            counts=[int(np.sum(a[:,0]==c)) for c in (0,1,2,3,4,-1)],
            reach_above_floor=[int(np.sum(ok & (a[:,2]>x))) for x in (.1,.01,.001)],
            discord_vs_fine=int(np.sum(a[:,0]!=fine[:,0])),
            common_reach=int(pair.sum()),median_rs=float(np.median(a[ok,3])) if ok.any() else None,
            rs_delta_q50_q90=np.quantile(vals,[.5,.9]).tolist() if len(vals) else None))
    return rows

def main():
    steps=np.array([128,64,32,16,8,4,2,1])
    dt=1/1024
    n=4096
    ans=dict(seed=46042,refine_seed=46043,n=n,grid=(steps*dt).tolist(),horizon=96,omega_m=M,
             codes=['initial','boundary','target','both','scheme_error','horizon'],
             floors=[.1,.01,.001],drag_redshift=1059.94,runs=[])
    for tau,amps in [(4.,[.06,.10]),(1.,[.06,.10])]:
        rng=np.random.default_rng(46042)
        refine=np.random.default_rng(46043)
        batches=[]
        for i in range(n//128):
            normals=rng.standard_normal((128,96*256+1))
            # Preserve the existing Gaussian increments on the 1/256 mesh.
            for fine in (1/512,dt):
                r=math.exp(-fine/tau)
                e=refine.standard_normal(normals[:,1:].shape)
                new=np.empty((128,2*e.shape[1]+1))
                new[:,0]=normals[:,0]
                new[:,1::2]=(r*normals[:,1:]+e)/math.sqrt(1+r*r)
                new[:,2::2]=(normals[:,1:]-r*e)/math.sqrt(1+r*r)
                normals=new
            batches.append(sample(normals,dt,tau,steps,np.array(amps),initial()))
        results=np.concatenate(batches,axis=2)
        for ia,a in enumerate(amps):
            rows=stats(results[ia])
            assert all(sum(r['counts'])==n and r['counts'][4]==0 for r in rows)
            ans['runs'].append(dict(tau=tau,alpha=a,rows=rows))
            print(tau,a,[r['counts'][2] for r in rows],rows[-1],flush=True)
    (Path(__file__).resolve().parents[1] / 'data' / 'volume_clock.json').write_bytes((json.dumps(ans,indent=2,allow_nan=False)+'\n').encode('utf-8'))

if __name__=='__main__':
    main()
