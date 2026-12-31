"""Quadrature of the angular exchange contribution at fixed octant coordinates.
Integrate the conditional azimuth distribution, retaining both moving time
thresholds and the finite-T dependence of the relative direction angle.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
if not __debug__:raise RuntimeError('enable assertions')
a,b,d=.46,.54,.12
w,x,y=.6,.4,.9

def times(u,v):
    t=(a*a-d*d)/(2*(a-d*u))
    s=(b*b-d*d)/(2*(b+d*v))
    jac=t*s*d*d/((a-d*u)*(b+d*v))
    return t,s,jac

def integrate(T,n):
    # mu is uniform on [-1,1]. Integrate positive and negative bands
    # separately, triangulating each square according to its larger offset.
    l,weights=leggauss(n)
    mu=l[:,None,None]
    i=(l[None,:,None]+1)/2
    j=(l[None,None,:]+1)/2
    W=weights[:,None,None]*weights[None,:,None]*weights[None,None,:]/8
    total=0.
    # For both thresholds in [-1,1], t>=.17,s>=.21. For T>=16
    # the chord times T is < 5.  Outside this range a cap is constant.
    assert T>=16
    for sign in (1,-1):
        M=np.minimum(5.,T*(1-sign*mu))
        z=M*i
        for u,v in ((z,z*j),(z*j,z)):
            t,s,jac=times(mu+sign*u/T,mu+sign*v/T)
            r=t-x/(2*T*T*(s+t))
            p=s-y/(2*T*T*(s+t))
            chord=w/(2*T*T*r*p)
            assert (T*np.sqrt(2*chord)<5).all()
            # Conditional probability that sign*T*(mu_m-mu)>=z.
            arg=(z/T+sign*mu*chord)/np.sqrt((1-mu**2)*chord*(2-chord))
            prob=np.arccos(np.clip(arg,-1,1))/np.pi
            total+=np.sum(W*M*z*jac*t*s/(8*(s+t)**2)*prob/2)
    t,s,jac=times(l,l)
    limit=np.dot(weights/2,jac*t*s/(8*(s+t)**2)*w*(1-l*l)/(4*t*s))
    return total,limit
for n in (48,88,128):
    for T in (16,64,256):
        finite,limit=integrate(T,n)
        print(n,T,finite,limit,finite/limit)
assert abs(finite/limit-1)<.001
print("band integration passed")
