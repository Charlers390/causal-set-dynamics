"""Deterministic end-to-end check of the volume clock and bridge product.
Use zero innovations and X0=0 as a test vector, not as a probability sample.
The reference solution is obtained from the conformal polynomial, without
reading any stored trajectories or evaluating the numerical clock field.
"""
from pathlib import Path
import sys
import math
import numpy as np
from scipy.integrate import quad

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from simulations import volume_clock as vc

R = 2.469e-5*(1+0.22710731766*3.044)
M = .143
A = 1/10001
coeff = [4*math.pi/3*math.comb(4,j)*math.sqrt(R)**(4-j)*(M/4)**j*
         6*math.factorial(4+j)/math.factorial(8+j) for j in range(5)]


def volume(y):
    return y**8*np.polynomial.polynomial.polyval(y,coeff)


def eta(a):
    return 2*a/(math.sqrt(R+M*a)+math.sqrt(R))


def reference(h):
    v0 = volume(eta(A))
    target = math.log(volume(eta(1.))/v0)
    last = math.ceil(target/h)
    vs = v0*np.exp(h*np.arange(last+1))
    low = np.zeros_like(vs)
    high = np.full_like(vs,2*eta(1.))
    for _ in range(64):
        mid = (low+high)/2
        left = volume(mid)<vs
        low = np.where(left,mid,low)
        high = np.where(left,high,mid)
    y = (low+high)/2
    np.testing.assert_allclose(volume(y),vs,rtol=5e-15,atol=0)
    a = math.sqrt(R)*y+M*y**2/4
    assert a[-2]<1<=a[-1]
    D = np.sqrt(vs)*(R+M*a)/a**4
    return last*h,math.log(a[-1]),D


def check():
    dt = 1/1024
    amps = np.array([.06,.75])
    strides = np.array([4,2,1])
    draws = np.zeros((1,60*1024+1))
    rb = .75*.02237/2.469e-5
    rs = 2997.92458*quad(lambda a:1/math.sqrt(3*(1+rb*a)*(R+M*a)),0,1/1060.94)[0]
    out = vc.sample(draws,dt,1.,strides,amps,vc.initial())
    for j,step in enumerate(strides):
        h = dt*step
        target,b,D = reference(h)
        for i,alpha in enumerate(amps):
            code,clock,minimum,drag,log_a,weight = out[i,j,0]
            # Evaluate the same surrogate on exact endpoints, using log products.
            exact = math.exp(math.fsum(np.log1p(-np.exp(-D[:-1]*D[1:]/(h*alpha**2)))))
            assert code==2 and clock==target and minimum==1.
            print('h',h,'alpha',alpha,'target node',target,'b error',abs(b-log_a),
                  'drag error Mpc',abs(rs-drag),'weight',weight,'exact-node weight',exact)
            assert abs(b-log_a)<1e-8 and abs(rs-drag)<1e-5
            assert abs(weight-exact)<1e-6
        if j==0:
            assert 0.01 < out[1,j,0,5] < .99
    print('Deterministic clock trace passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    check()
