"""Outer probability bound with path-dependent amplitude. Python >=3.9."""
from fractions import Fraction as F

def up(x):
    # Upward rounding in units of 10^-16
    return 1 + x.numerator*10**16//x.denominator

def hmin(u, q, L, T, D, lower):
    A=(F(314,100)**2/4-u*u/2)*T/D
    assert A>0 and 0<=lower<=u
    s=t=F(1)
    for n in range(24):
        t*= (L*q)**2*(A+2*n*lower**2)/((2*n+1)*(2*n+2))
        s+=t
    return s

def bound(T,D,L,q,limit):
    u=F(1)
    first=0
    for j in range(100):
        first+=up(F(4,5)*u/hmin(u,q,L,T,D,u))
        u*=q
    rest=up(F(4,5)*u/((1-q)*hmin(u,q,L,T,D,F(0))))
    c=(L*L-4)/2
    assert c>2 and L>2
    t=s=F(1)
    for n in range(1,121):
        t*=c/n
        s+=t
    large=up(4*L*D/(T*F(271,100)*s))
    total=first+rest+large
    print("T0",T,"D0",D,"L",L,"q",q)
    print("upper integers / 10^16:",first,rest,large,"total",total)
    assert F(total,10**16)<limit
    return total

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Use Python without -O")
    assert bound(82,52,F(905,100),F(95,100),F(3,10**7)) == 2943641688
    assert bound(41,45,F(712,100),F(92,100),F(301,10**6)) == 2997360911031
    print("PASS")
