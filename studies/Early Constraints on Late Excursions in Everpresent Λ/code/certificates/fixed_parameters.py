"""Exact rational comparisons. No decimal arithmetic or libm."""
from fractions import Fraction as F

def expbracket(x,m=180):
    assert 0<=x<m+2
    a=s=F(1)
    for j in range(1,m+1):
        a*=F(x,j)
        s+=a
    return s,s+a*F(x,m+1)/(1-F(x,m+2))

def run():
    for z,r,g,T,D,L,c,u in [(10**9,F(1,2),100,82,65,F(568,100),F(942,100),F(1,10000)),
                            (10**6,F(2,5),2,41,58,F(44,10),F(546,100),F(52,10000))]:
        f=F(45,1000)
        assert F(1485,16*210)*(min(r,g*(1-r)/(1+g))*(1-f)/(f*(1+f)))**2 >= (1+L)**2
        assert (F(1+z,1001)**6*((1-f)/(1+f))**2)>expbracket(T)[1]
        assert 1001**8*((1+g)/(1-f))**2<expbracket(D)[0]
        b=F(3,4)
        assert L**2*(F(314,100)**2/4-b*b/2)*T/D>c*c
        small=F(6,5)/expbracket(c)[0]
        y=L*b
        assert y>=2 and expbracket(F(1))[0]>F(271,100)
        big=F(D,T)*F(100,271)*(expbracket(b*b/2)[1]-1)*2*y/expbracket(y*y/2)[0]
        assert max(small,big)<u
        print(z, 'scaled upper integers / 10^10:',*[1+v*10**10//1 for v in (small,big)],'target',u)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    run()

def laplace_bound(T,D,L):
    """Cancel the common time scale by discounting the innovation hitting time."""
    bins=[]
    for i in range(100):
        lo,hi=F(i,100),F(i+1,100)
        a=(F(314,100)**2/4-hi**2/2)*T/D
        assert a>0
        s=t=F(1)
        for n in range(24):
            t*=L**2*(a+2*n*lo**2)/((2*n+1)*(2*n+2))
            s+=t
        bins.append(F(4,5)*hi/s)
    # For B>=1 use the positive-coefficient ratio comparison.
    tail=F(D,T)*F(100,271)*(expbracket(F(1,2))[1]-1)*2*L/expbracket(L**2/2)[0]
    j=max(range(len(bins)),key=bins.__getitem__)
    print("Laplace /10^10: first bins",1+bins[j]*10**10//1,"index",j,
          "tail",1+tail*10**10//1)
    return max(bins[j],tail)

if __name__=='__main__':
    assert laplace_bound(82,65,F(568,100))<F(13,10**6)
    assert laplace_bound(41,58,F(44,10))<F(112,10**5)

def common_background():
    """Check Theorem 4.4 (Section 4) with a common slope and common reference volume."""
    f=F(45,1000)
    for z,r,g,T0,D0,L,limit,printed in [
        (10**9,F(1,2),100,82,52,F(905,100),F(31,10**10),31),
        (10**6,F(2,5),2,41,45,F(712,100),F(511,10**8),51069)
    ]:
        m=min(r,g*(1-r)/(1+g))
        assert m*(1-f)/(f*(1+f))>=1+L and L>2
        assert F(1+z,1001)**6*((1-f)/(1+f))**2>expbracket(T0)[1]
        assert 1001**6*F(3360,1485)*((1+g)/(1-f))**2<expbracket(D0)[0]
        print("Common background z =", z)
        value = laplace_bound(T0,D0,L)
        assert isinstance(value,F)
        scaled = value*10**10
        assert -(-scaled.numerator//scaled.denominator) == printed
        assert value < limit and F(printed,10**10) <= limit

if __name__=='__main__':
    common_background()
