"""Rational upper bounds for one common normalized OU path. Python >=3.9."""
from fractions import Fraction as F

SCALE = 10**16
def up(x):
    return x.numerator*SCALE//x.denominator+1

def exp_pair(x):
    assert 0 <= x < 182
    t=s=F(1)
    for i in range(1,181):
        t=t*x/i
        s+=t
    return s,s+t*x/181/(1-x/182)

def ratio(lo,hi,scale,T,D):
    # Lower products for every adjacent coefficient ratio. The factors
    # give an upper bound on the ratio of the two positive series.
    assert 0 <= lo <= hi <= 1 and scale>1
    A=(F(314,100)**2/4-hi*hi/2)*T/D
    term=num=den=F(1)
    factor=F(1)
    for n in range(24):
        term*=(A+2*n*lo*lo)/((2*n+2)*(2*n+1))
        factor*=scale*scale
        num+=term
        den+=term*factor
    return num/den

def check(z,r,g,T,D,H,q):
    f=F(45,1000)
    assert min(r,g*(1-r)/(1+g))*(1-f)/(f*(1+f)) >= H
    assert F(1+z,1001)**6*((1-f)/(1+f))**2 > exp_pair(T)[1]
    assert 1001**6*F(3360,1485)*((1+g)/(1-f))**2 < exp_pair(D)[0]
    d=D/T
    # fixed normalized strip radius
    grid=[]
    for i in range(200):
        lo=F(i,200)
        hi=F(i+1,200)
        grid.append(up(F(4,5)*hi*ratio(lo,hi,H,T,D)))
    y=H-1
    assert y>2
    tail=up(2*d*y*(exp_pair(F(1,2))[1]-1)/exp_pair(y*y/2)[0])
    best=max(max(grid),tail)
    # arbitrary radius
    assert H*q>1 and 0<q<1
    head=0
    u=F(1)
    for j in range(100):
        head+=up(F(4,5)*u*ratio(u,u,H*q,T,D))
        u*=q
    small=up(F(4,5)*u/(1-q)*ratio(F(0),u,H*q,T,D))
    y=H-2
    c=(y*y-4)/2
    assert c>2 and y>2
    large=up(4*d*y/exp_pair(c)[0])
    print('z',z,'T D H q',T,D,H,q)
    print('fixed radius, max cell index / upper / tail',grid.index(max(grid)),max(grid),tail)
    print('free radius, head / small / large / total',head,small,large,head+small+large)
    return best,head+small+large

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    print('outward integers with denominator',SCALE)
    one=check(10**9,F(1,2),50,F('82.7'),F('50.23'),F('9.955'),F('.95'))
    two=check(10**6,F(2,5),2,F('41.26'),F('44.56'),F('8.123'),F('.92'))
    assert one == (11291876,1241347694)
    assert two == (20711602531,1430619719144)
    assert one[0]<11300000 and one[1]<1250000000
    assert two[0]<20800000000 and two[1]<1440000000000
    print('PASS')
