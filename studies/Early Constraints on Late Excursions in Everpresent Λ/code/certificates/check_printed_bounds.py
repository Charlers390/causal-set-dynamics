"""Second calculation of Theorems 4.4, 5.1, 5.2. No stored numbers as input.
Use integer Horner recursions for the products and rational Taylor bounds.
Compare all bounds against the target values after recomputation.
"""
from fractions import Fraction as Q
from math import lcm

S = 10**16
P = Q(157, 50)**2 / 4
F = Q(9, 200)


def ceil(x):
    return -(-x.numerator // x.denominator)


def exp_pair(x, n=180):
    # Evaluate the exponential polynomial backwards.
    assert isinstance(x, Q) and 0 <= x < n+2
    a, b = x.as_integer_ratio()
    num = den = 1
    for j in reversed(range(1, n+1)):
        num, den = b*j*den+a*num, b*j*den
    # den = b**n n!, so the entire positive tail is bounded as follows.
    partial = Q(num, den)
    return partial, partial + Q(a**(n+1), den*b*(n+1))/(1-x/(n+2))


def series(l, u, T, D, multiplier):
    """Sum from index 0 to 24 by nesting 1+r0*(1+r1*(...))."""
    intercept = (P-u*u/2)*T/D
    slope = 2*l*l
    common = lcm(intercept.denominator, slope.denominator)
    a, b = int(common*intercept), int(common*slope)
    p, q = (multiplier**2).as_integer_ratio()
    num = den = 1
    for j in reversed(range(24)):
        scale = common*q*(2*j+1)*(2*j+2)
        num, den = scale*den+(a+j*b)*p*num, scale*den
    return Q(num, den)


def clocks(z, r, g, T, D, K):
    assert (Q(z+1, 1001)**6*((1-F)/(1+F))**2 > exp_pair(T)[1])
    assert 1001**6*Q(224, 99)*((1+g)/(1-F))**2 < exp_pair(D)[0]
    assert min(r, g*(1-r)/(1+g))*(1-F) >= K*F*(1+F)


def calculate(z, r, g, T, D, K, q, joint):
    clocks(z, r, g, T, D, K)
    L = K-1
    assert L>2 and 0<q<1
    def local(l, u, scale):
        numerator = series(l, u, T, D, Q(1)) if joint else Q(1)
        return Q(4,5)*u*numerator/series(l, u, T, D, scale)
    k = K if joint else L
    m = 200 if joint else 100
    peak = max(local(Q(j,m), Q(j+1,m), k) for j in range(m))
    discount = Q(1) if joint else Q(100,271)
    tail = 2*L*D/T*discount*(exp_pair(Q(1,2))[1]-1)/exp_pair(L*L/2)[0]
    fixed = ceil(max(peak,tail)*(S if joint else 10**10))
    # Use powers rather than a running product for the geometric cover.
    head = sum(ceil(S*local(q**j, q**j, k*q)) for j in range(100))
    small = ceil(S*local(Q(0), q**100, k*q)/(1-q))
    y = k-2 if joint else k
    exponent = (y*y-4)/2
    assert y>2 and exponent>2
    large = ceil(S*4*y*D/T*discount/exp_pair(exponent,180 if joint else 120)[0])
    print('z', z, 'joint', joint, 'fixed', fixed, 'adaptive', (head,small,large), head+small+large)
    return fixed, head+small+large


CASES = (
    (10**9, '0.5', 100, '82', '52', '10.05', 50, '82.7', '50.23', '9.955', '.95'),
    (10**6, '0.4', 2, '41', '45', '8.12', 2, '41.26', '44.56', '8.123', '.92'),
)


def results():
    out = []
    for z,r,g,t,d,k,g2,t2,d2,k2,q in CASES:
        row = calculate(z,Q(r),g,Q(t),Q(d),Q(k),Q(q),False)
        row += calculate(z,Q(r),g2,Q(t2),Q(d2),Q(k2),Q(q),True)
        out.append(row)
    return out


def checked_numbers(rows):
    fixed = [Q('3.1e-9'), Q('5.11e-6')]
    adaptive = [Q('3.00e-7'), Q('3.01e-4')]
    joint = [Q('1.13e-9'), Q('1.25e-7'), Q('2.08e-6'), Q('1.44e-4')]
    exact = [11291876,1241347694,20711602531,1430619719144]
    assert len(rows)==2
    for j, (f,a,b,c) in enumerate(rows):
        assert Q(f,10**10) <= fixed[j], 'fixed cap'
        assert Q(a,S) <= adaptive[j], 'amplitude cap'
        assert exact[2*j:2*j+2]==[b,c], 'table numerators'
        assert Q(b,S)<=joint[2*j] and Q(c,S)<=joint[2*j+1], 'table cap'
        assert f == [31,51069][j], "fixed numerator"
        assert a == [2943641688,2997360911031][j], "amplitude numerator"


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    rows = results()
    checked_numbers(rows)
    print("PASS: eight caps and eight integer numerators.")
