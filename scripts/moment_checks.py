"""Finite consistency checks for moment transforms and pressure. Python 3.9+, standard library only."""
from fractions import Fraction as F
from math import comb, factorial as fac, prod
from itertools import combinations
import sys

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks.")

def rows():
    def row(n, moment):
        return [comb(n,k)*sum((-1)**j*comb(n-k,j)*moment(k+j)
                              for j in range(n-k+1)) for k in range(n+1)]
    for mu, norm in [
        (lambda k: 2*(k==0)-F(1,2**(k+1)), lambda n: F(5,2)-F(1,2**n)),
        (lambda k: 2*(k==0)-(k==1), lambda n: 2+2*n),
        (lambda k: F(1,k+1), lambda n: 1)]:
        for n in range(36):
            x, y = row(n,mu), row(n+1,mu)
            assert sum(map(abs,x)) == norm(n) <= sum(map(abs,y))
            assert all((n+1)*v==(n+1-k)*y[k]+(k+1)*y[k+1] for k,v in enumerate(x))
    print("Bernstein: three examples, n=0..35, norms and elevation OK")

def transfer():
    def poch3(j):
        return fac(j+2)//2
    first = [F(12,5),F(-3,35),F(1,720),F(-1,73920),F(1,11182080),F(-1,2322432000)]
    for m in range(41):
        convolution = sum(F(1,fac(j)*poch3(j)*fac(m-j)*poch3(m-j)) for j in range(m+1))
        beta_integral = F(fac(m+2)**2,fac(2*m+5))
        a = 72*F(-1,4)**m*beta_integral*convolution
        if m < len(first):
            assert a == first[m]
        j0 = F(-1,4)**m/fac(m)**2
        def dilations(params):
            return prod(F(x,x+2*m) for x in params)
        assert a == F(12,5)*j0*dilations([2,4,5,6,8])
        adj = F((2*m+2)*(2*m+6),16)
        assert -32*a*adj == -F(288,5)*j0*dilations([4,5,8])
        assert -32*a*adj*prod(2*m+x for x in (4,5,8)) == -9216*j0
    print("Parseval convolution, first six terms, dilations and recovery: m=0..40 OK")

def orders(n):
    # One fixed linear extension. Enumerate all forward graphs, retain only transitive ones.
    edges = sorted(combinations(range(n),2),key=lambda e:(e[1]-e[0],e[0]))
    size = 1<<len(edges)
    index = {e:1<<i for i,e in enumerate(edges)}
    triangles = [(index[i,k],index[k,j],index[i,j]) for i,k,j in combinations(range(n),3)]
    direct = {}
    totals = [0]*size
    for graph in range(size):
        if any(graph&a and graph&b and not graph&c for a,b,c in triangles):
            continue
        relations = {e for e,bit in index.items() if graph&bit}
        counts = {e:sum((e[0],k) in relations and (k,e[1]) in relations for k in range(n))
                  for e in relations}
        direct[graph] = counts
        short = sum(index[e] for e,m in counts.items() if m<=1)
        # Link weight 2, one-intermediate weight 4, all other factors 1.
        totals[short] += prod(2 if m==0 else 4 if m==1 else 1 for m in counts.values())
    def visit(i,mask,counts):
        if i==len(edges):
            assert direct.pop(mask)==counts
            return
        a,b = e = edges[i]
        m = sum(bool(mask & index[a,k]) and bool(mask & index[k,b]) for k in range(a+1,b))
        if m==0:
            visit(i+1,mask,counts)
        visit(i+1,mask | index[e],{**counts,e:m})
    cardinality = len(direct)
    visit(0,0,{})
    assert not direct
    # Subset sums give the weight of all orders covered by each candidate, including strict subsets.
    for bit in index.values():
        for j in range(size):
            if j&bit:
                totals[j] += totals[j^bit]
    assert all(total <= 4**bin(j).count('1') for j,total in enumerate(totals))
    print(f"n={n}: {cardinality} transitive orders, {size} covering graphs OK")

def transitions():
    # log(q)=2 atanh((q-1)/(q+1)), positive terms, geometric remainder.
    def log_interval(q):
        z=(q-1)/(q+1)
        lower = 2*sum(z**(2*j+1)/(2*j+1) for j in range(16))
        return lower, lower+2*z**33/(33*(1-z*z))
    for d, decimal in [(16,'0.04473531'),(10,'0.07303303')]:
        lo,hi=F(1),F(2)
        for _ in range(65):
            mid=(lo+hi)/2
            if mid**d-mid-1>0:
                hi=mid
            else:
                lo=mid
        assert lo**d-lo-1<0<hi**d-hi-1 and hi-lo==F(1,2**65)
        error=F(1,2*10**8)
        assert F(decimal)-error < log_interval(lo)[0] < log_interval(hi)[1] < F(decimal)+error
        print(f"transition d={d}: log(root) rounds to {decimal} OK")

def thin():
    # Compare ordinary series coefficients after removing the common Poisson exponential.
    g = [1,-9,16,-8]  # overall constant omitted
    for p in [F(1,7),F(2,3),F(1)]:
        law = [F(1)]
        for m in range(36):
            a = sum(x*y for x,y in zip(g,law))
            law = [(1-p)*x+p*y for x,y in zip(law+[0],[0]+law)]
            b = sum((1-p)**(m-j)/fac(m-j)*p**j*g[j]/fac(j) for j in range(min(m+1,4)))
            assert a/fac(m)==b and abs(a)<=16
    print("Thinning: three probabilities, coefficients m=0..35 OK")

if __name__ == "__main__":
    print(sys.version.split()[0])
    rows()
    transfer()
    for n in range(1,7):
        orders(n)
    thin()
    transitions()
