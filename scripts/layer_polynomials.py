"""Compare labelled height-2 and height-3 polynomials, for n up to 6."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from itertools import combinations,product
from math import factorial as fac, comb
if not __debug__: raise RuntimeError("Run without -O")

def direct(n):
    # Enumerate all forward graphs and discard failures of transitivity.
    # Count with a distinguished linear extension, then divide out its multiplicity.
    pairs=list(combinations(range(n),2))
    ans={2:Counter(),3:Counter()}
    for mask in range(1<<len(pairs)):
        rel={e for pos,e in enumerate(pairs) if mask>>pos&1}
        if any((i,j) in rel and (j,k) in rel and (i,k) not in rel
               for i,j,k in combinations(range(n),3)):
            continue
        pre=[sum(1<<i for i in range(j) if (i,j) in rel) for j in range(n)]
        level=[]
        for j in range(n):
            level.append(1+max([level[i] for i in range(j) if (i,j) in rel] or [0]))
        rank=max(level)
        if rank not in ans: continue
        @lru_cache(None)
        def extensions(s):
            if not s: return 1
            return sum(extensions(s^(1<<i)) for i in range(n) if s>>i&1 and not pre[i]&s)
        counts=[0]*(n-1)
        for i,j in rel:
            counts[sum((i,k) in rel and (k,j) in rel for k in range(i+1,j))]+=1
        ans[rank][tuple(counts)]+=Fraction(fac(n),extensions((1<<n)-1))
    return ans

def mul(a,b):
    out=Counter()
    for x,v in a.items():
        for y,w in b.items():
            out[tuple(i+j for i,j in zip(x,y))]+=v*w
    return out

def formula(n):
    zero=(0,)*(n-1)
    ans={2:Counter(),3:Counter()}
    for a in range(1,n):
        g=Counter({(k,)+zero[1:]:comb(a,k) for k in range(1,a+1)})
        t=Counter({zero:comb(n,a)})
        for _ in range(n-a): t=mul(t,g)
        ans[2].update(t)
        for b in range(1,n-a):
            c=n-a-b
            for columns in product(range(1,1<<a),repeat=b):
                links=sum(bin(x).count('1') for x in columns)
                t=Counter({(links,)+zero[1:]:comb(n,a)*comb(n-a,b)})
                g=Counter()
                for v in range(1,1<<b):
                    counts=list(zero)
                    counts[0]=bin(v).count('1')
                    free=0
                    for i in range(a):
                        m=sum((v>>j&1)*(x>>i&1) for j,x in enumerate(columns))
                        if m: counts[m]+=1
                        else: free+=1
                    for k in range(free+1):
                        g[(counts[0]+k,)+tuple(counts[1:])]+=comb(free,k)
                for _ in range(c): t=mul(t,g)
                ans[3].update(t)
    return ans

for n in range(2,7):
    d=direct(n)
    assert d==formula(n)
    assert sum((-1)**p[0]*w for p,w in d[2].items())==-(1+(-1)**n)
    print(n,[(h,len(d[h]),int(sum(d[h].values()))) for h in d],"(height, monomials, labelled orders) OK")
