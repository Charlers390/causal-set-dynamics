"""Independent all-rational check of Table 2. Standard library only.
Compute first, then compare the saved numerators and rounded table values.
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import re
import json

S = 10**78
N = 40

def ceildiv(a,b):
    return -(-a//b)

def exp_bounds(x):
    # Positive Taylor terms, reduced to [0,1/4]. Scale every endpoint by S.
    assert x >= 0
    x = Q(x)
    k = 0
    while 4*x>1:
        x /= 2
        k += 1
    p,q = x.numerator,x.denominator
    a=b=L=U=S
    for j in range(1,N+1):
        a = a*p//(j*q)
        b = ceildiv(b*p,j*q)
        L += a
        U += b
    # First omitted term times 2 bounds the entire tail.
    U += ceildiv(2*b*p,(N+1)*q)
    for _ in range(k):
        L,U=L*L//S,ceildiv(U*U,S)
    return Q(L,S),Q(U,S)

def atan_sum(q,n):
    return sum(Q((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(n))

TIMES = (1, 2, 4, 8, 16, 32, 64)
CASES = (("Baseline", 9, "0.5", 100, "6.68", 82, 65),
         ("Relaxed", 6, "0.4", 2, "5.4", 41, 58))


def compute():
    """Input consists only of explicit rational constants."""
    rows = {}
    pi_lower = 16*atan_sum(5,44)-4*atan_sum(239,15)
    assert pi_lower > Q('3.14159265358')
    root = Q(2)/pi_lower
    mass = Q(1+isqrt(root.numerator*S*S//root.denominator), S)
    assert mass**2 > root
    f = Q('.045')
    eh = exp_bounds(Q(1,2))[1]
    e = exp_bounds(1)[0]
    for name,power,threshold,g,ratio,t0,d0 in CASES:
        z,r,K,T,D = 10**power,Q(threshold),Q(ratio),Q(t0),Q(d0)
        assert Q(z+1,1001)**6*((1-f)/(1+f))**2 > exp_bounds(T)[1]
        assert 1001**8*((1+g)/(1-f))**2 < exp_bounds(D)[0]
        assert 2<K and K**2 < Q(1485,3360)*(min(r,g*(1-r)/(1+g))*(1-f)/(f*(1+f)))**2
        tail = exp_bounds(8*(K*K-1))[0]
        best = [max(1/exp_bounds((4*pi_lower**2-Q(1,2))*T/t)[0],
                    8*K*(1+D/t)/tail) for t in TIMES]
        where = [-1]*len(TIMES)
        L = K-1
        assert L>4 and pi_lower**2/4-Q(1,32)>2
        aux = max(mass*D/(4*e*T*L**2),
                  8*L*D/(e*T*exp_bounds(8*(L**2-1))[0]))
        for i in range(100,1600):
            u,l=Q(i+1,400),Q(i,400)
            c=exp_bounds(u*u/2)[1]-1
            gap=max(pi_lower**2/(4*u*u)-Q(1,2),1/c)
            y=K*l
            assert y>1
            low=Q(5,6)*(exp_bounds(y*y/2)[0]-eh)/y
            assert low>0 and gap>0
            m=min(Q(1),mass*u)
            w=L*l
            assert w>1
            denom=max(w*w/2+w**4/12+w**6/90, Q(5,6)*(exp_bounds(w*w/2)[0]-eh)/w)
            aux=max(aux,m*D/(e*T*gap*denom))
            for j,t in enumerate(TIMES):
                candidate=m*(c+D/t)/(low*exp_bounds(gap*T/t)[0])
                if candidate>best[j]:
                    best[j],where[j]=candidate,i
        rows[name]=(best,where,aux)
    return rows


def check_outputs(rows, text, saved):
    lines=[s for s in text.splitlines() if s.startswith(("Baseline ($","Relaxed ($")) and s.count("&")==7]
    assert len(lines)==2, "memory table shape"
    assert type(saved["divisor"]) is int and saved["divisor"]==10**60
    for line,(name,power,r,g,K,T,D) in zip(lines,CASES):
        parts=line.removesuffix(r"\\").split(" & ")
        assert len(parts)==8 and parts[0]==f"{name} ($z=10^{power}, r={r}$)", "memory regime"
        row=saved[name.lower()]
        assert [row[k] for k in ("z_max","target","auxiliary","K_lower","T_lower","D_upper")]==[
            10**power,r,g,K,T,D], "memory metadata"
        best,where,aux=rows[name]
        assert len(best)==len(where)==len(TIMES)
        for tau,b,index,cell in zip(TIMES,best,where,parts[1:]):
            match=re.fullmatch(r'\$(\d\.\d{2})\\times 10\^\{(-\d+)\}\$', cell)
            assert match, "memory number"
            unit=Q(10)**int(match[2])
            cap=Q(match[1])*unit
            den=saved["divisor"]
            n=row["fixed_tau"][str(tau)]
            assert type(n) is int and b <= Q(n,den), "memory numerator"
            assert cap-unit/100 < Q(n,den) <= cap, "memory rounding"
            assert index==row["worst_cell_index"][str(tau)], "memory cell"
        assert type(row["uniform_tau"]) is int and aux<=Q(row["uniform_tau"],den), "auxiliary numerator"


def check():
    rows=compute()
    root=Path(__file__).resolve().parents[2]
    text=(root/"reference/table_values.txt").read_text(encoding="utf8")
    saved=json.loads((root/"code/data/fixed_memory_bounds.json").read_bytes())
    check_outputs(rows,text,saved)
    for name,(best,where,aux) in rows.items():
        for tau,b,index in zip(TIMES,best,where):
            print(name,tau,'cell',index,'upper in units of 1e-60:',ceildiv(b.numerator*10**60,b.denominator))
        print(name,'auxiliary upper in units of 1e-60:',ceildiv(aux.numerator*10**60,aux.denominator))
    print("All 14 fixed-memory bounds and both auxiliary bounds verified by integer enclosures.")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Assertions required")
    check()
