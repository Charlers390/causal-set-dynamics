"""All-mass rim covers for the two specified kernels. python-flint==0.6.0.
Writes rim_cover.json next to this script. The runner executes a copy
inside results/. The separately versioned reference is never overwritten.
Do not run with -O. See README.md.
"""
import sys,json
from pathlib import Path
from math import factorial
if not __debug__: raise RuntimeError("assertions required")
here=Path(__file__).resolve().parent
from flint import arb as a, arb_poly as poly, ctx
ctx.prec=768
pi=a.pi()
c=pi/24
half=a(1)/2
def kernel(u,v):
    C=a(v)/10
    B=a(u)/5+16*C
    A=-16/(3*a(6).sqrt())
    p=poly([0,1])
    M=(p+half)*p*(p-half)*(A+B*(p-half)+C*(p-half)**2)
    q=[a(0)]*6
    R=M
    for n in range(5,-1,-1):
        q[n]=R[n]
        d=poly([1])
        for k in range(1,n+1):d*=p+k
        R=R-q[n]*d
    return q,-3*M[1]

def bound(q,R):
    d=poly(q).derivative()-poly(q)
    e=(d*poly([1,1]))**2
    def I(p):
        h=(p-3)/4
        V=sum(e[k]*(h+k+1).gamma()/a(2)**(h+k+1) for k in range(len(e)))
        return ((1+h).gamma()*(1-h).gamma()*V).sqrt()/(4*c**(1+h))
    r=a(R)**(-a(1)/4)
    return 8*pi*abs(q[0])*r**8+16*pi*c*((pi/2).sqrt()*(I(9*half)*r**5+15*I(7*half)*r**7/8)+2*I(a(3))*r**8)
def check(u,v):
    q,a0=kernel(u,v)
    assert a0<0 and sum(abs(j) for j in q)<1000
    R=16
    while not bound(q,R)<-a0:
        R+=16
        assert R<=2048
    print('q,a0,R,exterior',*[float(j) for j in q],float(a0),R,float(bound(q,R)),flush=True)
    M=320
    def pref(m):return pi/(4**(m+1)*factorial(m)*factorial(m+1)*c**(m*half+1))
    def tail(m):return 1000*(4*m+30)*(m*half+7).gamma()*pref(m)*a(R)**m
    while not tail(M)<a(2)**-100: M+=32
    assert 2*(M*half+7)*R**2/(16*c*(M+1)**4)<half
    error=a(0,2*(tail(M)+tail(M+1)))
    B=[];D=[]
    for m in range(2,M):
        t=m*half+1
        J=sum(x*(t+k).gamma() for k,x in enumerate(q))
        Jp=sum(x*(t+k).gamma()*(t+k).digamma() for k,x in enumerate(q))
        f=(-1)**m*pref(m)
        B.append(f*J)
        D.append(f*(Jp/2-J*(c.log()/2+2*a(2).log()+a(m+1).digamma()+a(m+2).digamma())))
    rows=[]
    def classify(left,right,H,G,center,depth):
        val = None  # log(s) is not evaluated on a bin touching zero.
        x=a((left+right)/2,(right-left)/2)
        dx=a((left+right)/2-center,(right-left)/2)
        b=H(dx)+error
        if b>0:
            rows.append([left,right,'B>0',b.lower().str(10)])
            return
        if b<0:
            rows.append([left,right,'B<0',str(b.upper().str(10))])
            return
        if left>0:
            val=1+x*(b*x.log()+G(dx)+error)
            if val<0:
                rows.append([left,right,'Re/s<0',str(val.upper().str(10))])
                return
        if depth>40:
            raise ValueError("Unresolved rim interval", left, right, b, val)
        mid=(left+right)/2
        classify(left,mid,H,G,center,depth+1)
        classify(mid,right,H,G,center,depth+1)
    for i in range(0,R,4):
        h=poly([i+2,1])
        classify(i,i+4,poly(B)(h),poly(D)(h),i+2,0)
    assert rows[0][0]==0 and rows[-1][1]==R and all(y[1]==z[0] for y,z in zip(rows,rows[1:]))
    print('covered',len(rows),'M',M,flush=True)
    return dict(radius=R,first_omitted=M,a0=a0.str(24),exterior=bound(q,R).str(24),intervals=rows)
if __name__=='__main__':
    result={'L6':check(14,-2),'L6star':check(22,-3)}
    (here/'rim_cover.json').write_text(json.dumps(result,indent=1)+'\n')
