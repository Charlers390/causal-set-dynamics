"""Table 2 / Remark 4.5. Directed interval bounds for the continuum of amplitudes.
Run with Python 3.9+ and mpmath. Output integers divided by 10**60.
"""
import json
from pathlib import Path
from mpmath import iv

SCALE = 10**60
TAUS = (1, 2, 4, 8, 16, 32, 64)


def up(v):
    # No float comparison or lossy rounding at serialization.
    n = int((v*SCALE).b) + 1 + int((v*SCALE).b)//10**50
    if not (v.b <= (iv.mpf(n)/SCALE).a):
        raise ArithmeticError("rounding check failed")
    return n


def scenario(z, r, g, k, t, d):
    x = iv.mpf
    f = x("0.045")
    R = x(r)
    G = x(g)
    K = x(k)
    T = x(t)
    D = x(d)
    base = iv.sqrt(x(1485)/3360)*(1-f)/(f*(1+f))
    assert K > 2 and K < base*R and K < base*G*(1-R)/(1+G)
    assert 0 < T < 6*iv.log(x(z+1)/1001)+2*iv.log((1-f)/(1+f))
    assert D > 8*iv.log(x(1001))+2*iv.log((1+G)/(1-f))
    # Lower barrier for psi(y), valid for y > 1
    def lower(y):
        assert y > 1
        return x(5)/6*(iv.exp(y*y/2)-iv.exp(x(1)/2))/y

    # Small B <= 1/4: use the survival factor alone for fixed tau.
    small = x(1)/4
    rates = iv.pi**2/(4*small**2)-x(1)/2
    best = {tau: up(iv.exp(-rates*T/tau)) for tau in TAUS}
    at = {tau: "small" for tau in TAUS}
    # Uniform in tau: innovation + eigenvalue bound, for B <= 1/4.
    universal = up(iv.sqrt(2/iv.pi)*small*D/(iv.exp(1)*T*(K-1)**2))
    for i in range(100, 1600):
        lo, hi = x(i)/400, x(i+1)/400
        c = iv.exp(hi**2/2)-1
        gap = iv.pi**2/(4*hi**2)-x(1)/2
        rate = gap if gap > 1/c else 1/c
        mass = iv.sqrt(2/iv.pi)*hi
        if mass > 1:
            mass = x(1)
        denom = lower(K*lo)
        y = (K-1)*lo
        q = y*y/2+y**4/12+y**6/90
        if y > 1 and lower(y) > q:
            q = lower(y)
        universal = max(universal, up(mass*D/(iv.exp(1)*T*rate*q)))
        for tau in TAUS:
            a = up(mass*iv.exp(-rate*T/tau)*(c+D/tau)/denom)
            if a > best[tau]:
                best[tau], at[tau] = a, i
    # B >= 4. Monotone Gaussian tails, separately for fixed and arbitrary tau.
    for tau in TAUS:
        tail = up(8*K*(1+D/tau)*iv.exp(-8*(K*K-1)))
        if tail > best[tau]:
            best[tau], at[tau] = tail, "tail"
    h = K-1
    universal = max(universal, up(8*h*D/(iv.exp(1)*T)*iv.exp(-8*(h*h-1))))
    return dict(z_max=z, target=r, auxiliary=g, K_lower=k, T_lower=t, D_upper=d,
                uniform_tau=universal, fixed_tau=best, worst_cell_index=at)


def certify():
    precision = iv.dps
    try:
        iv.dps = 55
        return dict(divisor=SCALE,
                    baseline=scenario(10**9, "0.5", 100, "6.68", 82, 65),
                    relaxed=scenario(10**6, "0.4", 2, "5.4", 41, 58))
    finally:
        iv.dps = precision


if __name__ == "__main__":
    result = certify()
    path = Path(__file__).resolve().parents[1]/"data"/"fixed_memory_bounds.json"
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode('utf-8'))
    for key in ("baseline", "relaxed"):
        row = result[key]
        print(key, row["uniform_tau"]/SCALE,
              [v/SCALE for v in row["fixed_tau"].values()])
