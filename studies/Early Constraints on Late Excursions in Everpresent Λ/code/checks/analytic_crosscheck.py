"""Independent frozen-moment identities and finite-mesh diagnostics.

Neither sampled values nor local optimization certify a continuous maximum.
"""
import sympy as sp
import mpmath as mp


def frozen():
    # d/du = H^{-1} d/dt, u=log a. Use independent formal functions.
    u = sp.Symbol("u", real=True)
    a = sp.exp(u)
    F = sp.Function("F", positive=True)(u)
    H = sp.Function("H", positive=True)(u)
    J = [sp.Function(f"J{i}")(u) for i in range(4)]
    P = [J[j]*F**sp.Rational(j+1, 2)/a**(3-j) for j in range(4)]
    slope = -F.diff(u)/F
    for j in range(4):
        raw = a**3/H if j == 0 else j*J[j-1]/(a*H)
        actual = P[j].diff(u).subs(J[j].diff(u), raw)
        source = 1 if j == 0 else j*P[j-1]
        expected = source/sp.sqrt(H**2/F) - (3-j+(j+1)*slope/2)*P[j]
        if sp.simplify(actual-expected) != 0:
            raise AssertionError(j)
        print("Frozen moment", j, "residual = 0")


def samples():
    # On (0,1], psi(B) >= B^2/2 and pi^2/4-B^2/2 can drop
    # below 2 near 1. Keep both terms, using the integrated series.
    def gap(x):
        psi = x*x/2*mp.hyper([1,1],[mp.mpf("1.5"),2],x*x/2)
        return max(mp.pi**2/(4*x*x)-mp.mpf(".5"), 1/psi)

    for name,T,D,K,cap in [
        ("4.4 baseline","82","52","9.05","3.1e-9"),
        ("4.4 relaxed","41","45","7.12","5.11e-6"),
        ("5.2 baseline","82.7","50.23","9.955","1.13e-9"),
        ("5.2 relaxed","41.26","44.56","8.123","2.08e-6")
    ]:
        T,D,K,cap = map(mp.mpf,(T,D,K,cap))
        def value(x):
            a = gap(x)*T/D
            def h(y):
                return mp.hyp1f1(a/2,mp.mpf(".5"),y*y/2)
            return mp.sqrt(2/mp.pi)*x*(h(x) if name.startswith("5") else 1)/h(K*x)
        coarse, x = max((value(mp.mpf(j)/200),mp.mpf(j)/200) for j in range(1,200))
        finer, y = max((value(x+mp.mpf(j)/100000),x+mp.mpf(j)/100000)
                       for j in range(-499,500))
        if not coarse < finer < cap:
            raise AssertionError(name)
        print(name, "199-node sample", mp.nstr(x,9), mp.nstr(coarse,14),
              "larger off-grid value", mp.nstr(y,9), mp.nstr(finer,14),
              "published cap", mp.nstr(cap,5))


if __name__ == "__main__":
    frozen()
    with mp.workdps(50):
        samples()
