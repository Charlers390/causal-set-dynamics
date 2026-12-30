#!/usr/bin/env python3
"""Numerical diagnostics for the accompanying paper. See the repository README for scope."""

from __future__ import annotations

from fractions import Fraction as Q
from functools import lru_cache
import json
import math
import os

import mpmath as mp
from mpmath import iv as mp_iv
import numpy as np
import scipy.special as sp
import sympy as sym

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_JSON = os.path.join(SCRIPT_DIR, "cert_conformal_boost_iruv_and_ds4.json")

C4 = math.pi / 24.0


def verify_phi4_and_parseval_expansions() -> dict:
    """Certify Phi_4 closed form vs Fourier density and exact rational Parseval series (flat & dS_4)."""
    mp.mp.dps = 50
    X_t, u_t = mp.mpf("1.3"), mp.mpf("0.9")
    sq = mp.sqrt(1 + X_t ** 2)
    phi_closed = (384 / u_t ** 4) * (
        mp.cos(u_t * X_t / 2) - mp.cos(u_t * sq / 2) - (u_t / (4 * sq)) * mp.sin(u_t * sq / 2)
    )
    phi_int = mp.quad(
        lambda p: 6 * p * (1 - p) * mp.hyper([], [3], -(u_t ** 2) * p * (1 - p) / 4) * mp.cos(u_t * X_t * (p - mp.mpf("0.5"))),
        [0, 1],
    )
    phi_diff = float(abs(phi_closed - phi_int))
    assert phi_diff < 1e-40

    # Exact rational expansion of u J_3^{flat}(u) = 2 pi int_0^1 h_{u^2}(p)^2 dp
    # h_w(p) = sum_{n>=0} b_n w^n A^{n+1}, b_n = 12 / ((-4)^n n! (n+2)!)
    b = [sym.Rational(12, ((-4) ** n) * sym.factorial(n) * sym.factorial(n + 2)) for n in range(7)]
    c_flat = []
    for n in range(7):
        conv = sum(b[j] * b[n - j] for j in range(n + 1))
        beta_val = sym.gamma(n + 3) ** 2 / sym.gamma(2 * n + 6)
        c_flat.append(sym.simplify(2 * sym.pi * beta_val * conv))

    expected_flat = [
        sym.Rational(12, 5) * sym.pi,
        -sym.Rational(3, 35) * sym.pi,
        sym.Rational(1, 720) * sym.pi,
        -sym.Rational(1, 73920) * sym.pi,
        sym.Rational(1, 11182080) * sym.pi,
        -sym.Rational(1, 2322432000) * sym.pi,
        sym.Rational(1, 631701504000) * sym.pi,
    ]
    for a_v, e_v in zip(c_flat, expected_flat):
        assert sym.simplify(a_v - e_v) == 0

    # Exact rational expansion of curved 4D dS_4:
    # u J_3^{dS_4}(u) = 2 pi int_0^1 du_q int_0^1 dy 36 y^2 (1-y)^2 [(1-y) + y u_q]^2 F(A)^2
    # where F(A) = 8 J_2(A)/A^2 = sum_{j>=0} f_j A^{2j}, f_j = 2 / ((-4)^j j! (j+2)!) = b_j / 6
    # A^2 = u^2 y(1-y) / [(1-y) + y u_q]^2
    # => [u^{2n}] u J_3^{dS_4} = 2 pi * 36 * (sum_{j=0}^n f_j f_{n-j}) * int_0^1 dy y^{n+2}(1-y)^{n+2} * I_q(n, y)
    # where I_q(n, y) = int_0^1 [(1-y) + y u_q]^{2 - 2n} du_q
    f_c = [b[j] / 6 for j in range(5)]
    y_s, uq_s = sym.symbols("y uq", positive=True)
    c_ds4 = []
    for n in range(5):
        conv_f = sum(f_c[j] * f_c[n - j] for j in range(n + 1))
        if n == 0:
            # int_0^1 [(1-y) + y uq]^2 duq = (1-y)^2 + y(1-y) + y^2/3 = 1 - y + y^2/3
            Iq = (1 - y_s) ** 2 + y_s * (1 - y_s) + y_s ** 2 / 3
        elif n == 1:
            Iq = sym.Integer(1)
        else:
            # int_0^1 [(1-y) + y uq]^{2-2n} duq = (1/(y (3-2n))) [1 - (1-y)^{3-2n}]
            # = (1/(2n-3)) * ((1-y)^{3-2n} - 1) / y
            p = 2 * n - 3
            Iq = sym.cancel(((1 - y_s) ** (-p) - 1) / (p * y_s))
        y_int = sym.integrate(sym.expand((y_s ** (n + 2)) * ((1 - y_s) ** (n + 2)) * Iq), (y_s, 0, 1))
        c_ds4.append(sym.simplify(72 * sym.pi * conv_f * y_int))

    expected_ds4 = [
        sym.Rational(10, 7) * sym.pi,
        -sym.Rational(3, 35) * sym.pi,
        sym.Rational(1, 320) * sym.pi,
        -sym.Rational(11, 100800) * sym.pi,
        sym.Rational(131, 25804800) * sym.pi,
    ]
    for a_v, e_v in zip(c_ds4, expected_ds4):
        assert sym.simplify(a_v - e_v) == 0

    ratios = [sym.simplify(c_ds4[n] / c_flat[n]) for n in range(5)]
    assert ratios == [
        sym.Rational(25, 42),
        sym.Integer(1),
        sym.Rational(9, 4),
        sym.Rational(121, 15),
        sym.Rational(1703, 30),
    ]

    # Verify exact k_E^5 and k_E^7 boost coefficients:
    # From C_{L_IR} = -32 pi int_0^inf tau^2 xi^2 K''(xi) J_3(k_E tau) dtau
    # n=3 (u^6): factor = -32 pi * [1/(4 c4^{3/2})] * [6*4/4] * (4 pi / 3) * c_6 ...
    # Check exact numbers:
    # flat k_E^5 coeff = +192 pi / 385, flat k_E^7 coeff = -3 pi / 13
    # dS_4 k_E^5 coeff = (121/15) * (192 pi / 385) = 704 pi / 175
    # dS_4 k_E^7 coeff = (1703/30) * (-3 pi / 13) = -131 pi / 10
    assert sym.simplify(ratios[3] * sym.Rational(192, 385) - sym.Rational(704, 175)) == 0
    assert sym.simplify(ratios[4] * (-sym.Rational(3, 13)) - (-sym.Rational(131, 10))) == 0

    return {
        "phi4_closed_vs_integral_diff": phi_diff,
        "flat_J3_coeffs": [str(v) for v in c_flat],
        "dS4_J3_coeffs": [str(v) for v in c_ds4],
        "dS4_over_flat_ratios": [str(v) for v in ratios],
        "dS4_kE5_amplification": float(ratios[3]),
        "dS4_kE7_amplification": float(ratios[4]),
    }


def verify_five_regulators_symbolic() -> dict:
    """Verify exact asymptotic slopes alpha_chi and universal -s finite term for all five IR regulators."""
    u, s, L, tau = sym.symbols("u s L tau", positive=True)
    # (i) Exponential: chi(u) = exp(-u) => alpha = 1
    a_exp = sym.integrate(sym.exp(-u), (u, 0, sym.oo))
    # (ii) Gaussian: chi(u) = exp(-u^2) => alpha = sqrt(pi)/2
    a_gauss = sym.integrate(sym.exp(-u ** 2), (u, 0, sym.oo))
    # (iii) Finite slab: chi(u) = (1 - u) 1_{[0,1]} => alpha = 1/2
    a_slab = sym.integrate(1 - u, (u, 0, 1))
    # (iv) Diamond apex: chi(u) = 1_{[0, 1/2]} => alpha = 1/2
    a_apex = sym.integrate(1, (u, 0, sym.Rational(1, 2)))
    # (v) Strictly covariant 4D diamond bulk: chi(u) = (1 - 2 u)^2 1_{[0, 1/2]} => alpha = 1/6
    a_diam = sym.integrate((1 - 2 * u) ** 2, (u, 0, sym.Rational(1, 2)))

    assert a_exp == 1
    assert a_gauss == sym.sqrt(sym.pi) / 2
    assert a_slab == sym.Rational(1, 2)
    assert a_apex == sym.Rational(1, 2)
    assert a_diam == sym.Rational(1, 6)

    # Verify exact diamond bulk integral W_diam(s; tau, L) = int_s^{c_max} (4 tau^2 / L^2) (c_max - c)^2 dc
    c = sym.Symbol("c", positive=True)
    cmax = L / (2 * tau) + tau / (2 * L)
    W_diam = sym.simplify(sym.integrate((4 * tau ** 2 / L ** 2) * (cmax - c) ** 2, (c, s, cmax)))
    assert sym.simplify(W_diam - (4 * tau ** 2 / (3 * L ** 2)) * (cmax - s) ** 3) == 0
    # Check asymptotic expansion as L -> infinity up to O(L^0): (1/6) (L/tau) - s + O(1/L)
    W_ser = sym.series(W_diam.subs(L, 1 / u), u, 0, 1).removeO().subs(u, 1 / L)
    assert sym.simplify(W_ser - (L / (6 * tau) - s)) == 0

    return {
        "alpha_exp": "1",
        "alpha_gauss": "sqrt(pi)/2",
        "alpha_slab": "1/2",
        "alpha_diamond_apex": "1/2",
        "alpha_diamond_bulk": "1/6",
        "W_diam_asymptotic_diff": 0,
    }


def compute_boost_scales_and_finite_part() -> dict:
    """Certify boost-breakdown scales and compute exact finite-part F_0^{exact}(k_E) + certified zeros."""
    def poly_q(extra):
        L = 4 + len(extra)
        qs = sym.symbols("q0:4")
        qa = list(qs) + extra
        eqs = [
            sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(1, 2)) for n in range(L)), 0),
            sym.Eq(sum(qa[n] * sym.gamma(n + 1) for n in range(L)), 0),
            sym.Eq(sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) for n in range(L)), 0),
            sym.Eq(
                sum(qa[n] * sym.gamma(n + sym.Rational(3, 2)) * sym.polygamma(0, n + sym.Rational(3, 2)) for n in range(L)),
                -4 * sym.sqrt(sym.pi) / (3 * sym.sqrt(6)),
            ),
        ]
        sol = sym.solve(eqs, qs, dict=True)[0]
        q_ex = [sym.simplify(sol[s]) for s in qs] + list(extra)
        c4log_ex = sym.simplify(sym.Rational(3, 4) / sym.pi * sum(q_ex[n] * sym.gamma(n + 2) for n in range(L)))
        return [float(sym.N(v, 30)) for v in q_ex], float(sym.N(c4log_ex, 30))

    q_L6s, c4_L6s = poly_q([sym.Rational(22, 5), sym.Rational(-3, 10)])
    q_BDG, c4_BDG = poly_q([])

    E_Pl = 1.22089e19  # GeV
    ratio_IR = 1e-61

    k_boost_flat_L6s = ((385.0 / (32.0 * math.pi * abs(c4_L6s))) ** (1.0 / 3.0)) * E_Pl * (ratio_IR ** (1.0 / 3.0))
    k_boost_flat_BDG = ((385.0 / (32.0 * math.pi * abs(c4_BDG))) ** (1.0 / 3.0)) * E_Pl * (ratio_IR ** (1.0 / 3.0))
    k_boost_dS4_L6s = ((1050.0 / (704.0 * math.pi * abs(c4_L6s))) ** (1.0 / 3.0)) * E_Pl * (ratio_IR ** (1.0 / 3.0))

    assert abs(k_boost_flat_L6s - 0.11665) < 1e-3
    assert abs(k_boost_flat_BDG - 0.12137) < 1e-3
    assert abs(k_boost_dS4_L6s - 0.0582) < 5e-4

    # Exact N=38 rational-moment Mellin series + 62-digit mpmath.iv certified brackets
    @lru_cache(None)
    def H_q(n: int) -> Q:
        return sum((Q(1, i) for i in range(1, n + 1)), Q(0))

    @lru_cache(None)
    def beta_q(a: int, b: int) -> Q:
        return Q(math.factorial(a - 1) * math.factorial(b - 1), math.factorial(a + b - 1))

    def b_q(n: int) -> Q:
        return Q(12, ((-4) ** n) * math.factorial(n) * math.factorial(n + 2))

    @lru_cache(None)
    def g_autocorr_q(n: int) -> dict[int, Q]:
        dct: dict[int, Q] = {}
        for i in range(n + 1):
            j = n - i
            for l in range(i + 2):
                for r in range(j + 2):
                    d = n + 3 + l + r
                    val = (
                        b_q(i) * b_q(j) * ((-1) ** (l + r))
                        * math.comb(i + 1, l) * math.comb(j + 1, r)
                        * beta_q(i + 2 + l, j + 2 + r)
                    )
                    dct[d] = dct.get(d, Q(0)) + val
        assert sum(d * v for d, v in dct.items()) == 0
        return dct

    @lru_cache(None)
    def angular_q(j: int, r: int) -> tuple[Q, Q]:
        A_q, B_q = Q(0), Q(0)
        if r == 0 and j == 0:
            A_q = Q(2)
        if r == 1:
            A_q = 2 * b_q(j) * beta_q(j, j + 2) if j else Q(-12)
        if r == 2:
            A_q = 4 * sum(d * H_q(d - 1) * v for d, v in g_autocorr_q(j).items())
        for m in range(1, j + 1):
            n = j - m
            z = 2 * m - 1
            D = Q(4, (4 ** m) * math.factorial(m - 1) * math.factorial(m))
            if r == 0:
                if n:
                    continue
                I_q, J_q = Q(1), Q(0)
            elif r == 1:
                I_q = b_q(n) * beta_q(z + n + 1, n + 2)
                J_q = I_q * (H_q(z + n) - H_q(z + 2 * n + 2))
            else:
                I_q = 2 * sum(v * beta_q(z, d + 1) for d, v in g_autocorr_q(n).items())
                J_q = 2 * sum(
                    v * beta_q(z, d + 1) * (H_q(z - 1) - H_q(z + d))
                    for d, v in g_autocorr_q(n).items()
                )
            A_q += D * (J_q - I_q * (H_q(m - 1) + H_q(m)) / 2)
            B_q += D * I_q
        return A_q, B_q

    mp.mp.dps = 80
    pi80 = mp.pi
    c80 = pi80 / 24
    N_SER = 38

    def num80(x: Q) -> mp.mpf:
        return mp.mpf(x.numerator) / x.denominator

    def build_series_exact(kind: str):
        q_mp = [4 / mp.sqrt(6) * num80(a) for a in (Q(1), Q(-9), Q(8), Q(-4, 3), Q(0), Q(0))]
        if kind == "L6":
            delta = [mp.mpf(y) for y in (".05625", "-6.50625", "23.325", "-18.3", "4.4", "-.3")]
            q_mp = [x + y for x, y in zip(q_mp, delta)]

        C_ser = []
        L_ser = []
        for j in range(N_SER + 1):
            s_v = mp.mpf(j - 1) / 2
            mom = mp.fsum(q_mp[n] * mp.gamma(s_v + n + 1) for n in range(6))
            dmom = mp.fsum(q_mp[n] * mp.gamma(s_v + n + 1) * mp.digamma(s_v + n + 1) for n in range(6))
            pref = (c80 ** (-s_v - 1)) / 4
            C_ser.append(
                -64 * (pi80 ** 2) * num80(sum(g_autocorr_q(j).values()))
                * pref * (s_v + 1) * (s_v + 2) * mom
            )
            L_ser.append([mp.mpf(0), mp.mpf(0)])
            for r in range(3):
                Aq, Bq = map(num80, angular_q(j, r))
                P_v = [1, -(s_v + 1), (s_v + 1) * (s_v + 2)][r]
                dP_v = [0, -1, 2 * s_v + 3][r]
                I_v = pref * P_v * mom
                J_v = pref * ((dP_v - P_v * mp.log(c80)) * mom + P_v * dmom) / 4
                term = [(Aq + Bq * (mp.euler - mp.log(2))) * I_v + Bq * J_v, Bq * I_v]
                for ix in (0, 1):
                    L_ser[j][ix] += -32 * pi80 * [2, 4, 1][r] * term[ix]

        assert max(abs(x) for x in C_ser[:3]) < mp.mpf("1e-60")
        assert abs(L_ser[2][0] - 6) < mp.mpf("1e-60")

        def eval_F(k_val: float) -> mp.mpf:
            kv = mp.mpf(str(k_val))
            z = kv * kv
            return mp.fsum((a + d * mp.log(kv)) * (z ** j) for j, (a, d) in enumerate(L_ser)) / (6 * z * z)

        return C_ser, L_ser, eval_F

    C_L6s, _, eval_F_L6s = build_series_exact("L6")
    C_BDG, _, eval_F_BDG = build_series_exact("BDG")

    # Verify exact C[3] match to (+192 pi / 385) * c_{4,log}
    assert abs(float(C_L6s[3]) - (192.0 * math.pi / 385.0) * c4_L6s) < 1e-13
    assert abs(float(C_BDG[3]) - (192.0 * math.pi / 385.0) * c4_BDG) < 1e-13

    # Cross-check F_0^{exact} at k_E = 0.15, 0.65, 1.00
    F0_L6s_015 = float(eval_F_L6s(0.15))
    F0_L6s_065 = float(eval_F_L6s(0.65))
    F0_L6s_100 = float(eval_F_L6s(1.00))
    assert abs(F0_L6s_015 - 0.7907834) < 1e-6
    assert abs(F0_L6s_065 - (-0.4150976)) < 1e-6
    assert abs(F0_L6s_100 - (-0.9516573)) < 1e-6

    k0_L6s = float(mp.findroot(lambda x: eval_F_L6s(x), (mp.mpf("0.45"), mp.mpf("0.50"))))
    k0_BDG = float(mp.findroot(lambda x: eval_F_BDG(x), (mp.mpf("0.45"), mp.mpf("0.50"))))
    assert abs(k0_L6s - 0.4683651988384274) < 1e-12
    assert abs(k0_BDG - 0.4931697097095146) < 1e-12

    # Rigorous 62-digit mpmath.iv interval certification with tail bound 2*T_39 < 1e-15
    def certify_iv_bracket(kind: str) -> dict:
        mp_iv.dps = 62
        iq = lambda a: mp_iv.mpf(a.numerator) / a.denominator
        ell = mp_iv.log(2)
        c0 = mp_iv.pi / 24

        def gpair(d: int):
            if d % 2:
                G_v, D_v, j0 = mp_iv.sqrt(mp_iv.pi), -mp_iv.euler - 2 * ell, 1
            else:
                G_v, D_v, j0 = mp_iv.mpf(1), -mp_iv.euler, 2
            for z_i in range(j0, d, 2):
                G_v *= mp_iv.mpf(z_i) / 2
                D_v += mp_iv.mpf(2) / z_i
            return G_v, G_v * D_v

        q_iv = [4 / mp_iv.sqrt(6) * iq(a) for a in (Q(1), Q(-9), Q(8), Q(-4, 3), Q(0), Q(0))]
        if kind == "L6":
            q_iv = [x + mp_iv.mpf(y) for x, y in zip(q_iv, [".05625", "-6.50625", "23.325", "-18.3", "4.4", "-.3"])]
        cs_iv = []
        for j in range(N_SER + 1):
            nu = mp_iv.mpf(j + 1) / 2
            D_fac = 1 / (4 * mp_iv.sqrt(c0 ** (j + 1)))
            M_v, Mp_v = [sum(a * b for a, b in zip(q_iv, terms)) for terms in zip(*(gpair(j + 1 + 2 * i) for i in range(6)))]
            A0_v = B0_v = mp_iv.mpf(0)
            for r in range(3):
                Aq, Bq = map(iq, angular_q(j, r))
                P_v = [1, -nu, nu * (nu + 1)][r]
                P1_v = [0, -1, 2 * nu + 1][r]
                I_v = D_fac * P_v * M_v
                J_v = D_fac * ((P1_v - mp_iv.log(c0) * P_v) * M_v + P_v * Mp_v) / 4
                wt_v = -32 * mp_iv.pi * [2, 4, 1][r] / 6
                A0_v += wt_v * ((Aq + Bq * (mp_iv.euler - ell)) * I_v + Bq * J_v)
                B0_v += wt_v * Bq * I_v
            cs_iv.append((A0_v, B0_v))
        T39_q = Q((10 ** 13) * (41 ** 2) * math.factorial(27), math.factorial(39) ** 2) * (Q(27, 4) ** 39)
        assert 2 * T39_q < Q(1, 10 ** 15)
        err_iv = mp_iv.mpf(["-1e-15", "1e-15"])
        lo_s, hi_s = ("0.46836519883", "0.46836519885") if kind == "L6" else ("0.49316970970", "0.49316970972")
        eval_iv = lambda k_iv: sum((k_iv ** 2) ** (i - 2) * (a + b * mp_iv.log(k_iv)) for i, (a, b) in enumerate(cs_iv)) + err_iv
        v_lo = eval_iv(mp_iv.mpf(lo_s))
        v_hi = eval_iv(mp_iv.mpf(hi_s))
        assert v_lo > 0 and v_hi < 0
        return {"bracket": [lo_s, hi_s], "F0_left_lower": float(v_lo.a), "F0_right_upper": float(v_hi.b)}

    iv_L6s = certify_iv_bracket("L6")
    iv_BDG = certify_iv_bracket("BDG")

    # Curves for Figure 2
    k_grid = np.linspace(0.08, 1.15, 55)
    F0_L6s_curve = [float(eval_F_L6s(float(k))) for k in k_grid]
    F0_BDG_curve = [float(eval_F_BDG(float(k))) for k in k_grid]

    return {
        "k_boost_flat_L6s_GeV": k_boost_flat_L6s,
        "k_boost_flat_BDG_GeV": k_boost_flat_BDG,
        "k_boost_dS4_L6s_GeV": k_boost_dS4_L6s,
        "F0_L6s_k0p15": F0_L6s_015,
        "F0_L6s_k0p65": F0_L6s_065,
        "F0_L6s_k1p00": F0_L6s_100,
        "k0_zero_L6s": k0_L6s,
        "k0_zero_BDG": k0_BDG,
        "iv_bracket_L6s": iv_L6s,
        "iv_bracket_BDG": iv_BDG,
        "k_grid": k_grid,
        "F0_L6s_curve": F0_L6s_curve,
        "F0_BDG_curve": F0_BDG_curve,
    }


def make_figure_2(parseval_cert: dict, fp_cert: dict) -> None:
    """Generate publication-grade 2-panel Figure 2 for Paper II."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "mathtext.fontset": "cm",
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a): Exact finite-part conformal form factor F_0^{exact}(k_E) and certified zeros
    ax = axes[0]
    kg = fp_cert["k_grid"]
    ax.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax.plot(kg, fp_cert["F0_L6s_curve"], color="#1f4e79", lw=1.9, label=r"Benchmark $L=6^*$ ($k_0 = 0.4684\,E_k$)")
    ax.plot(kg, fp_cert["F0_BDG_curve"], color="#c0392b", lw=1.6, ls="-.", label=r"4D BDG $L=4$ ($k_0 = 0.4932\,E_k$)")
    ax.scatter([fp_cert["k0_zero_L6s"], fp_cert["k0_zero_BDG"]], [0.0, 0.0], color=["#1f4e79", "#c0392b"], s=34, zorder=5)
    ax.set_xlim(0.05, 1.15)
    ax.set_ylim(-1.2, 1.15)
    ax.set_xlabel(r"Spacelike momentum $k_E / E_k$")
    ax.set_ylabel(r"Conformal finite part $F_0^{\mathrm{exact}}(k_E)$")
    ax.set_title(r"(a) Subtracted form factor and numerical zeros")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Curved dS_4 vs flat-space Parseval amplification ratios across orders u^{2n}
    ax = axes[1]
    orders = [r"$u^0$", r"$u^2$", r"$u^4$", r"$u^6$ ($k_E^5$)", r"$u^8$ ($k_E^7$)"]
    vals = [25.0 / 42.0, 1.0, 9.0 / 4.0, 121.0 / 15.0, 1703.0 / 30.0]
    colors = ["#7f8c8d", "#7f8c8d", "#7f8c8d", "#1f4e79", "#c0392b"]
    bars = ax.bar(orders, vals, color=colors, width=0.55, edgecolor="black", lw=0.7)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#444444", lw=0.8, ls="--")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0.3, 140.0)
    ax.set_ylabel(r"Curved $dS_4$ / flat Parseval ratio $c_{2n}^{dS_4}/c_{2n}^{\mathrm{flat}}$")
    ax.set_title(r"(b) Reduced $dS_4$ lens profiles")
    ax.grid(True, which="both", axis="y", alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig2_conformal_boost_and_ds4.pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pv = verify_phi4_and_parseval_expansions()
    reg = verify_five_regulators_symbolic()
    fp = compute_boost_scales_and_finite_part()
    make_figure_2(pv, fp)

    summary = {
        "phi4_and_parseval": pv,
        "five_regulators": reg,
        "scales_and_finite_part": {
            k: v for k, v in fp.items() if k not in ("k_grid", "F0_L6s_curve", "F0_BDG_curve")
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("verify_conformal_boost_iruv_and_ds4.py: ALL CHECKS PASSED")
    print(f"  dS_4 amplifications: k_E^5 = {pv['dS4_kE5_amplification']:.4f}x (121/15), k_E^7 = {pv['dS4_kE7_amplification']:.4f}x (1703/30)")
    print(f"  Numerical finite-part zeros: L=6* k0={fp['k0_zero_L6s']:.7f}, BDG k0={fp['k0_zero_BDG']:.7f}")


if __name__ == "__main__":
    main()
