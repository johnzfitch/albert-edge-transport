"""edge_bidegree.py --- the polar-completed edge and the jet edge at bidegrees (2,1), (1,2), exactly.

For q_s = exp_J(s u), k_t = exp_J(t v) with u, v in V (traceless), every map below is
expanded as a truncated power series in (s, t), keeping s^a t^b with a <= 2, b <= 2.
All coefficients are exact rationals (albert_exact.py; no floating point).

The polar-completed edge is computed through the edge map itself, factor by factor:
  dilation   exp(alpha a(q,k)) I,                alpha = c_1/sqrt78
  shape      P(exp_J(beta x(q,k))),              beta  = c_26/(2 sqrt7)
  compact    exp(gamma xi(q,k)),                 gamma = 2 c_52/3,  xi = log U(q,k)
with Delta = (P(q^{1/2})k + P(k^{1/2})q)/2 - q - k + e, a = tr(Delta)/3, x = Pi_V Delta,
q^{1/2} = exp_J(s u/2), P(z) = 2L_z^2 - L_{z o z}, and the compact factor
U = P(S^{-1/2}) P(q^{1/2}) P(k^{1/2}),  S = P(q^{1/2}) k,  S^{-1/2} by the Jordan binomial series.
U is cross-checked against the matrix polar factor (M M^*)^{-1/2} M, M = P(q^{1/2})P(k^{1/2}),
with M^* the trace-form adjoint.
The constants alpha, beta, gamma are irrational; the (p,q) coefficients with p+q = 3 are
linear in them (a cross term between two mixed terms has bidegree at least (2,2)), so the
script computes each factor's coefficient separately, and checks additivity on a rational
triple.

The jet edge is exp(st J), with J = alpha T(u,v)/3 I + beta L_{Pi_V(u x v)} + (gamma/2)[L_u, L_v]
(the bridge constants of prop:bridge rewritten with alpha, beta, gamma), so its only nonzero
coefficients have equal bidegree.

Run:  python edge_bidegree.py   (needs albert_exact.py beside it)
"""
import os
import random
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from albert_exact import (DIM, E, GRAM, L, PiV, add, bracket, cross, dN, eye,
                          jordan_fast, matadd, matmat, matscale, matsub, matvec,
                          scale, sub, tf, tr)

A, B = 2, 2                      # keep s^a t^b with a <= A, b <= B
KEYS = [(a, b) for a in range(A + 1) for b in range(B + 1)]
ZM = [[F(0)] * DIM for _ in range(DIM)]
ZV = [F(0)] * DIM


def is_zero_m(M):
    return all(x == 0 for row in M for x in row)


def is_zero_v(v):
    return all(x == 0 for x in v)


# --------------------------------------------------- series of Jordan elements

def vs_add(X, Y):
    return {k: add(X.get(k, ZV), Y.get(k, ZV)) for k in KEYS}


def vs_scale(c, X):
    return {k: scale(c, X.get(k, ZV)) for k in KEYS}


def vs_jordan(X, Y):
    out = {k: ZV[:] for k in KEYS}
    for (a1, b1), x in X.items():
        if is_zero_v(x):
            continue
        for (a2, b2), y in Y.items():
            if a1 + a2 > A or b1 + b2 > B or is_zero_v(y):
                continue
            out[(a1 + a2, b1 + b2)] = add(out[(a1 + a2, b1 + b2)], jordan_fast(x, y))
    return out


def vs_const(x):
    S = {k: ZV[:] for k in KEYS}
    S[(0, 0)] = x[:]
    return S


def vs_power_series(Y, coeffs):
    """sum_n coeffs[n] Y^n (Jordan powers) for Y without constant term."""
    out = vs_scale(coeffs[0], vs_const(E))
    P = vs_const(E)
    for n in range(1, len(coeffs)):
        P = vs_jordan(Y, P)
        out = vs_add(out, vs_scale(coeffs[n], P))
    return out


def binom(alpha, n):
    c = F(1)
    for i in range(n):
        c = c * (alpha - i) / (i + 1)
    return c


def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


NMAX = A + B                     # a series without constant term has Y^n = 0 for n > A+B
EXP = [F(1, fact(n)) for n in range(NMAX + 1)]


def vs_exp_line(c, u, var):
    """exp_J(c * var * u), var in {'s','t'}."""
    Y = {k: ZV[:] for k in KEYS}
    Y[(1, 0) if var == 's' else (0, 1)] = scale(c, u)
    return vs_power_series(Y, EXP)


# ------------------------------------------------------ series of 27x27 matrices

def ms_add(X, Y):
    return {k: matadd(X.get(k, ZM), Y.get(k, ZM)) for k in KEYS}


def ms_scale(c, X):
    return {k: matscale(c, X.get(k, ZM)) for k in KEYS}


def ms_mul(X, Y):
    out = {k: [row[:] for row in ZM] for k in KEYS}
    for (a1, b1), x in X.items():
        if is_zero_m(x):
            continue
        for (a2, b2), y in Y.items():
            if a1 + a2 > A or b1 + b2 > B or is_zero_m(y):
                continue
            out[(a1 + a2, b1 + b2)] = matadd(out[(a1 + a2, b1 + b2)], matmat(x, y))
    return out


def ms_const(M):
    S = {k: [row[:] for row in ZM] for k in KEYS}
    S[(0, 0)] = [row[:] for row in M]
    return S


def ms_power_series(X, coeffs):
    """sum_n coeffs[n] X^n for X without constant term."""
    out = ms_scale(coeffs[0], ms_const(eye()))
    P = ms_const(eye())
    for n in range(1, len(coeffs)):
        P = ms_mul(X, P)
        out = ms_add(out, ms_scale(coeffs[n], P))
    return out


def ms_minus_I(X):
    Y = dict(X)
    Y[(0, 0)] = matsub(X[(0, 0)], eye())
    return Y


def ms_L(X):
    return {k: L(x) for k, x in X.items()}


def ms_P(X):
    """P(z) = 2 L_z^2 - L_{z o z}, through the series."""
    LX = ms_L(X)
    return ms_add(ms_scale(2, ms_mul(LX, LX)), ms_scale(-1, ms_L(vs_jordan(X, X))))


def ms_apply(M, X):
    out = {k: ZV[:] for k in KEYS}
    for (a1, b1), m in M.items():
        if is_zero_m(m):
            continue
        for (a2, b2), x in X.items():
            if a1 + a2 > A or b1 + b2 > B or is_zero_v(x):
                continue
            out[(a1 + a2, b1 + b2)] = add(out[(a1 + a2, b1 + b2)], matvec(m, x))
    return out


def ms_adjoint(X):
    """Trace-form adjoint: M^* = G^{-1} M^T G, G = diag(GRAM)."""
    return {k: [[GRAM[j] * m[j][i] / GRAM[i] for j in range(DIM)] for i in range(DIM)]
            for k, m in X.items()}


LOG = [F(0)] + [F((-1) ** (n + 1), n) for n in range(1, NMAX + 1)]
INVSQRT = [binom(F(-1, 2), n) for n in range(NMAX + 1)]


# ------------------------------------------------------------------- the data

def random_traceless(rng):
    x = [F(rng.randint(-3, 3)) for _ in range(DIM)]
    return PiV(x)


def run(u, v, label):
    print("=" * 78)
    print(label)
    q = vs_exp_line(1, u, 's')
    k = vs_exp_line(1, v, 't')
    qh = vs_exp_line(F(1, 2), u, 's')
    kh = vs_exp_line(F(1, 2), v, 't')
    Pqh, Pkh = ms_P(qh), ms_P(kh)

    # interaction residue, through the edge map
    Delta = vs_add(vs_scale(F(1, 2), vs_add(ms_apply(Pqh, k), ms_apply(Pkh, q))),
                   vs_add(vs_scale(-1, vs_add(q, k)), vs_const(E)))
    pure = all(is_zero_v(Delta[(a, 0)]) and is_zero_v(Delta[(0, a)]) for a in range(A + 1))
    uv = jordan_fast(u, v)
    uu = jordan_fast(u, u)
    vv = jordan_fast(v, v)
    D21 = scale(F(1, 4), add(jordan_fast(u, uv), jordan_fast(uu, v)))
    D12 = scale(F(1, 4), add(jordan_fast(v, uv), jordan_fast(vv, u)))
    print("Delta: pure s^a and t^b coefficients vanish:", pure)
    print("Delta_(1,1) == u o v:", Delta[(1, 1)] == uv)
    print("Delta_(2,1) == (u o (u o v) + (u o u) o v)/4:", Delta[(2, 1)] == D21)
    print("Delta_(1,2) == (v o (u o v) + (v o v) o u)/4:", Delta[(1, 2)] == D12)
    a = {kk: tr(d) / 3 for kk, d in Delta.items()}
    x = {kk: PiV(d) for kk, d in Delta.items()}
    print("a_(2,1) == T(u o u, v)/6 == d_N(u,u,v)/2:",
          a[(2, 1)] == tf(uu, v) / 6 == dN(u, u, v) / 2, "  value", a[(2, 1)])
    print("x_(2,1) == Pi_V Delta_(2,1), nonzero:", x[(2, 1)] == PiV(D21), not is_zero_v(x[(2, 1)]))

    # compact factor U = P(S^{-1/2}) P(q^{1/2}) P(k^{1/2}),  S = P(q^{1/2}) k
    S = ms_apply(Pqh, k)
    Y = vs_add(S, vs_scale(-1, vs_const(E)))
    Sih = vs_power_series(Y, INVSQRT)
    M = ms_mul(Pqh, Pkh)
    U = ms_mul(ms_P(Sih), M)
    # cross-check against the matrix polar factor (M M^*)^{-1/2} M
    H = ms_mul(M, ms_adjoint(M))
    U2 = ms_mul(ms_power_series(ms_minus_I(H), INVSQRT), M)
    print("U == (M M^*)^{-1/2} M through the truncation:", all(U[kk] == U2[kk] for kk in KEYS))
    UtU = ms_mul(ms_adjoint(U), U)
    print("U^* U == I through the truncation:", all(UtU[kk] == (eye() if kk == (0, 0) else ZM)
                                                    for kk in KEYS))
    Ue = ms_apply(U, vs_const(E))
    print("U e == e:", all(Ue[kk] == (E if kk == (0, 0) else ZV) for kk in KEYS))
    xi = ms_power_series(ms_minus_I(U), LOG)
    print("xi_(1,1) == [L_u, L_v]/2:", xi[(1, 1)] == matscale(F(1, 2), bracket(L(u), L(v))))
    print("xi_(2,1) == 0, xi_(1,2) == 0:", is_zero_m(xi[(2, 1)]), is_zero_m(xi[(1, 2)]))
    print("xi has no pure terms:", all(is_zero_m(xi[(a, 0)]) and is_zero_m(xi[(0, a)])
                                       for a in range(A + 1)))

    def gamma_c(alpha, beta, gamma):
        dil = ms_power_series(ms_scale(alpha, {kk: matscale(a[kk], eye()) for kk in KEYS}), EXP)
        bx = vs_scale(beta, x)
        shape = ms_P(vs_power_series(bx, EXP))
        comp = ms_power_series(ms_scale(gamma, xi), EXP)
        return ms_mul(ms_mul(dil, shape), comp)

    def jet(alpha, beta, gamma):
        J = matadd(matadd(matscale(alpha * tf(u, v) / 3, eye()),
                          matscale(beta, L(PiV(cross(u, v))))),
                   matscale(gamma / 2, bracket(L(u), L(v))))
        X = {kk: [row[:] for row in ZM] for kk in KEYS}
        X[(1, 1)] = J
        return ms_power_series(X, EXP)

    ok = True
    pred21 = {}
    for name, abg in [("dilation", (F(1), F(0), F(0))), ("shape", (F(0), F(1), F(0))),
                      ("compact", (F(0), F(0), F(1)))]:
        G = gamma_c(*abg)
        Jt = jet(*abg)
        same11 = G[(1, 1)] == Jt[(1, 1)]
        jet_off = is_zero_m(Jt[(2, 1)]) and is_zero_m(Jt[(1, 2)])
        pred21[name] = G[(2, 1)]
        print("unit %-8s factor: (1,1) agrees with jet edge: %s;  jet edge (2,1),(1,2) zero: %s;"
              "  Gamma_c (2,1) zero: %s, (1,2) zero: %s"
              % (name, same11, jet_off, is_zero_m(G[(2, 1)]), is_zero_m(G[(1, 2)])))
        ok = ok and same11 and jet_off
    # closed forms of the (2,1) coefficient per unit constant
    f_dil = matscale(a[(2, 1)], eye())
    f_shape = matscale(2, L(x[(2, 1)]))
    print("dilation (2,1) == T(u o u, v)/6 * I:", pred21["dilation"] == f_dil)
    print("shape    (2,1) == 2 L_{x_(2,1)} == (1/2) L_{Pi_V(u o (u o v) + (u o u) o v)}:",
          pred21["shape"] == f_shape == matscale(F(1, 2), L(PiV(add(jordan_fast(u, uv),
                                                                     jordan_fast(uu, v))))))
    print("compact  (2,1) == 0:", is_zero_m(pred21["compact"]))
    # additivity on a rational triple
    al, be, ga = F(2, 3), F(5, 7), F(3, 11)
    G = gamma_c(al, be, ga)
    lin = matadd(matadd(matscale(al, pred21["dilation"]), matscale(be, pred21["shape"])),
                 matscale(ga, pred21["compact"]))
    print("(2,1) coefficient is linear in (alpha, beta, gamma) at", (al, be, ga), ":",
          G[(2, 1)] == lin)
    Jt = jet(al, be, ga)
    diff21 = matsub(G[(2, 1)], Jt[(2, 1)])
    print("Gamma_c - Gamma_jet at (2,1) nonzero:", not is_zero_m(diff21),
          "  at (1,1) zero:", is_zero_m(matsub(G[(1, 1)], Jt[(1, 1)])))
    print("Gamma_c - Gamma_jet at (2,2) nonzero:", not is_zero_m(matsub(G[(2, 2)], Jt[(2, 2)])))
    checks = [
        ("Delta_(2,1) = (u o (u o v) + (u o u) o v)/4", Delta[(2, 1)] == D21),
        ("Delta_(1,2) = (v o (u o v) + (v o v) o u)/4", Delta[(1, 2)] == D12),
        ("U = (M M^*)^{-1/2} M, unitary, fixes e", all(U[kk] == U2[kk] for kk in KEYS)),
        ("xi has no (2,1) or (1,2) term", is_zero_m(xi[(2, 1)]) and is_zero_m(xi[(1, 2)])),
        ("jet edge has no (2,1) or (1,2) term and agrees at (1,1)", ok),
        ("Gamma_c (2,1) = alpha T(u o u, v)/6 I + (beta/2) L_{Pi_V(u o (u o v) + (u o u) o v)}",
         pred21["dilation"] == f_dil and pred21["shape"] == f_shape
         and is_zero_m(pred21["compact"]) and G[(2, 1)] == lin),
        ("Gamma_c - Gamma_jet nonzero at (2,1)", not is_zero_m(diff21)),
    ]
    for name, val in checks:
        print("%s  %s" % ("PASS" if val else "FAIL", name))
    return ok


if __name__ == "__main__":
    rng = random.Random(20261014)
    u, v = random_traceless(rng), random_traceless(rng)
    run(u, v, "random rational traceless u, v (seed 20261014)")
    # a pair with T(u o u, v) = 0 but x_(2,1) != 0, to separate the two terms
    e1, e2, e3 = [F(1), 0, 0] + [F(0)] * 24, [F(0), 1, 0] + [F(0)] * 24, [F(0), 0, 1] + [F(0)] * 24
    e1, e2, e3 = [F(t) for t in e1], [F(t) for t in e2], [F(t) for t in e3]
    u2 = sub(e1, e2)                                   # diag(1,-1,0)
    v2 = [F(0)] * DIM
    v2[3] = F(1)                                       # off-diagonal a = 1 (real)
    run(u2, v2, "u = diag(1,-1,0), v = real off-diagonal entry a = 1")
