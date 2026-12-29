"""block_rows.py --- the closure, curvature, block and shortcut rows of the
verification table (sec:table).

Run from this directory:  python block_rows.py   (saved run: block_rows_output.txt)
Uses albert_num.py / albert_exact.py unchanged (packed coordinates
(a1,a2,a3, a in J_23, b in J_31, c in J_12), trace-form Gram diag(1,1,1,2 I_24)).

Rows covered, in order (each printed line starts with the row label):
  prop:closure            exact (Fraction) closure identity, three interfaces
  prop:order              fixed-interface break ||dT - d||/||d||; covariant form
  blem:cochain            rho = F u_k, invertible and singular edge maps
  prop:gaugereduction     flat reciprocal family -> C_i C_j^{-1}, reconstructed
  blem:vertexgauge        F^E = G_i F^B G_k^{-1}, H^E = G_i H^B G_i^{-1}; flat stays flat
  prop:leftonly           FIG. 8 data recomputed (same seed and code path as fig_gauge)
  blem:interface          d_i E_{i<-j} = R_{i<-j} d_j for interface-stabilizing B
  cor:nottorsion          rho = 0 with F != 0 on an F_4 holonomy
  prop:degen              rho^sigma = -sigma_ij on a flat connection
  prop:moment2            Pi_52 M = Pi_273 M = 0 for a symmetric second moment
  prop:effects            E_j = U Ehat_j, sum E_j = e, moment output
  thm:gammac              Gamma_c(e,k) = Gamma_c(q,e) = I
  thm:composite           five effective coefficients by finite differences
  prop:shortcuts (1)      Gibbs chart determinant
  prop:shortcuts (2)      polar derivative at q = e, c_i convention
  lem:cicj                negative control (c_j convention), and the exact [L_z,L_ck] = 0 row
  prop:shortcuts (3)      rank-two exchange; D is a derivation
  prop:shortcuts(2)       attainable ranks 0 and 16 (24 as a cross-check)

Conventions.  Norms of elements are trace-form norms; norms of operators are
Frobenius (or spectral where stated) norms in trace-form orthonormal coordinates,
X -> G^{1/2} X G^{-1/2}.  Spectral functions f(x) are computed as f(L_x) e (exact
for any f defined on spec L_x, because L_x^n e = x^n and spec x lies in spec L_x);
this is stable near the unit, where albert_num's Lagrange interpolation is not,
and the finite-difference rows need points near the unit.  Each section re-seeds
numpy.random.default_rng(20260809) (the master seed) unless it states otherwise.
No line of this script prints PASS/FAIL; every number printed is computed here.
"""
import itertools
import os
import random
import sys
import time
from fractions import Fraction as Fr

import numpy as np
from scipy.linalg import expm, logm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import albert_num as A  # noqa: E402
import albert_exact as X  # noqa: E402

SEED = 20260809
DIM = 27
E = A.E.copy()
Gh = np.diag(np.sqrt(A.G))
Gi = np.diag(1.0 / np.sqrt(A.G))
I27 = np.eye(DIM)
T0 = time.perf_counter()


# ============================================================ shared machinery
def on(Xm):
    """Operator in trace-form orthonormal coordinates."""
    return Gh @ Xm @ Gi


def fro(Xm):
    return float(np.linalg.norm(on(Xm)))


def nrm(x):
    return float(np.sqrt(max(A.tf(x, x), 0.0)))


def fJ(x, f):
    Lh = on(A.L(x))
    Lh = 0.5 * (Lh + Lh.T)
    w, Qm = np.linalg.eigh(Lh)
    return Gi @ (Qm @ np.diag(f(w)) @ Qm.T) @ Gh @ E


def expJ(x):
    return expm(A.L(x)) @ E


def sqrtJ(x):
    return fJ(x, np.sqrt)


def isqrtJ(x):
    return fJ(x, lambda t: 1.0 / np.sqrt(t))


def logJ(x):
    return fJ(x, np.log)


def detJ(x):
    p1, p2 = A.tr(x), A.tf(x, x)
    p3 = A.tf(x, A.jo(x, x))
    return (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6.0


def P(x):
    return A.P(x)


def polarU(q, K):
    rq = sqrtJ(q)
    S = P(rq) @ K
    return S, P(isqrtJ(S)) @ P(rq) @ P(sqrtJ(K))


def LogF4(U):
    Uh = on(U)
    return Gi @ np.real(logm(Uh)) @ Gh


def br(a, b):
    return a @ b - b @ a


def unit(i):
    v = np.zeros(DIM)
    v[i] = 1.0
    return v


def sharp(x):
    return A.jo(x, x) - A.tr(x) * x + 0.5 * (A.tr(x) ** 2 - A.tf(x, x)) * E


def cross(x, y):
    return sharp(x + y) - sharp(x) - sharp(y)


# trace-form orthonormal basis of V (columns)
BV = np.zeros((DIM, 26))
BV[:, 0] = (unit(0) - unit(1)) / np.sqrt(2)
BV[:, 1] = (unit(0) + unit(1) - 2 * unit(2)) / np.sqrt(6)
for k in range(3, DIM):
    BV[:, k - 1] = unit(k) / np.sqrt(2)
GV = np.diag(A.G)


def compressV(M):
    """26x26 matrix of z -> Pi_V M z on V, trace-form orthonormal basis."""
    return BV.T @ GV @ M @ BV


# the five value returns of prop:returns (float copies of returns.py)
def A1(x, y, z):
    return A.tf(x, y) / 26.0 * z


def A26(x, y, z):
    a = A.PiV(cross(x, y))
    return 3.0 / 14.0 * (A.jo(a, z) - A.tf(a, z) / 3.0 * E)


def A52(x, y, z):
    return -(br(A.L(x), A.L(y)) @ z) / 3.0


def A273(x, y, z):
    return 0.5 * (A.tf(x, z) * y - A.tf(y, z) * x) + (br(A.L(x), A.L(y)) @ z) / 3.0


def A324(x, y, z):
    return 0.5 * (A.tf(x, z) * y + A.tf(y, z) * x) - A1(x, y, z) - A26(x, y, z)


RET = (A1, A26, A52, A273, A324)


def opmat(fun, x, y):
    """27x27 matrix of z -> fun(x, y, Pi_V z)."""
    return np.array([fun(x, y, A.PiV(unit(j))) for j in range(DIM)]).T


# derivation basis and samplers ---------------------------------------------
def der_basis():
    Ls = [A.L(unit(i)) for i in range(DIM)]
    mats = [br(Ls[i], Ls[j]) for i, j in itertools.combinations(range(DIM), 2)]
    M = np.array([m.ravel() for m in mats])
    _, s, vt = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(s > 1e-9 * s[0]))
    return [vt[k].reshape(DIM, DIM) for k in range(r)], s[r - 1] / s[r]


DER, DGAP = der_basis()
_C3 = np.array([np.concatenate([D @ unit(i) for i in range(3)]) for D in DER]).T
_, _s8, _v8 = np.linalg.svd(_C3)
_r8 = int(np.sum(_s8 > 1e-8 * _s8[0]))
SO8 = [sum(c * D for c, D in zip(row, DER)) for row in _v8[_r8:]]
SO8GAP = _s8[_r8 - 1] / _s8[_r8] if _r8 < len(_s8) else np.inf


def rand_F4(rng):
    """The paper's sampler: exp(t xi/||xi||), xi normal in the 52 basis, t ~ U[0.2,3]."""
    xi = sum(c * D for c, D in zip(rng.standard_normal(len(DER)), DER))
    t = rng.uniform(0.2, 3.0)
    return expm(t * xi / fro(xi))


def rand_Spin8(rng):
    """Same sampler restricted to the frame-fixing derivations (so(8))."""
    xi = sum(c * D for c, D in zip(rng.standard_normal(len(SO8)), SO8))
    t = rng.uniform(0.2, 3.0)
    return expm(t * xi / fro(xi))


def rand_Strp(rng, s=0.5):
    """A structure-group element P(exp_J(s x)) g, x = rand_V, g = rand_F4."""
    return P(expJ(A.rand_V(rng, s))) @ rand_F4(rng)


# Gamma_c, the jet edge, O-hat, the context gauge ------------------------------
def residue(q, k):
    D = 0.5 * (P(sqrtJ(q)) @ k + P(sqrtJ(k)) @ q) - q - k + E
    return A.tr(D) / 3.0, A.PiV(D)


def Gamma_c(q, k, c):
    """con:gammac; P(exp_J(z)) = exp(2 L_z) is used for the shape factor and the
    principal real logarithm (logm) for the lift xi (def:log)."""
    a, x = residue(q, k)
    _, U = polarU(q, k)
    xi = LogF4(U)
    return (np.exp(c[0] * a / np.sqrt(78.0))
            * expm(c[1] / np.sqrt(7.0) * A.L(x)) @ expm(2.0 * c[2] / 3.0 * xi))


def Ohat(q, k, g):
    """con:offstruct carrier extension; g = (gamma_273, gamma_324)."""
    u, v = A.PiV(logJ(q)), A.PiV(logJ(k))
    MK = opmat(A273, u, v)
    MS = opmat(A324, u, v)
    return expm(g[1] * MS) @ expm(g[0] * MK)


def Gamma_jet(u, v, c):
    """con:jetedge with the B^iso of prop:bridge, one exponential."""
    a = A.PiV(cross(u, v))
    Xg = (c[0] * A.tf(u, v) / np.sqrt(702.0) * I27 + c[1] / np.sqrt(28.0) * A.L(a)
          + c[2] / 3.0 * br(A.L(u), A.L(v)))
    return expm(Xg)


def ctx_gauge(q, K, gates):
    """G_i of sec:composite-map: e^{g_d delta} P(S~^{g_s/2}) exp(g_u Log U)."""
    gd, gs, gu = gates
    S, U = polarU(q, K)
    delta = (np.log(detJ(q)) + np.log(detJ(K))) / 3.0
    St = np.exp(-delta) * S
    return np.exp(gd * delta) * expm(gs * A.L(logJ(St))) @ expm(gu * LogF4(U))


def block_tokens(rng, n=4, scale=0.8):
    hQ = [0.3 * rng.standard_normal() * E + A.rand_V(rng, scale) for _ in range(n)]
    hK = [0.3 * rng.standard_normal() * E + A.rand_V(rng, scale) for _ in range(n)]
    q = [expJ(h) for h in hQ]
    kap = [expJ(h) for h in hK]
    u = [A.PiV(h) for h in hQ]
    v = [A.PiV(h) for h in hK]
    s = np.array([[A.tf(u[i], v[j]) / np.sqrt(26.0) for j in range(n)] for i in range(n)])
    al = np.exp(s - s.max(axis=1, keepdims=True))
    al /= al.sum(axis=1, keepdims=True)
    Kagg = [sum(al[i, j] * kap[j] for j in range(n)) for i in range(n)]
    return q, kap, u, v, al, Kagg


def sec(title):
    print("\n== %s ==  (t = %.1f s)" % (title, time.perf_counter() - T0))


print("library: dim Der(J) = %d (gap %.1e); frame-fixing so(8) = %d (gap %.1e)"
      % (len(DER), DGAP, len(SO8), SO8GAP))
_rng = np.random.default_rng(SEED)
_x = A.rand_pos(_rng, 3.0, 1.0)
print("library: max |f(L_x)e - albert_num f(x)| / |f(x)| for exp, sqrt, log at a "
      "rand_pos(3,1) draw: %.1e"
      % max(nrm(fJ(_x, f) - g(_x)) / nrm(g(_x))
            for f, g in ((np.exp, A.exp_J), (np.sqrt, A.sqrt_J), (np.log, A.log_J))))


# ======================================================== prop:closure (exact)
sec("prop:closure  (exact, fractions.Fraction)")
X.struct_tensor()
rr = random.Random(SEED)


def rq(m=4):
    return Fr(rr.randint(-m, m), rr.randint(1, m))


def exact_interface(Didx):
    """Coordinate interface d = selection of Didx, with a non-orthogonal right
    inverse Q = iota + N, N : D -> ker d random rational."""
    kidx = [i for i in range(DIM) if i not in Didx]
    nD = len(Didx)
    dmat = [[Fr(1) if Didx[r_] == c_ else Fr(0) for c_ in range(DIM)] for r_ in range(nD)]
    Q = [[Fr(0)] * nD for _ in range(DIM)]
    for r_, i in enumerate(Didx):
        Q[i][r_] = Fr(1)
    for i in kidx:
        for r_ in range(nD):
            Q[i][r_] = rq(2)
    return dmat, Q


def mm(Am, Bm):
    Bt = list(zip(*Bm))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in Am]


def mv(Am, x):
    return [sum(a * b for a, b in zip(row, x)) for row in Am]


def exact_gauge():
    """A rational invertible structure-group map G = P(x), x with N(x) != 0, and
    its inverse P(x^{-1}), x^{-1} = x^# / N(x)."""
    while True:
        x = X.vec(*(rr.randint(1, 3) for _ in range(3)),
                  tuple(Fr(rr.randint(-1, 1)) for _ in range(8)),
                  tuple(Fr(rr.randint(-1, 1)) for _ in range(8)),
                  tuple(Fr(rr.randint(-1, 1)) for _ in range(8)))
        n = X.norm_cubic(x)
        if n != 0:
            break
    xinv = X.scale(1 / n, X.adjoint(x))
    return X.P(x), X.P(xinv)


ifaces = {"reference Peirce d = Pi^{1/2}_{e1} (D = J_12 + J_31, dim 16)": list(range(11, 27)),
          "strict d = pi_Eoff (D = Eoff, dim 24)": list(range(3, 27))}
for name, Didx in ifaces.items():
    dmat, Q = exact_interface(Didx)
    gauged = [("", dmat, Q)]
    Gx, Gxi = exact_gauge()
    gauged.append((" gauged by P(x), d_G = d P(x)^{-1}, Q_G = P(x) Q", mm(dmat, Gxi), mm(Gx, Q)))
    for tag, dm, Qm in gauged:
        nD = len(Didx)
        dQ = mm(dm, Qm)
        dQres = max(abs(dQ[i][j] - (1 if i == j else 0)) for i in range(nD) for j in range(nD))
        Pk = [[(1 if i == j else 0) - sum(Qm[i][r_] * dm[r_][j] for r_ in range(nD))
               for j in range(DIM)] for i in range(DIM)]
        r1 = r2 = r3 = Fr(0)
        for _ in range(4):
            sig = [rq() for _ in range(nD)]
            p = [rq() for _ in range(DIM)]
            y = [a + b for a, b in zip(mv(Qm, sig), mv(Pk, p))]
            r1 = max(r1, max(abs(a - b) for a, b in zip(mv(dm, y), sig)))
            rhs = [a + b for a, b in zip(p, mv(Qm, [s_ - t_ for s_, t_ in zip(sig, mv(dm, p))]))]
            r2 = max(r2, max(abs(a - b) for a, b in zip(y, rhs)))
            y2 = [a + b for a, b in zip(mv(Qm, mv(dm, p)), mv(Pk, p))]
            r3 = max(r3, max(abs(a - b) for a, b in zip(y2, p)))
        rank, _ = X.rank_and_pivots([[Qm[i][c_] for c_ in range(nD)] + Pk[i] for i in range(DIM)])
        print("prop:closure  %s%s: max|dQ - I| = %s; max|d y - sigma| = %s; "
              "max|(Q sigma + Pi^ker p) - (p + Q(sigma - d p))| = %s; "
              "max|y - p| at sigma = d p: %s; rank over Q of (sigma,p) -> y = %d of %d"
              % (name, tag, dQres, r1, r2, r3, rank, DIM))


# ============================================================== prop:order
sec("prop:order")
DIDX = list(range(11, 27))
KIDX = list(range(0, 11))
d0 = np.zeros((16, DIM))
for r_, i in enumerate(DIDX):
    d0[r_, i] = 1.0
Q0 = d0.T.copy()              # in trace-form orthonormal coordinates d0 Q0 = I

rng = np.random.default_rng(SEED)        # the fig_closure.py pair
q = A.rand_pos(rng, 3.0, 1.0)
K = A.rand_pos(rng, 3.0, 1.0)
S, U = polarU(q, K)
delta = np.log(detJ(S)) / 3.0
Tfull = expm(A.L(logJ(np.exp(-delta) * S))) @ U        # P(S~^{1/2}) U
for nm, T in (("full polar P(S~^{1/2})U", Tfull), ("compact factor U", U),
              ("dilated full polar e^delta P(S~^{1/2})U = A(q,K)", np.exp(delta) * Tfull)):
    Th = on(T)
    print("prop:order  fixed-interface break, fig_closure pair (seed %d, rand_pos(3,1) x2), "
          "T = %s: ||dT - d||_2/||d||_2 = %.4g;  ||dT - d||_F/||d||_F = %.4g"
          % (SEED, nm, np.linalg.norm(d0 @ Th - d0, 2) / np.linalg.norm(d0, 2),
             np.linalg.norm(d0 @ Th - d0) / np.linalg.norm(d0)))
# covariant form: interface-stabilizing transports T = P(d) g, d diagonal positive,
# g in Spin(8) (frame-fixing); R = d T Q.
rng = np.random.default_rng(SEED)
cov_res, cert_res, ker_leak = 0.0, 0.0, 0.0
for _ in range(5):
    dg = np.zeros(DIM)
    dg[:3] = np.exp(rng.standard_normal(3))
    T = on(P(dg) @ rand_Spin8(rng))
    R = d0 @ T @ Q0
    cov_res = max(cov_res, np.linalg.norm(d0 @ T - R @ d0) / np.linalg.norm(d0 @ T))
    ker_leak = max(ker_leak, np.linalg.norm((d0 @ T)[:, KIDX]) / np.linalg.norm(T))
    sig = rng.standard_normal(16)
    p = rng.standard_normal(DIM)
    y = Q0 @ sig + (I27 - Q0 @ d0) @ p
    cert_res = max(cert_res, np.linalg.norm(d0 @ (T @ y) - R @ sig) / np.linalg.norm(R @ sig))
print("prop:order  covariant form, 5 interface-stabilizing T = P(diag) g, g = random Spin(8):"
      " ||d T|_ker d||/||T|| = %.1e; ||d T - R d||/||d T|| = %.1e; "
      "||d(T y) - R sigma||/||R sigma|| (y closed at sigma) = %.1e" % (ker_leak, cov_res, cert_res))


# ============================================================ blem:cochain
sec("blem:cochain")
rng = np.random.default_rng(SEED)
n = 4


def cochain_check(Tm, u):
    worst, Fmax = 0.0, 0.0
    for i, j, k in itertools.permutations(range(n), 3):
        d = lambda a, b: Tm[a, b] @ u[b] - u[a]       # noqa: E731
        rho = d(i, k) - d(i, j) - Tm[i, j] @ d(j, k)
        Fk = Tm[i, k] - Tm[i, j] @ Tm[j, k]
        worst = max(worst, np.linalg.norm(rho - Fk @ u[k]) / np.linalg.norm(Fk @ u[k]))
        Fmax = max(Fmax, np.linalg.norm(Fk))
    return worst, Fmax


Tinv = {(i, j): rng.standard_normal((DIM, DIM)) / np.sqrt(DIM)
        for i in range(n) for j in range(n)}
Tsing = {(i, j): (rng.standard_normal((DIM, 20)) @ rng.standard_normal((20, DIM))) / DIM
         for i in range(n) for j in range(n)}
u = [rng.standard_normal(DIM) for _ in range(n)]
for nm, fam in (("invertible (Gaussian 27x27)", Tinv), ("singular (rank 20)", Tsing)):
    Tm = np.empty((n, n), dtype=object)
    for (i, j), M in fam.items():
        Tm[i, j] = M
    ranks = sorted({int(np.linalg.matrix_rank(M)) for M in fam.values()})
    w, Fm = cochain_check(Tm, u)
    print("blem:cochain  %s edge maps, ranks %s, %d vertices, all 24 ordered triples: "
          "max ||rho - F u_k||/||F u_k|| = %.1e  (max ||F|| = %.2f)" % (nm, ranks, n, w, Fm))
Cs = [rand_Strp(rng) for _ in range(n)]
Tm = np.empty((n, n), dtype=object)
for i in range(n):
    for j in range(n):
        Tm[i, j] = Cs[i] @ np.linalg.inv(Cs[j])
fl = max(fro(Tm[i, k] - Tm[i, j] @ Tm[j, k]) / fro(Tm[i, k])
         for i, j, k in itertools.permutations(range(n), 3))
rh = max(nrm((Tm[i, k] @ u[k] - u[i]) - (Tm[i, j] @ u[j] - u[i]) - Tm[i, j] @ (Tm[j, k] @ u[k] - u[j]))
         / nrm(u[k]) for i, j, k in itertools.permutations(range(n), 3))
print("blem:cochain  factorable T = C_i C_j^{-1} (C_i structure-group): max ||F||/||T_ik|| = %.1e;"
      " max ||rho||/||u_k|| = %.1e" % (fl, rh))


# ===================================================== prop:gaugereduction
sec("prop:gaugereduction")
rng = np.random.default_rng(SEED)
n = 5
Ctrue = [rand_Strp(rng) for _ in range(n)]
Ered = {(i, j): Ctrue[i] @ np.linalg.inv(Ctrue[j]) for i in range(n) for j in range(n) if i != j}
recip = max(fro(Ered[(j, i)] @ Ered[(i, j)] - I27) for (i, j) in Ered)
flat = max(fro(Ered[(i, k)] - Ered[(i, j)] @ Ered[(j, k)]) / fro(Ered[(i, k)])
           for i, j, k in itertools.permutations(range(n), 3))
# reconstruction along the path 0 -> 1 -> 2 -> ... (root r = 0, C_r = I)
Crec = [I27]
for i in range(1, n):
    Crec.append(Ered[(i, i - 1)] @ Crec[i - 1])
rec = max(fro(Ered[(i, j)] - Crec[i] @ np.linalg.inv(Crec[j])) / fro(Ered[(i, j)]) for (i, j) in Ered)
al = rng.random((n, n))
al /= al.sum(axis=1, keepdims=True)
vv = [rng.standard_normal(DIM) for _ in range(n)]
att = 0.0
for i in range(n):
    y = sum(al[i, j] * (Ered[(i, j)] if i != j else I27) @ vv[j] for j in range(n))
    lhs = np.linalg.solve(Crec[i], y)
    rhs = sum(al[i, j] * np.linalg.solve(Crec[j], vv[j]) for j in range(n))
    att = max(att, nrm(lhs - rhs) / nrm(rhs))
print("prop:gaugereduction  complete directed graph, %d vertices, E = C_i C_j^{-1} with C_i "
      "structure-group: reciprocity residual %.1e; max ||F||/||E_ik|| = %.1e" % (n, recip, flat))
print("prop:gaugereduction  C_i rebuilt from path products (root 0, path 0->1->...->%d): "
      "max ||E_ij - C_i C_j^{-1}||/||E_ij|| = %.1e; scalar-attention identity after the gauge "
      "change, max rel. residual = %.1e" % (n - 1, rec, att))


# ======================================================= blem:vertexgauge
sec("blem:vertexgauge  (canonical block: jet edge x O-hat, r = I, G_i from (q_i, K_i))")
rng = np.random.default_rng(SEED)
n = 4
cG = (0.8, -0.6, 1.1)
gP = (0.5, -0.7)
gates = (0.7, 0.8, 0.9)
qT, kT, uT, vT, alT, KT = block_tokens(rng, n)
Gs = [ctx_gauge(qT[i], KT[i], gates) for i in range(n)]
Gsi = [np.linalg.inv(G) for G in Gs]
Bb = {(i, j): Gamma_jet(uT[i], vT[j], cG) @ Ohat(qT[i], kT[j], gP) for i in range(n) for j in range(n)}
Eb = {(i, j): Gs[i] @ Bb[(i, j)] @ Gsi[j] for (i, j) in Bb}
rF = rH = rInv = 0.0
FBmin = np.inf
for i, j, k in itertools.permutations(range(n), 3):
    FB = Bb[(i, k)] - Bb[(i, j)] @ Bb[(j, k)]
    FE = Eb[(i, k)] - Eb[(i, j)] @ Eb[(j, k)]
    FBmin = min(FBmin, fro(FB) / fro(Bb[(i, k)]))
    rF = max(rF, fro(FE - Gs[i] @ FB @ Gsi[k]) / fro(FE))
    HB = Bb[(i, j)] @ Bb[(j, k)] @ np.linalg.inv(Bb[(i, k)])
    HE = Eb[(i, j)] @ Eb[(j, k)] @ np.linalg.inv(Eb[(i, k)])
    rH = max(rH, fro(HE - Gs[i] @ HB @ Gsi[i]) / fro(HE))
    rInv = max(rInv, max(abs(np.trace(np.linalg.matrix_power(HE, m)) - np.trace(np.linalg.matrix_power(HB, m)))
                         / abs(np.trace(np.linalg.matrix_power(HB, m))) for m in (1, 2, 3)))
print("blem:vertexgauge  %d tokens, c = %s, gamma_perp = %s, gates (g_delta,g_s,g_u) = %s, "
      "24 ordered triples: min ||F^B||/||B_ik|| = %.3f (B is curved)" % (n, cG, gP, gates, FBmin))
print("blem:vertexgauge  max ||F^E - G_i F^B G_k^{-1}||/||F^E|| = %.1e; "
      "max ||H^E - G_i H^B G_i^{-1}||/||H^E|| = %.1e; max rel |tr (H^E)^m - tr (H^B)^m|, m<=3: %.1e"
      % (rF, rH, rInv))
Cf = [rand_Strp(rng) for _ in range(n)]
Bf = {(i, j): Cf[i] @ np.linalg.inv(Cf[j]) for i in range(n) for j in range(n)}
Ef = {(i, j): Gs[i] @ Bf[(i, j)] @ Gsi[j] for (i, j) in Bf}
flatB = max(fro(Bf[(i, k)] - Bf[(i, j)] @ Bf[(j, k)]) / fro(Bf[(i, k)])
            for i, j, k in itertools.permutations(range(n), 3))
flatE = max(fro(Ef[(i, k)] - Ef[(i, j)] @ Ef[(j, k)]) / fro(Ef[(i, k)])
            for i, j, k in itertools.permutations(range(n), 3))
print("blem:vertexgauge  flat stays flat: flat B = C_i C_j^{-1}: max ||F^B||/||B_ik|| = %.1e; "
      "after the same G_i: max ||F^E||/||E_ik|| = %.1e" % (flatB, flatE))


# ========================================================== prop:leftonly
sec("prop:leftonly  (FIG. 8 recomputed with fig_plates.fig_gauge's seed and code path)")
rng = np.random.default_rng(SEED)
Cs = []
for _ in range(3):
    x = A.rand_V(rng, 0.6)
    Cs.append(A.P(A.exp_J(0.5 * x)))
Bij = Cs[0] @ np.linalg.inv(Cs[1])
Bjk = Cs[1] @ np.linalg.inv(Cs[2])
Bik = Cs[0] @ np.linalg.inv(Cs[2])
gs = np.linspace(0.0, 1.0, 41)
Xg = [A.rand_V(rng, 1.0) for _ in range(3)]
two, left, fact = [], [], 0.0
for g in gs:
    G = [A.P(A.exp_J(0.5 * g * x)) for x in Xg]
    Eij = G[0] @ Bij @ np.linalg.inv(G[1])
    Ejk = G[1] @ Bjk @ np.linalg.inv(G[2])
    Eik = G[0] @ Bik @ np.linalg.inv(G[2])
    two.append(A.frob(Eik - Eij @ Ejk) / A.frob(Bik))
    Fl = G[0] @ Bik - (G[0] @ Bij) @ (G[1] @ Bjk)
    left.append(A.frob(Fl) / A.frob(Bik))
    pred = G[0] @ Bij @ (I27 - G[1]) @ Bjk
    if g > 0:
        fact = max(fact, A.frob(Fl - pred) / A.frob(Fl))
left = np.array(left)
print("prop:leftonly  left-only ||F||/||B_ik|| over context strength in (0,1]: min %.3g, "
      "at strength 1: %.3f, max %.3f; at strength 0: %.1e"
      % (left[1:].min(), left[-1], left.max(), left[0]))
print("prop:leftonly  vertex gauge on the same family: max ||F||/||B_ik|| = %.1e; "
      "factorization F = G_i B_ij (I - G_j) B_jk, max rel. residual = %.1e" % (max(two), fact))


# ========================================================= blem:interface
sec("blem:interface")
rng = np.random.default_rng(SEED)
n = 4
qT, kT, uT, vT, alT, KT = block_tokens(rng, n)
Gs = [on(ctx_gauge(qT[i], KT[i], gates)) for i in range(n)]
Gsi = [np.linalg.inv(G) for G in Gs]
Bs = {}
for i in range(n):
    for j in range(n):
        dg = np.zeros(DIM)
        dg[:3] = np.exp(rng.standard_normal(3))
        Bs[(i, j)] = on(P(dg) @ rand_Spin8(rng))
di = [d0 @ Gsi[i] for i in range(n)]
Qi = [Gs[i] @ Q0 for i in range(n)]
Pk0 = I27 - Q0 @ d0
r_dQ = max(np.linalg.norm(di[i] @ Qi[i] - np.eye(16)) for i in range(n))
r_Pk = max(np.linalg.norm((I27 - Qi[i] @ di[i]) - Gs[i] @ Pk0 @ Gsi[i]) / np.linalg.norm(Gs[i] @ Pk0 @ Gsi[i])
           for i in range(n))
r_hyp = max(np.linalg.norm(d0 @ B - (d0 @ B @ Q0) @ d0) / np.linalg.norm(d0 @ B) for B in Bs.values())
r_int = 0.0
for (i, j), B in Bs.items():
    Eij = Gs[i] @ B @ Gsi[j]
    R = d0 @ B @ Q0
    r_int = max(r_int, np.linalg.norm(di[i] @ Eij - R @ di[j]) / np.linalg.norm(R @ di[j]))
print("blem:interface  %d tokens, G_i = context gauges of the block (gates %s), "
      "B_{i<-j} = P(diag) g, g random Spin(8): max ||d_i Q_i - I|| = %.1e; "
      "max rel ||(I - Q_i d_i) - G_i Pi0 G_i^{-1}|| = %.1e" % (n, gates, r_dQ, r_Pk))
print("blem:interface  hypothesis max ||d0 B - R d0||/||d0 B|| = %.1e; "
      "conclusion max ||d_i E_{i<-j} - R_{i<-j} d_j||/||R d_j|| = %.1e" % (r_hyp, r_int))
# cor:certtransport on the same data (extra line)
sigs = [rng.standard_normal(16) for _ in range(n)]
ws = [Qi[j] @ sigs[j] + (I27 - Qi[j] @ di[j]) @ rng.standard_normal(DIM) for j in range(n)]
ct = 0.0
for i in range(n):
    p = sum(alT[i, j] * Gs[i] @ Bs[(i, j)] @ Gsi[j] @ ws[j] for j in range(n))
    sb = sum(alT[i, j] * (d0 @ Bs[(i, j)] @ Q0) @ sigs[j] for j in range(n))
    ct = max(ct, np.linalg.norm(di[i] @ p - sb) / np.linalg.norm(sb),
             np.linalg.norm(Qi[i] @ sb + (I27 - Qi[i] @ di[i]) @ p - p) / np.linalg.norm(p))
print("blem:interface  (extra, cor:certtransport) max rel residual of d_i p_i = sigma_bar_i and "
      "Q_i sigma_bar_i + Pi^ker_i p_i = p_i: %.1e" % ct)
Bjet = on(Gamma_jet(uT[0], vT[1], cG) @ Ohat(qT[0], kT[1], gP))
print("blem:interface  (extra, control) canonical jet edge B_{0<-1}: ||d0 B|_ker d0||/||B|| = %.3f "
      "(nonzero: the hypothesis fails and no R exists, lem:factor)"
      % (np.linalg.norm((d0 @ Bjet)[:, KIDX], 2) / np.linalg.norm(Bjet, 2)))


# ========================================================== cor:nottorsion
sec("cor:nottorsion")
rng = np.random.default_rng(SEED)
Tij, Tjk, Tik = rand_F4(rng), rand_F4(rng), rand_F4(rng)
H = Tij @ Tjk @ np.linalg.inv(Tik)
Fop = Tik - Tij @ Tjk
s = np.linalg.svd(on(H - I27), compute_uv=False)
_, _, vt = np.linalg.svd(on(H - I27))
rk = int(np.sum(s > 1e-8 * s[0]))
fixb = Gi @ vt[rk:].T                          # Fix(H), packed coordinates
# H is trace-form orthogonal and fixes e, so Fix(H) = R e + (Fix(H) cap V)
fV = [A.PiV(fixb[:, m]) for m in range(fixb.shape[1])]
f = max(fV, key=nrm)
f = f / nrm(f)
uk = np.linalg.solve(Tik, f)
uk /= nrm(uk)
ui, uj = rng.standard_normal(DIM), rng.standard_normal(DIM)
rho = (Tik @ uk - ui) - (Tij @ uj - ui) - Tij @ (Tjk @ uk - uj)
wr = rng.standard_normal(DIM)
wr /= nrm(wr)
print("cor:nottorsion  edges = three random F_4 elements (paper's sampler); dim Fix(H) = %d "
      "(threshold 1e-8, gap %.1e); |H e - e| = %.1e"
      % (DIM - rk, s[rk - 1] / s[rk] if rk < len(s) else np.inf, nrm(H @ E - E)))
print("cor:nottorsion  u_k = T_ik^{-1} f, f unit traceless in Fix(H), ||u_k|| = 1: ||rho|| = %.1e; "
      "||H - I||_F = %.3f, ||H - I||_2 = %.3f; ||F||_F = %.3f; ||F w|| at a random unit w = %.3f"
      % (nrm(rho), fro(H - I27), np.linalg.norm(on(H - I27), 2), fro(Fop), nrm(Fop @ wr)))


# ============================================================== prop:degen
sec("prop:degen")
rng = np.random.default_rng(SEED)
n = 4
Cs = [rand_Strp(rng) for _ in range(n)]
sg = [rng.standard_normal(DIM) for _ in range(n)]
Tfl = {(i, j): Cs[i] @ np.linalg.inv(Cs[j]) for i in range(n) for j in range(n)}
Tcv = {(i, j): rand_Strp(rng) for i in range(n) for j in range(n)}
for nm, Tm in (("flat T = C_i C_j^{-1}", Tfl), ("curved T (independent structure-group edges)", Tcv)):
    r_flat = r_gen = 0.0
    for i, j, k in itertools.permutations(range(n), 3):
        s_ = lambda a, b: Tm[(a, b)] @ sg[b]                 # noqa: E731
        rs = s_(i, k) - s_(i, j) - Tm[(i, j)] @ s_(j, k)
        Fk = Tm[(i, k)] - Tm[(i, j)] @ Tm[(j, k)]
        r_gen = max(r_gen, nrm(rs - (Fk @ sg[k] - s_(i, j))) / nrm(rs))
        r_flat = max(r_flat, nrm(rs + s_(i, j)) / nrm(s_(i, j)))
    print("prop:degen  %s, 24 triples: max ||rho^sigma - (F sigma_k - sigma_ij)||/||rho^sigma|| = %.1e;"
          " max ||rho^sigma + sigma_ij||/||sigma_ij|| = %.3g" % (nm, r_gen, r_flat))


# ============================================================ prop:moment2
sec("prop:moment2")
Lb = [A.L(BV[:, a]) for a in range(26)]
Bmat = np.zeros((676, DIM * DIM))
for a in range(26):
    for b in range(26):
        Bmat[a * 26 + b] = on(br(Lb[a], Lb[b])).ravel()
P52 = Bmat @ Bmat.T / 9.0
SW = np.zeros((676, 676))
for a in range(26):
    for b in range(26):
        SW[a * 26 + b, b * 26 + a] = 1.0
PL = 0.5 * (np.eye(676) - SW)
P273 = PL - P52
print("prop:moment2  (sanity) Pi_52 = beta*beta/9: tr = %.6f, ||Pi^2 - Pi|| = %.1e; Pi_273 = Pi_Lambda2 - "
      "Pi_52: tr = %.6f, ||Pi^2 - Pi|| = %.1e"
      % (np.trace(P52), np.linalg.norm(P52 @ P52 - P52), np.trace(P273), np.linalg.norm(P273 @ P273 - P273)))
rng = np.random.default_rng(SEED)
worst52 = worst273 = 0.0
for _ in range(5):
    kap = [A.rand_pos(rng, 3.0, 1.0) for _ in range(6)]
    a = np.exp(rng.standard_normal(6))
    a /= a.sum()
    kc = [BV.T @ GV @ k for k in kap]                    # V-coordinates of Pi_V kappa
    M = sum(a_ * np.outer(k, k) for a_, k in zip(a, kc)).ravel()
    worst52 = max(worst52, np.linalg.norm(P52 @ M) / np.linalg.norm(M))
    worst273 = max(worst273, np.linalg.norm(P273 @ M) / np.linalg.norm(M))
Mo = sum(a_ * np.outer(kc[0], k) for a_, k in zip(a, kc)).ravel()
print("prop:moment2  5 draws, M = sum_j alpha_j kappa_j (x) kappa_j (6 sources, kappa_j = Pi_V rand_pos):"
      " max ||Pi_52 M||/||M|| = %.1e; max ||Pi_273 M||/||M|| = %.1e" % (worst52, worst273))
print("prop:moment2  (control) ordered moment sum_j alpha_j kappa_1 (x) kappa_j: ||Pi_52||/||.|| = %.3f,"
      " ||Pi_273||/||.|| = %.3f" % (np.linalg.norm(P52 @ Mo) / np.linalg.norm(Mo),
                                    np.linalg.norm(P273 @ Mo) / np.linalg.norm(Mo)))


# ============================================================ prop:effects
sec("prop:effects")
rng = np.random.default_rng(SEED)
r1 = r2 = r3 = 0.0
for _ in range(5):
    q = A.rand_pos(rng, 3.0, 1.0)
    ks = [A.rand_pos(rng, 3.0, 1.0) for _ in range(5)]
    K = sum(ks)
    Pq = P(sqrtJ(q))
    Aj = [Pq @ k for k in ks]
    S = sum(Aj)
    PSm = P(isqrtJ(S))
    Ej = [PSm @ a for a in Aj]
    Eh = [P(isqrtJ(K)) @ k for k in ks]
    _, U = polarU(q, K)
    r1 = max(r1, max(nrm(e_ - U @ h) / nrm(e_) for e_, h in zip(Ej, Eh)))
    r2 = max(r2, nrm(sum(Ej) - E) / nrm(E))
    aj = rng.standard_normal(5)
    Mm = sum(a_ * k for a_, k in zip(aj, ks))
    out = sum(a_ * e_ for a_, e_ in zip(aj, Ej))
    r3 = max(r3, nrm(out - PSm @ Pq @ Mm) / nrm(out))
print("prop:effects  5 receivers x 5 sources, rand_pos(3,1): max ||E_j - U Ehat_j||/||E_j|| = %.1e; "
      "max ||sum E_j - e||/||e|| = %.1e; moment output max rel = %.1e" % (r1, r2, r3))


# ============================================================== thm:gammac
sec("thm:gammac")
rng = np.random.default_rng(SEED)
un = 0.0
for _ in range(5):
    q = A.rand_pos(rng, 3.0, 1.0)
    k = A.rand_pos(rng, 3.0, 1.0)
    c = rng.standard_normal(3)
    un = max(un, fro(Gamma_c(E, k, c) - I27), fro(Gamma_c(q, E, c) - I27))
print("thm:gammac  5 draws (q, k rand_pos(3,1), c standard normal): "
      "max ||Gamma_c(e,k) - I||_F, ||Gamma_c(q,e) - I||_F = %.1e" % un)
q = A.rand_pos(rng, 3.0, 1.0)
k = A.rand_pos(rng, 3.0, 1.0)
c = rng.standard_normal(3)
g = rand_F4(rng)
Gm = Gamma_c(q, k, c)
gin = np.linalg.inv(g)
eqv = fro(Gamma_c(g @ q, g @ k, c) - g @ Gm @ gin) / fro(Gm)
_, Uqk = polarU(q, k)
_, Ukq = polarU(k, q)
xs = fro(LogF4(Ukq) + LogF4(Uqk)) / fro(LogF4(Uqk))
aq, xq = residue(q, k)
ak, xk = residue(k, q)
print("thm:gammac  (extra) equivariance ||Gamma(gq,gk) - g Gamma g^{-1}||/||Gamma|| = %.1e (g random F_4);"
      " exchange: |a(q,k)-a(k,q)| = %.1e, ||x(q,k)-x(k,q)|| = %.1e, ||xi(k,q)+xi(q,k)||/||xi|| = %.1e"
      % (eqv, abs(aq - ak), nrm(xq - xk), xs))


# ============================================================ thm:composite
sec("thm:composite")
rng = np.random.default_rng(SEED)


def mixed_fd(fun, h):
    return (fun(h, h) - fun(h, -h) - fun(-h, h) + fun(-h, -h)) / (4 * h * h)


worst_plain = worst_rich = worst_fit = 0.0
for trial in range(3):
    c = rng.standard_normal(3)
    gp = rng.standard_normal(2)
    u0 = A.rand_V(rng, 1.0)
    v0 = A.rand_V(rng, 1.0)
    pred = np.array([c[0] * np.sqrt(26 / 27), c[1] * np.sqrt(7) / 3, -c[2], gp[0], gp[1]])

    def Mst(s, t):
        qs, kt = expJ(s * u0), expJ(t * v0)
        return Gamma_c(qs, kt, c) @ Ohat(qs, kt, gp)

    basisops = np.array([compressV(opmat(f, u0, v0)).ravel() for f in RET]).T
    out = []
    for h in (2e-3, 1e-3):
        J = compressV(mixed_fd(Mst, h))
        out.append(J)
    Jr = (4 * out[1] - out[0]) / 3.0                       # Richardson in h^2
    for tag, J in (("h = 1e-3", out[1]), ("Richardson(2e-3, 1e-3)", Jr)):
        coef, *_ = np.linalg.lstsq(basisops, J.ravel(), rcond=None)
        fit = np.linalg.norm(basisops @ coef - J.ravel()) / np.linalg.norm(J.ravel())
        err = np.max(np.abs(coef - pred)) / np.max(np.abs(pred))
        print("thm:composite  trial %d, %s: recovered %s vs predicted %s; max |coef - pred|/max|pred| "
              "= %.1e; fit residual (outside the five-channel span) = %.1e"
              % (trial, tag, np.array2string(coef, precision=7), np.array2string(pred, precision=7), err, fit))
        if tag.startswith("h"):
            worst_plain = max(worst_plain, err)
        else:
            worst_rich = max(worst_rich, err)
        worst_fit = max(worst_fit, fit)
print("thm:composite  over 3 trials: max coefficient error %.1e (h = 1e-3), %.1e (Richardson); "
      "max fit residual %.1e" % (worst_plain, worst_rich, worst_fit))


# ===================================================== prop:shortcuts (1)
sec("prop:shortcuts (1) Gibbs chart determinant")
rng = np.random.default_rng(SEED)


def gibbs(x):
    ex = expJ(x)
    return ex / A.tr(ex)


def logmean(a, b):
    return (a - b) / (np.log(a) - np.log(b))


worst = 0.0
for _ in range(3):
    x = A.rand_V(rng, 1.5) + rng.standard_normal() * E
    hstep = 1e-5
    J = np.array([BV.T @ GV @ (gibbs(x + hstep * BV[:, m]) - gibbs(x - hstep * BV[:, m])) / (2 * hstep)
                  for m in range(26)]).T
    lam = A.spectrum(x)
    w = np.exp(lam - lam.max())
    w /= w.sum()
    pred = 3 * w.prod() * (logmean(w[0], w[1]) * logmean(w[0], w[2]) * logmean(w[1], w[2])) ** 8
    det = np.linalg.det(J)
    worst = max(worst, abs(det / pred - 1))
    print("prop:shortcuts(1)  lambda = %s: det(D Gamma_J|_V) by central FD (h = 1e-5) = %.6e, "
          "formula = %.6e, rel. diff = %.1e" % (np.array2string(lam, precision=3), det, pred, abs(det / pred - 1)))
print("prop:shortcuts(1)  max rel. diff over 3 draws = %.1e" % worst)


# ======================================= prop:shortcuts (2) and lem:cicj
sec("prop:shortcuts (2) polar derivative at q = e; lem:cicj negative control")
rng = np.random.default_rng(SEED)
EDGE = {(0, 1): slice(19, 27), (0, 2): slice(11, 19), (1, 2): slice(3, 11)}   # J_12, J_13, J_23


def pred_dU(h0, kap, g, swap=False):
    """sum_{i<j} 4[L_{z_ij}, L_{c_i}] in the frame c_i = g e_i (c_j if swap)."""
    D = np.zeros((DIM, DIM))
    for (i, j), sl in EDGE.items():
        hij = np.zeros(DIM)
        hij[sl] = h0[sl]
        z = 0.5 * np.tanh((np.log(kap[i]) - np.log(kap[j])) / 4) * (g @ hij)
        ci = g @ unit(j if swap else i)
        D += 4 * br(A.L(z), A.L(ci))
    return D


def fd_dU(h, K, eps=1e-5):
    return (polarU(E + eps * h, K)[1] - polarU(E - eps * h, K)[1]) / (2 * eps)


wr_ok, wr_bad = 0.0, []
for frame in ("standard frame", "rotated frame g = random F_4", "rotated frame g = random F_4"):
    g = I27 if frame.startswith("standard") else rand_F4(rng)
    kap = np.exp(rng.standard_normal(3))
    Kd = np.zeros(DIM)
    Kd[:3] = kap
    K = g @ Kd
    h0 = np.zeros(DIM)
    h0[3:] = rng.standard_normal(24)
    Dfd = fd_dU(g @ h0, K)
    Dok = pred_dU(h0, kap, g)
    Dbad = pred_dU(h0, kap, g, swap=True)
    ro = fro(Dfd - Dok) / fro(Dfd)
    rb = fro(Dfd - Dbad) / fro(Dfd)
    wr_ok = max(wr_ok, ro)
    wr_bad.append(rb)
    print("prop:shortcuts(2)  %s, kappa = %s: ||D_fd - pred(c_i)||/||D_fd|| = %.1e;  "
          "lem:cicj control ||D_fd - pred(c_j)||/||D_fd|| = %.6f"
          % (frame, np.array2string(kap, precision=3), ro, rb))
print("prop:shortcuts(2)  polar derivative at q = e, c_i convention, max rel. residual over 3 frames = %.1e"
      % wr_ok)
print("lem:cicj  negative control, c_j convention: relative residuals %s (min %.6f, max %.6f)"
      % ([round(x, 6) for x in wr_bad], min(wr_bad), max(wr_bad)))
# the exact lem:cicj row: [L_z, L_{c_k}] = 0 for z in J_ij, all three edges, over Q
mx = Fr(0)
nz = 0
for (i, j), sl in EDGE.items():
    kk = 3 - i - j
    Lck = X.L(X.basis(kk))
    for idx in range(sl.start, sl.stop):
        Lz = X.L(X.basis(idx))
        Cm = X.bracket(Lz, Lck)
        mx = max(mx, max(abs(t) for row in Cm for t in row))
        nz += 1
print("lem:cicj  (exact row) max |entry| of [L_z, L_{c_k}] over the %d basis z of J_12, J_13, J_23, "
      "over Q: %s" % (nz, mx))


# ======================================================= prop:shortcuts (3)
sec("prop:shortcuts (3) rank-two exchange; D a derivation")
rng = np.random.default_rng(SEED)
we = wd = wk = 0.0
for frame in ("standard", "rotated", "rotated"):
    g = I27 if frame == "standard" else rand_F4(rng)
    for (i, j), sl in EDGE.items():
        kk = 3 - i - j
        z0 = np.zeros(DIM)
        z0[sl] = rng.standard_normal(8)
        z0 /= np.sqrt(np.sum(z0[sl] ** 2))           # q(z,z) = <z,z>_J = 2
        z = g @ z0
        ci, cj, ck = g @ unit(i), g @ unit(j), g @ unit(kk)
        D = 4 * br(A.L(z), A.L(ci))
        a, s_ = ci - cj, ci + cj
        for t in (0.3, 1.1, np.pi / 2, 2.7):
            et = expm(t * D)
            pi_ = s_ / 2 + np.cos(2 * t) / 2 * a + np.sin(2 * t) / 2 * z
            pj_ = s_ / 2 - np.cos(2 * t) / 2 * a - np.sin(2 * t) / 2 * z
            we = max(we, nrm(et @ ci - pi_), nrm(et @ cj - pj_))
        for _ in range(3):
            x, y = rng.standard_normal(DIM), rng.standard_normal(DIM)
            lhs = D @ A.jo(x, y)
            wd = max(wd, nrm(lhs - A.jo(D @ x, y) - A.jo(x, D @ y)) / (fro(D) * nrm(x) * nrm(y)))
        wk = max(wk, nrm(D @ s_), nrm(D @ ck))
print("prop:shortcuts(3)  3 frames x 3 edges, t in {0.3, 1.1, pi/2, 2.7}: max ||e^{tD}c_i - formula||, "
      "||e^{tD}c_j - formula|| = %.1e; derivation residual max ||D(xoy) - Dx o y - x o Dy||/"
      "(||D|| ||x|| ||y||) = %.1e; max ||D s||, ||D c_k|| = %.1e" % (we, wd, wk))


# ============================================ prop:shortcuts(2) ranks 0/16/24
sec("prop:shortcuts(2) attainable ranks: finite-difference Jacobian of q -> U(q,K) at q = e")
rng = np.random.default_rng(SEED)
ONB = np.zeros((DIM, DIM))
for kx in range(DIM):
    ONB[:, kx] = unit(kx) / np.sqrt(A.G[kx])


def jac_U(K, eps=1e-5):
    return np.array([on(fd_dU(ONB[:, m], K, eps)).ravel() for m in range(DIM)]).T


cases = [("kappa = (1.7,1.7,1.7), K = 1.7 e", (1.7, 1.7, 1.7), I27),
         ("kappa = (2.3,2.3,0.7)", (2.3, 2.3, 0.7), I27),
         ("kappa = (0.4,1.9,1.9)", (0.4, 1.9, 1.9), I27),
         ("kappa = (2.3,0.7,2.3), rotated frame", (2.3, 0.7, 2.3), rand_F4(rng)),
         ("kappa = (2.3,0.7,1.4) [24: cross-check of p1checks]", (2.3, 0.7, 1.4), I27)]
s_ref = None
res = []
for nm, kap, g in cases:
    Kd = np.zeros(DIM)
    Kd[:3] = kap
    J = jac_U(g @ Kd)
    sv = np.linalg.svd(J, compute_uv=False)
    res.append((nm, kap, g, J, sv))
    if len(set(kap)) == 3:
        s_ref = sv[0]
for nm, kap, g, J, sv in res:
    thr = 1e-6 * s_ref
    r = int(np.sum(sv > thr))
    gap = sv[r - 1] / sv[r] if 0 < r < len(sv) else np.nan
    Jf = np.array([on(pred_dU(np.linalg.solve(g, ONB[:, m]) * (np.arange(DIM) >= 3), np.array(kap), g)).ravel()
                   for m in range(DIM)]).T
    pr = int(np.linalg.matrix_rank(Jf, tol=1e-12 * max(s_ref, 1)))
    print("prop:shortcuts(2)  %s: FD rank = %d at threshold 1e-6 x sigma_1(rank-24 case); "
          "sigma_1 = %.3e, sigma_r = %.3e, sigma_{r+1} = %.3e, gap %s; formula rank %d; "
          "||J_fd - J_formula||/||J_fd|| = %s"
          % (nm, r, sv[0], sv[r - 1] if r > 0 else np.nan, sv[r] if r < len(sv) else np.nan,
             ("10^%.1f" % np.log10(gap)) if np.isfinite(gap) else "n/a", pr,
             ("%.1e" % (np.linalg.norm(J - Jf) / np.linalg.norm(J))) if np.linalg.norm(J) > 1e-9
             else "n/a (J_fd = %.1e absolute)" % np.linalg.norm(J)))

print("\nruntime %.1f s" % (time.perf_counter() - T0))
