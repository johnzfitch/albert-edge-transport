#!/usr/bin/env python3
"""leftonly_rolecomplete.py --- the left-only control read two ways.

Paper: "Exactly three channels generate F_4-equivariant pair transport, and
invariant scores cannot see its rotation: an attention layer on the Albert algebra".

A flat edge family B_{i<-j} = C_i C_j^{-1} (C_i random invertible structure-group
elements) is given a context factor G_i (random structure-group elements) two ways:
the vertex gauge E = G_i B G_j^{-1} and the left-only form Ehat = G_i B.  The
single-fiber triangle curvature F_ijk = T_ik - T_ij T_jk of the left-only form is
nonzero (prop:cite-leftonly), while its role-complete holonomy
    H^QK_ijk = T_ij V_j^{-1} T_jk T_ik^{-1},   V_j = T_jj,
is the identity: the left-only family is the bi-gauge transform of B with
g^Q_i = G_i and g^K_j = I, so H^QK(Ehat) = G_i H^QK(B) G_i^{-1} = I for flat B
(the gauge note, FitchGaugeNote).  All norms are trace-form Frobenius norms.

Run from this directory:  python leftonly_rolecomplete.py   (seed 20261014)
"""
import itertools

import numpy as np
from scipy.linalg import expm

import albert_num as A

rng = np.random.default_rng(20261014)
n = 4


def rand_str(scale=0.5):
    """exp of a random element of str(J) = L(J) + Der(J): L_x plus a bracket."""
    x = rng.standard_normal(27) * scale / 3
    a, b = rng.standard_normal(27), rng.standard_normal(27)
    D = A.L(a) @ A.L(b) - A.L(b) @ A.L(a)
    D = D * scale / A.frob(D)
    return expm(A.L(x) + D)


C = [rand_str() for _ in range(n)]
G = [rand_str() for _ in range(n)]
B = {(i, j): C[i] @ np.linalg.inv(C[j]) for i in range(n) for j in range(n)}
fams = {
    "vertex gauge G_i B G_j^-1": {k: G[k[0]] @ v @ np.linalg.inv(G[k[1]]) for k, v in B.items()},
    "left-only G_i B": {k: G[k[0]] @ v for k, v in B.items()},
}
I27 = np.eye(27)
res = {}
for name, T in fams.items():
    fmin, fmax, hmax = np.inf, 0.0, 0.0
    for i, j, k in itertools.permutations(range(n), 3):
        F = T[i, k] - T[i, j] @ T[j, k]
        f = A.frob(F) / A.frob(T[i, k])
        H = T[i, j] @ np.linalg.inv(T[j, j]) @ T[j, k] @ np.linalg.inv(T[i, k])
        h = A.frob(H - I27) / A.frob(I27)
        fmin, fmax, hmax = min(fmin, f), max(fmax, f), max(hmax, h)
    res[name] = (fmin, fmax, hmax)
    print("%-28s single-fiber ||F||/||T_ik||: min %.3g max %.3g;   role-complete "
          "max ||H^QK - I||/||I|| = %.1e   (%d ordered triples)"
          % (name, fmin, fmax, hmax, n * (n - 1) * (n - 2)))
vg, lo = res["vertex gauge G_i B G_j^-1"], res["left-only G_i B"]
ok = vg[1] < 1e-12 and vg[2] < 1e-12 and lo[0] > 1e-3 and lo[2] < 1e-12
print("PASS" if ok else "FAIL",
      " left-only control: single-fiber curvature nonzero (min %.3g), role-complete "
      "holonomy flat (max %.1e); vertex gauge flat in both readings" % (lo[0], lo[2]))
