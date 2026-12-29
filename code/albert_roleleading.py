#!/usr/bin/env python3
"""albert_roleleading.py --- numerical regression of prop:albertroleleading.

Paper: "Exactly three channels generate F_4-equivariant pair transport, and
invariant scores cannot see its rotation: an attention layer on the Albert algebra".

Edge maps built from the Albert compact polar factor,
    T_eps(x, y) = U(exp_J(eps x), exp_J(eps y)),   x, y in V,
cross-role edges T_{iQ<-jK} = T_eps(x_i, y_j) and role bridges V_j = T_eps(x_j, y_j).
The role-complete triangle holonomy is
    H = T(x_i, y_j) V_j^{-1} T(x_j, y_k) T(x_i, y_k)^{-1}.
The proposition predicts
    log H = (1/2) eps^2 [L_a, L_b] + O(eps^4),  a = x_i - x_j,  b = y_j - y_k,
i.e. (1/2) eps^2 beta(W) with W = a ^ b, and the class score
    c(H) = (1/2)||I - H||_F^2 = (1/8) eps^4 ||[L_a, L_b]||_F^2 + O(eps^6).
Every T_eps is even in eps (U(q^-1, K^-1) = U(q, K)), so H(-eps) = H(eps) exactly.
All norms are trace-form Frobenius norms (albert_num.frob).  This is a regression,
not a proof; the proof is in the paper.

Run from this directory:  python albert_roleleading.py   (seed 20261014)
"""
import numpy as np

import albert_num as A

rng = np.random.default_rng(20261014)
I27 = np.eye(27)


def T(eps, x, y):
    _, U, _ = A.polar(A.exp_J(eps * x), A.exp_J(eps * y))
    return U


def holonomy(eps, xs, ys, i, j, k):
    Tij = T(eps, xs[i], ys[j])
    Vj = T(eps, xs[j], ys[j])
    Tjk = T(eps, xs[j], ys[k])
    Tik = T(eps, xs[i], ys[k])
    return Tij @ np.linalg.inv(Vj) @ Tjk @ np.linalg.inv(Tik)


worst_ratio = 0.0
ok_all = True
for trial in range(3):
    xs = [A.rand_V(rng) for _ in range(3)]
    ys = [A.rand_V(rng) for _ in range(3)]
    i, j, k = 0, 1, 2
    a = xs[i] - xs[j]
    b = ys[j] - ys[k]
    La, Lb = A.L(a), A.L(b)
    C = La @ Lb - Lb @ La                      # beta(a ^ b)
    print("trial %d: ||beta(W)|| = %.4f" % (trial, A.frob(C)))
    rel = []
    for eps in (0.4, 0.2, 0.1, 0.05):
        H = holonomy(eps, xs, ys, i, j, k)
        Hm = holonomy(-eps, xs, ys, i, j, k)
        Z = A.logm_real(H)
        pred = 0.5 * eps ** 2 * C
        r4 = A.frob(Z - pred) / eps ** 4
        rr = A.frob(Z - pred) / A.frob(pred)
        cH = 0.5 * A.frob(I27 - H) ** 2
        cpred = 0.125 * eps ** 4 * A.frob(C) ** 2
        par = A.frob(H - Hm) / A.frob(H - I27)
        orth = A.frob(H.T @ np.diag(A.G) @ H - np.diag(A.G)) / A.frob(np.diag(A.G))
        print("   eps=%.2f  ||logH - eps^2 beta(W)/2||/eps^4 = %.4f   relative = %.2e   "
              "c(H)/(eps^4 ||beta W||^2/8) = %.6f   ||H(eps)-H(-eps)||/||H-I|| = %.1e   "
              "|H^T G H - G| = %.1e" % (eps, r4, rr, cH / cpred, par, orth))
        rel.append((eps, rr, cH / cpred, par))
    # relative error must fall like eps^2 (factor about 4 per halving) and be small
    drops = [rel[n][1] / rel[n + 1][1] for n in range(len(rel) - 1)]
    ok = (rel[-1][1] < 1e-2 and min(drops) > 3.0 and abs(rel[-1][2] - 1) < 1e-2
          and max(r[3] for r in rel) < 1e-10)
    ok_all &= ok
    worst_ratio = max(worst_ratio, abs(rel[-1][2] - 1))
    print("   relative error ratios per halving of eps: " +
          ", ".join("%.2f" % d for d in drops))
print("PASS" if ok_all else "FAIL",
      " log H^QK = (eps^2/2) beta(W) + O(eps^4) on 3 random triples; class score "
      "c(H) / (eps^4 ||beta(W)||^2 / 8) within %.1e of 1 at eps = 0.05; "
      "H even in eps" % worst_ratio)
