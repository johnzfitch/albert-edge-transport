#!/usr/bin/env python3
"""fig_plates.py --- FIG. 3-6, 8 and 9 of "Transporter attention on the Albert algebra".

Run from this directory:  python fig_plates.py   (writes ../figs/fig_*.pdf and prints
every quantity the captions quote; the saved run is fig_plates_output.txt).
Pass figure names to build a subset, e.g.  python fig_plates.py separation boundary.
FIG. 7 is built by fig_closure.py; FIG. 1 is TikZ in the paper source and FIG. 2 is
TikZ in ../figs/fig_peirce.tikz, input by the paper source.

FIG. 5 follows K along exp(t xi) K with xi = [L_a, L_b] for a, b two orthogonal
directions of the Peirce space J_23; xi is a derivation that annihilates the frame,
so exp(t xi) fixes the diagonal q, and the script prints the drift of the ten pair
words of thm:gauge along the path to confirm it.
Needs python/es_figure.py of the author's Etch & Sketch style kit, which is not public
(set ES_KIT to its python folder), and LuaLaTeX for the PGF backend.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("ES_KIT", ""))

from es_figure import es_style, es_save, ES_PALETTE, ES_INK, ES_GREY  # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon                # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "figs"))
os.makedirs(OUT, exist_ok=True)

BLUE, AMBER, FOREST, WINE, GREY, INK = ES_PALETTE

es_style(backend="pgf")

import albert_num as A                                                 # noqa: E402

# general position: the F_4 stabilizer of a pair has dimension 8 (orbit dimension 44)
import itertools as _it
_Ls = [A.L(np.eye(27)[i]) for i in range(27)]
_mats = [_Ls[i] @ _Ls[j] - _Ls[j] @ _Ls[i] for i, j in _it.combinations(range(27), 2)]
_, _sd, _vtd = np.linalg.svd(np.array([m.ravel() for m in _mats]), full_matrices=False)
_DER = [_vtd[k].reshape(27, 27) for k in range(int(np.sum(_sd > 1e-9 * _sd[0])))]


def stab_dim(q, K, tol=1e-8):
    """Dimension of the joint annihilator of (q, K) in Der(J), with its gap."""
    M = np.array([np.concatenate([D @ q, D @ K]) for D in _DER]).T
    sv = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(sv > tol * sv[0]))
    return len(_DER) - r, (sv[r - 1] / sv[r] if r < len(sv) else np.inf)


# =============================================================== FIG: ledger
def fig_ledger():
    """The type ledger as arrows that exist and arrows that do not."""
    fig, ax = plt.subplots(figsize=(5.9, 3.55))
    ax.set_axis_off()
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.35, 6.1)

    chan = [("$\\mathbf{1}$", 5.35, "sym"), ("$\\mathbf{26}$", 4.35, "sym"),
            ("$\\mathbf{324}$", 3.35, "sym"), ("$\\mathbf{52}$", 2.05, "skew"),
            ("$\\mathbf{273}$", 1.05, "skew")]
    tgt = {"$\\mathbf{1}$": ("$\\mathbb{R}I$", 5.35),
           "$\\mathbf{26}$": ("$L(V)$", 4.35),
           "$\\mathbf{52}$": ("$\\mathrm{Der}(J)$", 2.05)}

    xL, xR, xV = 2.55, 6.55, 9.25
    ax.text(xL, 6.0, "$V\\otimes V$", ha="center", color=INK)
    ax.text(xR, 6.0, "$\\mathfrak{str}(J)$", ha="center", color=INK)

    # parity brackets
    ax.plot([1.28, 1.10, 1.10, 1.28], [5.62, 5.62, 3.08, 3.08],
            color=GREY, lw=0.7)
    ax.text(0.98, 4.35, "$\\mathrm{Sym}^2V$", rotation=90, va="center",
            ha="center", color=GREY, fontsize=8)
    ax.plot([1.28, 1.10, 1.10, 1.28], [2.32, 2.32, 0.78, 0.78],
            color=GREY, lw=0.7)
    ax.text(0.98, 1.55, "$\\Lambda^2V$", rotation=90, va="center",
            ha="center", color=GREY, fontsize=8)

    yV = 0.30
    for name, y, par in chan:
        col = BLUE if name in tgt else WINE
        ax.text(xL, y, name, ha="center", va="center", color=col,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=col, lw=0.8))
        # value return: always exists
        ax.add_patch(FancyArrowPatch((xL + 0.32, y - 0.30), (xV - 0.55, yV + 0.18),
                                     arrowstyle="-|>", mutation_scale=7,
                                     color=GREY, lw=0.55, alpha=0.5,
                                     connectionstyle="arc3,rad=-0.34"))
        if name in tgt:
            lab, yt = tgt[name]
            ax.add_patch(FancyArrowPatch((xL + 0.62, y), (xR - 0.72, yt),
                                         arrowstyle="-|>", mutation_scale=9,
                                         color=BLUE, lw=1.0))
            ax.text(xR, yt, lab, ha="center", va="center", color=BLUE,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white",
                              ec=BLUE, lw=0.8))
        else:
            # the missing arrow, drawn as absent
            ax.add_patch(FancyArrowPatch((xL + 0.62, y), (xL + 2.30, y),
                                         arrowstyle="-", mutation_scale=9,
                                         color=WINE, lw=0.9, ls=(0, (2.2, 1.8))))
            xm, ym = xL + 1.95, y
            ax.plot([xm - 0.17, xm + 0.17], [ym - 0.17, ym + 0.17],
                    color=WINE, lw=1.2)
            ax.plot([xm - 0.17, xm + 0.17], [ym + 0.17, ym - 0.17],
                    color=WINE, lw=1.2)
            ax.text(xL + 2.46, y, "no equivariant lift", va="center",
                    ha="left", color=WINE, fontsize=7.4)

    ax.text(xV, yV, "$V$", ha="center", va="center", color=GREY,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=GREY, lw=0.7))
    ax.text(xV, yV + 0.62, "five value returns $A_R$", ha="center",
            va="bottom", color=GREY, fontsize=7.4)

    ax.text(xL, 0.28, "$\\mathbf{273}=\\ker\\mu$", ha="center", color=WINE,
            fontsize=7.6)
    es_save(fig, os.path.join(OUT, "fig_ledger.pdf"))
    plt.close(fig)


# ================================================================ FIG: field
def fig_field():
    """The compact-factor magnitude as a field on a two-parameter pair family."""
    ss = np.linspace(0.06, 3.0, 108)
    tt = np.linspace(0.0, np.pi / 2, 96)
    rng = np.random.default_rng(20260809)
    print("FIG. 4  u_diag along diag(1,-0.6,-0.4), D along diag(1,0.35,-1.35),"
          " w = unit vector at packed index 3 (real part of the (2,3) entry)")
    D = A.PiV(np.array([1.0, 0.35, -1.35] + [0.0] * 24))
    D = D / np.sqrt(A.tf(D, D))
    w = np.zeros(A.DIM)
    w[3] = 1.0
    w = A.PiV(w)
    w = w / np.sqrt(A.tf(w, w))
    ud = A.PiV(np.array([1.0, -0.6, -0.4] + [0.0] * 24))
    ud = ud / np.sqrt(A.tf(ud, ud))

    Z = np.zeros((len(tt), len(ss)))
    for j, s in enumerate(ss):
        q = A.exp_J(s * ud)
        for i, t in enumerate(tt):
            K = A.exp_J(s * (np.cos(t) * D + np.sin(t) * w))
            _, U, _ = A.polar(q, K)
            Z[i, j] = np.linalg.norm(A.logm_real(U) * np.sqrt(A.G)[:, None]
                                     / np.sqrt(A.G)[None, :])

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.95),
                             gridspec_kw=dict(width_ratios=[1.32, 1.0]))
    ax = axes[0]
    Sg, Tg = np.meshgrid(ss, tt)
    Xp, Yp = Sg * np.cos(Tg), Sg * np.sin(Tg)
    cs = ax.pcolormesh(Xp, Yp, Z, cmap="magma_r", shading="gouraud",
                       rasterized=True)
    ax.contour(Xp, Yp, Z, levels=11, colors="white", linewidths=0.45,
               alpha=0.75)
    ax.plot([0, 3.0], [0, 0], color=FOREST, lw=1.6)
    ax.text(1.55, 0.13, "shared frame: $\\mathcal U\\equiv I$", color=FOREST,
            fontsize=7.4)
    ax.set_aspect("equal")
    ax.set_xlabel("$s\\cos t$")
    ax.set_ylabel("$s\\sin t$")
    ax.set_xlim(0, 3.05)
    ax.set_ylim(-0.06, 3.05)
    fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03,
                 label="$\\lVert\\operatorname{Log}\\mathcal U\\rVert$")

    ax2 = axes[1]
    for t, ls in ((np.pi / 2, "-"), (1.0, "--"), (0.4, ":")):
        i = int(np.argmin(np.abs(tt - t)))
        ax2.loglog(ss, Z[i], ls, lw=1.2,
                   label="$t=%.2f$" % tt[i])
    ref = Z[-1][0] / ss[0] ** 2
    ax2.loglog(ss, 1.9 * ref * ss ** 2, color=GREY, lw=0.8, alpha=0.9)
    ax2.text(0.30, 3.2 * ref * 0.09, "slope $2$", color=GREY, fontsize=7.4)
    ax2.set_xlabel("$s$")
    ax2.set_ylabel("$\\lVert\\operatorname{Log}\\mathcal U\\rVert$")
    ax2.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    es_save(fig, os.path.join(OUT, "fig_field.pdf"))
    plt.close(fig)


# =============================================================== FIG: alcove
def fig_alcove(n=520):
    """The complementary SU(3) alcove, its exceptional lines, and the family."""
    def xy(t):
        t = np.asarray(t)
        return np.array([(t[0] - t[2]) * np.sqrt(3) / 2.0,
                         t[1] * 1.5])

    V0, V1, V2 = xy([0, 0, 0]), xy([2 / 3, -1 / 3, -1 / 3]), xy([1 / 3, 1 / 3, -2 / 3])

    rng = np.random.default_rng(20260809)
    pts, gp, gg = [], [], []
    for _ in range(n):
        sig = rng.uniform(0.4, 6.5)
        q = A.rand_pos(rng, 3.0, sig)
        K = A.rand_pos(rng, 3.0, sig)
        d_, g_ = stab_dim(q, K)
        gp.append(d_)
        gg.append(g_)
        try:
            _, U, _ = A.polar(q, K)
            t = A.su3_angles(U)
        except Exception:
            continue
        if t is None:
            continue
        pts.append(A.alcove_rep(t))
        pts.append(A.alcove_rep(-np.asarray(t)))
    print("FIG. 6  %d sampled pairs requested, %d plotted (each with its inverse: %d points)"
          % (n, len(pts) // 2, len(pts)))
    print("FIG. 6  general position: stabilizer dimensions %s, relative threshold 1e-8, smallest gap 10^%.1f"
          % ({d: gp.count(d) for d in sorted(set(gp))}, np.log10(min(gg))))
    # the spread sweep quoted in the Sampling paragraph: 200 pairs at each spread
    for sig_fixed in (1.0, 5.0):
        rng_s = np.random.default_rng(20260809)
        t1 = []
        for _ in range(200):
            qs = A.rand_pos(rng_s, 3.0, sig_fixed)
            Ks = A.rand_pos(rng_s, 3.0, sig_fixed)
            _, Us, _ = A.polar(qs, Ks)
            t1.append(A.alcove_rep(A.su3_angles(Us))[0])
        print("FIG. 6  spread sigma = %.0f, 200 pairs: t_1 in [%.3f, %.3f]"
              % (sig_fixed, min(t1), max(t1)))
    P = np.array([xy(t) for t in pts])

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.set_axis_off()
    ax.add_patch(Polygon([V0, V1, V2], closed=True, fc="white",
                         ec=INK, lw=1.1, zorder=1))

    def seg(cond_pts, **kw):
        ax.plot([cond_pts[0][0], cond_pts[1][0]],
                [cond_pts[0][1], cond_pts[1][1]], **kw)

    # t2 = 0 : from (0,0,0) to (1/2,0,-1/2)
    seg([xy([0, 0, 0]), xy([0.5, 0.0, -0.5])], color=WINE, lw=1.3, zorder=3)
    # t1 = 1/2 : from (1/2,0,-1/2) to (1/2,-1/4,-1/4)
    seg([xy([0.5, 0.0, -0.5]), xy([0.5, -0.25, -0.25])],
        color=AMBER, lw=1.3, ls=(0, (4, 2)), zorder=3)
    # t3 = -1/2 : from (1/2,0,-1/2) to (1/4,1/4,-1/2)
    seg([xy([0.5, 0.0, -0.5]), xy([0.25, 0.25, -0.5])],
        color=AMBER, lw=1.3, ls=(0, (4, 2)), zorder=3)

    ax.scatter(P[:, 0], P[:, 1], s=4.0, color=BLUE, alpha=0.42,
               linewidths=0, zorder=4)

    ax.text(V0[0] - 0.028, V0[1], "$\\mathcal U=I$", ha="right", va="center",
            fontsize=7.8, color=INK)
    ax.text(0.885, 0.0, "$t_2=0$", color=WINE, fontsize=7.6, va="center")
    ax.text(0.672, -0.410, "$t_1=\\tfrac12$", color=AMBER, fontsize=7.6,
            ha="center", va="top")
    ax.text(0.672, 0.410, "$t_3=-\\tfrac12$", color=AMBER, fontsize=7.6,
            ha="center", va="bottom")
    ax.text(0.30, 0.455, "closed alcove of the\ncomplementary $SU(3)$",
            fontsize=7.6, color=GREY, ha="center")
    ax.annotate("the polar family", xy=(0.13, -0.075), xytext=(0.30, -0.300),
                fontsize=7.6, color=BLUE, ha="center",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.set_aspect("equal")
    ax.set_xlim(-0.20, 1.06)
    ax.set_ylim(-0.62, 0.66)
    es_save(fig, os.path.join(OUT, "fig_alcove.pdf"))
    plt.close(fig)
    return P


# =========================================================== FIG: separation
def sharp(x):
    """The adjoint x# = x o x - (tr x) x + sigma_2(x) e."""
    return A.jo(x, x) - A.tr(x) * x + 0.5 * (A.tr(x) ** 2 - A.tr(A.jo(x, x))) * A.E


def ten_words(p, q):
    """The ten pair words of thm:gauge: tr, sigma_2, N of each element, <p,q>,
    <p#,q> = 3 d_N(p,p,q), <p,q#> = 3 d_N(p,q,q) and <p#,q#>."""
    s2 = lambda x: 0.5 * (A.tr(x) ** 2 - A.tr(A.jo(x, x)))
    return np.array([A.tr(p), s2(p), A.detJ(p), A.tr(q), s2(q), A.detJ(q),
                     A.tf(p, q), A.tf(sharp(p), q), A.tf(p, sharp(q)),
                     A.tf(sharp(p), sharp(q))])


def fig_separation():
    """Singular spectrum of the transport difference along a stabilizer path."""
    rng = np.random.default_rng(20260809)
    q = A.exp_J(A.PiV(np.array([1.15, 0.05, -1.2] + [0.0] * 24)))
    K = A.rand_pos(rng, 3.0, 2.0)

    def edge(i):
        v = np.zeros(A.DIM)
        v[i] = 1.0
        return v
    # xi = [L_a, L_b] with a, b two orthogonal directions of the same Peirce space
    # J_23 (packed indices 3 and 4): a derivation that kills e_1, e_2, e_3, so
    # exp(t xi) fixes the diagonal q.
    xi = A.L(edge(3)) @ A.L(edge(4)) - A.L(edge(4)) @ A.L(edge(3))
    from scipy.linalg import expm
    ts = np.linspace(0.0, 3.0, 34)
    Gh = np.diag(np.sqrt(A.G))
    Gi = np.diag(1.0 / np.sqrt(A.G))
    _, U1, _ = A.polar(q, K)
    sv, inv_drift, cls_drift = [], [], []
    for t in ts:
        g = expm(t * xi)
        K2 = g @ K
        _, U2, _ = A.polar(q, K2)
        sv.append(np.linalg.svd(Gh @ (U1 - U2) @ Gi, compute_uv=False))
        w1, w0 = ten_words(q, K2), ten_words(q, K)
        inv_drift.append(np.max(np.abs(w1 - w0) / np.maximum(1.0, np.abs(w0))))
        cls_drift.append(max(abs(np.trace(np.linalg.matrix_power(U2, k))
                                 - np.trace(np.linalg.matrix_power(U1, k)))
                             for k in (1, 2, 3)))
    sv = np.array(sv)
    rel_thr = 1e-9
    nz = np.array([int(np.sum(row > rel_thr * max(row[0], 1e-300))) if row[0] > 1e-12 else 0
                   for row in sv])
    gaps = [row[r - 1] / row[r] for row, r in zip(sv, nz) if 0 < r < len(row)]

    print("FIG. 5  |xi q| = %.1e" % np.linalg.norm(xi @ q))
    print("FIG. 5  max relative drift of the ten pair words of thm:gauge along the path: %.1e" % max(inv_drift))
    print("FIG. 5  max drift of tr U^k (k <= 3) along the path:     %.1e" % max(cls_drift))
    print("FIG. 5  rank of U1 - U2 for t > 0:", sorted(set(nz[1:].tolist())),
          " threshold %.0e relative, smallest gap 10^%.1f" % (rel_thr, np.log10(min(gaps))))
    # the three blind directions: Fix(U2^{-1} U1) at t = 3
    _, U2, _ = A.polar(q, expm(3.0 * xi) @ K)
    M = np.linalg.solve(U2, U1)
    w, v = np.linalg.eig(M)
    F3 = v[:, np.abs(w - 1) < 1e-7].real
    F3 = np.linalg.qr(F3)[0]
    Pf = F3 @ np.linalg.pinv(F3)
    prods = [A.jo(F3[:, i], F3[:, j]) for i in range(F3.shape[1]) for j in range(F3.shape[1])]
    print("FIG. 5  dim Fix(U2^-1 U1) at t = 3: %d; contains e: %.1e; closed under the"
          " Jordan product: %.1e; associative: %.1e"
          % (F3.shape[1], np.linalg.norm(Pf @ A.E - A.E),
             max(np.linalg.norm(Pf @ x - x) for x in prods),
             max(np.linalg.norm(A.jo(A.jo(F3[:, i], F3[:, j]), F3[:, k])
                                - A.jo(F3[:, i], A.jo(F3[:, j], F3[:, k])))
                 for i in range(3) for j in range(3) for k in range(3))))
    # payload separation at t = 3, payloads isotropic for the trace form
    D3 = U1 - U2
    rel = []
    for _ in range(4000):
        wv = Gi @ rng.standard_normal(A.DIM)
        dw = D3 @ wv
        rel.append(np.sqrt(A.tf(dw, dw) / A.tf(wv, wv)))
    print("FIG. 5  relative payload separation at t = 3: median %.3f, largest singular"
          " value %.3f" % (np.median(rel), sv[-1, 0]))

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.85),
                             gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    ax = axes[0]
    for k in range(sv.shape[1]):
        ax.plot(ts, sv[:, k], color=BLUE, lw=0.7, alpha=0.45)
    ax.plot(ts, sv[:, 0], color=INK, lw=1.3)
    ax.plot(ts, sv[:, -1], color=WINE, lw=1.3)
    ax.set_xlabel("stabilizer parameter $t$")
    ax.set_ylabel("singular values of $\\mathcal U_1-\\mathcal U_2$")
    ax.text(1.55, sv[:, 0].max() * 0.93, "largest", color=INK, fontsize=7.4)
    ax.set_ylim(-0.09 * sv[:, 0].max(), 1.08 * sv[:, 0].max())
    ax.text(1.55, -0.065 * sv[:, 0].max(), "smallest three: $0$", color=WINE,
            fontsize=7.4)

    ax2 = axes[1]
    ax2.step(ts, nz, where="mid", color=FOREST, lw=1.4)
    ax2.set_ylim(0, 28)
    ax2.set_xlabel("stabilizer parameter $t$")
    ax2.set_ylabel("$\\operatorname{rank}(\\mathcal U_1-\\mathcal U_2)$")
    ax2.axhline(24, color=GREY, lw=0.7, ls=":")
    ax2.text(0.35, 25.2, "$24$: the universal ceiling", color=GREY, fontsize=7.2)
    fig.tight_layout()
    es_save(fig, os.path.join(OUT, "fig_separation.pdf"))
    plt.close(fig)


# ================================================================ FIG: gauge
def fig_gauge():
    """A flat edge family, gauged two ways: curvature conjugated, or created."""
    rng = np.random.default_rng(20260809)
    from scipy.linalg import expm
    # a flat family B_{i<-j} = C_i C_j^{-1}
    Cs = []
    for _ in range(3):
        x = A.rand_V(rng, 0.6)
        Cs.append(A.P(A.exp_J(0.5 * x)))
    Bij = Cs[0] @ np.linalg.inv(Cs[1])
    Bjk = Cs[1] @ np.linalg.inv(Cs[2])
    Bik = Cs[0] @ np.linalg.inv(Cs[2])
    gs = np.linspace(0.0, 1.0, 41)
    Xg = [A.rand_V(rng, 1.0) for _ in range(3)]
    two, left, base = [], [], []
    for g in gs:
        G = [A.P(A.exp_J(0.5 * g * x)) for x in Xg]
        Eij = G[0] @ Bij @ np.linalg.inv(G[1])
        Ejk = G[1] @ Bjk @ np.linalg.inv(G[2])
        Eik = G[0] @ Bik @ np.linalg.inv(G[2])
        two.append(A.frob(Eik - Eij @ Ejk))
        Hij, Hjk, Hik = G[0] @ Bij, G[1] @ Bjk, G[0] @ Bik
        left.append(A.frob(Hik - Hij @ Hjk))
        base.append(A.frob(Bik))
    fig, ax = plt.subplots(figsize=(5.5, 2.85))
    ax.semilogy(gs, np.maximum(np.array(left) / np.array(base), 1e-18),
                color=WINE, lw=1.5, label="left-only context $G_iB_{i\\leftarrow j}$")
    ax.semilogy(gs, np.maximum(np.array(two) / np.array(base), 1e-18),
                color=FOREST, lw=1.5,
                label="vertex gauge $G_iB_{i\\leftarrow j}G_j^{-1}$")
    ax.set_ylim(1e-18, 5e1)
    ax.set_xlabel("context strength")
    ax.set_ylabel("$\\lVert F_{ijk}\\rVert/\\lVert B_{i\\leftarrow k}\\rVert$")
    ax.legend(frameon=False, loc="center right")
    ax.text(0.30, 6e-14, "machine zero: the underlying family is flat",
            color=GREY, fontsize=7.2)
    fig.tight_layout()
    es_save(fig, os.path.join(OUT, "fig_gauge.pdf"))
    plt.close(fig)


# ============================================================= FIG: boundary
def fig_boundary():
    """Three registers, three fates, three panels."""
    eps = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
    rng = np.random.default_rng(20260809)
    K = A.rand_pos(rng, 3.0, 1.0)
    sig = np.log(A.detJ(K))
    dl, ln, cn = [], [], []
    for e in eps:
        q = np.array([1.0, 1.3, e] + [0.0] * 24)
        S, U, delta = A.polar(q, K)
        dl.append(delta)
        ln.append(A.frob(A.logm_real(U)))
        Gh = np.diag(np.sqrt(A.G)); Gi = np.diag(1.0 / np.sqrt(A.G))
        cn.append(np.linalg.cond(Gh @ A.P(A.sqrt_J(q)) @ Gi))
    dl, ln, cn = np.array(dl), np.array(ln), np.array(cn)
    closed = (np.log(1.3) + np.log(eps) + sig) / 3.0
    print("FIG. 9  path q = diag(1, 1.3, eps); K = rand_pos(eta=3, sigma=1), so"
          " log det K = eta: %.4f" % sig)
    print("FIG. 9  max |delta - closed form| = %.1e" % np.max(np.abs(dl - closed)))
    print("FIG. 9  max |cond * eps / 1.3 - 1| = %.1e" % np.max(np.abs(cn * eps / 1.3 - 1)))
    print("FIG. 9  |Log U| from %.3f to %.3f" % (ln[0], ln[-1]))

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.25), sharex=True)
    ax = axes[0]
    ax.semilogx(eps, closed, "-", lw=1.3, color=BLUE)
    ax.semilogx(eps, dl, "o", ms=3.6, color=BLUE, mfc="white")
    ax.set_ylabel("$\\delta$")
    ax.set_title("dilation: exact", fontsize=8)
    ax.text(0.5, 0.09, "slope $\\tfrac13$", transform=ax.transAxes,
            fontsize=7.0, color=GREY)

    ax = axes[1]
    ax.loglog(eps, cn, "^-", ms=3.4, lw=1.2, color=WINE)
    ax.loglog(eps, cn[0] * (eps[0] / eps), ":", lw=0.9, color=GREY)
    ax.set_ylabel("$\\operatorname{cond}P(q_\\varepsilon^{1/2})$")
    ax.set_title("shape: diverges", fontsize=8)
    ax.text(0.42, 0.13, "slope $-1$", transform=ax.transAxes, fontsize=7.0,
            color=GREY)

    ax = axes[2]
    ax.semilogx(eps, ln, "s-", ms=3.2, lw=1.2, color=FOREST)
    ax.set_ylim(0, max(ln) * 1.35)
    ax.set_ylabel("$\\lVert\\operatorname{Log}\\mathcal U\\rVert$")
    ax.set_title("compact: bounded", fontsize=8)

    for ax in axes:
        ax.set_xlabel("$\\varepsilon$")
        ax.invert_xaxis()
    fig.tight_layout()
    es_save(fig, os.path.join(OUT, "fig_boundary.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["ledger", "field", "alcove", "separation", "gauge",
                             "boundary"]
    for name in which:
        print("building", name, flush=True)
        globals()["fig_" + name]()
    print("done")


