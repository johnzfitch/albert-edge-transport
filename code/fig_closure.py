#!/usr/bin/env python3
"""fig_closure.py --- FIG. 7 of "Transporter attention on the Albert algebra".

Left panel: the baseline locus (g = 0) and the certificate locus (g = 1) of the
closure gate, and the already-closed line. Right panel: the factorization diagram of
lem:factor, with three magnitudes computed here by closure_magnitudes(). For the
reference Peirce interface d = Pi^{1/2}_{e_1}, whose image is J_12 + J_31 and whose
kernel (diagonal + J_23) is 11-dimensional, each value is
||d T restricted to ker d||_2 / ||T||_2 in trace-form orthonormal coordinates, at the
pair q, K = rand_pos(rng, 3.0, 1.0) with rng seeded 20260809. The full polar transport
is P(S~^{1/2}) U with S~ = e^{-delta} S; the frame-fixing automorphism is
exp([L_a, L_b]) with a, b the first two coordinates of J_23.

Run from this directory:  python fig_closure.py   (writes ../figs/fig_closure.pdf)
Needs python/es_figure.py of the author's Etch & Sketch style kit, which is not public
(set ES_KIT to its python folder), and LuaLaTeX with TeX Gyre Schola and
Libertinus Math for the PGF backend.
"""
import os
import sys
import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ES_KIT", ""))

from es_figure import es_style, es_save, ES_PALETTE                    # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle              # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "figs"))
os.makedirs(OUT, exist_ok=True)

BLUE, AMBER, FOREST, WINE, GREY, INK = ES_PALETTE

es_style(backend="pgf")

sys.path.insert(0, HERE)
import albert_num as A                                                 # noqa: E402


def closure_magnitudes():
    """||d T|_{ker d}|| / ||T|| for the three transports of FIG. 7, right panel."""
    Gh = np.diag(np.sqrt(A.G))
    Gi = np.diag(1.0 / np.sqrt(A.G))
    img = list(range(11, 27))       # J_31 (b) and J_12 (c): Peirce 1/2-space of e_1
    ker = list(range(0, 11))        # diagonal and J_23 (a)

    def mag(T):
        To = Gh @ T @ Gi
        return np.linalg.norm(To[np.ix_(img, ker)], 2) / np.linalg.norm(To, 2)

    rng = np.random.default_rng(20260809)
    q = A.rand_pos(rng, 3.0, 1.0)
    K = A.rand_pos(rng, 3.0, 1.0)
    S, U, delta = A.polar(q, K)
    full = A.P(A.sqrt_J(np.exp(-delta) * S)) @ U
    a, b = np.zeros(A.DIM), np.zeros(A.DIM)
    a[3], b[4] = 1.0, 1.0
    frame_fixing = expm(A.L(a) @ A.L(b) - A.L(b) @ A.L(a))
    vals = (mag(full), mag(U), mag(frame_fixing))
    print("FIG. 7  ||d T|_ker d|| / ||T||: full polar %.3f, compact only %.3f,"
          " frame-fixing %.1e" % vals)
    return vals


def _box(ax, x, y, w, h, text, color=INK, size=7.6):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, color=color, fontsize=size,
            ha="center", va="center")


def _arrow(ax, a, b, color=INK, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=1.2, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def fig_closure():
    """The two exact loci of the closure gate, and where a transported
    interface exists."""
    m_full, m_comp, m_fix = closure_magnitudes()
    fix_txt = "$0$" if m_fix == 0.0 else "$%.0e$" % m_fix
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75),
                             gridspec_kw=dict(width_ratios=[1.05, 1.0]))
    ax = axes[0]
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.08, 1.24)
    ax.axhline(0.0, color=BLUE, lw=1.7)
    ax.axhline(1.0, color=AMBER, lw=1.7)
    ax.axvline(0.0, color=FOREST, lw=1.7)
    ax.scatter([0, 0], [0, 1], s=16, color=INK, zorder=5)
    ax.text(-1.0, 0.055, "$y_i=\\tilde y_i$  (baseline)", color=BLUE, fontsize=7.6)
    ax.text(-1.0, 1.055, "$\\partial_i y_i=\\bar\\sigma_i$  (certificate)",
            color=AMBER, fontsize=7.6)
    ax.text(0.045, 0.62, "already closed", color=FOREST, fontsize=7.6,
            rotation=90, va="center")
    ax.set_xlabel("$\\bar\\sigma_i-\\partial_i\\tilde y_i$")
    ax.set_ylabel("$g_\\partial$")
    ax.set_yticks([0.0, 0.5, 1.0])

    # right panel: the factorization square of lem:factor
    d = axes[1]
    d.set_xlim(0, 10)
    d.set_ylim(0, 10)
    d.axis("off")
    d.set_facecolor("white")
    _box(d, 0.6, 8.2, 3.0, 1.1, "im $Q_j$")
    _box(d, 0.6, 6.7, 3.0, 1.1, "ker $\\partial_j$", color=WINE)
    d.text(2.1, 9.75, "$W_j$", color=GREY, fontsize=8.3, ha="center")
    _box(d, 7.1, 6.8, 2.6, 2.6, "$W_i$")
    _box(d, 1.2, 2.9, 1.8, 1.1, "$D_j$")
    _box(d, 7.6, 2.9, 1.8, 1.1, "$D_i$")
    _arrow(d, (3.8, 8.75), (7.0, 8.55))
    d.text(5.3, 9.05, "$\\mathrm T$", color=INK, fontsize=8.0, ha="center")
    _arrow(d, (3.8, 7.25), (7.0, 7.55), color=WINE)
    _arrow(d, (2.1, 6.5), (2.1, 4.1))
    d.text(1.5, 5.3, "$\\partial_j$", color=INK, fontsize=8.7, ha="center")
    _arrow(d, (8.5, 6.6), (8.5, 4.1))
    d.text(9.0, 5.3, "$\\partial_i$", color=INK, fontsize=8.7, ha="center")
    _arrow(d, (3.95, 6.55), (7.75, 4.05), color=WINE, rad=0.22)
    d.text(4.55, 5.55, "$\\partial_i\\mathrm T|_{\\ker\\partial_j}$", color=WINE,
           fontsize=8.3, ha="right")
    _arrow(d, (3.15, 3.45), (7.5, 3.45), color=FOREST, ls="--")
    d.text(5.3, 2.75, "$R$", color=FOREST, fontsize=8.7, ha="center")
    d.text(5.0, 1.55, "$R$ exists $\\iff$ the curved composite vanishes",
           color=GREY, fontsize=6.9, ha="center")
    d.text(5.0, 0.75,
           "full polar $%.3f$\\quad compact only $%.3f$\\quad "
           "frame-fixing %s" % (m_full, m_comp, fix_txt),
           color=GREY, fontsize=6.9, ha="center")

    fig.tight_layout()
    es_save(fig, os.path.join(OUT, "fig_closure.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["closure"]
    for name in which:
        print("building", name, flush=True)
        globals()["fig_" + name]()
    print("done")
