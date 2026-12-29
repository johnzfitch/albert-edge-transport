"""cost_timing.py --- run times behind the cost table of sec:cost.

Times each operation of the table with the implementations in this directory
(albert_num.py for the Jordan-algebra routines, numpy/scipy for the dense matrix
routines), in double precision on one thread, and prints the median over repeated
runs together with its ratio to a single carrier action Mv.  The Jordan product of
albert_num is a dense contraction with the 27 x 27 x 27 structure tensor (numpy
einsum), not a sparse octonion routine, and the spectral functions diagonalize the
27 x 27 operator L_x (numpy eigh); both facts govern their rows.  The environment
(CPU, Python, numpy, scipy, BLAS) is printed first; absolute seconds are for that
machine, and only the ratios are meant to transfer.
Run from this directory:  python cost_timing.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import platform
import sys
import timeit

import numpy as np
import scipy
from scipy.linalg import expm, logm

import albert_num as A

rng = np.random.default_rng(20260809)
D = A.DIM
x, y = A.rand_pos(rng, 3.0, 1.0), A.rand_pos(rng, 3.0, 1.0)
q, K = A.rand_pos(rng, 3.0, 1.0), A.rand_pos(rng, 3.0, 1.0)
u, v = A.PiV(x), A.PiV(y)
M = rng.standard_normal((D, D))
M2 = rng.standard_normal((D, D))
w = rng.standard_normal(D)
X = 0.3 * (M - M.T)                        # skew, as a Lie-algebra element
U = A.polar(q, K)[1]
Pdense = rng.standard_normal((676, 676))   # a dense operator on V (x) V
theta = rng.standard_normal(676)


def cross_structured(a, b):
    # Pi_V(a x b) for a, b in V: a x b = 2 a o b - <a,b> e on V (prop:residue)
    return A.PiV(2.0 * A.jo(a, b))


OPS = [
    ("outer product x (x) y", "d^2", lambda: np.outer(x, y)),
    ("carrier action Mv", "d^2", lambda: M @ w),
    ("Jordan product x o y", "d^3 (dense structure tensor)", lambda: A.jo(x, y)),
    ("operator product MM", "d^3", lambda: M @ M2),
    ("quadratic representation P(x)", "d^3", lambda: A.P(x)),
    ("Jordan spectral decomposition", "d^3 (eigh of L_x)", lambda: A.idempotents(x)),
    ("Jordan square root", "d^3 (eigh of L_x)", lambda: A.sqrt_J(x)),
    ("polar factor U(q,K)", "d^3", lambda: A.polar(q, K)),
    ("matrix exponential", "d^3", lambda: expm(X)),
    ("matrix logarithm", "d^3", lambda: logm(U)),
    ("dense pair projector Pi_R theta", "(d-1)^4", lambda: Pdense @ theta),
    ("structured cross contraction", "d^3 (one Jordan product)", lambda: cross_structured(u, v)),
]


def median_time(fn, target=0.2):
    n = 1
    while True:
        t = timeit.timeit(fn, number=n)
        if t > target / 5 or n > 1_000_000:
            break
        n *= 4
    runs = [timeit.timeit(fn, number=n) / n for _ in range(7)]
    return float(np.median(runs))


def blas_name():
    try:
        cfg = np.show_config(mode="dicts")
        return cfg["Build Dependencies"]["blas"]["name"]
    except Exception:  # pragma: no cover
        return "unknown"


print("CPU:", platform.processor() or platform.machine())
print("Python %s, numpy %s, scipy %s, BLAS %s, threads pinned to 1"
      % (platform.python_version(), np.__version__, scipy.__version__, blas_name()))
times = [(name, scal, median_time(fn)) for name, scal, fn in OPS]
base = dict((n, t) for n, _, t in times)["carrier action Mv"]
print("%-34s %-30s %12s %10s" % ("operation", "scaling", "seconds", "relative"))
for name, scal, t in times:
    print("%-34s %-30s %12.2e %10.1f" % (name, scal, t, t / base))
