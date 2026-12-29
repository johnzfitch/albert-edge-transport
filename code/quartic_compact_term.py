"""quartic_compact_term.py --- exact fourth-order compact term (prop:shortcuts (5)).

For a symmetric pair g = k + p with involution theta (theta = -1 on p), write
e^{eX} e^{eY} = e^{Pi} e^{K}, X, Y in p, Pi in p, K in k.  Applying the group
involution, Theta(e^{eX}e^{eY}) = e^{-eX}e^{-eY} = e^{-Pi}e^{K}, so
    e^{2 Pi} = e^{eX} e^{2eY} e^{eX},     K = log(e^{-Pi} e^{eX} e^{eY}).
Both are computed here exactly (Fractions) in the free associative algebra on
X, Y truncated at degree 5, and K is compared with
    e^2/2 C - e^4/24 ([X,[X,C]] + 3[Y,[X,C]] + [Y,[Y,C]]),   C = [X,Y],
with the odd-degree part of K checked to vanish through degree 5.
"""
from fractions import Fraction as F
from itertools import product

N = 5  # truncation degree


def mul(a, b):
    out = {}
    for wa, ca in a.items():
        for wb, cb in b.items():
            if len(wa) + len(wb) <= N:
                w = wa + wb
                out[w] = out.get(w, 0) + ca * cb
    return {w: c for w, c in out.items() if c != 0}


def add(*xs):
    out = {}
    for x in xs:
        for w, c in x.items():
            out[w] = out.get(w, 0) + c
    return {w: c for w, c in out.items() if c != 0}


def scale(s, a):
    return {w: s * c for w, c in a.items() if s * c != 0}


ONE = {"": F(1)}


def exp(a):
    out, term = dict(ONE), dict(ONE)
    for k in range(1, N + 1):
        term = scale(F(1, k), mul(term, a))
        out = add(out, term)
    return out


def log(a):
    x = add(a, scale(-1, ONE))   # a = 1 + x, x has no constant term
    out, power = {}, dict(ONE)
    for k in range(1, N + 1):
        power = mul(power, x)
        out = add(out, scale(F((-1) ** (k + 1), k), power))
    return out


def br(a, b):
    return add(mul(a, b), scale(-1, mul(b, a)))


X, Y = {"X": F(1)}, {"Y": F(1)}  # epsilon absorbed: degree = power of epsilon
g = mul(exp(X), exp(Y))
Pi = scale(F(1, 2), log(mul(mul(exp(X), exp(scale(2, Y))), exp(X))))
K = log(mul(exp(scale(-1, Pi)), g))

odd_Pi_even = {w: c for w, c in Pi.items() if len(w) % 2 == 0}
odd_K = {w: c for w, c in K.items() if len(w) % 2 == 1}
C = br(X, Y)
K2 = {w: c for w, c in K.items() if len(w) == 2}
K4 = {w: c for w, c in K.items() if len(w) == 4}
pred2 = scale(F(1, 2), C)
pred4 = scale(F(-1, 24), add(br(X, br(X, C)), scale(3, br(Y, br(X, C))), br(Y, br(Y, C))))
print("Pi has even-degree terms through degree 5:", bool(odd_Pi_even))
print("K has odd-degree terms through degree 5:  ", bool(odd_K))
print("K2 == C/2:", K2 == pred2)
print("K4 == -(1/24)([X,[X,C]] + 3[Y,[X,C]] + [Y,[Y,C]]):", K4 == pred4)
print("K4 =", K4)
