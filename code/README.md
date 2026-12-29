# Code packet: the architecture paper

Paper: *Exactly three channels generate F₄-equivariant pair transport, and invariant
scores cannot see its rotation: an attention layer on the Albert algebra*
(`../albert-edge-transport.tex`).

Every row of the paper's verification table (Appendix B) names one of the scripts
below, and each script writes its output beside it as `<script>_output.txt`.

## Running

```
python run_all.py
```

from this directory. It runs every script in order, rewrites every
`*_output.txt`, regenerates four of the paper's plates in `../figs/`, and prints one
line per script with its exit status, wall time and PASS/FAIL counts (the last run
is saved as `run_all_summary.txt`). It exits nonzero if any script fails or prints
a FAIL line.

Requirements: Python 3.14, numpy, scipy, sympy, matplotlib. The two figure scripts
also need LuaLaTeX and my Etch & Sketch style kit, which is not public; the environment
variable `ES_KIT` names its `python` folder. Without it these two scripts fail, and
`run_all.py` reports that. Their plates are in `../figs`.
The saved outputs were produced with Python 3.14.6, numpy 2.5.0, scipy 1.18.0 and
sympy 1.14.0. Only `cost_timing_output.txt` changes from run to run (wall-clock
timings); every other output is deterministic and was identical, apart from the
printed run times, to the output of the same script in the r13 packet.

## Scripts

| script | what it checks | kind |
|---|---|---|
| `albert_exact.py` | the Albert algebra over Q from Cayley–Dickson doubling (library) | exact |
| `albert_num.py` | the same algebra in double precision; Jordan functions, polar factor, samplers (library; caches `struct.npy`) | — |
| `battery.py` | Schur constants: tr(L_x L_y) = 3⟨x,y⟩ + 2 tr x tr y, tr([L_p,L_q]D) = 3⟨Dp,q⟩, ββ* = 9I, CC* = (28/3)I | exact |
| `returns.py` | the five value returns and the three bridge constants | exact |
| `compiler.py` | the implementation identities | exact |
| `exact_rows.py` | projectors, representation counts, Peirce compatibility, shared-square lane, unital lift, residual exponent, edge-convention commutator (imports `witnesses.py`, `flag_blocks.py`, `saturation.py` as libraries) | exact |
| `quartic_compact_term.py` | the quartic compact term in the free associative algebra | exact |
| `edge_bidegree.py` | the bidegree-(2,1) and (1,2) coefficients of the polar-completed edge and of the jet edge, through the edge maps | exact |
| `p1checks.py`, `p1checks_gaps.py` | boundary spectrum, shortcut regressions (and further rows of the unified manuscript) | regression |
| `regression_checks.py` | star flatness, basepoint identity (and further rows of the unified manuscript) | regression |
| `polar_rows.py` | polar-factor rows, relative spectrum, the boundary closed form | regression |
| `block_rows.py` | closure, curvature, gauge, interface, block and shortcut rows | exact rows in Fraction; others regression |
| `albert_roleleading.py` | **new**: leading compact role-complete curvature on the Albert carrier (Proposition 4.11) | regression |
| `leftonly_rolecomplete.py` | **new**: the left-only control read two ways — single-fiber triangle curvature (nonzero) and role-complete holonomy (identity) — against the vertex gauge | regression |
| `cost_timing.py` | run times of the cost table (machine-dependent) | measurement |
| `fig_plates.py` | plates FIG. 2, FIG. 3, FIG. 6 (run with arguments `separation gauge boundary`) | plates and quoted quantities |
| `fig_closure.py` | plate FIG. 4 and the three magnitudes of Remark 5.5 | plate and measurement |
| `run_all.py` | runs everything above | — |

## Labels and figure numbers printed by the scripts

The scripts other than the two new ones were written for the unified manuscript
(*Transporter attention on the Albert algebra*, r13), from which this paper and its
two companions were split. They are copied unchanged, so the result labels and
figure numbers they print are r13's. In this paper:

| printed (r13) | this paper |
|---|---|
| FIG. 5 (`fig_plates.py`, separation) | FIG. 2 |
| FIG. 8 (`fig_plates.py`, gauge; also `block_rows.py` prop:leftonly) | FIG. 3 |
| FIG. 7 (`fig_closure.py`) | FIG. 4 |
| FIG. 9 (`fig_plates.py`, boundary) | FIG. 6 |
| prop:closure, prop:order, lem:factor, prop:compat, prop:cone, prop:moment2, thm:gammac, thm:composite, blem:interface, cor:certtransport, prop:relspec, prop:boundaryspec, prop:shortcuts, lem:cicj | same labels in this paper |
| blem:cochain, prop:gaugereduction, thm:starflat, blem:vertexgauge, prop:leftonly | stated from the gauge note: blem:cite-cochain, prop:cite-gaugereduction, thm:cite-starflat, blem:cite-vertexgauge, prop:cite-leftonly |
| cor:nottorsion | rem:fixedspace (the F₄ fixed-space remark) |
| thm:polar, cor:dilationsplit, prop:symmetries, prop:shared-frame, thm:parity, thm:curvature, thm:mixedcartan, prop:basepoint, prop:effects, prop:vis, thm:separation, bcor:rank24, prop:returns, prop:bridge, prop:compiler, thm:moment, sec:projectors, prop:unarycov | stated from the algebra paper: thm:cite-polar, prop:cite-symmetries, thm:cite-parity, thm:cite-mixedjet, prop:cite-basepoint, prop:cite-effects, prop:cite-vis, thm:cite-separation, thm:cite-stratum, prop:cite-returns, prop:cite-bridge, prop:cite-compiler, thm:cite-typeledger, Section 2.3, prop:cite-unarycov |

Rows that `exact_rows.py`, `p1checks.py`, `regression_checks.py` and `polar_rows.py`
print for results that are not used in this paper belong to the companion algebra
paper and are not cited here.

## Paths

The two figure scripts write to `../figs` and import the kit from the folder that
`ES_KIT` names. This is the only change to the scripts for this repository. `run_all.py` is new for this
packet (its script list is this paper's, and it passes the three plate names to
`fig_plates.py`).
