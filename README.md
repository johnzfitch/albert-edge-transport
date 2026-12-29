# Exactly three channels generate F₄-equivariant pair transport, and invariant scores cannot see its rotation

*An attention layer on the Albert algebra*

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25740806.svg)](https://doi.org/10.5281/zenodo.25740806)

**DOI:** [10.5281/zenodo.25740806](https://doi.org/10.5281/zenodo.25740806) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25740807](https://doi.org/10.5281/zenodo.25740807).

The paper is [`albert-edge-transport.pdf`](albert-edge-transport.pdf), 84 pages. This repository also has the LaTeX source and the code.

## Abstract

In ordinary attention a query and a key produce a number, and this number scales the value. The only operators on the value that depend on the pair are attention-gated mixtures of fixed head maps. We build an attention layer in which each edge also carries a typed operator. It takes the value from the sender’s frame into the receiver’s. The values live in the traceless Albert module V = H<sub>3</sub>(𝕆)<sup>∘</sup> ≅ <strong>26</strong>, the 26-dimensional space of Hermitian 3 × 3 matrices of trace zero over the octonions, on which the exceptional group F<sub>4</sub> acts.

The tensor square V ⊗ V ≅ <strong>1</strong> ⊕ <strong>26</strong> ⊕ <strong>52</strong> ⊕ <strong>273</strong> ⊕ <strong>324</strong> is multiplicity-free, so each of its five pieces gives one way for a pair to act on a third vector. Exactly the <strong>1</strong>, <strong>26</strong> and <strong>52</strong> channels lift to the structure algebra, where they generate dilation, Jordan shape and automorphism transport. The channels <strong>273</strong> and <strong>324</strong> are value-only. For positive states the pair product in the structure group factors into a scale, a shape and a compact automorphism 𝒰. The mixed second jets of its endpoint P(q<sup>1/2</sup>)K and of log 𝒰 are, up to explicit constants, the three transport-capable channels. Scalar scores that are invariant under F<sub>4</sub> see only the conjugacy class of 𝒰. Scores that are not F<sub>4</sub>-invariant, ordinary query–key logits among them, are outside that statement. These results are proved in the companion paper and stated here.

Now take a token graph on which every token is routed to itself and one token is routed as a source to every receiver. For invertible edge maps, the role-complete triangles through that token are flat if and only if the layer is ordinary attention with the same weights after independent query and key gauges, that is, changes of coordinates. A context operator inserted on the left alone creates single-fiber triangle curvature, and conjugation by vertex gauges does not.

On these results we build a frame-conditioned block. It has an edge operator whose mixed second jet, compressed to V, realizes every element of the five-channel bank; one polar context gauge per receiver; a gated defect closure, whose certificate survives a later map exactly when that map intertwines the defect interface; and a triangle-curvature branch. With all gates at zero the block is scaled dot-product attention. We give the compiled primitives, the cost, a battery of exact null tests with deliberate failure controls, and a minimal profile that needs one polar factor per receiver and no edge operators. The classification covers only the homogeneous trilinear sector, and we make no performance claim.

## Files

| Path | What it is |
|---|---|
| `albert-edge-transport.pdf` | the paper |
| `albert-edge-transport.tex` | its LaTeX source |
| `code/` | the programs, with their stored outputs |
| `figs/` | the figures |

## Running the programs

`cd code && python run_all.py` runs every check; [`code/README.md`](code/README.md) lists them. The two figure scripts need the style kit (see below), so without it they fail and the other scripts run.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/AlbertEdgeTransport`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/AlbertEdgeTransport) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
