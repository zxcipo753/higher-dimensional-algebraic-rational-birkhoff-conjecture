# The Higher-Dimensional Algebraic and Rational Birkhoff Conjecture in Constant-Curvature Spaces

**Qian Peng, Peiwei Wu** · December 15, 2026 · v1.1.0

[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Citation](CITATION.cff)

Qian Peng is the [corresponding author](mailto:qianpeng@student.unimelb.edu.au).
Author identifiers are [Qian Peng, 0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu, 0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669).

## Main results

1. **Rigidity.** In Euclidean, hyperbolic and spherical space of dimension $d\ge 3$, a connected $C^2$ mirror preserving $d-1$ generically independent, pairwise Poisson-commuting rational functions of oriented geodesics lies on one totally geodesic hyperplane or one irreducible projective quadric. For velocity-rational or polynomial data, one connected domain must contain a full open side locally on a dense union of patches, with the same family agreeing across impacts there. This requirement applies to each smooth face interior of a piecewise smooth table. Compact connected $C^2$ billiard boundaries in Euclidean and hyperbolic space are ellipsoids. Spherical boundaries also allow great spheres and nonconvex quadrics.
2. **Descent and splitting.** On any connected open domain, a continuous free-flow invariant on a dense open set of unit frames, rational on velocity fibers, descends to a rational function of the oriented geodesic. No boundary access or uniform degree bound is needed for descent. Polynomial fibers give a regular function. Reduced unoriented Plücker numerators and denominators are separately invariant on connected nonflat mirrors.
3. **Tangent lines and complex flexes.** On a nonlinear irreducible algebraic hypersurface, one nonconstant integral with constant value on the tangent complex suffices. For smooth patches of curvature rank at least two, two kernel vectors at an asymptotic direction and a weighted reflection calculation give a direct proof.
4. **Sharpness.** Strictly convex examples with smooth real boundary on irreducible projective quartics have $d-2$ independent commuting polynomial integrals. Their linear angular momenta have rank $2d-5$, which is at least $d-1$ for $d\ge4$.

Here rationality concerns functions of geodesics or velocity, independently of any rotation number. The theorem assumes no geometric caustic. When the second fundamental form has rank at least two somewhere, the argument uses no external billiard classification. The planar-dual rank-one case uses [Glutsyuk’s Theorem 1.36](https://doi.org/10.4171/JEMS/1027).

## Reproduce the checks

The checks require Python 3 and SymPy. From the repository root, install SymPy if needed and run the verifier in either mode.

```sh
python3 -m pip install sympy
python3 verify/verify.py
python3 -O verify/verify.py
```

The [verification program](verify/verify.py) uses explicit checks that stay active under optimization. Its 13 suites test selected identities and examples involving reflections, Poisson brackets, flex jets, curvature ranks, rotational symmetry and chord coordinates. Suite 9 reuses a pencil from Suite 6. The manuscript proves the two-fold obstruction, rational reconstruction and passage from local patches to a single quadric.

To rebuild the PDF with Tectonic, run

```sh
tectonic main.tex
```

## License

[Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
