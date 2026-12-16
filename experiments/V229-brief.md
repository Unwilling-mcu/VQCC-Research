# V229 — Full-boundary quadratic synthesis research gate

Parent (protected research): `b461c0d10975bbfce726f020dd2a14678a628d23`. Keep the accepted V222 portfolio and its 18 exact member hashes unchanged. Public best 33.63194 (provided December 16 snapshot rank 1333); local 33.5806291018148. Chemistry baseline Q=405, lambda_eff=46.86237833613459, fixed charged nonloader=6422, loader=3220 per pass, cost=244111283.61454204. Both official errors are almost exactly 0.02.

## Empirical cause of V228 failure
V228 assessed 1100 fixed product windows; single-product intersections and 9768 paired alternatives did not reduce the 3220 charged CCX. This is a restriction-specific result, not a global lower bound. Changes spanning cache preparation, HMR outcomes, and output transformation are not covered. The V227 shared dictionary was physically invalid (error_2=8.371), and even 127 forced local orbital matches had relaxed error_2 floor=0.0217044. Keep orbital vectors and factorization unchanged during V229.

## Newly implemented, UNTESTED workbench
- `src/chemistry/v229_quadratic_cut.py`: exact affine quadratic-form normal form, alternating polar-rank construction per scalar quadratic output, and rank-weighted multi-output basis selection across 3+ CCX dependencies on an actual V228 window.
- `tests/test_v229_quadratic_cut.py`: synthetic three-product compression, independent outputs, random equivalence, invalid coordinates.
No native measurement or new circuit is claimed. Reject any identified mathematical defect. The scalar alternating polar rank is a valid minimum for computing that single quadratic with affine AND controls, but selecting a multi-output basis and adding scalar ranks only gives a constructive upper bound, not the optimal global multi-output AND count.

## Execution order and falsifiable gates
1. Run `python -m unittest tests.test_v229_quadratic_cut -v`, fix all defects, add exhaustive small GF2 polynomial truth-table tests. Never silently ignore a test failure.
2. Replay exact original V222 KMB/KMX files, verify all pins from `receipts/v228-audit.json` and `receipts/v222-verified.json`, use V228 `windows` and `v228_product_space` without altering input or generator.
3. Start with exact windows in slots 0, 1, 5, 7, 11, and the other ten; rank candidate cuts by at least three coupled products with a common output dependency. Screen at most 14 CCX per cut and rank <=8 first, cap runtime and store failure counts.
4. Report how many real cuts pass the new screen, their per-slot theoretical CCX savings, and whether 207 aggregate reductions (from loader 3220 down to 3013) are even plausible. If zero promising cuts, STOP this particular strategy immediately. Do not run native on synthetic-only gains.
5. For genuine cuts, derive full replacement on the actual input value space, preserve the output values and each HMR outcome sign including overwritten classical bits. Consider extending fixed boundaries only with a new formal commuting argument; never commute across HMR/phase without a proof.
6. Implement each resulting affine basis function using live wires and all newly synthesized products; price all extra CNOT, 128-qubit cap, temporary AND cleanup, and corrections. Do not treat a basis change or product realization as free. Require net native charged cost <3220 and exact reachable/legal behavior before official run.
7. Use unchanged official verifier 78016 shots default + paired holdout, exact source provenance and original physical accuracy. Recompute full chemistry Q, R, lambda, T and aggregate local score. Generate a Kaggle notebook and /kaggle/working/submission.zip only after valid gain.
8. If three-plus quadratic cuts fail, pivot to full-chain (15-loader) sequential multi-output synthesis and measured CNOT-vs-CCX co-optimization or an independently justified representation/gauge. No repeated 3-product sweep without a changed hypothesis.

## Quantitative thresholds (conditional, fixed normalization and Q)
- Loader L <= 3013 for public ~34.00; L <= 2984 for conservative local score34; L <=2396 for historical public sixth; L <=1861 for historical leader.
- The five high slots at 244,239,239,239,238 could be reduced to 199 each for an aggregate 204-CCX saving (L=3016), still slightly short of public 34. Lossless improvements must cover the other ten too.
- These are conditional and cannot establish actual public score before full verification and Kaggle submission.

No automatic submission, merge or speculative score claims.
