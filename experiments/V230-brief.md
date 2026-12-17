# V230 — Joint cache representation and consumer synthesis

**Starting point**: V229 commit `bb39937c7f1f4da1b50cee405b466e18626c0a0f`.
**Protected**: V222 exact 18-member portfolio, confirmed public 33.63194, local 33.5806291018148. Do not alter or submit without verified full gain.
**Current report**: `experiments/V229.md` and `receipts/v229-global.json`. V229: 29,767 product groups, 397 cache-elimination tests, zero savings, and no new native candidate. These lower bounds are conditional on the original boundary/control space.

## Falsifiable hypothesis

The existing loader DAG chooses nonlinear cache functions `C_i=f_i(A,W)` and then uses them as controls for many downstream products. Holding those consumer dependencies fixed restricts resynthesis. A **co-designed** set of 2–4 caches and every dependent consumer can instead compute different temporary functions and yet preserve the **complete** multivariate value, measurement-outcome distribution, and branch-relative phases at the cut. New cache wires may be reused, rematerialized or measured only when full correction is proven.

This hypothesis is NOT a claimed saving. The goal of the first screen is to determine if the unrestricted local problem admits *any* net AND reduction after output/phase constraints; fixed-cut lower bounds may still apply.

## Experiment protocol

1. Reproduce exact original V222 KMB/KMX hashes and `v229-global.json` from the private official mount. Load the 15 source circuits using existing `v228_exact_loader` symbolic ANF and actual incoming word chain. Preserve original factorization, 1,219 legal transitions, and full 2,048 address space as applicable.
2. For each loader build an SSA DAG of X/CX/CCX/HMR/Z/CZ, tracking source operands, lifetime, last read, measurement index, control dependency and relative-phase polynomials. Model HMR as an instrument with independent outcomes, not as zeroing a classical wire at no cost. Reject unsupported semantics.
3. Identify up to 3 pilot cones with 2–4 *cache-producing* CCXs and 3–12 downstream *consumer* CCXs. These cones must include all consumer rewrites and any necessary outgoing cache value, output words and outcome-sign functions. Start within a single measurement epoch; cross an HMR only after instrument-equivalence can be certified.
4. Build an exact small-cut reference on the allowed input subspace and independent randomized dirty-word tests. Calculate external observable functions and their ANFs. Use CEGAR SAT/SMT, bounded multiplicative-complexity, XOR-AND graph resynthesis, and optionally heuristic rewrite to find net fewer nonlinear products. Introduce new nonlinear cache functions and allow all consumer controls to change. Explicitly incorporate complement/affine transforms and alternative temporary storage. Do not simply widen V229's terminal set.
5. Establish *lower bounds* via dimension/rank/degree or SAT UNSAT for each pilot. If the old CCX count is minimal even with redesigned cache functions and consumers, close that cone with a certificate. Avoid claiming global optimality from these local bounds.
6. For a successful value-network candidate, test every legal chained transition, all dirty inputs required by the source contract, all HMR outcomes and relative phases; construct the corresponding Kickmix circuit, accounting for CNOT preparations, CCXs, temporary AND erasure, feedforward, Q<=128 and runtime. If the full emitter cannot preserve phases, reject regardless of AND savings.
7. Stop this architecture after 3 pilot cones if none yields *net native* charged savings or if proved upper bound across analogous cones is too small. No unbounded search over 29,767 groups.

## Budget and portfolio

Chemistry accepted: 405 qubits, effective normalization 46.86237833613459, 6,422 nonloader charged ops, loader 3,220 charged ops/pass, 12,862 total. Conditional public 34 requires L<=3,013, or >=207 per-pass CCX savings if all else unchanged. This benchmark does not imply achievable gains. Recompute exact organizer costs if Q, normalization, repetition or physical data changes.

Run a second independent architectural feasibility screen if chemistry pilot fails:
- Change the ***factorization and preparation decomposition together***, targeting a smaller number of entire Givens/loader stage families while keeping physical errors <=0.020. Existing vectors are at tolerance, so do not repeat V227's invalid full-direction sharing, V228's forced-subtree sharing or small same-dictionary perturbations. Require a certified error budget and complete Q²T estimate before native implementation.
- Alternatively examine the accepted invsqrt or DQI architectures only with a fundamentally different, quantitatively justified algorithm, not yet another small kernel optimization.

## Delivery

Write `experiments/V230.md`, `receipts/v230-*.json`, testable code in `src/chemistry/` and complete independent tests. Stop with a clear falsification if no improvement. A research success must include (a) a strictly lower complete chemistry cost; (b) unchanged full 78,016-shot default and prespecified holdout verifiers; (c) exact archive/provenance/license audit; and (d) improved portfolio score. Only then create `notebooks/V230_Joint_Cache_Compiler.ipynb`, publish a verified `/kaggle/working/submission.zip`, and print `READY_TO_SUBMIT`. No automatic submission or merge. Preserve V222.
