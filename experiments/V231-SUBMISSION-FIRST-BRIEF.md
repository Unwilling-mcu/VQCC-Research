# V231 — Submission-first recovery and exact-rewrite sprint

## Mission and order

The objective is a **complete verified portfolio improvement**, not another speculative architecture, synthetic gate-count result, or negative-results report. Use a short bounded path:

1. Recover and independently verify **the strongest legally reusable, source-reproducible public task circuits** already referenced by this repository; inspect new current available public candidate assets as appropriate. Test DQI, invsqrt, chemistry against the protected baseline individually, with the unmodified organizer verifier. Reuse existing pinned input/circuit manifests and do not import unlicensed or source-unreproducible assets as original work.
2. Assemble the strongest compatible complete portfolio. Only promote a strictly better fully verified total. Handle verifier randomness with prespecified independent holdouts, not random-seed selection. Keep each source's attribution, licenses, and exact hash.
3. If the public frontier fails, perform a **bounded exact native rewrite sprint** on the accepted invsqrt, then DQI, then chemistry circuits: parse the actual KMB circuit, identify linear regions, reversible compute/uncompute motifs, repeated exact motifs, scratch-liveness and measurable resource reductions. Do not repeat V223–V230's rejected full algorithm architectures. Check all quantum phases, measurement feedback, scratch restoration, error/tolerance and the actual charged Q^2T or organizer task metric. Limit the sprint to the most promising 3 circuit rewrites per task, with cost and proof gates *before* full verification.
4. Stop if none yields a complete gain. Provide only the measured task frontier, actual verifier receipts, exact reasons for rejection, and one hypothesis with a quantified resource budget. No fake score or submission archive.

## Repo baseline

Repository: Unwilling-mcu/VQCC-Research
Research source: protected V222 commit `a816edd48dc69d320ade559b7124dd59cad1ba54` and most recent V230 rejected checkpoint `88dc47cac2bf3679dfa9af067c3653afa790309a`.
Confirmed Kaggle public: 33.63194. Protected **offline** portfolio score: 33.5806291018148. These have different protocols; do not compare a candidate's local result directly to the *public* score. Compare candidates against V222 on the same unchanged local protocol; only Kaggle reports a new public score.

V222 task costs:
- invsqrt 60127.786384860774
- DQI 306423123329.58777
- chemistry 244111283.61454204

18 accepted archive members and SHA in `receipts/v222-verified.json`. Retain all original 18 member hashes for protected baseline; a changed task will necessarily change that task's member digest, so record new member hashes for the promoted candidate rather than incorrectly insisting all 18 remain unchanged.

Recent user-provided leaderboard snapshot: rank1429, sixth35.26542, first36.64949. Refresh live official board, label date/time, and do not assume leader is fixed. Competition submission deadline: verify live official source.

Past negative work: V223 direct decoder and fused trace too expensive; V224 tensor search 0; V225 half-GCD insufficient workspace; V226 repeated series reciprocals far over budget; V227 chemistry common orbital dictionary broke accuracy; V228 live-span and restricted basis 0; V229 nonlinear-product families 0; V230 cache consumers and spectral dictionary failed structural/physical resource gates. Do not rerun without materially new mechanism.

## Concrete Phase A — Public source audit

Check previous manifests `research/public_frontier`, public Kaggle notebooks and data, author source releases, generator references, exact version, licenses and reproducibility. Current accepted chemistry uses a credited compiled public reference. An accepted compiled public artifact **does not automatically establish prize eligibility**. Record provenance and source recreation status separately. The best visible public score is not proof its task circuit is better.

Produce `receipts/v231-frontier.json` with V222 and recovered candidate task costs, Q, T, repetition factors, verification status, SHA, provenance, license, availability, local GM and rejection reasons. Verify all complete replacements, including exact phase/restoration, not hashes alone.

Phase A budget: no uncontrolled download loops, no unbounded searches. If a candidate cannot be source-reproduced or its license is unclear, classify it as research-only until resolved.

## Concrete Phase B — Exact native rewrite sprint

Test bounded transformations in real circuits: affine/CX condensation, provably commuting block reorder, duplicate controlled operations, exact Toffoli compute/uncompute shortening, reuse of linear parity controls with correct live ranges, qubit allocation improvements that reduce actual organizer cost, and exact phase-safe optimization of fixed motifs. Reject any rewrite that changes measurements or Q structure without a complete instrument equivalence proof. For chemistry, maintain the original physical params and table unless an independently verified alternate passes both <=0.020 error tests.

For each attempt write before/after:
- input SHA, rewrite type and code ref
- exact proof or native phase/restoration checks
- full task Q, charged gates, repetition factor, organizer cost
- local portfolio score on matching protocol
- independent holdout result
- promote/reject.

Use ≤3 strongest hypotheses per task initially, not 30 speculative algorithms.

## Promotion and delivery

Any candidate must pass unchanged original full verifier and independent holdout, physical tolerance, license/source audit, appropriate origin/provenance, native scratch and phase checks. Preserve the entire accepted V222 ZIP unchanged as a rollback reference.

Only after measured complete gain, create a standalone Kaggle notebook in `notebooks/V231_Submission_First.ipynb`; it must produce **exactly** `/kaggle/working/submission.zip` in Kaggle, with a complete member and ZIP SHA receipt. Print `READY_TO_SUBMIT` only after successful local checks. Do not automatically submit to Kaggle.

If no improvement after both bounded phases, stop and report what failed, transparently. No empty submission notebook, fake predicted leaderboard score or assurance of breakthrough. Do not merge research branches without user's permission.

## Immediate execution order

- Read this complete file via GitHub; do not rely on a pasted text attachment's first line.
- Verify exact commit and GitHub repo.
- Protect V222 first.
- Execute Phase A public frontier comparison now, then Phase B if necessary.
- Commit reproducible meaningful files to this research branch with a small human-readable scorecard. Report **real verified files**, not intentions.
