# V225 sources and reproducibility boundary

[Retrieval hashes, dates, notebook sessions, versions and task picks](../receipts/v225-sources.json) distinguish public records from our own measurements. No new competitor implementation was integrated. The generator experiments use the supplied V225 branch, existing V224 compiler, V218 public source capsule and unchanged competition helpers.

## Competition obligations

The [competition rules](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules), sections B(5) and B(7), specify Apache 2.0 for the winning submission and source used to generate it, subject to the stated exceptions. Winners must be able to deliver working generation code, explain dependencies and methodology, provide [documentation](https://www.kaggle.com/WinningModelDocumentationGuidelines), and grant the necessary rights. Respect the external-data, security and sharing terms. No private submissions were accessed.

V222 is a credited compiled benchmark. [V222 lineage](V222.md) and its [NOTICE](../research/public_frontier/v222/NOTICE) cover reproduced bytes and coefficient differences. That does not establish complete generative provenance for every inherited circuit. No prize-eligibility claim follows. The [V218 source lineage](../research/public_frontier/v218/README.md) credits Syed Asad Ali and contributors under Apache 2.0. V225 loads the pinned mathematical reference without editing it. The local block emitter reuses the repository's V218 accumulator. New V225 window scheduling, checkpointing, phase tables and projection screens are research implementations. No public weights or compiled circuits were committed here.

## Competitive evidence

- [Acceleratorer experiment 182](https://github.com/Acceleratorer/quantum-circuit-compilation-clean/blob/5dff168c7059390e3b74d9383f528c23986901a4/experiments/exp-182/README.md) reports 33.63550 with compiled components. The repository had no identified root license. Reference only.
- [Public picks v30](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks/versions/30) lists 973 manifest entries. The Apache 2.0 registry credits varianceofx v1, Kaliden Aiarys v10 and Sargis Khachatryan v23. The reported DQI default cost 307.599B is worse than V222. The inverter and chemistry costs 60,096.2644 and 244,110,464.14 together imply roughly +0.0059 under comparable conditions. No new generator advantage was established. Also reviewed descriptions of James Barlow's Apache 2.0 generator v7, negative-results v53 and BLTC v2 datasets.
- [December 14 discussion](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/767978) and public notebook search results for ozertuu, kozykappa, areebbb and alexchilton provide context. Search metadata and title scores do not establish algorithms, licensing or matched verification. The leaderboard snapshot is independent. No DQI circuit was chosen by observed random failures.

## Technical references

- [Optimized DQI](https://arxiv.org/abs/2510.10967) and [decoded quantum interferometry](https://arxiv.org/abs/2408.08292) motivate separating a compact Euclidean dialogue from the cost of producing explicit scan inputs. Our bridge checks the explicit polynomials.
- [FLINT half-GCD](https://flintlib.org/doc/algorithms/polynomials/half-gcd.html) explains the truncated recursive recurrence. [PML](https://github.com/vneiger/pml/commit/acdf47bde349eb82bae36be8484c7f7dba5bdd68) adds partial linearization and middle-product slices. Its reviewed header specifies GPL-2.0-or-later. We used independent Python implementations, with no FLINT or PML source copied.
- [Polytof](https://github.com/ZIB-IOL/polytof/tree/0dcac107d15adc34dc646242d222f21ae7d32699), MIT, and [its paper](https://arxiv.org/abs/2602.15285) are covered by the [V224 tests](V224.md). This iteration changes the polynomial products and their scheduling.
- [Reversible pebbling](https://arxiv.org/abs/1904.02121) and [temporary AND cleanup](https://arxiv.org/abs/1709.06648) motivate charging retained operands and measurement correction explicitly. [Diagonal synthesis](https://arxiv.org/abs/1306.3991) provides an alternative to a full result register.
- [Tensor hypercontraction](https://arxiv.org/abs/2011.03494) motivates joint representation and cost design. [Dirty-qubit lookup](https://arxiv.org/abs/1812.00954) highlights the memory cost of trading lookup depth for extra registers. Neither paper establishes performance under this verifier.
