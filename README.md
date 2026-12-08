# VQCC Research

[V219 Kaggle notebook](notebooks/V219_Breakthrough_Compiler.ipynb) · [Experiments](experiments/V219.md) · [Selected portfolio and holdout receipts](receipts/v219-verified-portfolio.json). Attach the official data and the accepted portfolio. The notebook includes the compilers, a credited public inverter comparison and all notices.

[Download the standalone V218 decoder notebook](notebooks/V218_Full_Decoder_Integration.ipynb). For an offline run, attach [V218_decoder_fixtures.bin](research/public_frontier/v218/V218_decoder_fixtures.bin) as a Kaggle dataset file. With Internet enabled the notebook fetches that file automatically. Attach the official competition data and the accepted 33.61999 portfolio to a CPU Kaggle notebook and select **Run All**. The compiled challenger passed full local DQI verification but exceeded the public parent cost. See [the experiment report](experiments/V218.md) and [verifier receipts](receipts/v218-full-decoder.json).

## V217 and portable tools

V217 continues the 33.61999 portfolio with a sparse fifth-power compiler for GF(4096). The portable experiment compiles both implementations, runs an independent all-input gate simulation and prints a JSON receipt. Linux Python 3.13 is the tested target.

```sh
python3.13 -m unittest discover -v
python3.13 -m src.dqi.experiment
python3.13 scripts/notebook.py
python3.13 -m src.verification.intake /path/to/incoming
python3.13 scripts/verify_baseline.py /path/to/accepted.zip
python3.13 -m src.dqi.native_series '/path/to/archive (4).zip'
```

Install NumPy for the chemistry tests (python3.13 -m pip install numpy). The portable arithmetic experiment and intake tools use the standard library. The last requires NumPy, the hash-pinned Rithvik release and the Linux x86-64 CPython 3.13 ABI. The V217 notebook runs standalone and optionally runs the same native experiment with VQCC_RITHVIK_ZIP set. Launch from a clean kernel. Local code and source modules are run from the repository root.

See RESEARCH_STATE.md for evidence, incoming/README.md for source intake, ATTRIBUTION.md for rights, and submissions/README.md for the verification gate. Receipts are machine-readable and small enough for source control.

[Competition and organizer announcements](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/)

For an immutable run record, use python scripts/track.py. For a full native Kaggle comparison, attach the official competition data and your accepted portfolio output or dataset and select Run All. The notebook discovers the protected members by SHA-256 and bundles the reproduced public invsqrt text circuit and its notices. The public invsqrt comparison and the V217 DQI component experiment are independent. The native comparison requires the full original competition data and the accepted ZIP.
