# Public member reproduction

Use archive (3) SHA-256 9fe082e0d22e3b95b802b0c0ba548c6798ebd869cff503446af2fb82ea11148e and archive (4) SHA-256 32b1b2f12a5c96eddd0b7fde53a1b100a22ff9d8d756336d031c42a50da847a5. Keep all payloads outside source control. Follow incoming/README.md before extracting the reviewed source tree.

From the archive (3) generators directory, set OFFICIAL to the read-only competition directory and RUN to a fresh private work directory. Use absolute paths. CPU must be an eligible CPU number. The native generator interpreter requires CPython 3.13, NumPy, SciPy and Numba for invsqrt. The DQI build requires NumPy. The sandboxed build drivers require bubblewrap. In a managed environment without user namespaces the upstream drivers support --no-sandbox and prepare a clean child environment.

```sh
python3.13 dqi/rebuild.py --official "$OFFICIAL" --python "$PYGEN" --out "$RUN/dqi" --cpu "$CPU"
bash invsqrt/rebuild.sh --official "$OFFICIAL" --python-gen "$PYGEN" --out "$RUN/invsqrt" --cpu "$CPU"
```

For the alternative chemistry gauge, use generators/chem/third_party_michaelrustad/gauge.py with the ThemBones table asm_words.npz, 40 sweeps and OPENBLAS_NUM_THREADS=1. Compare each contiguous array's SHA-256 (bytes followed by dtype and shape strings) against generators/chem/regenerated_npz_arrays.json. For the public carried chemistry member, follow src.chemistry.rebuild. Only the latter uses the carried table. These artifacts must be independently compared to the protected member before any portfolio substitution.
