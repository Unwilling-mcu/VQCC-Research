# V224 reproduction

Use a private Linux workspace with Python 3.13, NumPy, a C++20 compiler and the pinned native competition mount. Keep temporary data outside Git. Set OFFICIAL to the directory containing kickmix and verifiers. Start in the project root. The control build can reuse the original verified V218 restored-control directory if its two KMB hashes match. Use an empty work directory otherwise. The trace preserves the original absolute project binding, so keep the source directory alive.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$OFFICIAL/kickmix:$OFFICIAL/verifiers"
W=$(mktemp -d)
R=$W/v224
mkdir "$R"
python -m unittest discover -v
python scripts/v224_control.py "$OFFICIAL" "$W"
python scripts/v224_trace.py "$W/v218/restored-control" "$OFFICIAL" "$R/audit"
python -c 'import kickmix as k, sys; k.Circuit.from_file(sys.argv[1],format="kmb").to_file(sys.argv[2],format="kmx")' "$W/v218/restored-control/full.kmb" "$R/control.kmx"
sha256sum "$R/control.kmx" > "$R/sha"
LC_ALL=C grep -vE '^INFO_TAG "(V224_|STAGE_)' "$R/audit/trace.kmx" | sha256sum > "$R/stripped"
python scripts/v224_audit.py "$R/audit" > "$R/tables.json"
python scripts/v224_dynamic.py "$R/audit"
git clone https://github.com/ZIB-IOL/polytof "$R/polytof"
(
  cd "$R/polytof"
  git checkout --detach 0dcac107d15adc34dc646242d222f21ae7d32699
  mkdir -p bin
  sed -E 's/U64 seed = .*;/U64 seed = 224901;/' src/cpd.cpp > ../seeded.cpp
  g++ -DVEC_WORDS=2 -O3 -std=c++20 -march=native -pthread -I third_party -I src ../seeded.cpp -o bin/seeded
  g++ -DVEC_WORDS=2 -O3 -std=c++20 -march=native -pthread -I third_party -I src src/bco.cpp -o bin/bco
)
python scripts/v224_polytof.py "$R/audit/calls" "$R/polytof/bin" "$R/all"
python scripts/v224_joint.py "$R/audit" "$R/polytof/bin" "$R/joint2"
python scripts/v224_report.py "$R" > "$R/report.json"
diff -u receipts/v224-audit.json "$R/report.json"
diff -u receipts/v224-polytof.json "$R/all/summary.json"
```

The campaign used the existing verified V218 build, independently rechecked the capsule fixtures, and reran the instrumented generator. The probe is diagnostic only. A newly selected replacement requires full end-to-end regeneration and official default and independent verification before packaging. Use fresh search directories because Polytof resumes from existing pools.
