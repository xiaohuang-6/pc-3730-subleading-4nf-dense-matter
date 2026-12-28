#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 1. Refuse python3 -O and PYTHONOPTIMIZE=1 on every verification script
for s in src/symbolic_and_okubo.py src/interval_quadrature.py src/eft_uq_and_tov.py src/audit_primary_sources.py src/tamper_suite.py src/build_manifest.py; do
  if python3 -O -B "$s" --verify >/dev/null 2>&1; then
    echo "ERROR: python3 -O was not refused by $s" >&2
    exit 1
  fi
  if PYTHONOPTIMIZE=1 python3 -B "$s" --verify >/dev/null 2>&1; then
    echo "ERROR: PYTHONOPTIMIZE=1 was not refused by $s" >&2
    exit 1
  fi
done
echo "PY_O_REFUSED=True"
echo "PYTHONOPTIMIZE_1_REFUSED=True"

# 2. Check zero bytecode before running
PYC_BEFORE="$(python3 -B -c 'import os; print(sum(1 for r,d,fs in os.walk(".") if ".git" not in r.split(os.sep) for f in fs if f.endswith((".pyc",".pyo"))))')"
echo "PYC_COUNT_BEFORE=${PYC_BEFORE}"
test "$PYC_BEFORE" -eq 0

# 3. Verify manifest SHA-256
python3 -B src/build_manifest.py --verify

# 4. Zero-warning ISO C++17 compilation
g++ -std=c++17 -O3 -fopenmp -Wall -Wextra -Wpedantic -Werror src/four_nf_mc.cpp -o src/four_nf_mc
echo "CPP17_ZERO_WARNING_BUILD=OK"

# 5. Live SymPy + finite-Fock-space Okubo verification
python3 -B src/symbolic_and_okubo.py --verify

# 6. Live 80-digit outward-rounded mpmath.iv verification
python3 -B src/interval_quadrature.py --verify

# 7. Live deterministic ISO C++17 12D MC replay (byte-exact vs frozen data/cpp_mc_results.json!)
TMP_MC="$(mktemp)"
./src/four_nf_mc --out "$TMP_MC" >/dev/null
diff -u data/cpp_mc_results.json "$TMP_MC"
rm -f "$TMP_MC"
echo "CPP17_MC_BYTE_IDENTICAL=True"

# 8. Live EFT truncation UQ, symmetry energy, and TOV/Love-number verification
python3 -B src/eft_uq_and_tov.py --verify

# 9. Primary-source audit (checked_by_calculation vs manual_reading_only)
python3 -B src/audit_primary_sources.py --verify

# 10. 25 real math/code/manifest tamper tests
python3 -B src/tamper_suite.py

# 11. Privacy / leak scan
LEAK_HITS="$(python3 -B -c '
import os, re
pats = [
    re.compile("/pscra" + "tch/sd/x/" + "xhu" + "ang6"),
    re.compile("/glo" + "bal/homes/x/" + "xhu" + "ang6"),
    re.compile(r"\b" + "log" + "in03" + r"\b"),
    re.compile("gh" + "p_[A-Za-z0-9]{20,}"),
    re.compile("github_" + "pat_[A-Za-z0-9_]{20,}"),
    re.compile("sk" + "-[A-Za-z0-9]{20,}"),
    re.compile(r"[A-Za-z0-9._%+-]+@" + "duke" + r"\.edu", re.I),
]
hits = []
for r, ds, fs in os.walk("."):
    if ".git" in r.split(os.sep):
        continue
    for f in fs:
        rel = os.path.join(r, f)
        if rel == "./src/four_nf_mc":
            continue
        try:
            txt = open(rel, "r", encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        for pat in pats:
            if pat.search(txt):
                hits.append(f"{rel}:{pat.pattern}")
if hits:
    import sys
    sys.stderr.write("LEAK_DETAILS=" + ";".join(hits) + "\n")
print(len(hits))
')"
echo "LEAK_HITS=${LEAK_HITS}"
test "$LEAK_HITS" -eq 0

# 12. Remove ephemeral binary & verify zero bytecode
rm -f src/four_nf_mc
PYC_AFTER="$(python3 -B -c 'import os; print(sum(1 for r,d,fs in os.walk(".") if ".git" not in r.split(os.sep) for f in fs if f.endswith((".pyc",".pyo"))))')"
echo "PYC_COUNT_AFTER=${PYC_AFTER}"
test "$PYC_AFTER" -eq 0

echo "ALL_CHECKS_PASSED"
