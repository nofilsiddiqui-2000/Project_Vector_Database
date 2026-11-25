#!/usr/bin/env bash
# One-command setup on macOS / Linux (also works in Git Bash on Windows). Run from the repository root:
#     bash install.sh
#
# 1. finds Python 3.11+ (64-bit)
# 2. creates the virtual environment .venv (kept if it already exists)
# 3. installs the exact package versions we used (requirements-lock.txt);
#    if they are not available for your Python, the minimum versions (requirements.txt)
# 4. runs the tests (expected: "122 passed, 2 skipped" without datasets)
# 5. unpacks our saved results (results_snapshot.zip -> results/)
# Afterwards: source .venv/bin/activate   then   python -m plots.make_all

set -u
cd "$(dirname "$0")"

fail() { printf '\nINSTALL FAILED: %s\n' "$1" >&2; exit 1; }
step() { printf '\n== %s\n' "$1"; }

# 1. Python 3.11+ 64-bit
step "Looking for Python 3.11 or newer (64-bit)"
CHECK='import sys, struct; print(sys.version.split()[0]); sys.exit(0 if sys.version_info >= (3, 11) and struct.calcsize("P") == 8 else 1)'
PY=""
for cand in python3.14 python3.13 python3.12 python3.11 python3 python; do
    command -v "$cand" >/dev/null 2>&1 || continue
    if ver=$("$cand" -c "$CHECK" 2>/dev/null); then PY=$cand; echo "found Python $ver ($cand)"; break; fi
done
[ -n "$PY" ] || fail "no 64-bit Python 3.11+ found. Install it (python.org, or: brew install python / sudo apt install python3 python3-venv) and run this script again."

# 2. virtual environment (bin/ on macOS / Linux, Scripts/ in Git Bash on Windows)
venv_python() { if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; fi; }
if [ -n "$(venv_python)" ]; then
    step "Using the existing virtual environment .venv"
else
    step "Creating the virtual environment .venv"
    "$PY" -m venv .venv || fail "could not create .venv (on Debian/Ubuntu: sudo apt install python3-venv)"
fi
VPY=$(venv_python)
[ -n "$VPY" ] || fail ".venv has no python executable; delete the .venv folder and run again"

# 3. packages
step "Installing packages (a few minutes the first time)"
"$VPY" -m pip install --quiet --upgrade pip || fail "could not upgrade pip (are you online?)"
if ! "$VPY" -m pip install --quiet -r requirements-lock.txt; then
    echo "the exact versions are not available for this Python; installing the minimum versions instead"
    "$VPY" -m pip install --quiet -r requirements.txt || fail "pip could not install requirements.txt (see the error above)"
fi

# 4. tests
step "Running the tests"
"$VPY" -m pytest -q || fail "some tests failed (see above); see Troubleshooting in README.md"

# 5. saved results
step "Unpacking our saved results into results/"
"$VPY" scripts/results_snapshot.py unpack || fail "could not unpack results_snapshot.zip"

printf '\nINSTALL OK.\nNext, in this folder:\n'
if [ -x .venv/bin/python ]; then echo "    source .venv/bin/activate"; else echo "    source .venv/Scripts/activate"; fi
echo "    python -m plots.make_all      # every figure and table -> results/figures, results/tables"
