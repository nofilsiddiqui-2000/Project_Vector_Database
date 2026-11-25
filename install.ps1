# One-command setup on Windows (PowerShell). Run from the repository root:
#     powershell -ExecutionPolicy Bypass -File install.ps1
#
# 1. finds Python 3.11+ (64-bit)
# 2. creates the virtual environment .venv (kept if it already exists)
# 3. installs the exact package versions we used (requirements-lock.txt);
#    if they are not available for your Python, the minimum versions (requirements.txt)
# 4. runs the tests (expected: "122 passed, 2 skipped" without datasets)
# 5. unpacks our saved results (results_snapshot.zip -> results/)
# Afterwards: .venv\Scripts\Activate.ps1   then   python -m plots.make_all

$ErrorActionPreference = "Continue"  # every step checks its exit code itself
Set-Location $PSScriptRoot

function Stop-Install($msg) { Write-Host "`nINSTALL FAILED: $msg" -ForegroundColor Red; exit 1 }
function Write-Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

# 1. Python 3.11+ 64-bit: try the "py" launcher first, then "python"
Write-Step "Looking for Python 3.11 or newer (64-bit)"
$check = "import sys, struct; print(sys.version.split()[0]); sys.exit(0 if sys.version_info >= (3, 11) and struct.calcsize('P') == 8 else 1)"
$python = $null
foreach ($cand in @(@("py", "-3"), @("python"))) {
    if (-not (Get-Command $cand[0] -ErrorAction SilentlyContinue)) { continue }
    $exe = $cand[0]; $pre = @($cand | Select-Object -Skip 1)
    $ver = & $exe @pre -c $check 2>$null
    if ($LASTEXITCODE -eq 0) { $python = $cand; Write-Host "found Python $ver ($($cand -join ' '))"; break }
    if ($ver) { Write-Host "skipping Python $ver ($($cand -join ' ')): need 3.11+ 64-bit" }
}
if (-not $python) { Stop-Install "no 64-bit Python 3.11+ found. Install it from https://www.python.org (tick 'Add python.exe to PATH') and run this script again." }

# 2. virtual environment
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    Write-Step "Using the existing virtual environment .venv"
} else {
    Write-Step "Creating the virtual environment .venv"
    $exe = $python[0]; $pre = @($python | Select-Object -Skip 1)
    & $exe @pre -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Install "could not create .venv" }
}

# 3. packages
Write-Step "Installing packages (a few minutes the first time)"
& $venvPy -m pip install --quiet --upgrade pip
if ($LASTEXITCODE -ne 0) { Stop-Install "could not upgrade pip (are you online?)" }
& $venvPy -m pip install --quiet -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "the exact versions are not available for this Python; installing the minimum versions instead" -ForegroundColor Yellow
    & $venvPy -m pip install --quiet -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Stop-Install "pip could not install requirements.txt (see the error above)" }
}

# 4. tests
Write-Step "Running the tests"
& $venvPy -m pytest -q
if ($LASTEXITCODE -ne 0) { Stop-Install "some tests failed (see above); see Troubleshooting in README.md" }

# 5. saved results
Write-Step "Unpacking our saved results into results/"
& $venvPy scripts/results_snapshot.py unpack
if ($LASTEXITCODE -ne 0) { Stop-Install "could not unpack results_snapshot.zip" }

Write-Host "`nINSTALL OK." -ForegroundColor Green
Write-Host "Next, in this folder:"
Write-Host "    .venv\Scripts\Activate.ps1"
Write-Host "    python -m plots.make_all      # every figure and table -> results\figures, results\tables"
