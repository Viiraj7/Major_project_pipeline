$ErrorActionPreference = "Stop"

function Invoke-CheckedCommand {
    param(
        [string]$Description,
        [scriptblock]$Command
    )

    Write-Host $Description
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $Description"
    }
}

Write-Host "[1/5] Checking Windows Python launcher (py.exe)..."
$pyCmd = Get-Command py -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    throw "py.exe not found. Install Python 3.12 from python.org and retry."
}

Invoke-CheckedCommand "[2/5] Ensuring Python 3.12 is available..." {
    py -3.12 -c "import sys; print(sys.executable)"
}

Write-Host "[3/5] Recreating .venv with official CPython..."
if (Test-Path ".venv") {
    Remove-Item -Recurse -Force ".venv"
}
Invoke-CheckedCommand "Creating virtual environment..." {
    py -3.12 -m venv .venv
}

$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtual environment python not found at $venvPython"
}

Invoke-CheckedCommand "[4/5] Upgrading pip/setuptools/wheel..." {
    & $venvPython -m pip install --upgrade pip setuptools wheel --index-url https://pypi.org/simple --trusted-host pypi.org --trusted-host files.pythonhosted.org
}

Invoke-CheckedCommand "[5/5] Installing pinned dependencies (binary wheels only)..." {
    & $venvPython -m pip install --only-binary=:all: --prefer-binary -r requirements.txt --index-url https://pypi.org/simple --trusted-host pypi.org --trusted-host files.pythonhosted.org
}

Invoke-CheckedCommand "Verifying imports..." {
    & $venvPython -c "import streamlit, numpy, PIL, tensorflow; print('Dependency check passed')"
}

Write-Host "Setup complete."
Write-Host "Run app with: .venv\Scripts\python.exe -m streamlit run app.py"
