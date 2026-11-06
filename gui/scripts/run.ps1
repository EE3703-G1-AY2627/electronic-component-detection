# Launches the GUI. Usage: powershell -ExecutionPolicy Bypass -File scripts\run.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path .venv)) {
    Write-Error "No virtual environment found. Run scripts\setup.ps1 first."
}
. .venv\Scripts\Activate.ps1
python main.py
exit $LASTEXITCODE
