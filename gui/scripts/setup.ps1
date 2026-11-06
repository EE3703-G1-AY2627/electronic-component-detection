# Creates gui\.venv and installs requirements.txt.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# Native programs don't stop the script on failure by themselves, so check each one.
function Invoke-Step([scriptblock]$Step) {
    & $Step
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

# 1. Create the virtual environment (only the first time) and activate it
if (-not (Test-Path .venv)) { Invoke-Step { python -m venv .venv } }
. .venv\Scripts\Activate.ps1

# 2. Install the packages. PyPI's Windows build of PyTorch is CPU-only, so NVIDIA machines fetch the CUDA build first.
Invoke-Step { python -m pip install --upgrade pip }
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Invoke-Step { python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 }
}
Invoke-Step { python -m pip install -r requirements.txt }

# 3. Report the device the GUI will run on
Invoke-Step { python -c "import torch; print('Ready, running on', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" }
