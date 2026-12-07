param([switch]$Wheel)

$ErrorActionPreference = "Stop"

Push-Location $PSScriptRoot
try {
    $python = ".\.venv312\Scripts\python.exe"
    if ($Wheel) {
        if (Test-Path $python) {
            & $python -m pip wheel --no-deps --wheel-dir dist .
        } else {
            & py -3.12 -m pip wheel --no-deps --wheel-dir dist .
        }
        exit $LASTEXITCODE
    }
    if (!(Test-Path $python)) {
        throw "Create .venv312 first (see README.md)."
    }
    & $python -m pip install -e . "pyinstaller>=6.12,<7"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $python -m PyInstaller --onedir --noconfirm --noupx --name VehicleAI `
        --specpath build --paths src --collect-data vehicle_ai --collect-data ultralytics `
        --collect-binaries onnxruntime --hidden-import lap --hidden-import dill `
        --hidden-import torchvision --collect-submodules yt_dlp "$PSScriptRoot\app.py"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Copy-Item models, configs -Destination dist\VehicleAI -Recurse -Force
    & $python -c "from shutil import make_archive; make_archive('build/VehicleAI', 'zip', 'dist', 'VehicleAI')"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Move-Item build\VehicleAI.zip dist\VehicleAI.zip -Force
    Write-Host "Created dist\VehicleAI.zip"
} finally {
    Pop-Location
}
