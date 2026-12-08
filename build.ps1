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
    & $python -m PyInstaller --onedir --noconfirm --noupx --name VehicleAI --icon "$PSScriptRoot\plate.ico" `
        --specpath build --distpath build\package --additional-hooks-dir "$PSScriptRoot\packaging\hooks" `
        --paths src --collect-data vehicle_ai --collect-data ultralytics `
        --collect-binaries onnxruntime --hidden-import lap --hidden-import dill `
        --hidden-import torchvision --add-binary "$PSScriptRoot\.venv312\Lib\site-packages\torchvision\*.pyd;torchvision" `
        --collect-submodules yt_dlp "$PSScriptRoot\app.py"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & ".\build\package\VehicleAI\VehicleAI.exe" --check-build
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Copy-Item models, configs -Destination build\package\VehicleAI -Recurse -Force
    & $python -c "from shutil import make_archive; make_archive('build/VehicleAI', 'zip', 'build/package', 'VehicleAI')"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    New-Item -ItemType Directory -Force dist | Out-Null
    Move-Item build\VehicleAI.zip dist\VehicleAI.zip -Force
    Write-Host "Created dist\VehicleAI.zip"
} finally {
    Pop-Location
}
