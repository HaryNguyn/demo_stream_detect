param([switch]$Wheel, [switch]$Portable)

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
    if ($Portable) {
        # One file: the folder above embedded in a small launcher that installs it to
        # %LOCALAPPDATA%\VehicleAI on first run (packaging\launcher.cs). csc.exe ships with Windows.
        $csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
        if (!(Test-Path $csc)) { throw "csc.exe (.NET Framework 4) not found." }
        $stage = "build\portable"
        if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
        New-Item -ItemType Directory -Force $stage | Out-Null
        $commit = (git rev-parse --short HEAD 2>$null)
        $version = "$(Get-Date -Format yyyyMMdd-HHmmss)-$commit"
        [IO.File]::WriteAllText("$PSScriptRoot\$stage\version.txt", $version)
        & $python -c "import sys, zipfile, pathlib; root = pathlib.Path(sys.argv[1]); z = zipfile.ZipFile(sys.argv[2], 'w', zipfile.ZIP_DEFLATED, compresslevel=6); [z.write(f, f.relative_to(root).as_posix()) for f in sorted(root.rglob('*')) if f.is_file()]; z.close()" build\package\VehicleAI "$stage\payload.zip"
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        & $csc /nologo /target:winexe /optimize+ /codepage:65001 "/win32icon:$PSScriptRoot\plate.ico" `
            /reference:System.IO.Compression.dll /reference:System.IO.Compression.FileSystem.dll `
            /reference:System.Windows.Forms.dll /reference:System.Drawing.dll `
            "/resource:$stage\payload.zip,payload.zip" "/resource:$stage\version.txt,version.txt" `
            /out:dist\VehicleAI_Setup.exe packaging\launcher.cs
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        Remove-Item $stage -Recurse -Force
        $size = [math]::Round((Get-Item dist\VehicleAI_Setup.exe).Length / 1MB)
        Write-Host "Created dist\VehicleAI_Setup.exe ($size MB, version $version)"
    }
} finally {
    Pop-Location
}
