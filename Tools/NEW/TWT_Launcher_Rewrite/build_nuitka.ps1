$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m nuitka run.py `
  --onefile `
  --enable-plugin=pyqt5 `
  --windows-console-mode=disable `
  --windows-icon-from-ico=app/assets/app.ico `
  --include-data-dir=app/assets=app/assets `
  --output-dir=release `
  --output-filename=TWT_Launcher_Studio.exe `
  --assume-yes-for-downloads `
  --remove-output `
  --company-name="TWT" `
  --product-name="TWT Launcher Studio" `
  --file-version=3.1.9.0 `
  --product-version=3.1.9.0
if ($LASTEXITCODE -ne 0) { throw "Nuitka build failed with exit code $LASTEXITCODE" }

Copy-Item "app/assets/app.ico" "release/TWT_Launcher_Studio.ico" -Force

if (Test-Path "data/launcher.json") {
    New-Item -ItemType Directory -Force release/data | Out-Null
    Copy-Item "data/launcher.json" "release/data/launcher.json" -Force
}

Write-Host "Built: $PSScriptRoot\release\TWT_Launcher_Studio.exe"
