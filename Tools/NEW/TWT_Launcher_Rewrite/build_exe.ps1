param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)

& $Python -m pip install --quiet pyinstaller
& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name "TWT_Launcher_Studio" `
    --add-data "app\assets;app\assets" `
    run.py

Write-Host ""
Write-Host "构建完成：dist\TWT_Launcher_Studio.exe" -ForegroundColor Green
