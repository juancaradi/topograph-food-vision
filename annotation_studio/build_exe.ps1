$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Ejecute setup.ps1 primero.' }
& $py -m pip install 'pyinstaller>=6.12,<7'
if ($LASTEXITCODE -ne 0) { throw 'No se pudo instalar PyInstaller.' }
& $py -m PyInstaller --noconfirm --clean --onedir --windowed --paths .. --add-data 'studio/engine_worker.py:studio' --name 'TopoGraph Annotation Studio' .\main.py
if ($LASTEXITCODE -ne 0) { throw 'No se pudo generar el ejecutable.' }
$exe = Join-Path $PSScriptRoot 'dist\TopoGraph Annotation Studio\TopoGraph Annotation Studio.exe'
Write-Host "Ejecutable: $exe" -ForegroundColor Green
