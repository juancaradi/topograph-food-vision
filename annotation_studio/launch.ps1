$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Ejecute setup.ps1 primero.' }
& $py .\main.py @args
if ($LASTEXITCODE -ne 0) { throw 'Annotation Studio termino con error.' }
