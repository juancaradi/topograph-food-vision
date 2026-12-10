$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$rootPython = Join-Path (Split-Path $PSScriptRoot -Parent) '.venv\Scripts\python.exe'
$studioPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $studioPython)) {
    if (Test-Path $rootPython) { & $rootPython -m venv .venv }
    else { & python -m venv .venv }
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo crear el entorno del editor.' }
}
& $studioPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Instalacion de dependencias incompleta.' }
& $studioPython -c "import tkinter, numpy, scipy, PIL; print('Entorno de Annotation Studio OK')"
if ($LASTEXITCODE -ne 0) { throw 'Compruebe Python y Tcl/Tk.' }
Write-Host 'Ejecute .\launch.ps1 para abrir el editor.' -ForegroundColor Green
