$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'read_config.ps1')
$config = Get-TopoGraphConfig -Root $root
$python = $config.paths.inference_python
if (-not (Test-Path $python)) { throw 'Ejecute setup.ps1 primero.' }
# Prevent Ultralytics from installing packages during experimental runs.
$env:YOLO_AUTOINSTALL = 'false'
Set-Location (Join-Path $root 'research_lab')
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 40
