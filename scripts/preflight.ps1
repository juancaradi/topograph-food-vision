$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'read_config.ps1')
$config = Get-TopoGraphConfig -Root $root
$python = $config.paths.inference_python
& $python (Join-Path $PSScriptRoot 'preflight.py')
if ($LASTEXITCODE -ne 0) { throw 'Revise modelos y dependencias faltantes.' }
