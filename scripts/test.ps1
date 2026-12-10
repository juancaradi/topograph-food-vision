$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'read_config.ps1')
$config = Get-TopoGraphConfig -Root $root
$python = $config.paths.inference_python
Push-Location (Join-Path $root 'research_lab')
try { & $python -m pytest -q; if ($LASTEXITCODE -ne 0) { throw 'Fallo Research Lab.' } } finally { Pop-Location }
Push-Location (Join-Path $root 'annotation_studio')
try { & $python -m pytest -q; if ($LASTEXITCODE -ne 0) { throw 'Fallo Annotation Studio.' } } finally { Pop-Location }
