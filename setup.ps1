param([string]$ExistingPython = '', [switch]$SkipStudio)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Assert-Native { if ($LASTEXITCODE -ne 0) { throw "Comando externo fallo: $LASTEXITCODE" } }
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$constraintArgs = @()
if ($ExistingPython) {
    if (-not (Test-Path -LiteralPath $ExistingPython -PathType Leaf)) { throw 'Python anterior no encontrado.' }
    New-Item -ItemType Directory -Force .local | Out-Null
    $constraints = Join-Path $root '.local\constraints-existing.txt'
    & $ExistingPython -c "import importlib.metadata as m; print('\n'.join(sorted({d.metadata['Name']+'=='+d.version for d in m.distributions() if d.metadata['Name']})))" | Set-Content -Encoding ascii $constraints
    Assert-Native
    $constraintArgs = @('-c', $constraints)
}
if (-not (Test-Path $python)) {
    if ($ExistingPython) { & $ExistingPython -m venv .venv }
    else { & py -3.13 -m venv .venv }
    Assert-Native
}
# Install only required packages; constraints reproduce versions already present in the working environment.
# Fetch only CPU wheels from PyTorch, then resolve dependencies from PyPI.
$wheelDir = Join-Path $root ('.local\torch-wheels-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $wheelDir | Out-Null
try {
    & $python -m pip download --index-url https://download.pytorch.org/whl/cpu --no-deps --only-binary=:all: --dest $wheelDir @constraintArgs torch torchvision
    Assert-Native
    $wheels = @(Get-ChildItem -LiteralPath $wheelDir -Filter '*.whl' | ForEach-Object { $_.FullName })
    if ($wheels.Count -ne 2) { throw 'Expected exactly two PyTorch wheels.' }
    & $python -m pip install --index-url https://pypi.org/simple @constraintArgs @wheels
    Assert-Native
} finally {
    Remove-Item -LiteralPath $wheelDir -Recurse -Force
}
& $python -m pip install -r requirements-inference.txt @constraintArgs
Assert-Native
& $python -m pip check
Assert-Native
& $python -c "import sentencepiece,transformers,torch,torchvision,ultralytics,gudhi,ripser,streamlit,pytest,clip; assert callable(clip.tokenize); print('PyTorch',torch.__version__,'Transformers',transformers.__version__,'Ultralytics',ultralytics.__version__)"
Assert-Native
if (-not $SkipStudio) { & (Join-Path $root 'annotation_studio\setup.ps1') }
Write-Host 'Instalacion terminada. Ejecute scripts\test.ps1 y scripts\preflight.ps1.'
