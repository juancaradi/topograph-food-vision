# Dot-source this script to get the resolved configuration, using Python's single loader.
function Get-TopoGraphConfig {
    param([string]$Root)
    $bootstrap = Join-Path $Root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $bootstrap -PathType Leaf) {
        $raw = & $bootstrap (Join-Path $Root 'topograph_config.py') --json
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $raw = & py -3.13 (Join-Path $Root 'topograph_config.py') --json
    } else {
        $raw = & python (Join-Path $Root 'topograph_config.py') --json
    }
    if ($LASTEXITCODE -ne 0) { throw 'Invalid TopoGraph configuration.' }
    return (($raw -join "`n") | ConvertFrom-Json)
}
