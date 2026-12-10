param([string]$OllamaExe = '', [string]$ModelDirectory = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'read_config.ps1')
$config = Get-TopoGraphConfig -Root $root
$uri = [uri]$config.ollama.base_url
if ($uri.Scheme -ne 'http' -or $uri.Host -notin @('localhost','127.0.0.1','[::1]','::1')) { throw 'Configured Ollama is not a local HTTP server. Start it separately.' }
if (-not $OllamaExe) { $OllamaExe = $config.ollama.executable }
if (-not $OllamaExe) { $OllamaExe = (Get-Command ollama -CommandType Application -ErrorAction Stop).Source }
if (-not (Test-Path -LiteralPath $OllamaExe -PathType Leaf)) { throw 'Ollama executable not found.' }
if (-not $ModelDirectory) { $ModelDirectory = $config.ollama.models_directory }
if ($ModelDirectory) {
    if (-not (Test-Path -LiteralPath $ModelDirectory -PathType Container)) { throw 'Ollama models directory not found.' }
    $env:OLLAMA_MODELS = $ModelDirectory
}
$env:OLLAMA_HOST = $uri.Authority
& $OllamaExe serve
if ($LASTEXITCODE -ne 0) { throw 'Ollama exited with an error.' }
