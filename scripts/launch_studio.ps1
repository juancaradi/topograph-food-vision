$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$env:TOPOGRAPH_HOME = $root
& (Join-Path $root 'annotation_studio\launch.ps1') @args
