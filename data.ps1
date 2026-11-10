<#
.SYNOPSIS
Downloads, verifies and prepares all data and pretrained models.

.DESCRIPTION
Stages, run in order by default:
  fetch    Download every file in config/data_sources.json and check its checksums.
           About 7.1 GB of datasets plus about 150 MB of models and libraries.
  unpack   Unpack the pretrained models and the ONNX Runtime release.
  prepare  Extract the datasets, resample speech to 16 kHz, write split manifests and
           pack training audio for fast loading (about 15 GB on disk in data/).

Every stage skips work that is already done, so the script can be rerun after an
interruption.

.EXAMPLE
./data.ps1
./data.ps1 -Stage prepare
#>
param(
    [ValidateSet("all", "fetch", "unpack", "prepare")]
    [string]$Stage = "all",
    [string]$Python = ""
)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
if (-not $Python) { $Python = Join-Path $root ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) { throw "Python not found at $Python. Create the venv first (see README)." }
$env:PYTHONPATH = Join-Path $root "python"

function Invoke-Step([string[]]$Arguments) {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $($Arguments -join ' ')" }
}

if ($Stage -in @("all", "fetch")) { Invoke-Step @("-m", "selab.data.fetch", "valentini", "demand", "models", "deps") }
if ($Stage -in @("all", "unpack")) { Invoke-Step @("-m", "selab.data.unpack") }
if ($Stage -in @("all", "prepare")) { Invoke-Step @("-m", "selab.data.prepare") }
