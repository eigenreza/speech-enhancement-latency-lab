<#
.SYNOPSIS
Reruns the whole study from a clean state: build, data preparation, training, tuning,
evaluation, benchmarks, figures and tables.

.DESCRIPTION
Removes earlier build output, prepared data, checkpoints and results first, so no stale
stage is reused. Downloads are kept (they are verified by checksum). Takes about two
hours on a laptop with a small NVIDIA GPU; the benchmark stage needs an otherwise idle
machine.

.EXAMPLE
./reproduce.ps1
#>
param([string]$Python = "")

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root
if (-not $Python) { $Python = Join-Path $root ".venv\Scripts\python.exe" }
$env:PYTHONPATH = Join-Path $root "python"

function Step([string]$Name, [scriptblock]$Body) {
    Write-Host "== $Name"
    & $Body
    if ($LASTEXITCODE -ne 0) { throw "Stage failed: $Name" }
}
function Py([string[]]$Arguments) {
    & $Python -W ignore @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $($Arguments -join ' ')" }
}

foreach ($path in @("build", "data\extracted", "data\prepared", "checkpoints\neural", "results", "models\neural_mask_gru.onnx")) {
    if (Test-Path $path) { Remove-Item -Recurse -Force $path }
}

Step "build and C++ tests" { & (Join-Path $root "build.ps1") }
Step "Python tests (no data needed)" { & $Python -m pytest -q -p no:cacheprovider }
Step "data" { & (Join-Path $root "data.ps1") }
Step "train" { Py @("-m", "selab.neural.train") }
Step "export" { Py @("-m", "selab.neural.export") }
Step "tune classic methods on the development speakers" { Py @("-m", "selab.eval.tune_classic") }
Step "evaluate" { Py @("-m", "selab.eval.run_all") }
Step "benchmark" { Py @("-m", "selab.eval.cost") }
Step "summaries, figures, README tables" { Py @("-m", "selab.eval.summarize") }
Step "all tests with data" { & $Python -m pytest -q -p no:cacheprovider }
