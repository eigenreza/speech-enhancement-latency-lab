<#
.SYNOPSIS
Builds the C++ core, tools, tests and Python module on Windows, then runs the C++ tests.

.DESCRIPTION
Finds Visual Studio (or Build Tools) with vswhere, loads the 64-bit MSVC environment,
and uses CMake with Ninja. CMake and Ninja from PATH are used when present; otherwise the
copies bundled with Visual Studio are used. ONNX Runtime is used when its release folder
exists under deps/ (data.ps1 fetches it).

.EXAMPLE
./build.ps1
./build.ps1 -Clean
./build.ps1 -SkipTests
#>
param(
    [switch]$Clean,
    [switch]$SkipTests,
    [string]$BuildDir = "build",
    [string]$Python = "",
    [string]$OnnxRuntime = ""
)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root

if (-not $Python) { $Python = Join-Path $root ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) { throw "Python not found at $Python. Create the venv first (see README)." }

if (-not $OnnxRuntime) {
    $candidate = Get-ChildItem (Join-Path $root "deps") -Directory -Filter "onnxruntime-win-x64-*" -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($candidate) { $OnnxRuntime = $candidate.FullName }
}

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found. Install Visual Studio Build Tools with the C++ workload." }
    # -all also lists installations that the installer marks as incomplete but that
    # still have a working compiler; the vcvars64.bat check below confirms it.
    $vs = & $vswhere -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
        Where-Object { Test-Path (Join-Path $_ "VC\Auxiliary\Build\vcvars64.bat") } | Select-Object -First 1
    if (-not $vs) { throw "No Visual Studio installation with the C++ tools was found." }
    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    $env:PATH = (Split-Path $vswhere) + ";" + $env:PATH
    cmd /c "`"$vcvars`" >nul 2>nul && set" | ForEach-Object {
        if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
    if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) {
        $env:PATH = (Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin") + ";" +
                    (Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja") + ";" + $env:PATH
    }
}

if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }

$configure = @("-S", ".", "-B", $BuildDir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DPython_EXECUTABLE=$Python")
if ($OnnxRuntime) { $configure += "-DONNXRUNTIME_ROOT=$OnnxRuntime" }
& cmake @configure
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
& cmake --build $BuildDir
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

if (-not $SkipTests) {
    & (Join-Path $BuildDir "selab_tests.exe") --gtest_brief=1
    if ($LASTEXITCODE -ne 0) { throw "C++ tests failed" }
}
