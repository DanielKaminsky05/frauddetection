# One-time setup for running the Spark pipeline natively on Windows.
#
# Spark needs (1) a JDK 17+ and (2) Hadoop's winutils.exe + hadoop.dll to write
# Parquet on Windows. This script installs the JDK with winget (if missing) and
# drops winutils into ./tools/hadoop, which spark/session.py picks up automatically.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$hadoopBin = Join-Path $repo "tools\hadoop\bin"

if (-not (Get-Command java -ErrorAction SilentlyContinue) -and -not (Test-Path "C:\Program Files\Eclipse Adoptium")) {
    Write-Host "Installing Temurin JDK 17..."
    winget install --id EclipseAdoptium.Temurin.17.JDK -e --silent --accept-package-agreements --accept-source-agreements
}

New-Item -ItemType Directory -Force $hadoopBin | Out-Null
$base = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.6/bin"
foreach ($f in @("winutils.exe", "hadoop.dll")) {
    $dest = Join-Path $hadoopBin $f
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $f..."
        Invoke-WebRequest "$base/$f" -OutFile $dest
    }
}

Write-Host "Creating virtualenv and installing requirements..."
if (-not (Test-Path (Join-Path $repo ".venv"))) { python -m venv (Join-Path $repo ".venv") }
& (Join-Path $repo ".venv\Scripts\python.exe") -m pip install -q -r (Join-Path $repo "requirements.txt")

Write-Host "Done. Run the pipeline from Git Bash with: bash run.sh all"
