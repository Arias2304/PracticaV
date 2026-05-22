# run.ps1 - creates/uses a Python 3.12 venv, installs dependencies, and runs the app
param(
    [string]$RequirementsFile = "requirements.txt",
    [string]$VenvDir = ".venv312"
)

$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$VenvPath = if ([System.IO.Path]::IsPathRooted($VenvDir)) { $VenvDir } else { Join-Path $ScriptDir $VenvDir }
$pythonExe = Join-Path $VenvPath "Scripts\python.exe"

Push-Location $ScriptDir
try {

if (-not (Test-Path $pythonExe)) {
    Write-Host "Creating Python 3.12 virtual environment in $VenvPath..."
    py -3.12 -m venv $VenvPath
}

if (-not (Test-Path $pythonExe)) {
    Write-Host "Could not create venv with Python 3.12. Install Python 3.12 and retry."
    exit 1
}

Write-Host "Using interpreter: $pythonExe"
& $pythonExe --version

Write-Host "Upgrading pip..."
& $pythonExe -m pip install --upgrade pip

if (-not (Test-Path $RequirementsFile) -and (Test-Path "requirement.txt")) {
    Write-Host "requirements.txt not found, using requirement.txt for compatibility..."
    $RequirementsFile = "requirement.txt"
}

if (Test-Path $RequirementsFile) {
    Write-Host "Installing dependencies from $RequirementsFile..."
    & $pythonExe -m pip install -r $RequirementsFile
} else {
    Write-Host "Could not find requirements.txt or requirement.txt"
    exit 1
}

Write-Host "Checking YOLO dependencies..."
& $pythonExe -c "import torch; from ultralytics import YOLO; print('YOLO OK - torch', torch.__version__)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "YOLO could not be loaded. Run this script again after dependencies finish installing, or check incidentes.log."
    exit 1
}

Write-Host "Starting main.py..."
& $pythonExe main.py

} finally {
    Pop-Location
}
