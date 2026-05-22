param(
    [string]$VenvPython = ".\.venv312\Scripts\python.exe",
    [string]$AppName = "SafeBuildAI"
)

if (-not (Test-Path $VenvPython)) {
    Write-Host "Python del venv no encontrado en $VenvPython"
    Write-Host "Ejecuta primero .\run.ps1 para crear .venv312"
    exit 1
}

if (-not (Test-Path ".\main.py")) {
    Write-Host "No se encontro main.py. Ejecuta este script dentro de la carpeta proyecto1."
    exit 1
}

$sep = [IO.Path]::PathSeparator
$dataArgs = @(
    "--add-data", "runs\detect\train9\weights\best.pt${sep}runs\detect\train9\weights",
    "--add-data", "safety_monitor.db${sep}."
)

$runningApp = Get-Process -Name $AppName -ErrorAction SilentlyContinue
if ($runningApp) {
    Write-Host "Cierra $AppName.exe antes de compilar. El ejecutable anterior esta en uso."
    exit 1
}

$buildStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$BuildName = "$AppName-$buildStamp"
$workPath = Join-Path "build" $BuildName
$distPath = "dist"

Write-Host "Instalando/actualizando herramientas de build..."
& $VenvPython -m pip install --upgrade pip pyinstaller
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Generando ejecutable ($BuildName)..."
$env:SAFEBUILD_APP_NAME = $BuildName
& $VenvPython -m PyInstaller `
  --noconfirm `
  --workpath $workPath `
  --distpath $distPath `
  SafeBuildAI.spec
$env:SAFEBUILD_APP_NAME = $null

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Build completado."
Write-Host "Ejecutable: .\dist\$BuildName\$BuildName.exe"
Write-Host "Comparte la carpeta completa .\dist\$BuildName (no solo el .exe)."
Write-Host "Puedes borrar builds antiguos de dist cuando ningun SafeBuildAI.exe este abierto."
