param(
    [string]$OutputDir = "dist\holistic-live-package",
    [switch]$Zip
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$sourceAppDir = Join-Path $repoRoot "web\holistic-live"
$sourceModel = Join-Path $repoRoot "mediapipe\models\holistic_landmarker.task"
$serverScript = Join-Path $repoRoot "tools\serve_static_site.ps1"

if (-not (Test-Path $sourceAppDir)) {
    throw "Source app directory not found: $sourceAppDir"
}
if (-not (Test-Path $sourceModel)) {
    throw "Model file not found: $sourceModel"
}
if (-not (Test-Path $serverScript)) {
    throw "Server script not found: $serverScript"
}

$outputRoot = Join-Path $repoRoot $OutputDir
$packageRoot = Join-Path $outputRoot "holistic-live"
$modelTargetDir = Join-Path $packageRoot "model"

if (Test-Path $outputRoot) {
    Remove-Item -LiteralPath $outputRoot -Recurse -Force
}

New-Item -ItemType Directory -Path $packageRoot -Force | Out-Null
New-Item -ItemType Directory -Path $modelTargetDir -Force | Out-Null

Copy-Item -Path (Join-Path $sourceAppDir "*") -Destination $packageRoot -Recurse -Force
Copy-Item -LiteralPath $sourceModel -Destination (Join-Path $modelTargetDir "holistic_landmarker.task") -Force
Copy-Item -LiteralPath $serverScript -Destination (Join-Path $packageRoot "start-server.ps1") -Force

$configPath = Join-Path $packageRoot "config.js"
$configText = Get-Content -LiteralPath $configPath -Raw
$configText = $configText.Replace("../../mediapipe/models/holistic_landmarker.task", "./model/holistic_landmarker.task")
Set-Content -LiteralPath $configPath -Value $configText -Encoding UTF8

$launchPath = Join-Path $packageRoot "run-holistic-live.ps1"
$launchScript = @'
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $root "start-server.ps1") -Root $root -Port 8000
'@
Set-Content -LiteralPath $launchPath -Value $launchScript -Encoding UTF8

$readmePath = Join-Path $packageRoot "README.txt"
$readme = @"
Holistic Live Package
=====================

Contents
- index.html and app assets
- model\holistic_landmarker.task
- run-holistic-live.ps1
- start-server.ps1

Run on another Windows machine
1. Extract this folder anywhere.
2. Open PowerShell in the package folder.
3. Run:
   powershell -ExecutionPolicy Bypass -File .\run-holistic-live.ps1
4. Open Firefox and go to:
   http://localhost:8000/

Notes
- Firefox is currently the recommended browser for this package.
- The app still loads the MediaPipe web runtime from jsDelivr, so internet access is required.
- If PowerShell script execution is blocked, use the command above with ExecutionPolicy Bypass.
"@
Set-Content -LiteralPath $readmePath -Value $readme -Encoding UTF8

if ($Zip) {
    $zipPath = Join-Path $outputRoot "holistic-live-package.zip"
    if (Test-Path $zipPath) {
        Remove-Item -LiteralPath $zipPath -Force
    }
    Compress-Archive -Path (Join-Path $packageRoot "*") -DestinationPath $zipPath
    Write-Host "Created zip archive: $zipPath"
}

Write-Host "Package created at: $packageRoot"
