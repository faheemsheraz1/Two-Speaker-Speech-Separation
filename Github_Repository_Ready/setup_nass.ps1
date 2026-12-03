<#
Set up the released NASS (Noise-Aware Speech Separation) checkpoint in an
isolated Python 3.10 virtual environment.  It does not alter .venv, which is
used by the desktop application and the Conv-TasNet/SepFormer benchmark.

Run from the project folder:
    powershell -ExecutionPolicy Bypass -File .\setup_nass.ps1

The official checkpoint archive is approximately 323 MB.
#>

[CmdletBinding()]
param(
    [switch]$SkipDownloads,
    [string]$PythonLauncher = "py"
)

$ErrorActionPreference = "Stop"
$ProjectDirectory = Split-Path -Parent $PSCommandPath
$ThirdPartyDirectory = Join-Path $ProjectDirectory "third_party"
$SourceDirectory = Join-Path $ThirdPartyDirectory "NASS-main"
$SpeechBrainDirectory = Join-Path $SourceDirectory "speechbrain"
$CheckpointDirectory = Join-Path $SpeechBrainDirectory "recipes\LibriMix\separation\results\sepformer-libri2mix\1234\save"
$EnvironmentDirectory = Join-Path $ProjectDirectory ".nass_venv"
$NassPython = Join-Path $EnvironmentDirectory "Scripts\python.exe"

New-Item -ItemType Directory -Force -Path $ThirdPartyDirectory | Out-Null

if (-not $SkipDownloads -and -not (Test-Path -LiteralPath $SpeechBrainDirectory)) {
    $SourceArchive = Join-Path $ThirdPartyDirectory "NASS-main.zip"
    Write-Host "Downloading the official NASS source..."
    Invoke-WebRequest -Uri "https://github.com/TzuchengChang/NASS/archive/refs/heads/main.zip" -OutFile $SourceArchive
    Expand-Archive -LiteralPath $SourceArchive -DestinationPath $ThirdPartyDirectory -Force
}

if (-not (Test-Path -LiteralPath $SpeechBrainDirectory)) {
    throw "NASS source was not found at $SpeechBrainDirectory. Run without -SkipDownloads or copy the official source there."
}

if (-not $SkipDownloads -and -not (Test-Path -LiteralPath $CheckpointDirectory)) {
    $ResultsArchive = Join-Path $ThirdPartyDirectory "NASS-results.zip"
    Write-Host "Downloading the official released NASS checkpoint (about 323 MB)..."
    Invoke-WebRequest -Uri "https://github.com/TzuchengChang/NASS/releases/download/Pretrained_Model/results.zip" -OutFile $ResultsArchive
    Expand-Archive -LiteralPath $ResultsArchive -DestinationPath (Join-Path $SpeechBrainDirectory "recipes\LibriMix\separation") -Force
}

if (-not (Test-Path -LiteralPath $CheckpointDirectory)) {
    throw "NASS checkpoint was not found at $CheckpointDirectory. The results.zip archive must be extracted under the NASS separation recipe."
}

if (-not (Test-Path -LiteralPath $NassPython)) {
    Write-Host "Creating the isolated Python 3.10 environment..."
    & $PythonLauncher -3.10 -m venv $EnvironmentDirectory
}

Write-Host "Installing NASS runtime dependencies..."
& $NassPython -m pip install --disable-pip-version-check --upgrade pip
& $NassPython -m pip install --disable-pip-version-check --index-url https://pypi.org/simple "typing_extensions==4.4.0"
& $NassPython -m pip install --disable-pip-version-check --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==1.13.1+cpu" "torchaudio==0.13.1+cpu"
& $NassPython -m pip install --disable-pip-version-check --index-url https://pypi.org/simple -r (Join-Path $ProjectDirectory "requirements-nass.txt")

Write-Host "NASS is ready. Validate it with:"
Write-Host ".\.nass_venv\Scripts\python.exe .\nass_inference.py --input <mixture.wav> --output-dir .\nass_output"
