<#
.SYNOPSIS
    Automated setup and execution script for the Mobile Price Prediction project.

.DESCRIPTION
    This script:
    1. Creates a Python virtual environment (if not already present)
    2. Installs all required dependencies
    3. Runs the Jupyter Notebook end-to-end (generates model + scaler .pkl files)
    4. Launches the Streamlit web app

.EXAMPLE
    .\run.ps1              # Full setup + notebook + launch app
    .\run.ps1 -SkipNotebook  # Skip notebook, just launch app (if .pkl files exist)
    .\run.ps1 -SetupOnly     # Only install dependencies, don't run anything
#>

param(
    [switch]$SkipNotebook,
    [switch]$SetupOnly
)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir    = Join-Path $ProjectDir ".venv"
$PythonExe  = Join-Path $VenvDir "Scripts\python.exe"
$PipExe     = Join-Path $VenvDir "Scripts\pip.exe"
$Notebook   = Join-Path $ProjectDir "Group_XX_Mobile_Price_Prediction.ipynb"
$AppFile    = Join-Path $ProjectDir "app.py"
$ModelFile  = Join-Path $ProjectDir "best_mobile_price_model.pkl"
$ScalerFile = Join-Path $ProjectDir "feature_scaler.pkl"

# ── Helper ──────────────────────────────────────────────────────────
function Write-Step($msg) { Write-Host "`n>> $msg" -ForegroundColor Cyan }

# ── Step 1: Virtual Environment ─────────────────────────────────────
Write-Step "Checking virtual environment..."

if (-not (Test-Path $PythonExe)) {
    Write-Host "   Creating virtual environment at $VenvDir"
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create virtual environment. Ensure Python 3.10+ is on your PATH."
    }
    Write-Host "   Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "   Virtual environment already exists." -ForegroundColor Green
}

# ── Step 2: Install Dependencies ────────────────────────────────────
Write-Step "Installing dependencies..."

& $PipExe install --quiet --upgrade pip
& $PipExe install --quiet `
    pandas `
    numpy `
    scikit-learn `
    matplotlib `
    seaborn `
    streamlit `
    joblib `
    nbconvert `
    nbclient `
    ipykernel

if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency installation failed."
}
Write-Host "   All dependencies installed." -ForegroundColor Green

if ($SetupOnly) {
    Write-Step "Setup complete. Exiting (SetupOnly mode)."
    exit 0
}

# ── Step 3: Run the Notebook ────────────────────────────────────────
if (-not $SkipNotebook) {
    Write-Step "Running the Jupyter Notebook (this trains the models)..."

    if (-not (Test-Path $Notebook)) {
        Write-Error "Notebook not found at: $Notebook"
    }

    Push-Location $ProjectDir
    & $PythonExe -m jupyter nbconvert `
        --to notebook `
        --execute `
        --inplace `
        --ExecutePreprocessor.timeout=300 `
        --ExecutePreprocessor.kernel_name=python3 `
        $Notebook
    $nbExitCode = $LASTEXITCODE
    Pop-Location

    if ($nbExitCode -ne 0) {
        Write-Error "Notebook execution failed. Check the notebook for errors."
    }
    Write-Host "   Notebook executed successfully." -ForegroundColor Green
} else {
    Write-Step "Skipping notebook execution (SkipNotebook flag)."
}

# ── Step 4: Verify Model Artifacts ──────────────────────────────────
Write-Step "Verifying model artifacts..."

$missingFiles = @()
if (-not (Test-Path $ModelFile))  { $missingFiles += "best_mobile_price_model.pkl" }
if (-not (Test-Path $ScalerFile)) { $missingFiles += "feature_scaler.pkl" }

if ($missingFiles.Count -gt 0) {
    Write-Error "Missing required files: $($missingFiles -join ', '). Run the notebook first (without -SkipNotebook)."
}
Write-Host "   Model and scaler files found." -ForegroundColor Green

# ── Step 5: Launch Streamlit App ────────────────────────────────────
Write-Step "Launching Streamlit app..."
Write-Host "   App will open at http://localhost:8501" -ForegroundColor Yellow
Write-Host "   Press Ctrl+C to stop the server.`n" -ForegroundColor Yellow

Push-Location $ProjectDir
& $PythonExe -m streamlit run $AppFile
Pop-Location
