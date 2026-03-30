#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────
# Automated setup and execution script for Mobile Price Prediction
#
# Usage:
#   ./run.sh                # Full setup + notebook + launch app
#   ./run.sh --skip-notebook # Skip notebook, just launch app
#   ./run.sh --setup-only    # Only install dependencies
# ──────────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON_EXE="$VENV_DIR/bin/python"
PIP_EXE="$VENV_DIR/bin/pip"
NOTEBOOK="$SCRIPT_DIR/Group_XX_Mobile_Price_Prediction.ipynb"
APP_FILE="$SCRIPT_DIR/app.py"
MODEL_FILE="$SCRIPT_DIR/best_mobile_price_model.pkl"
SCALER_FILE="$SCRIPT_DIR/feature_scaler.pkl"

SKIP_NOTEBOOK=false
SETUP_ONLY=false

for arg in "$@"; do
    case $arg in
        --skip-notebook) SKIP_NOTEBOOK=true ;;
        --setup-only)    SETUP_ONLY=true ;;
    esac
done

step() { echo -e "\n\033[36m>> $1\033[0m"; }
ok()   { echo -e "   \033[32m$1\033[0m"; }
warn() { echo -e "   \033[33m$1\033[0m"; }

# ── Step 1: Virtual Environment ─────────────────────────────────────
step "Checking virtual environment..."

if [ ! -f "$PYTHON_EXE" ]; then
    echo "   Creating virtual environment at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
    ok "Virtual environment created."
else
    ok "Virtual environment already exists."
fi

# ── Step 2: Install Dependencies ────────────────────────────────────
step "Installing dependencies..."

"$PIP_EXE" install --quiet --upgrade pip
"$PIP_EXE" install --quiet -r "$SCRIPT_DIR/requirements.txt"

ok "All dependencies installed."

if $SETUP_ONLY; then
    step "Setup complete. Exiting (setup-only mode)."
    exit 0
fi

# ── Step 3: Run the Notebook ────────────────────────────────────────
if ! $SKIP_NOTEBOOK; then
    step "Running the Jupyter Notebook (this trains the models)..."

    if [ ! -f "$NOTEBOOK" ]; then
        echo "ERROR: Notebook not found at: $NOTEBOOK" >&2
        exit 1
    fi

    cd "$SCRIPT_DIR"
    "$PYTHON_EXE" -m jupyter nbconvert \
        --to notebook \
        --execute \
        --inplace \
        --ExecutePreprocessor.timeout=300 \
        --ExecutePreprocessor.kernel_name=python3 \
        "$NOTEBOOK"

    ok "Notebook executed successfully."
else
    step "Skipping notebook execution (--skip-notebook flag)."
fi

# ── Step 4: Verify Model Artifacts ──────────────────────────────────
step "Verifying model artifacts..."

missing=""
[ ! -f "$MODEL_FILE" ]  && missing="$missing best_mobile_price_model.pkl"
[ ! -f "$SCALER_FILE" ] && missing="$missing feature_scaler.pkl"

if [ -n "$missing" ]; then
    echo "ERROR: Missing required files:$missing" >&2
    echo "Run the notebook first (without --skip-notebook)." >&2
    exit 1
fi
ok "Model and scaler files found."

# ── Step 5: Launch Streamlit App ────────────────────────────────────
step "Launching Streamlit app..."
warn "App will open at http://localhost:8501"
warn "Press Ctrl+C to stop the server."
echo

cd "$SCRIPT_DIR"
"$PYTHON_EXE" -m streamlit run "$APP_FILE"
