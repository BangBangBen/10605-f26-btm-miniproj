#!/usr/bin/env bash
# One-shot AWS g5.xlarge environment setup for:
#   Deep Learning Base AMI with Single CUDA (Ubuntu 24.04)
#
# Usage:
#   ./scripts/setup_aws_env.sh
#
# Optional environment overrides:
#   VENV_DIR=~/btm_env      Path for the Python virtual environment
#   TORCH_VERSION=2.10.0    PyTorch version pinned by README.md
#   SKIP_DOWNLOAD=1         Skip `python3 code/download_data.py`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_DIR="${VENV_DIR:-$HOME/btm_env}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

banner() {
  printf '\n====================================================================\n'
  printf '  %s\n' "$1"
  printf '====================================================================\n'
}

# ---- 1. Verify NVIDIA driver & GPU -------------------------------------------
banner "1. Checking NVIDIA GPU & Driver"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Confirm you launched a GPU instance (g5.xlarge) with an NVIDIA AMI." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# ---- 2. Ensure python3-venv and tmux are available (Ubuntu 24.04) ------------
banner "2. Checking system prerequisites (python3-venv, tmux)"
NEED_APT=()
if ! python3 -m venv --help >/dev/null 2>&1; then
  NEED_APT+=(python3-venv)
fi
if ! command -v tmux >/dev/null 2>&1; then
  NEED_APT+=(tmux)
fi
if (( ${#NEED_APT[@]} > 0 )); then
  echo "Installing missing apt packages: ${NEED_APT[*]}"
  sudo apt-get update -y
  sudo apt-get install -y "${NEED_APT[@]}"
else
  echo "System prerequisites already installed."
fi

# ---- 3. Create virtual environment & install pinned dependencies -------------
banner "3. Setting up Python venv at ${VENV_DIR}"
if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
else
  echo "Reusing existing venv at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python3 -m pip install --no-cache-dir --upgrade pip
python3 -m pip install --no-cache-dir \
  "torch==${TORCH_VERSION}" \
  numpy \
  huggingface_hub \
  boto3

# ---- 4. Verify PyTorch CUDA support ------------------------------------------
banner "4. Verifying PyTorch CUDA"
python3 -c '
import torch
print(f"torch: {torch.__version__} | cuda_available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA is not available! Check NVIDIA driver and torch version."
props = torch.cuda.get_device_properties(0)
print(f"gpu: {props.name} | vram: {props.total_memory / (1024**3):.1f} GiB")
'

# ---- 5. Download release checkpoints & training pool (~2 GB) -----------------
if [[ "$SKIP_DOWNLOAD" == "1" ]]; then
  banner "5. Skipping data download (SKIP_DOWNLOAD=1)"
else
  banner "5. Downloading models/ and pool/ via code/download_data.py"
  python3 code/download_data.py
fi

# ---- 6. Done -----------------------------------------------------------------
banner "Setup Complete!"
cat <<EOF
Next steps:
  1. Activate the environment in your shell (or inside tmux):
       source "${VENV_DIR}/bin/activate"
  2. Start a tmux session so long runs survive SSH disconnects:
       tmux new -s moe
  3. Run the M0 smoke test & rule-compliance check (~2 min):
       ./scripts/run_moe_experiments.sh m0
EOF
