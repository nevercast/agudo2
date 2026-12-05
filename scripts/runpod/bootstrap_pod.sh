#!/usr/bin/env bash
# Idempotent on-pod bootstrap for agudo2 on Runpod PyTorch GPU pods.
# Run over SSH after syncing the repo to /workspace/agudo2:
#   bash /workspace/agudo2/scripts/runpod/bootstrap_pod.sh

set -euo pipefail

REPO_DIR="${AGUDO_REPO_DIR:-/workspace/agudo2}"
CACHE_ROOT="${AGUDO_CACHE_ROOT:-/workspace/.cache}"

export DEBIAN_FRONTEND=noninteractive
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export UV_CACHE_DIR="${CACHE_ROOT}/uv"
export HF_HOME="${CACHE_ROOT}/hf"
export RUSTUP_HOME="${CACHE_ROOT}/rustup"
export CARGO_HOME="${CACHE_ROOT}/cargo"
mkdir -p "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${HF_HOME}" "${RUSTUP_HOME}" "${CARGO_HOME}"
export PATH="${CARGO_HOME}/bin:${PATH}"

echo "==> [1/4] Installing C++20 / Rust build toolchains & utilities (apt + rustup)"
apt-get update -qq
apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  ninja-build \
  git \
  tmux \
  rsync \
  pkg-config \
  curl \
  ca-certificates

if ! command -v rustc >/dev/null 2>&1; then
  echo "Installing Rust toolchain via rustup into ${CARGO_HOME}..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
else
  rustup update stable >/dev/null 2>&1 || true
fi

echo "==> [2/4] Installing Python dependencies into template PyTorch environment"
# Official Runpod PyTorch templates ship torch+CUDA in system Python.
# Install missing project deps into the existing interpreter so we do not
# overwrite or re-download multi-GB PyTorch/CUDA wheels.
python3 -m pip install --break-system-packages --upgrade pip >/dev/null
python3 -m pip install --break-system-packages \
  "numpy>=1.26" \
  "pyyaml>=6.0" \
  "nanobind>=2.2" \
  "pytest>=8.0" \
  "ruff>=0.6"

echo "==> [3/4] Checking GPU, CPU, and build environment"
echo "CPU cores: $(nproc)"
g++ --version | head -n 1
cmake --version | head -n 1
ninja --version | sed 's/^/ninja /'
rustc --version
cargo --version
python3 - <<'PY'
import sys, torch, numpy, yaml, nanobind
print(f"Python:   {sys.version.split()[0]}")
print(f"PyTorch:  {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"GPU:      {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
print(f"NumPy:    {numpy.__version__}")
print(f"nanobind: {nanobind.__version__}")
PY

echo "==> [4/4] Building agudo2 sim_core extensions at ${REPO_DIR}"
if [ -f "${REPO_DIR}/sim_core/v3/Cargo.toml" ] && [ -f "${REPO_DIR}/sim_core/CMakeLists.txt" ]; then
  echo "Building RocketSim v3 (Rust+PyO3) and v2 (C++20+nanobind) backends..."
  python3 "${REPO_DIR}/scripts/build_sim_core.py" --backend all --run-tests
elif [ -f "${REPO_DIR}/sim_core/v3/Cargo.toml" ]; then
  echo "Building RocketSim v3 (Rust+PyO3)..."
  python3 "${REPO_DIR}/scripts/build_sim_core.py" --backend v3 --run-tests
elif [ -f "${REPO_DIR}/sim_core/CMakeLists.txt" ]; then
  echo "Found sim_core/CMakeLists.txt — building v2 Release target + nanobind extension..."
  python3 "${REPO_DIR}/scripts/build_sim_core.py" --backend v2 --run-tests
else
  echo "No sim_core build manifest found yet — skipping native build."
fi

echo "==> Bootstrap complete."
