#!/usr/bin/env bash
# Fast Vast.ai pod bootstrap for agudo2 (paired with pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime).
# Installs gcc/libc6-dev (required by Triton JIT in rl/models/micro_attn.py), uv Python 3.12 venv,
# and hydrates canonical assets via scripts/sync_volume_s3.py (Cloudflare R2 or S3 fallback).
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
if ! command -v gcc >/dev/null 2>&1; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev
fi
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

if [ -f /workspace/.env.vast ]; then
    sed -i 's/\r$//' /workspace/.env.vast
    set -a
    # shellcheck disable=SC1091
    source /workspace/.env.vast
    set +a
fi

uv venv --python 3.12 /workspace/.venv --clear
uv pip install --python /workspace/.venv/bin/python torch boto3 pyyaml numpy scipy onnxruntime

/workspace/.venv/bin/python -c "import torch, onnxruntime; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0), 'ort', onnxruntime.__version__); x=torch.randn(128,128,device='cuda',dtype=torch.bfloat16); print('bf16 ok:', round((x@x).sum().item(), 2))"

cd /workspace/agudo2
/workspace/.venv/bin/python -u scripts/sync_volume_s3.py pull "$@"
/workspace/.venv/bin/python -c "import sys; sys.path.insert(0, '/workspace/agudo2'); import sim_core; assert sim_core.BACKEND == 'v3'; print('sim_core v3 READY')"
echo "=== BOOTSTRAP_VAST_COMPLETE ==="
