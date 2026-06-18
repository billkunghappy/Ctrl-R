#!/bin/bash
# Ctrl-R setup: installs verl (this repo), the ctrlg_custom logits-processor
# package, the ctrlg library (from Ctrl-G-VLLM), flash-attn, and the datasets.
# Run from the repo root inside your conda env (see README for env creation).
set -e
export cwd=$(pwd)

# 1. Install vLLM / mcore stack (no megatron / sglang by default)
USE_MEGATRON=0 USE_SGLANG=0 bash scripts/install_vllm_sglang_mcore.sh

# 2. Install verl (this repo)
pip install --no-deps -e .

# 3. Install the custom Ctrl-G logits processors
pip install -e "${cwd}/custom_ctrlg"

# 4. Install the ctrlg library (HMM distillation + vLLM constrained generation).
#    The vLLM-compatible ctrlg lives on the distillation-vllm branch of Ctrl-G-VLLM.
cd "${cwd}"
if [ ! -d "Ctrl-G-VLLM" ]; then
    git clone -b distillation-vllm https://github.com/billkunghappy/Ctrl-G-VLLM.git
fi
pip install -e "${cwd}/Ctrl-G-VLLM"

# 5. Install a flash-attn wheel matching torch 2.8 / cu12 / cp312.
#    Pick the wheel matching your torch/cuda/python from
#    https://github.com/Dao-AILab/flash-attention/releases
cd "${cwd}"
FA_WHL=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
wget -nc "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${FA_WHL}"
pip install "${FA_WHL}"
rm -f "${FA_WHL}" flashinfer_python* 2>/dev/null || true

# 6. Working directories
mkdir -p data rollout_output/verl validation_output/verl

# 7. Datasets (DAPO-Math, boxed)
echo "Downloading datasets to ${cwd}/data ..."
hf download billkunghappy/dapo_aime_boxed_V1 --repo-type=dataset --local-dir ./data/dapo_aime_boxed_V1
hf download billkunghappy/dapo_aime         --repo-type=dataset --local-dir ./data/dapo_aime
hf download billkunghappy/dapo_aime_debug   --repo-type=dataset --local-dir ./data/dapo_aime_debug

echo "Setup complete. Set WANDB_API_KEY and CHECKPOINTS_DIR, then see README for run commands."
