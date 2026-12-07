#!/usr/bin/env bash
# Production 2-Node x 8 RTX A6000 (16 GPUs, 768 GB VRAM) Launcher for SwitchAudioTok
#
# Usage:
#   On Node 0 (master):
#     NODE_RANK=0 MASTER_ADDR=<node0_ip> MANIFEST=/data/audio.jsonl bash scripts/launch_2node_a6000.sh
#   On Node 1 (worker):
#     NODE_RANK=1 MASTER_ADDR=<node0_ip> MANIFEST=/data/audio.jsonl bash scripts/launch_2node_a6000.sh

set -euo pipefail

NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
CONFIG="${CONFIG:-configs/tokenizer_base.yaml}"
MANIFEST="${MANIFEST:-}"

# RTX A6000 (Ampere PCIe Gen4) NCCL & Performance tuning
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# Uncomment if running over Ethernet without InfiniBand:
# export NCCL_IB_DISABLE=1
# export NCCL_SOCKET_IFNAME=eth0

EXTRA_ARGS=()
if [[ -n "${MANIFEST}" ]]; then
  EXTRA_ARGS+=(--manifest "${MANIFEST}")
else
  echo "[WARN] MANIFEST not set — launching synthetic stress test across 2x8 A6000!"
  EXTRA_ARGS+=(--synthetic)
fi

torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  scripts/train_tokenizer.py \
  --config "${CONFIG}" \
  "${EXTRA_ARGS[@]}"
