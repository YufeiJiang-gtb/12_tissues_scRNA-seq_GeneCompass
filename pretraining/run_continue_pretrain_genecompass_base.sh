#!/usr/bin/env bash
# 从 GeneCompass_Base 继续预训练，数据使用 scdata/output/merged。
#
# 运行前先确认已经激活环境，并且 torchrun 可用。
# 如果你和当前服务器一样有 GLIBCXX 问题，可能还需要：
#   export LD_LIBRARY_PATH=/home/s502025300013/anaconda3/envs/GeneCompass/lib:$LD_LIBRARY_PATH
#
# 用法：
#   bash pretraining/run_continue_pretrain_genecompass_base.sh
#   NPROC_PER_NODE=8 bash pretraining/run_continue_pretrain_genecompass_base.sh
#
# 额外参数会透传给 Python 脚本，例如：
#   bash pretraining/run_continue_pretrain_genecompass_base.sh --learning_rate 2e-5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-12349}"
# 冻结底部 N 层 Transformer；0 表示不冻结。
# 例如：FREEZE_LAYERS=4 bash pretraining/run_continue_pretrain_genecompass_base.sh
FREEZE_LAYERS="${FREEZE_LAYERS:-0}"

cd "$SCRIPT_DIR"

torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --nnodes=1 \
  --node_rank=0 \
  --master_port="${MASTER_PORT}" \
  "${SCRIPT_DIR}/continue_pretrain_genecompass_base.py" \
  --dataset_dir "${REPO_ROOT}/scdata/output/merged" \
  --init_checkpoint "${REPO_ROOT}/pretrained_models/GeneCompass_Base" \
  --token_dict "${REPO_ROOT}/prior_knowledge/human_mouse_tokens.pickle" \
  --output_directory "${REPO_ROOT}/outputs" \
  --run_name "continue_GeneCompass_Base_merged" \
  --num_train_epochs 5 \
  --per_device_train_batch_size 15 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5e-5 \
  --warmup_steps 1000 \
  --save_strategy "epoch" \
  --save_total_limit 5 \
  --freeze_layers 4 \
  --dataloader_num_workers 4 \
  --fp16 \
  --gradient_checkpointing \
  "$@"
