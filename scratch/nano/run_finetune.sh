#!/usr/bin/env bash
# Fine-tune OlmoEarth NANO on dragon01.
# Usage:  bash run_finetune.sh            (fit)
#         bash run_finetune.sh predict    (predict on the "predict" group)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DATASET_PATH=/home/tkunlamai/olmoEarth/data/datasets/labels
export MANAGEMENT_DIR=${MANAGEMENT_DIR:-$HOME/olmoearth_finetune/project_data}
export PROJECT_NAME=${PROJECT_NAME:-olmoearth_labels}
export RUN_NAME=${RUN_NAME:-run_nano_01122026}
# TODO: set this to (max label value + 1), excluding nodata 255.
export NUM_CLASSES=${NUM_CLASSES:?set NUM_CLASSES, e.g. NUM_CLASSES=5 bash run_finetune.sh}
# Remove this line to log to W&B online (requires `wandb login`).
export WANDB_MODE=${WANDB_MODE:-offline}
# Pick GPUs, e.g. CUDA_VISIBLE_DEVICES=0,1 bash run_finetune.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

mkdir -p "$MANAGEMENT_DIR"

MODE=${1:-fit}
rslearn model "$MODE" --config "$SCRIPT_DIR/model.yaml"
