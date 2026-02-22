#!/bin/bash
# ============================================================
# Training script for HSIC-Residual: Cross-dataset Generalization
# Train on ImageNet, evaluate on 10 downstream datasets.
#
# [One-time setup before first run]
#   cd /home/yj-go/nas/YJ-Go/26y_DG/HSIC_Residual
#   git clone https://github.com/KaiyangZhou/Dassl.pytorch.git dassl
#   /home/yj-go/anaconda3/envs/gopro/bin/pip install -e dassl
#
# Usage:
#   bash scripts/train_cross.sh <BACKBONE> <DATA_ROOT> [EXTRA_OPTS]
#
# BACKBONE : vit_b16 | rn50
# DATA_ROOT: root directory containing all datasets
#
# Example:
#   bash scripts/train_cross.sh vit_b16 /data/DG
# ============================================================

BACKBONE=${1:-vit_b16}
DATA_ROOT=${2:-/data/DG}
EXTRA=${@:3}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"
if [ ! -f "$PYTHON" ]; then
    echo "ERROR: Python not found at $PYTHON"; exit 1
fi

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH}"

$PYTHON -c "import dassl" 2>/dev/null || {
    echo "ERROR: dassl not found. Install first (see script header)"; exit 1
}

TRAINER_CFG="${ROOT_DIR}/configs/trainers/HSIC_Residual/${BACKBONE}.yaml"

echo "========================================"
echo "Cross-dataset: Train on ImageNet"
echo "Backbone: $BACKBONE"
echo "========================================"

for SEED in 1 2 3; do
    OUTPUT_DIR="${ROOT_DIR}/outputs/cross_dataset/${BACKBONE}/imagenet/seed${SEED}"
    mkdir -p "$OUTPUT_DIR"

    $PYTHON "${ROOT_DIR}/train.py" \
        --root "$DATA_ROOT" \
        --seed "$SEED" \
        --trainer HSIC_Residual \
        --dataset-config-file "${ROOT_DIR}/configs/datasets/imagenet.yaml" \
        --config-file "$TRAINER_CFG" \
        --output-dir "$OUTPUT_DIR" \
        DATALOADER.TRAIN_X.BATCH_SIZE 4 \
        $EXTRA
done
