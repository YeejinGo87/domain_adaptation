#!/bin/bash
# ============================================================
# Evaluation script for HSIC-Residual: Cross-dataset Generalization
# Load ImageNet-trained model, test on 10 downstream datasets.
#
# Usage:
#   bash scripts/test_cross.sh <BACKBONE> <DATA_ROOT> [EXTRA_OPTS]
#
# Example:
#   bash scripts/test_cross.sh vit_b16 /data/DG
# ============================================================

BACKBONE=${1:-vit_b16}
DATA_ROOT=${2:-/data/DG}
EXTRA=${@:3}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH}"

$PYTHON -c "import dassl" 2>/dev/null || {
    echo "ERROR: dassl not found. Install first."; exit 1
}

TRAINER_CFG="${ROOT_DIR}/configs/trainers/HSIC_Residual/${BACKBONE}.yaml"

# 10 downstream test datasets
TARGET_DATASETS=(
    "caltech101"
    "oxford_pets"
    "stanford_cars"
    "oxford_flowers"
    "food101"
    "fgvc_aircraft"
    "sun397"
    "dtd"
    "eurosat"
    "ucf101"
)

for SEED in 1 2 3; do
    MODEL_DIR="${ROOT_DIR}/outputs/cross_dataset/${BACKBONE}/imagenet/seed${SEED}"

    if [ ! -d "$MODEL_DIR" ]; then
        echo "Model not found at $MODEL_DIR — run train_cross.sh first"
        continue
    fi

    for DATASET in "${TARGET_DATASETS[@]}"; do
        echo "========================================"
        echo "Eval: $DATASET  |  seed=$SEED"
        echo "========================================"

        OUTPUT_DIR="${ROOT_DIR}/outputs/cross_dataset/${BACKBONE}/${DATASET}/seed${SEED}"
        mkdir -p "$OUTPUT_DIR"

        $PYTHON "${ROOT_DIR}/train.py" \
            --root "$DATA_ROOT" \
            --seed "$SEED" \
            --trainer HSIC_Residual \
            --dataset-config-file "${ROOT_DIR}/configs/datasets/${DATASET}.yaml" \
            --config-file "$TRAINER_CFG" \
            --output-dir "$OUTPUT_DIR" \
            --model-dir "$MODEL_DIR" \
            --eval-only \
            $EXTRA
    done
done
