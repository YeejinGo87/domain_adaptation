#!/bin/bash
# ============================================================
# Training script for PromptSRC: Multi-source DG protocol
# Leave-one-domain-out, 3 seeds, report mean top-1 accuracy.
#
# Usage:
#   bash scripts/promptsrc/train_dg.sh <DATASET> <DATA_ROOT> [EXTRA_OPTS]
#
# Example:
#   bash scripts/promptsrc/train_dg.sh pacs /data/DG
# ============================================================

DATASET=${1:-pacs}
DATA_ROOT=${2:-/data/DG}
EXTRA=${@:3}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"
TRAINER="PromptSRC"
CFG="vit_b16_dg"
BACKBONE="vit_b16"

# ---- Domain configurations ----
if [ "$DATASET" = "pacs" ]; then
    DATASET_CFG="pacs"
    ALL_DOMAINS=("art_painting" "cartoon" "photo" "sketch")
    BATCH_SIZE=8
elif [ "$DATASET" = "office_home" ]; then
    DATASET_CFG="office_home"
    ALL_DOMAINS=("art" "clipart" "product" "real_world")
    BATCH_SIZE=4
elif [ "$DATASET" = "vlcs" ]; then
    DATASET_CFG="vlcs"
    ALL_DOMAINS=("caltech" "labelme" "pascal" "sun")
    BATCH_SIZE=8
elif [ "$DATASET" = "digits_dg" ]; then
    DATASET_CFG="digits_dg"
    ALL_DOMAINS=("mnist" "mnist_m" "svhn" "syn")
    BATCH_SIZE=8
elif [ "$DATASET" = "domainnet" ]; then
    DATASET_CFG="domainnet"
    ALL_DOMAINS=("clipart" "infograph" "painting" "quickdraw" "real" "sketch")
    BATCH_SIZE=4
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

TRAINER_CFG="${ROOT_DIR}/configs/trainers/PromptSRC/${CFG}.yaml"
DATASET_CFG_FILE="${ROOT_DIR}/configs/datasets/${DATASET_CFG}.yaml"

# ---- Leave-one-domain-out loop ----
for TARGET in "${ALL_DOMAINS[@]}"; do
    SOURCES=()
    for D in "${ALL_DOMAINS[@]}"; do
        if [ "$D" != "$TARGET" ]; then
            SOURCES+=("$D")
        fi
    done

    echo "========================================"
    echo "Trainer : $TRAINER"
    echo "Dataset : $DATASET  |  Target: $TARGET"
    echo "Sources : ${SOURCES[*]}"
    echo "========================================"

    for SEED in 1 2 3; do
        OUTPUT_DIR="${ROOT_DIR}/outputs/${DATASET}/${BACKBONE}/target_${TARGET}/${TRAINER}/seed${SEED}"
        mkdir -p "$OUTPUT_DIR"

        $PYTHON "${ROOT_DIR}/train.py" \
            --root "$DATA_ROOT" \
            --seed "$SEED" \
            --trainer "$TRAINER" \
            --dataset-config-file "$DATASET_CFG_FILE" \
            --config-file "$TRAINER_CFG" \
            --output-dir "$OUTPUT_DIR" \
            --source-domains "${SOURCES[@]}" \
            --target-domains "$TARGET" \
            -- \
            DATALOADER.TRAIN_X.BATCH_SIZE "$BATCH_SIZE" \
            $EXTRA
    done
done
