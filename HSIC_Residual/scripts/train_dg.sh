#!/bin/bash
# ============================================================
# Training script for HSIC-Residual: Multi-source DG protocol
# Leave-one-domain-out, 3 seeds, report mean top-1 accuracy.
#
# [One-time setup before first run]
#   cd /home/yj-go/nas/YJ-Go/26y_DG/HSIC_Residual
#   git clone https://github.com/KaiyangZhou/Dassl.pytorch.git dassl
#   /home/yj-go/anaconda3/envs/gopro/bin/pip install -e dassl
#
# Usage (run from anywhere):
#   bash scripts/train_dg.sh <DATASET> <BACKBONE> <DATA_ROOT> [EXTRA_OPTS]
#
# DATASET  : pacs | office_home | vlcs | digits_dg | domainnet
# BACKBONE : vit_b16 | rn50
# DATA_ROOT: root directory containing all datasets
#
# Example:
#   bash scripts/train_dg.sh pacs vit_b16 /data/DG
# ============================================================

DATASET=${1:-pacs}
BACKBONE=${2:-vit_b16}
DATA_ROOT=${3:-/data/DG}
EXTRA=${@:4}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

# ---- Python interpreter (gopro conda env) ----
PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"
if [ ! -f "$PYTHON" ]; then
    echo "ERROR: Python not found at $PYTHON"
    exit 1
fi

# ---- PYTHONPATH: clip + dassl ----
export PYTHONPATH="${ROOT_DIR}/dassl:${ROOT_DIR}:${PYTHONPATH}"

# ---- Sanity check: dassl ----
$PYTHON -c "import dassl" 2>/dev/null || {
    echo "ERROR: dassl not found. Run:"
    echo "  cd ${ROOT_DIR}"
    echo "  git clone https://github.com/KaiyangZhou/Dassl.pytorch.git dassl"
    echo "  ${PYTHON} -m pip install -e dassl"
    exit 1
}

# ---- Domain configurations ----
if [ "$DATASET" = "pacs" ]; then
    DATASET_CFG="pacs"
    ALL_DOMAINS=("art_painting" "cartoon" "photo" "sketch")
    BATCH_SIZE=8

elif [ "$DATASET" = "office_home" ]; then
    DATASET_CFG="office_home"
    ALL_DOMAINS=("art" "clipart" "product" "real_world")   # dassl OfficeHomeDG lowercase
    BATCH_SIZE=4

elif [ "$DATASET" = "vlcs" ]; then
    DATASET_CFG="vlcs"
    ALL_DOMAINS=("caltech" "labelme" "pascal" "sun")       # dassl VLCS lowercase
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
    echo "Supported: pacs | office_home | vlcs | digits_dg | domainnet"
    exit 1
fi

TRAINER_CFG="${ROOT_DIR}/configs/trainers/HSIC_Residual/${BACKBONE}.yaml"
DATASET_CFG_FILE="${ROOT_DIR}/configs/datasets/${DATASET_CFG}.yaml"

# ---- Leave-one-domain-out loop ----
for TARGET in "${ALL_DOMAINS[@]}"; do
    # Build source domain list (all except target)
    SOURCES=()
    for D in "${ALL_DOMAINS[@]}"; do
        if [ "$D" != "$TARGET" ]; then
            SOURCES+=("$D")
        fi
    done

    echo "========================================"
    echo "Dataset : $DATASET"
    echo "Backbone: $BACKBONE"
    echo "Target  : $TARGET"
    echo "Sources : ${SOURCES[*]}"
    echo "========================================"

    for SEED in 1 2 3; do
        OUTPUT_DIR="${ROOT_DIR}/outputs/${DATASET}/${BACKBONE}/target_${TARGET}/seed${SEED}"
        mkdir -p "$OUTPUT_DIR"

        $PYTHON "${ROOT_DIR}/train.py" \
            --root "$DATA_ROOT" \
            --seed "$SEED" \
            --trainer HSIC_Residual \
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
