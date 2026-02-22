#!/bin/bash
# ============================================================
# Evaluation script for CoOp DG
# Loads best model from train output directory and evaluates.
#
# Usage:
#   bash scripts/coop/test_dg.sh <DATASET> <DATA_ROOT> [EXTRA_OPTS]
#
# Example:
#   bash scripts/coop/test_dg.sh pacs /data/DG
# ============================================================

DATASET=${1:-pacs}
DATA_ROOT=${2:-/data/DG}
EXTRA=${@:3}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"
TRAINER="CoOp"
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

TRAINER_CFG="${ROOT_DIR}/configs/trainers/CoOp/${CFG}.yaml"
DATASET_CFG_FILE="${ROOT_DIR}/configs/datasets/${DATASET_CFG}.yaml"

# Associative arrays to accumulate per-domain accuracy sums
declare -A DOMAIN_SUM
declare -A DOMAIN_COUNT
for D in "${ALL_DOMAINS[@]}"; do
    DOMAIN_SUM[$D]=0
    DOMAIN_COUNT[$D]=0
done

for TARGET in "${ALL_DOMAINS[@]}"; do
    SOURCES=()
    for D in "${ALL_DOMAINS[@]}"; do
        if [ "$D" != "$TARGET" ]; then
            SOURCES+=("$D")
        fi
    done

    echo "========================================"
    echo "Trainer : $TRAINER  |  Dataset : $DATASET  |  Target: $TARGET"
    echo "========================================"

    for SEED in 1 2 3; do
        MODEL_DIR="${ROOT_DIR}/outputs/${DATASET}/${BACKBONE}/target_${TARGET}/${TRAINER}/seed${SEED}"
        # Skip if model not found
        if [ ! -d "$MODEL_DIR" ] || [ -z "$(find "$MODEL_DIR" -name 'model.pth.tar-*' 2>/dev/null)" ]; then
            echo "[SKIP] No trained model found for seed${SEED} at $MODEL_DIR"
            continue
        fi

        $PYTHON "${ROOT_DIR}/train.py" \
            --root "$DATA_ROOT" \
            --seed "$SEED" \
            --trainer "$TRAINER" \
            --dataset-config-file "$DATASET_CFG_FILE" \
            --config-file "$TRAINER_CFG" \
            --output-dir "${MODEL_DIR}/eval" \
            --model-dir "$MODEL_DIR" \
            --load-epoch 10 \
            --source-domains "${SOURCES[@]}" \
            --target-domains "$TARGET" \
            --eval-only \
            -- \
            DATALOADER.TRAIN_X.BATCH_SIZE "$BATCH_SIZE" \
            $EXTRA

        # Find the latest log file (dassl appends timestamp to new logs)
        LOG=$(ls -t "${MODEL_DIR}/eval"/log.txt* 2>/dev/null | head -1)
        ACC=$(grep -m1 "^\* accuracy:" "$LOG" 2>/dev/null | grep -oP '[0-9]+\.[0-9]+')
        if [ -n "$ACC" ]; then
            DOMAIN_SUM[$TARGET]=$(echo "${DOMAIN_SUM[$TARGET]} + $ACC" | bc)
            DOMAIN_COUNT[$TARGET]=$((DOMAIN_COUNT[$TARGET] + 1))
        fi
    done
done

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================================"
echo " RESULTS SUMMARY  |  $DATASET  |  $TRAINER  |  $BACKBONE"
echo "============================================================"
printf "%-20s  %8s  %8s  %8s  %8s\n" "Domain" "Seed1" "Seed2" "Seed3" "Mean"
echo "------------------------------------------------------------"

TOTAL_SUM=0
TOTAL_COUNT=0

for TARGET in "${ALL_DOMAINS[@]}"; do
    SEED_ACCS=()
    for SEED in 1 2 3; do
        LOG=$(ls -t "${ROOT_DIR}/outputs/${DATASET}/${BACKBONE}/target_${TARGET}/${TRAINER}/seed${SEED}/eval"/log.txt* 2>/dev/null | head -1)
        ACC=$(grep -m1 "^\* accuracy:" "$LOG" 2>/dev/null | grep -oP '[0-9]+\.[0-9]+')
        SEED_ACCS+=("${ACC:---}")
    done

    if [ "${DOMAIN_COUNT[$TARGET]}" -gt 0 ]; then
        MEAN=$(echo "scale=1; ${DOMAIN_SUM[$TARGET]} / ${DOMAIN_COUNT[$TARGET]}" | bc)
        TOTAL_SUM=$(echo "$TOTAL_SUM + ${DOMAIN_SUM[$TARGET]}" | bc)
        TOTAL_COUNT=$((TOTAL_COUNT + DOMAIN_COUNT[$TARGET]))
    else
        MEAN="--"
    fi

    printf "%-20s  %7s%%  %7s%%  %7s%%  %7s%%\n" \
        "$TARGET" "${SEED_ACCS[0]}" "${SEED_ACCS[1]}" "${SEED_ACCS[2]}" "$MEAN"
done

echo "------------------------------------------------------------"
if [ "$TOTAL_COUNT" -gt 0 ]; then
    OVERALL=$(echo "scale=1; $TOTAL_SUM / $TOTAL_COUNT" | bc)
    printf "%-20s  %8s  %8s  %8s  %7s%%\n" "Overall Average" "" "" "" "$OVERALL"
fi
echo "============================================================"
