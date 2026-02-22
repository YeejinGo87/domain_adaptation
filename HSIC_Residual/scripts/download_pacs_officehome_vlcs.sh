#!/bin/bash
# ============================================================
# Download PACS + OfficeHome + VLCS (quick comparison datasets)
#
# Usage:
#   bash scripts/download_pacs_officehome_vlcs.sh <DATA_ROOT>
#
# Example:
#   bash scripts/download_pacs_officehome_vlcs.sh /data/DG
# ============================================================

set -e
DATA_ROOT=${1:-/data/DG}
mkdir -p "$DATA_ROOT"

PYTHON="/home/yj-go/anaconda3/envs/gopro/bin/python"

# Install gdown if needed
$PYTHON -c "import gdown" 2>/dev/null || \
    $PYTHON -m pip install -q gdown

echo ""
echo "============================================================"
echo " Downloading 3 DG datasets to: $DATA_ROOT"
echo "============================================================"

# ============================================================
# 1. PACS  (~200MB)
#    Structure: $DATA/pacs/images/{art_painting,cartoon,photo,sketch}/{class}/
#    Splits:    $DATA/pacs/splits/
# ============================================================
echo ""
echo "=== [1/3] PACS ==="
if [ ! -d "$DATA_ROOT/pacs" ]; then
    echo "Downloading PACS..."
    $PYTHON -m gdown --id "1m4X4fROCCXMO0lRLrr6Zz9Vb3974NWhE" \
        -O "$DATA_ROOT/_tmp_pacs.zip"
    echo "Extracting PACS..."
    unzip -q "$DATA_ROOT/_tmp_pacs.zip" -d "$DATA_ROOT/"
    rm -f "$DATA_ROOT/_tmp_pacs.zip"
    echo "PACS done."
else
    echo "PACS already exists, skipping."
fi
echo "  -> $(ls $DATA_ROOT/pacs/ 2>/dev/null)"

# ============================================================
# 2. Office-Home  (~500MB)
#    Structure: $DATA/office_home_dg/{Art,Clipart,Product,Real_World}/{class}/
# ============================================================
echo ""
echo "=== [2/3] OfficeHome ==="
if [ ! -d "$DATA_ROOT/office_home_dg" ]; then
    echo "Downloading OfficeHome..."
    # Primary: gdown from original Google Drive
    $PYTHON -m gdown --id "0B81rNlvomiwed0V1YUxQdC1uOTg" \
        -O "$DATA_ROOT/_tmp_officehome.zip" || {
        # Fallback: direct download
        wget -q --show-progress \
            "https://www.dropbox.com/s/qhilmhsr5ttze9t/OfficeHome.zip?dl=1" \
            -O "$DATA_ROOT/_tmp_officehome.zip"
    }
    echo "Extracting OfficeHome..."
    unzip -q "$DATA_ROOT/_tmp_officehome.zip" -d "$DATA_ROOT/"
    rm -f "$DATA_ROOT/_tmp_officehome.zip"
    # Dassl expects folder name: office_home_dg
    for POSSIBLE in "OfficeHomeDataset_10072016" "OfficeHome" "office-home"; do
        [ -d "$DATA_ROOT/$POSSIBLE" ] && \
            mv "$DATA_ROOT/$POSSIBLE" "$DATA_ROOT/office_home_dg" && break
    done
    echo "OfficeHome done."
else
    echo "OfficeHome already exists, skipping."
fi
echo "  -> $(ls $DATA_ROOT/office_home_dg/ 2>/dev/null)"

# ============================================================
# 3. VLCS  (~1GB)
#    Structure: $DATA/VLCS/{CALTECH,LABELME,PASCAL,SUN}/{class}/
# ============================================================
echo ""
echo "=== [3/3] VLCS ==="
if [ ! -d "$DATA_ROOT/VLCS" ]; then
    echo "Downloading VLCS..."
    $PYTHON -m gdown --id "1r0WL5DDqKfSPp9E3tRENwHaXNs1olLZd" \
        -O "$DATA_ROOT/_tmp_vlcs.zip"
    echo "Extracting VLCS..."
    unzip -q "$DATA_ROOT/_tmp_vlcs.zip" -d "$DATA_ROOT/"
    rm -f "$DATA_ROOT/_tmp_vlcs.zip"
    # Ensure top-level folder is named VLCS
    for POSSIBLE in "vlcs" "VLCS_Dataset"; do
        [ -d "$DATA_ROOT/$POSSIBLE" ] && \
            mv "$DATA_ROOT/$POSSIBLE" "$DATA_ROOT/VLCS" && break
    done
    echo "VLCS done."
else
    echo "VLCS already exists, skipping."
fi
echo "  -> $(ls $DATA_ROOT/VLCS/ 2>/dev/null)"

# ============================================================
# Done
# ============================================================
echo ""
echo "============================================================"
echo " All 3 datasets downloaded."
echo " Check structure:"
echo "============================================================"
ls -la "$DATA_ROOT/"

echo ""
echo "Next step - install dassl and run training:"
echo "  cd /home/yj-go/nas/YJ-Go/26y_DG/HSIC_Residual"
echo "  git clone https://github.com/KaiyangZhou/Dassl.pytorch.git dassl"
echo "  /home/yj-go/anaconda3/envs/gopro/bin/pip install -e dassl"
echo ""
echo "  bash scripts/train_dg.sh pacs vit_b16 $DATA_ROOT"
