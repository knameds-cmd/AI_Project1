#!/bin/bash
# Run all 4 cumulative improvement experiments back-to-back, then build the
# comparison artifacts. Adjust the variables below for your server environment.
set -e

# ===== User-tunable variables =====
# Default layout assumed (run this script from inside Dermnet_improve/):
#   <parent>/
#     ├── dermnet_224/            ← DATA_ROOT
#     ├── outputs_dermnet_224/    ← BASELINE_DIR (parent of baseline_cnn_run)
#     └── Dermnet_improve/        ← you are here, OUTPUT_ROOT lands here
DATA_ROOT="../dermnet_224/dermnet_224"
OUTPUT_ROOT="./outputs_dermnet_improve"
BASELINE_DIR="../outputs_dermnet_224/baseline_cnn_run"   # set to "" if not available

EPOCHS_AB=20      # Run A and Run B
EPOCHS_C=25       # Run C
EPOCHS_D=30       # Run D (final, longer to let cosine LR finish)

BATCH_SIZE=32
LR=1e-3
NUM_WORKERS=4
SEED=42
# ==================================

PY="${PYTHON:-python}"

mkdir -p "$OUTPUT_ROOT"

echo "=============================================="
echo "Run A: EfficientNet-B0 transfer (improved baseline)"
echo "=============================================="
$PY Dermnet_Improve.py \
    --data_root "$DATA_ROOT" --output_root "$OUTPUT_ROOT" \
    --run_name exp1_effnet_baseline \
    --epochs "$EPOCHS_AB" --batch_size "$BATCH_SIZE" --lr "$LR" \
    --num_workers "$NUM_WORKERS" --seed "$SEED"

echo "=============================================="
echo "Run B: + class-weighted loss + WeightedRandomSampler"
echo "=============================================="
$PY Dermnet_Improve.py \
    --data_root "$DATA_ROOT" --output_root "$OUTPUT_ROOT" \
    --run_name exp2_class_balanced \
    --epochs "$EPOCHS_AB" --batch_size "$BATCH_SIZE" --lr "$LR" \
    --num_workers "$NUM_WORKERS" --seed "$SEED" \
    --use_class_weights --use_weighted_sampler

echo "=============================================="
echo "Run C: + RandomResizedCrop + RandAugment + stronger ColorJitter"
echo "=============================================="
$PY Dermnet_Improve.py \
    --data_root "$DATA_ROOT" --output_root "$OUTPUT_ROOT" \
    --run_name exp3_strong_aug \
    --epochs "$EPOCHS_C" --batch_size "$BATCH_SIZE" --lr "$LR" \
    --num_workers "$NUM_WORKERS" --seed "$SEED" \
    --use_class_weights --use_weighted_sampler --strong_aug

echo "=============================================="
echo "Run D: + cosine LR (warmup 3) + label smoothing 0.1"
echo "=============================================="
$PY Dermnet_Improve.py \
    --data_root "$DATA_ROOT" --output_root "$OUTPUT_ROOT" \
    --run_name exp4_cosine_smoothing \
    --epochs "$EPOCHS_D" --batch_size "$BATCH_SIZE" --lr "$LR" \
    --num_workers "$NUM_WORKERS" --seed "$SEED" \
    --use_class_weights --use_weighted_sampler --strong_aug \
    --scheduler cosine --warmup_epochs 3 --label_smoothing 0.1

echo "=============================================="
echo "Comparison: aggregate all runs"
echo "=============================================="
if [ -n "$BASELINE_DIR" ]; then
    $PY compare_models.py --output_root "$OUTPUT_ROOT" --baseline_dir "$BASELINE_DIR"
else
    $PY compare_models.py --output_root "$OUTPUT_ROOT"
fi

echo "All experiments finished. Outputs in $OUTPUT_ROOT"
