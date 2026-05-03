#!/bin/bash

OUTPUT_ROOT="./outputs_dermnet_224"
RUN_DIR="$OUTPUT_ROOT/baseline_cnn_run"

rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"

python Dermnet_Baseline.py --image_size 224 --batch_size 32 --epochs 12 --lr 0.001 --weight_decay 0.0001 --dropout 0.4 --c1 32 --c2 64 --c3 128 --c4 256 --rotation 10 --save_sample_predictions