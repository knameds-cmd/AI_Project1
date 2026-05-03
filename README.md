# DermNet 23-Class Skin Disease Classification

PyTorch project that classifies dermatology images into 23 disease categories on the DermNet dataset. Two model families are implemented and compared:

1. A **custom CNN baseline** (4 conv blocks + FC head) trained from scratch.
2. An **EfficientNet-B0 transfer-learning** pipeline improved across **4 cumulative experiments**.

---

## 1. Project Goal

Build, train, and compare image classification models for 23 skin diseases, then quantify how each engineering improvement affects accuracy.

| Run | Model | Key changes (cumulative) | Test accuracy |
|---|---|---|---|
| `baseline_custom_cnn` | 4-block CNN (from scratch) | basic augmentation, Adam | reference |
| `exp1_effnet_baseline` | EfficientNet-B0 (ImageNet) | transfer learning | 0.5722 |
| `exp2_class_balanced` | EfficientNet-B0 | + class-weighted loss + WeightedRandomSampler | (see results) |
| `exp3_strong_aug` | EfficientNet-B0 | + RandomResizedCrop + RandAugment + stronger ColorJitter | (see results) |
| `exp4_cosine_smoothing` | EfficientNet-B0 | + cosine LR (warmup 3) + label smoothing 0.1 | **0.6232** |

The best run (`exp4_cosine_smoothing`) reaches **62.32% test accuracy** on the held-out test split.

---

## 2. Dataset Information

The `dermnet_224/` folder contains the DermNet dataset, exported and resized to **224 × 224** with a stratified `train` / `val` / `test` split.

- **Source:** DermNet image archive (medical dermatology atlas).
- **Classes:** 23 skin disease categories.
- **Splits:**
  - train: **13,223** images
  - val:  **2,334** images
  - test:  **4,002** images
- **Layout** (consumed by `torchvision.datasets.ImageFolder`):
  ```
  dermnet_224/
  ├── train/<class_name>/*.jpg
  ├── val/<class_name>/*.jpg
  ├── test/<class_name>/*.jpg
  ├── class_count_summary.json     ← per-split, per-class counts
  ├── export_config_summary.json   ← export metadata (target size, totals)
  ├── train_export_log.csv
  ├── val_export_log.csv
  ├── test_export_log.csv
  └── full_export_log.csv
  ```
- **Class list (alphabetical, used as label index 0..22):**
  ```
  Acne and Rosacea Photos
  Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions
  Atopic Dermatitis Photos
  Bullous Disease Photos
  Cellulitis Impetigo and other Bacterial Infections
  Eczema Photos
  Exanthems and Drug Eruptions
  Hair Loss Photos Alopecia and other Hair Diseases
  Herpes HPV and other STDs Photos
  Light Diseases and Disorders of Pigmentation
  Lupus and other Connective Tissue diseases
  Melanoma Skin Cancer Nevi and Moles
  Nail Fungus and other Nail Disease
  Poison Ivy Photos and other Contact Dermatitis
  Psoriasis pictures Lichen Planus and related diseases
  Scabies Lyme Disease and other Infestations and Bites
  Seborrheic Keratoses and other Benign Tumors
  Systemic Disease
  Tinea Ringworm Candidiasis and other Fungal Infections
  Urticaria Hives
  Vascular Tumors
  Vasculitis Photos
  Warts Molluscum and other Viral Infections
  ```

**Note:** the dataset is medical imagery intended for research/education only and is not for clinical use.

---

## 3. Environment and Dependencies

- **Python:** 3.10 or newer
- **GPU:** CUDA-capable GPU strongly recommended (training was performed on CUDA). CPU works for the inference demo and for `--smoke_test` of training.

Install required packages:

```bash
pip install torch torchvision \
            scikit-learn pandas numpy matplotlib pillow
```

Use the official PyTorch install command if you need a specific CUDA build: <https://pytorch.org/get-started/locally/>.

---

## 4. Training Instructions

### 4.1 Baseline (custom CNN)

Run from the repository root:

```bash
bash Dermnet_Baseline.sh
```

Or with explicit arguments:

```bash
python Dermnet_Baseline.py \
  --data_root ./dermnet_224 \
  --output_root ./outputs_dermnet_224 \
  --image_size 224 --batch_size 32 --epochs 12 \
  --lr 1e-3 --weight_decay 1e-4 --dropout 0.4 \
  --c1 32 --c2 64 --c3 128 --c4 256 \
  --rotation 10 --save_sample_predictions
```

Outputs: `outputs_dermnet_224/baseline_cnn_run/` containing `best_model.pt`, `training_history.csv`, learning-curve PNGs, `confusion_matrix_test.png`, `classification_report_test.csv`, and `dataset_summary.json`.

### 4.2 Improved model — all 4 experiments back-to-back

```bash
cd Dermnet_improve
bash Dermnet_Improve.sh
```

This runs `exp1_effnet_baseline` → `exp2_class_balanced` → `exp3_strong_aug` → `exp4_cosine_smoothing` in order, then runs the comparison script. Each experiment writes its artifacts to `outputs_dermnet_improve/<run_name>/`.

### 4.3 Run a single improved experiment

```bash
cd Dermnet_improve
python Dermnet_Improve.py \
  --data_root ../dermnet_224 \
  --output_root ./outputs_dermnet_improve \
  --run_name exp4_cosine_smoothing \
  --epochs 30 --batch_size 32 --lr 1e-3 \
  --num_workers 4 --seed 42 \
  --use_class_weights --use_weighted_sampler --strong_aug \
  --scheduler cosine --warmup_epochs 3 --label_smoothing 0.1
```

### 4.4 Key training flags (`Dermnet_Improve.py`)

| Flag | Default | Purpose |
|---|---|---|
| `--data_root` | `./dermnet_224` | Path to dataset root with `train/`, `val/`, `test/` |
| `--output_root` | `./outputs_dermnet_improve` | Where each run's folder is created |
| `--run_name` | `exp1_effnet_baseline` | Subfolder name for this run |
| `--epochs` | `20` | Max training epochs (early stopping may end earlier) |
| `--batch_size` | `32` | Mini-batch size |
| `--lr` | `1e-3` | Adam learning rate |
| `--early_stopping_patience` | `6` | Stop after N epochs without val-acc improvement |
| `--use_class_weights` | off | Class-weighted CrossEntropyLoss |
| `--use_weighted_sampler` | off | WeightedRandomSampler over training set |
| `--strong_aug` | off | RandomResizedCrop + RandAugment + stronger ColorJitter |
| `--scheduler` | `none` | `cosine` for cosine annealing with warmup |
| `--warmup_epochs` | `0` | Linear warmup epochs before cosine schedule |
| `--label_smoothing` | `0.0` | Cross-entropy label smoothing factor |
| `--smoke_test` | off | Limit train/val/test to a few batches per epoch (for local sanity check) |
| `--seed` | `42` | RNG seed (Python / NumPy / PyTorch) |

### 4.5 Local sanity check without GPU

```bash
cd Dermnet_improve
python Dermnet_Improve.py --data_root ../dermnet_224 \
  --run_name smoke --epochs 1 --smoke_test --smoke_max_batches 5
```

---

## 5. Evaluation Instructions

### 5.1 Per-run evaluation (automatic at end of training)

Both training scripts evaluate the best checkpoint on the test split as their final step and write the following artifacts into the run folder:

- `classification_report_test.csv` — precision / recall / F1 / support per class
- `confusion_matrix_test.png` — 23×23 test confusion matrix
- `per_class_metrics.csv` (improved runs) — per-class metric summary
- `correct_cases.png`, `failure_cases.png` (improved runs) — qualitative samples
- `sample_predictions.png` — random batch of predictions
- `learning_curve_loss.png`, `learning_curve_accuracy.png` — train/val curves
- `training_history.csv` — per-epoch loss/acc/time
- `run_summary.json` — best epoch, best val acc, final test acc, config, total training time

### 5.2 Cross-run comparison

After at least one improved run finishes, aggregate everything into the `comparison/` folder:

```bash
cd Dermnet_improve
python compare_models.py \
  --output_root ./outputs_dermnet_improve \
  --baseline_dir ../outputs_dermnet_224/baseline_cnn_run
```

`--baseline_dir` is optional — omit it if the baseline has not been trained.

Outputs in `outputs_dermnet_improve/comparison/`:

- `results_table.csv` — one row per run with model, best epoch, best val acc, final test acc, params, training time, and the flags used
- `val_acc_curves.png`, `train_acc_curves.png` — accuracy overlays across all runs
- `val_loss_curves.png`, `train_loss_curves.png` — loss overlays
- `per_class_f1_heatmap.png` — runs × classes heatmap of per-class F1

The script is robust to partial output (e.g., only `exp1` finished, or no baseline directory).

---

## 6. Inference Demo

`Dermnet_improve/inference_demo.py` loads a trained EfficientNet-B0 checkpoint (and optionally the baseline CNN checkpoint) and predicts the top-k disease classes for a single image. The script is self-contained — it embeds the `BaselineCNN` definition so it does not import the training script.

### 6.1 Prerequisites

Trained checkpoints are **not** committed to this repository (`.pt` files are gitignored). You must train first:

1. **Required** — improved model:
   ```bash
   cd Dermnet_improve && bash Dermnet_Improve.sh
   ```
   This produces `outputs_dermnet_improve/<run_name>/best_model.pt` and `dataset_summary.json` for every experiment.
2. **Optional** — baseline model (only if you also want the side-by-side comparison):
   ```bash
   bash Dermnet_Baseline.sh
   ```
   Produces `outputs_dermnet_224/baseline_cnn_run/best_model.pt`.

### 6.2 CLI arguments (`Dermnet_improve/inference_demo.py`)

| Flag | Required | Default | Purpose |
|---|---|---|---|
| `--image` | yes | — | Path to the image file to classify |
| `--improved_ckpt` | yes | — | Path to the improved EfficientNet-B0 `.pt` checkpoint |
| `--baseline_ckpt` | no | `""` | Path to the baseline CustomCNN `.pt` checkpoint (enables side-by-side) |
| `--class_names_json` | no | auto | Path to `dataset_summary.json`. If omitted, the script looks next to `--improved_ckpt` |
| `--topk` | no | `3` | Number of top predictions to print |
| `--image_size` | no | `224` | Input resize size (must match training) |
| `--save_visualization` | no | `""` | If set, writes a 1×3 PNG (input image + improved bar chart + baseline bar chart) at this path |

### 6.3 Run — improved model only

```bash
cd Dermnet_improve
python inference_demo.py \
  --image /absolute/or/relative/path/to/your_skin_image.jpg \
  --improved_ckpt outputs_dermnet_improve/exp4_cosine_smoothing/best_model.pt \
  --topk 3
```

### 6.4 Run — improved + baseline comparison + save visualization

```bash
cd Dermnet_improve
python inference_demo.py \
  --image /absolute/or/relative/path/to/your_skin_image.jpg \
  --improved_ckpt outputs_dermnet_improve/exp4_cosine_smoothing/best_model.pt \
  --baseline_ckpt ../outputs_dermnet_224/baseline_cnn_run/best_model.pt \
  --topk 5 \
  --save_visualization demo_result.png
```

### 6.5 Run with a different experiment's checkpoint

You can swap in any of `exp1_effnet_baseline`, `exp2_class_balanced`, `exp3_strong_aug`, `exp4_cosine_smoothing`:

```bash
cd Dermnet_improve
python inference_demo.py \
  --image /path/to/img.jpg \
  --improved_ckpt outputs_dermnet_improve/exp2_class_balanced/best_model.pt
```

### 6.6 Run with an explicit class-names file

Use this when the checkpoint and `dataset_summary.json` are not in the same folder:

```bash
cd Dermnet_improve
python inference_demo.py \
  --image /path/to/img.jpg \
  --improved_ckpt /any/path/best_model.pt \
  --class_names_json outputs_dermnet_improve/exp4_cosine_smoothing/dataset_summary.json
```

### 6.7 Expected output

On startup the script prints:

```
[Setup] device=cuda, classes=23, image=...
```

(It auto-detects CUDA; falls back to CPU otherwise.)

For the improved model:

```
[ Improved Model: EfficientNet-B0 ]
Top-3 predictions
  1. Psoriasis pictures Lichen Planus and related diseases   42.31%
  2. Eczema Photos                                            18.07%
  3. Atopic Dermatitis Photos                                  9.55%
```

If `--baseline_ckpt` is provided, an analogous `[ Baseline CNN ]` block follows.

If `--save_visualization PATH.png` is provided, a 200-dpi 1×3 figure (input image + improved bar chart + baseline bar chart) is written to `PATH.png`.

### 6.8 Note on input normalization

The two model families use different normalization, applied internally by the script (you do not need to preprocess yourself):

- Improved (EfficientNet-B0): ImageNet stats — `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
- Baseline (CustomCNN): `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`

---

## Repository Layout

```
.
├── README.md                       ← this file
├── .gitignore                      ← excludes *.pt, outputs_*, __pycache__, .DS_Store
├── Dermnet_Baseline.py             ← baseline custom CNN training
├── Dermnet_Baseline.sh             ← baseline run wrapper
├── Dermnet_improve/
│   ├── Dermnet_Improve.py          ← EfficientNet-B0 training (config-driven)
│   ├── Dermnet_Improve.sh          ← runs all 4 cumulative experiments + comparison
│   ├── compare_models.py           ← aggregates runs into a comparison folder
│   ├── inference_demo.py           ← single-image inference + optional bar chart
│   └── .gitignore
└── dermnet_224/                    ← dataset (train/val/test ImageFolder + logs)
```
