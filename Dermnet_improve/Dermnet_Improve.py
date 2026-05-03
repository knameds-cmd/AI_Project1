"""
DermNet 224 - Improved Model Training Script (EfficientNet-B0).

Supports flexible experiment configurations through CLI flags so a single
script can drive all 4 cumulative experiments (baseline transfer, +class
balance, +strong aug, +cosine LR + label smoothing).

Designed to:
  - run on either GPU (server) or CPU (local smoke test) automatically,
  - produce all artifacts the report needs in one shot per run
    (curves, confusion matrix, per-class metrics, sample predictions,
     correct/failure cases, run summary),
  - support --smoke_test for a quick local code-path check.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import RandAugment


# ============================================================
# ARGUMENTS
# ============================================================
def get_args():
    parser = argparse.ArgumentParser(description="DermNet 224 Improved (EfficientNet-B0)")

    parser.add_argument("--data_root", type=str, default="./dermnet_224")
    parser.add_argument("--output_root", type=str, default="./outputs_dermnet_improve")
    parser.add_argument("--run_name", type=str, default="exp1_effnet_baseline")

    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=6)

    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--use_weighted_sampler", action="store_true")
    parser.add_argument("--strong_aug", action="store_true")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"])
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)

    parser.add_argument("--smoke_test", action="store_true",
                        help="Limit train/val/test to a small number of batches per epoch")
    parser.add_argument("--smoke_max_batches", type=int, default=50)

    parser.add_argument("--num_sample_predictions", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ============================================================
# UTILS
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_json(data, save_path: Path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def denormalize_image(tensor_img, mean, std):
    img = tensor_img.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * std[c] + mean[c]
    img = torch.clamp(img, 0, 1)
    return img.permute(1, 2, 0).numpy()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# MODEL
# ============================================================
def build_model(num_classes: int) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


# ============================================================
# DATASET
# ============================================================
class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        class_name = self.classes[label]
        return image, label, path, class_name


def build_transforms(image_size, mean, std, strong_aug):
    if strong_aug:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            RandAugment(num_ops=2, magnitude=9),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_transform, eval_transform


def build_datasets(args, mean, std):
    data_root = Path(args.data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"
    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected train/, val/, test/ under {data_root}"
        )

    train_t, eval_t = build_transforms(args.image_size, mean, std, args.strong_aug)
    train_ds = ImageFolderWithPaths(str(train_dir), transform=train_t)
    val_ds = ImageFolderWithPaths(str(val_dir), transform=eval_t)
    test_ds = ImageFolderWithPaths(str(test_dir), transform=eval_t)

    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError("Class order mismatch across train/val/test folders.")
    return train_ds, val_ds, test_ds


def get_class_weights(train_dataset, device):
    targets = np.array(train_dataset.targets)
    class_counts = np.bincount(targets)
    weights = 1.0 / class_counts
    return torch.tensor(weights, dtype=torch.float32, device=device)


def get_weighted_sampler(train_dataset):
    targets = np.array(train_dataset.targets)
    class_counts = np.bincount(targets)
    sample_weights = 1.0 / class_counts[targets]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float32)
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=len(targets), replacement=True
    )


# ============================================================
# TRAIN / EVAL
# ============================================================
def run_one_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    running_correct = 0
    running_total = 0
    all_targets, all_preds, all_paths, all_class_names = [], [], [], []

    for batch_idx, (images, labels, paths, class_names) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)

            if is_train:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * labels.size(0)
        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)
        all_targets.extend(labels.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_paths.extend(list(paths))
        all_class_names.extend(list(class_names))

    if running_total == 0:
        return {
            "loss": float("nan"), "acc": float("nan"),
            "targets": [], "preds": [], "paths": [], "class_names": [],
        }

    return {
        "loss": running_loss / running_total,
        "acc": running_correct / running_total,
        "targets": all_targets,
        "preds": all_preds,
        "paths": all_paths,
        "class_names": all_class_names,
    }


# ============================================================
# SCHEDULER
# ============================================================
def make_scheduler(optimizer, scheduler_type, total_epochs, warmup_epochs):
    if scheduler_type == "none":
        return None
    if scheduler_type == "cosine":
        def lr_lambda(step):
            if warmup_epochs > 0 and step < warmup_epochs:
                return float(step + 1) / float(warmup_epochs)
            progress = (step - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"Unknown scheduler: {scheduler_type}")


# ============================================================
# PLOTTING / SAVING HELPERS
# ============================================================
def save_learning_curves(history_df, output_dir):
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="train_loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="val_loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Learning Curve (Loss)")
    plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "learning_curve_loss.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_acc"], label="train_acc")
    plt.plot(history_df["epoch"], history_df["val_acc"], label="val_acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Learning Curve (Accuracy)")
    plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "learning_curve_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(cm, class_names, save_path):
    plt.figure(figsize=(14, 12))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label"); plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def _plot_image_grid(samples, idx_to_class, mean, std, save_path, title_prefix=""):
    """samples: list of (image_tensor, label, pred, prob, path)."""
    if len(samples) == 0:
        return
    n = len(samples)
    cols = 4
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))
    for i, (img_t, label, pred, prob, _) in enumerate(samples, start=1):
        plt.subplot(rows, cols, i)
        plt.imshow(denormalize_image(img_t, mean, std))
        plt.axis("off")
        plt.title(
            f"True: {idx_to_class[label]}\nPred: {idx_to_class[pred]} ({prob:.2f})",
            fontsize=8,
        )
    if title_prefix:
        plt.suptitle(title_prefix, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_random_sample_predictions(model, dataset, idx_to_class, mean, std, device,
                                   save_path, n=12):
    model.eval()
    indices = np.random.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    samples = []
    with torch.no_grad():
        for idx in indices:
            image, label, path, _ = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            probs = torch.softmax(logits, dim=1)
            prob, pred = probs.max(dim=1)
            samples.append((image, int(label), int(pred.item()), float(prob.item()), path))
    _plot_image_grid(samples, idx_to_class, mean, std, save_path)


def save_correct_and_failure_cases(model, dataset, idx_to_class, mean, std, device,
                                   correct_save_path, failure_save_path,
                                   n=12, max_eval=2000):
    """Iterate part of dataset, sort correct/failed by confidence, save both grids."""
    model.eval()
    rng = np.random.default_rng(123)
    indices = list(range(len(dataset)))
    if len(indices) > max_eval:
        indices = rng.choice(indices, size=max_eval, replace=False).tolist()

    correct_samples, failure_samples = [], []
    with torch.no_grad():
        for idx in indices:
            image, label, path, _ = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            probs = torch.softmax(logits, dim=1)
            prob, pred = probs.max(dim=1)
            entry = (image, int(label), int(pred.item()), float(prob.item()), path)
            if pred.item() == label:
                correct_samples.append(entry)
            else:
                failure_samples.append(entry)

    correct_samples.sort(key=lambda x: -x[3])
    failure_samples.sort(key=lambda x: -x[3])
    _plot_image_grid(
        correct_samples[:n], idx_to_class, mean, std,
        correct_save_path, title_prefix="High-confidence Correct Predictions",
    )
    _plot_image_grid(
        failure_samples[:n], idx_to_class, mean, std,
        failure_save_path, title_prefix="High-confidence Failure Cases",
    )


# ============================================================
# MAIN
# ============================================================
def main():
    args = get_args()
    set_seed(args.seed)

    output_root = Path(args.output_root)
    run_dir = output_root / args.run_name
    safe_mkdir(run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] device={device}, run_name={args.run_name}, smoke_test={args.smoke_test}")

    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    train_ds, val_ds, test_ds = build_datasets(args, norm_mean, norm_std)
    num_classes = len(train_ds.classes)
    class_names = train_ds.classes
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    print(f"[Data] num_classes={num_classes}, "
          f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    if args.use_weighted_sampler:
        sampler = get_weighted_sampler(train_ds)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
        )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    model = build_model(num_classes).to(device)
    total_params, trainable_params = count_params(model)
    print(f"[Model] efficientnet_b0 | params total={total_params:,} trainable={trainable_params:,}")

    if args.use_class_weights:
        class_weights = get_class_weights(train_ds, device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.scheduler, args.epochs, args.warmup_epochs)

    max_batches = args.smoke_max_batches if args.smoke_test else None

    history_rows = []
    best_val_acc = -1.0
    best_epoch = -1
    early_stop_counter = 0
    total_train_time = 0.0

    for epoch in range(1, args.epochs + 1):
        epoch_lr = optimizer.param_groups[0]["lr"]  # lr actually used this epoch
        start_time = time.time()
        train_result = run_one_epoch(model, train_loader, criterion, device,
                                     optimizer, max_batches=max_batches)
        val_result = run_one_epoch(model, val_loader, criterion, device,
                                   max_batches=max_batches)
        epoch_time = time.time() - start_time
        total_train_time += epoch_time

        if scheduler is not None:
            scheduler.step()
        history_rows.append({
            "epoch": epoch,
            "train_loss": train_result["loss"], "train_acc": train_result["acc"],
            "val_loss": val_result["loss"], "val_acc": val_result["acc"],
            "epoch_time_sec": epoch_time, "lr": epoch_lr,
        })
        print(f"Epoch [{epoch}/{args.epochs}] | "
              f"train_loss={train_result['loss']:.4f}, train_acc={train_result['acc']:.4f} | "
              f"val_loss={val_result['loss']:.4f}, val_acc={val_result['acc']:.4f} | "
              f"lr={epoch_lr:.2e} | time={epoch_time:.1f}s")

        if val_result["acc"] > best_val_acc:
            best_val_acc = val_result["acc"]
            best_epoch = epoch
            early_stop_counter = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        else:
            early_stop_counter += 1

        if early_stop_counter >= args.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(run_dir / "training_history.csv", index=False)
    save_learning_curves(history_df, run_dir)

    # Reload best checkpoint
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))

    final_test = run_one_epoch(model, test_loader, criterion, device, max_batches=max_batches)
    print(f"\n[Final] best_epoch={best_epoch}, best_val_acc={best_val_acc:.4f}, "
          f"test_acc={final_test['acc']:.4f}")

    # Confusion matrix + classification report
    if len(final_test["targets"]) > 0:
        cm = confusion_matrix(
            final_test["targets"], final_test["preds"],
            labels=list(range(num_classes)),
        )
        save_confusion_matrix(cm, class_names, run_dir / "confusion_matrix_test.png")

        report = classification_report(
            final_test["targets"], final_test["preds"],
            labels=list(range(num_classes)),
            target_names=class_names, digits=4,
            output_dict=True, zero_division=0,
        )
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(run_dir / "classification_report_test.csv")

        per_class = report_df.loc[class_names, ["precision", "recall", "f1-score", "support"]]
        per_class.to_csv(run_dir / "per_class_metrics.csv")

    # Sample predictions (random + correct/failure)
    save_random_sample_predictions(
        model, test_ds, idx_to_class, norm_mean, norm_std, device,
        run_dir / "sample_predictions.png", n=args.num_sample_predictions,
    )
    save_correct_and_failure_cases(
        model, test_ds, idx_to_class, norm_mean, norm_std, device,
        correct_save_path=run_dir / "correct_cases.png",
        failure_save_path=run_dir / "failure_cases.png",
        n=args.num_sample_predictions,
        max_eval=200 if args.smoke_test else 2000,
    )

    dataset_summary = {
        "data_root": str(Path(args.data_root).resolve()),
        "num_classes": num_classes, "class_names": class_names,
        "train_count": len(train_ds), "val_count": len(val_ds), "test_count": len(test_ds),
    }
    save_json(dataset_summary, run_dir / "dataset_summary.json")

    run_summary = {
        "run_name": args.run_name,
        "model": "efficientnet_b0",
        "device": str(device),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "final_test_acc": float(final_test["acc"]) if not math.isnan(final_test["acc"]) else None,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "use_class_weights": args.use_class_weights,
        "use_weighted_sampler": args.use_weighted_sampler,
        "strong_aug": args.strong_aug,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "label_smoothing": args.label_smoothing,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "total_train_time_sec": float(total_train_time),
        "smoke_test": args.smoke_test,
    }
    save_json(run_summary, run_dir / "run_summary.json")
    print(f"[Done] Outputs saved to {run_dir}")


if __name__ == "__main__":
    main()
