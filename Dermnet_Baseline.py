import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================================================
# ARGUMENTS
# ============================================================
def get_args():
    parser = argparse.ArgumentParser(description="DermNet 224 Phase2 (ImageFolder version)")

    parser.add_argument("--data_root", type=str, default="./dermnet_224", help="Path to dermnet_224 folder")
    parser.add_argument("--output_root", type=str, default="./outputs_dermnet_224", help="Directory to save outputs")

    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=4)

    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--c1", type=int, default=32)
    parser.add_argument("--c2", type=int, default=64)
    parser.add_argument("--c3", type=int, default=128)
    parser.add_argument("--c4", type=int, default=256)

    parser.add_argument("--rotation", type=float, default=10.0)
    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--save_sample_predictions", action="store_true")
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


def save_json(data: dict, save_path: Path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def denormalize_image(tensor_img, mean, std):
    img = tensor_img.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * std[c] + mean[c]
    img = torch.clamp(img, 0, 1)
    return img.permute(1, 2, 0).numpy()


# ============================================================
# MODEL
# ============================================================
class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int, image_size: int, c1: int, c2: int, c3: int, c4: int, dropout: float):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c3, c4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        flattened_dim = c4 * (image_size // 16) * (image_size // 16)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# DATASET HELPERS
# ============================================================
class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        class_name = self.classes[label]
        return image, label, path, class_name


def build_datasets(args, mean, std):
    data_root = Path(args.data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected directories not found under {data_root}. Need train/, val/, test/."
        )

    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=args.rotation),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = ImageFolderWithPaths(train_dir, transform=train_transform)
    val_dataset = ImageFolderWithPaths(val_dir, transform=eval_transform)
    test_dataset = ImageFolderWithPaths(test_dir, transform=eval_transform)

    if train_dataset.classes != val_dataset.classes or train_dataset.classes != test_dataset.classes:
        raise ValueError("Class order mismatch across train/val/test folders.")

    return train_dataset, val_dataset, test_dataset


# ============================================================
# TRAIN / EVAL
# ============================================================
def run_one_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    all_targets = []
    all_preds = []
    all_paths = []
    all_class_names = []

    for images, labels, paths, class_names in loader:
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

    return {
        "loss": running_loss / running_total,
        "acc": running_correct / running_total,
        "targets": all_targets,
        "preds": all_preds,
        "paths": all_paths,
        "class_names": all_class_names,
    }


def save_learning_curves(history: pd.DataFrame, output_dir: Path):
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="train_loss")
    plt.plot(history["epoch"], history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning Curve (Loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve_loss.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_acc"], label="train_acc")
    plt.plot(history["epoch"], history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve (Accuracy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path):
    plt.figure(figsize=(14, 12))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_sample_predictions(model, dataset, idx_to_class, mean, std, device, save_path: Path, n: int = 12):
    model.eval()
    indices = np.random.choice(len(dataset), size=min(n, len(dataset)), replace=False)

    cols = 4
    rows = int(np.ceil(len(indices) / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))

    with torch.no_grad():
        for i, idx in enumerate(indices, start=1):
            image, label, filepath, class_name = dataset[idx]
            logits = model(image.unsqueeze(0).to(device))
            pred = torch.argmax(logits, dim=1).item()

            plt.subplot(rows, cols, i)
            plt.imshow(denormalize_image(image, mean, std))
            plt.axis("off")
            plt.title(
                f"True: {idx_to_class[label]}\nPred: {idx_to_class[pred]}",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def get_class_weights_from_imagefolder(train_dataset, device):
    targets = np.array(train_dataset.targets)
    class_counts = np.bincount(targets)
    weights = 1.0 / class_counts
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ============================================================
# MAIN
# ============================================================
def main():
    args = get_args()
    set_seed(args.seed)

    output_root = Path(args.output_root)
    run_dir = output_root / "baseline_cnn_run"
    safe_mkdir(run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    norm_mean = [0.5, 0.5, 0.5]
    norm_std = [0.5, 0.5, 0.5]

    train_dataset, val_dataset, test_dataset = build_datasets(args, norm_mean, norm_std)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}

    model = BaselineCNN(
        num_classes=num_classes,
        image_size=args.image_size,
        c1=args.c1,
        c2=args.c2,
        c3=args.c3,
        c4=args.c4,
        dropout=args.dropout,
    ).to(device)

    if args.use_class_weights:
        class_weights = get_class_weights_from_imagefolder(train_dataset, device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history_rows = []
    best_val_acc = -1.0
    best_epoch = -1
    early_stop_counter = 0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_result = run_one_epoch(model, train_loader, criterion, device, optimizer)
        val_result = run_one_epoch(model, val_loader, criterion, device)

        epoch_time = time.time() - start_time
        history_rows.append({
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_acc": train_result["acc"],
            "val_loss": val_result["loss"],
            "val_acc": val_result["acc"],
            "epoch_time_sec": epoch_time,
        })

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"train_loss={train_result['loss']:.4f}, train_acc={train_result['acc']:.4f} | "
            f"val_loss={val_result['loss']:.4f}, val_acc={val_result['acc']:.4f} | "
            f"time={epoch_time:.1f}s"
        )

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

    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    final_val = run_one_epoch(model, val_loader, criterion, device)
    final_test = run_one_epoch(model, test_loader, criterion, device)

    print("\n[Final Evaluation]")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val_acc: {best_val_acc:.4f}")
    print(f"Final test_acc: {final_test['acc']:.4f}")

    cm = confusion_matrix(final_test["targets"], final_test["preds"])
    save_confusion_matrix(cm, class_names, run_dir / "confusion_matrix_test.png")

    report = classification_report(
        final_test["targets"],
        final_test["preds"],
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(run_dir / "classification_report_test.csv")

    if args.save_sample_predictions:
        save_sample_predictions(
            model,
            test_dataset,
            idx_to_class,
            mean=norm_mean,
            std=norm_std,
            device=device,
            save_path=run_dir / "sample_predictions_test.png",
            n=args.num_sample_predictions,
        )

    dataset_summary = {
        "data_root": str(Path(args.data_root).resolve()),
        "num_classes": num_classes,
        "class_names": class_names,
        "train_count": len(train_dataset),
        "val_count": len(val_dataset),
        "test_count": len(test_dataset),
    }
    save_json(dataset_summary, run_dir / "dataset_summary.json")

    run_summary = {
        "device": str(device),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "final_test_acc": float(final_test["acc"]),
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "use_class_weights": args.use_class_weights,
        "c1": args.c1,
        "c2": args.c2,
        "c3": args.c3,
        "c4": args.c4,
        "dropout": args.dropout,
        "rotation": args.rotation,
    }
    save_json(run_summary, run_dir / "run_summary.json")


if __name__ == "__main__":
    main()
