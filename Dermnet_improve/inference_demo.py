"""
Inference demo: predict the DermNet skin disease class for a single image.

Loads the improved EfficientNet-B0 model (and optionally the original
custom-CNN baseline) from saved checkpoints, runs both on the input image,
and prints top-k predictions with confidence scores. Optionally saves a
matplotlib bar-chart visualisation.

Self-contained: this file embeds the BaselineCNN class definition so it
runs on the server without depending on the original training script.

Example
-------
python inference_demo.py \\
    --image path/to/skin.jpg \\
    --improved_ckpt outputs_dermnet_improve/exp4_cosine_smoothing/best_model.pt \\
    --baseline_ckpt ../outputs_dermnet_224/baseline_cnn_run/best_model.pt \\
    --topk 3 \\
    --save_visualization demo_out.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BASELINE_MEAN = [0.5, 0.5, 0.5]
BASELINE_STD = [0.5, 0.5, 0.5]


# ============================================================
# Models (improved + baseline)
# ============================================================
def build_improved_model(num_classes: int) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


class BaselineCNN(nn.Module):
    """Identical to the architecture in Dermnet_Baseline.py (default channels)."""

    def __init__(self, num_classes: int, image_size: int = 224,
                 c1: int = 32, c2: int = 64, c3: int = 128, c4: int = 256,
                 dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c3, c4, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        flat = c4 * (image_size // 16) * (image_size // 16)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ============================================================
# Utilities
# ============================================================
def load_class_names(path_hint: Path | None) -> list[str]:
    """Try to read class_names from a dataset_summary.json near a checkpoint."""
    candidates = []
    if path_hint is not None:
        candidates.append(path_hint)
    if not candidates:
        raise FileNotFoundError("Could not locate dataset_summary.json")

    for cand in candidates:
        if cand.exists():
            with open(cand, encoding="utf-8") as f:
                data = json.load(f)
            return data["class_names"]
    raise FileNotFoundError(f"dataset_summary.json not found at {candidates}")


def load_image_tensor(image_path: Path, mean, std, image_size: int = 224) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    tx = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return tx(img).unsqueeze(0)


def topk_predictions(model, image_tensor, class_names, device, k=3):
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    top_probs, top_indices = torch.topk(probs, k=min(k, len(class_names)))
    return [(class_names[i], float(p)) for p, i in zip(top_probs.tolist(), top_indices.tolist())]


def print_predictions(title, preds):
    print(f"\n[ {title} ]")
    print("Top-{} predictions".format(len(preds)))
    for rank, (name, prob) in enumerate(preds, start=1):
        # Truncate long names for tidy column alignment
        display = name if len(name) <= 50 else name[:47] + "..."
        print(f"  {rank}. {display:<50s} {prob*100:6.2f}%")


def save_bar_visualization(image_path: Path, improved_preds, baseline_preds, save_path: Path):
    fig = plt.figure(figsize=(14, 6))

    # Input image
    ax_img = plt.subplot(1, 3, 1)
    ax_img.imshow(Image.open(image_path).convert("RGB"))
    ax_img.set_title("Input image")
    ax_img.axis("off")

    def bar(ax, preds, title):
        names = [p[0] for p in preds][::-1]
        probs = [p[1] * 100 for p in preds][::-1]
        ax.barh(names, probs)
        ax.set_xlabel("Confidence (%)")
        ax.set_xlim(0, 100)
        ax.set_title(title)
        for i, p in enumerate(probs):
            ax.text(p + 1, i, f"{p:.1f}%", va="center", fontsize=8)

    bar(plt.subplot(1, 3, 2), improved_preds, "Improved (EfficientNet-B0)")
    if baseline_preds is not None:
        bar(plt.subplot(1, 3, 3), baseline_preds, "Baseline CNN")
    else:
        ax = plt.subplot(1, 3, 3)
        ax.axis("off")
        ax.text(0.5, 0.5, "(no baseline ckpt provided)", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nVisualization saved to {save_path}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="DermNet inference demo (CLI)")
    parser.add_argument("--image", type=str, required=True, help="Path to image to classify")
    parser.add_argument("--improved_ckpt", type=str, required=True,
                        help="Path to improved model checkpoint (EfficientNet-B0)")
    parser.add_argument("--baseline_ckpt", type=str, default="",
                        help="Optional path to baseline CNN checkpoint")
    parser.add_argument("--class_names_json", type=str, default="",
                        help="Path to dataset_summary.json. Defaults to one alongside improved_ckpt.")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--save_visualization", type=str, default="",
                        help="If set, save a bar chart comparison to this path")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    improved_ckpt = Path(args.improved_ckpt)
    if not improved_ckpt.exists():
        raise FileNotFoundError(improved_ckpt)

    if args.class_names_json:
        class_names_path = Path(args.class_names_json)
    else:
        class_names_path = improved_ckpt.parent / "dataset_summary.json"
    class_names = load_class_names(class_names_path)
    num_classes = len(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] device={device}, classes={num_classes}, image={image_path}")

    # Improved model
    improved_model = build_improved_model(num_classes).to(device)
    improved_model.load_state_dict(torch.load(improved_ckpt, map_location=device))
    improved_input = load_image_tensor(image_path, IMAGENET_MEAN, IMAGENET_STD, args.image_size)
    improved_preds = topk_predictions(improved_model, improved_input, class_names,
                                      device, k=args.topk)
    print_predictions("Improved Model: EfficientNet-B0", improved_preds)

    # Baseline (optional)
    baseline_preds = None
    if args.baseline_ckpt:
        baseline_ckpt = Path(args.baseline_ckpt)
        if not baseline_ckpt.exists():
            print(f"[warn] baseline_ckpt not found: {baseline_ckpt}")
        else:
            baseline_model = BaselineCNN(num_classes=num_classes,
                                         image_size=args.image_size).to(device)
            baseline_model.load_state_dict(torch.load(baseline_ckpt, map_location=device))
            baseline_input = load_image_tensor(image_path, BASELINE_MEAN, BASELINE_STD,
                                                args.image_size)
            baseline_preds = topk_predictions(baseline_model, baseline_input, class_names,
                                              device, k=args.topk)
            print_predictions("Baseline CNN", baseline_preds)

    if args.save_visualization:
        save_bar_visualization(image_path, improved_preds, baseline_preds,
                               Path(args.save_visualization))


if __name__ == "__main__":
    main()
