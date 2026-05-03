"""
Aggregate results from all runs in outputs_dermnet_improve/ (and optionally
the original baseline run) into a comparison table, validation-accuracy
overlay plot, and per-class F1 heatmap.

Designed to run after Dermnet_Improve.sh completes on the server, but is
also robust to partial output (e.g., only one experiment finished, or the
baseline directory is missing).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Display order — kept consistent across artifacts
EXPECTED_RUNS = [
    "exp1_effnet_baseline",
    "exp2_class_balanced",
    "exp3_strong_aug",
    "exp4_cosine_smoothing",
]


def load_run_summary(run_dir: Path):
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return None
    with open(summary_path, encoding="utf-8") as f:
        return json.load(f)


def load_history(run_dir: Path):
    history_path = run_dir / "training_history.csv"
    if not history_path.exists():
        return None
    return pd.read_csv(history_path)


def load_per_class_f1(run_dir: Path, class_names):
    """Return a Series of per-class f1 indexed by class name (0.0 if missing)."""
    report_path = run_dir / "classification_report_test.csv"
    if not report_path.exists():
        return pd.Series([0.0] * len(class_names), index=class_names)
    df = pd.read_csv(report_path, index_col=0)
    f1 = df.loc[df.index.intersection(class_names), "f1-score"]
    return f1.reindex(class_names).fillna(0.0)


def load_class_names(output_root: Path):
    """Find a dataset_summary.json from any available run."""
    for run_dir in discover_run_dirs(output_root):
        summary_path = run_dir / "dataset_summary.json"
        if summary_path.exists():
            with open(summary_path, encoding="utf-8") as f:
                return json.load(f)["class_names"]
    return None


def discover_run_dirs(output_root: Path) -> list[Path]:
    """Return EXPECTED_RUNS order first, then any other folder containing
    run_summary.json, then folders with at least training_history.csv."""
    if not output_root.exists():
        return []
    seen, ordered = set(), []
    for name in EXPECTED_RUNS:
        d = output_root / name
        if d.is_dir():
            ordered.append(d)
            seen.add(d.resolve())
    for d in sorted(output_root.iterdir()):
        if not d.is_dir() or d.name == "comparison":
            continue
        if d.resolve() in seen:
            continue
        if (d / "run_summary.json").exists() or (d / "training_history.csv").exists():
            ordered.append(d)
    return ordered


def collect_runs(output_root: Path, baseline_dir: Path | None):
    """Return list of dicts: {label, run_dir, summary, history}.

    Order: baseline (if any) first, then EXPECTED_RUNS in fixed order, then
    any other run-like folders found under output_root.
    """
    runs = []
    if baseline_dir is not None and baseline_dir.exists():
        runs.append({
            "label": "baseline_custom_cnn",
            "run_dir": baseline_dir,
            "summary": load_run_summary(baseline_dir),
            "history": load_history(baseline_dir),
        })

    for run_dir in discover_run_dirs(output_root):
        runs.append({
            "label": run_dir.name,
            "run_dir": run_dir,
            "summary": load_run_summary(run_dir),
            "history": load_history(run_dir),
        })

    return runs


def build_results_table(runs, save_path: Path):
    rows = []
    for r in runs:
        s = r["summary"] or {}
        rows.append({
            "run": r["label"],
            "model": s.get("model", "?"),
            "best_epoch": s.get("best_epoch"),
            "best_val_acc": s.get("best_val_acc"),
            "final_test_acc": s.get("final_test_acc"),
            "total_params": s.get("total_params"),
            "trainable_params": s.get("trainable_params"),
            "total_train_time_sec": s.get("total_train_time_sec"),
            "epochs_requested": s.get("epochs_requested"),
            "use_class_weights": s.get("use_class_weights"),
            "use_weighted_sampler": s.get("use_weighted_sampler"),
            "strong_aug": s.get("strong_aug"),
            "scheduler": s.get("scheduler"),
            "label_smoothing": s.get("label_smoothing"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"[compare] wrote {save_path}")
    print(df.to_string(index=False))
    return df


def _plot_curves(runs, column, ylabel, title, save_path: Path,
                 legend_loc="lower right"):
    plt.figure(figsize=(10, 6))
    plotted = 0
    for r in runs:
        h = r["history"]
        if h is None or column not in h.columns or len(h) == 0:
            continue
        plt.plot(h["epoch"], h[column], label=r["label"], linewidth=1.8)
        plotted += 1
    if plotted == 0:
        print(f"[compare] no history available, skipping {save_path.name}")
        plt.close()
        return
    plt.xlabel("Epoch"); plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc=legend_loc)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[compare] wrote {save_path}")


def plot_val_acc_curves(runs, save_path: Path):
    _plot_curves(runs, column="val_acc",
                 ylabel="Validation Accuracy",
                 title="Validation Accuracy Across Runs",
                 save_path=save_path, legend_loc="lower right")


def plot_train_acc_curves(runs, save_path: Path):
    _plot_curves(runs, column="train_acc",
                 ylabel="Training Accuracy",
                 title="Training Accuracy Across Runs",
                 save_path=save_path, legend_loc="lower right")


def plot_val_loss_curves(runs, save_path: Path):
    _plot_curves(runs, column="val_loss",
                 ylabel="Validation Loss",
                 title="Validation Loss Across Runs",
                 save_path=save_path, legend_loc="upper right")


def plot_train_loss_curves(runs, save_path: Path):
    _plot_curves(runs, column="train_loss",
                 ylabel="Training Loss",
                 title="Training Loss Across Runs",
                 save_path=save_path, legend_loc="upper right")


def plot_per_class_f1_heatmap(runs, class_names, save_path: Path):
    if class_names is None:
        print("[compare] class_names unavailable, skipping per_class_f1_heatmap.png")
        return
    rows = []
    labels = []
    for r in runs:
        f1 = load_per_class_f1(r["run_dir"], class_names)
        rows.append(f1.values)
        labels.append(r["label"])
    if not rows:
        return
    matrix = np.array(rows)

    plt.figure(figsize=(max(12, len(class_names) * 0.55), max(3, len(labels) * 0.55) + 2))
    im = plt.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    plt.colorbar(im, label="F1-score")
    plt.yticks(range(len(labels)), labels)
    plt.xticks(range(len(class_names)), class_names, rotation=90)
    plt.title("Per-class F1 across runs")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, f"{matrix[i, j]:.2f}",
                     ha="center", va="center", fontsize=6,
                     color="white" if matrix[i, j] < 0.5 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[compare] wrote {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate DermNet improvement runs")
    parser.add_argument("--output_root", type=str, default="./outputs_dermnet_improve")
    parser.add_argument("--baseline_dir", type=str, default="",
                        help="Path to original baseline run dir (optional)")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None

    comparison_dir = output_root / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    runs = collect_runs(output_root, baseline_dir)
    if not runs:
        print(f"[compare] no runs found under {output_root}")
        return

    build_results_table(runs, comparison_dir / "results_table.csv")
    plot_val_acc_curves(runs, comparison_dir / "val_acc_curves.png")
    plot_train_acc_curves(runs, comparison_dir / "train_acc_curves.png")
    plot_val_loss_curves(runs, comparison_dir / "val_loss_curves.png")
    plot_train_loss_curves(runs, comparison_dir / "train_loss_curves.png")

    class_names = load_class_names(output_root)
    plot_per_class_f1_heatmap(runs, class_names, comparison_dir / "per_class_f1_heatmap.png")


if __name__ == "__main__":
    main()
