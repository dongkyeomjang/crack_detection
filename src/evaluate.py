"""Evaluation script for a trained crack-detection checkpoint.

Loads a checkpoint, runs it over a validation/test set, and reports Accuracy,
Precision, Recall and F1-score together with the confusion matrix. The
confusion matrix is also saved as a PNG.

Usage::

    python src/evaluate.py --data_dir data/val --checkpoint checkpoints/best.pth
    # or point at a root that has a val/ sub-folder:
    python src/evaluate.py --data_dir data --checkpoint checkpoints/best.pth
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: render straight to file.
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import CrackDataset  # noqa: E402
from model import CrackDetector  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Evaluate a crack-detection model.")
    p.add_argument("--data_dir", type=str, default="data",
                   help="Evaluation data folder (class sub-folders), or a root "
                        "that contains a val/ sub-folder.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best.pth",
                   help="Path to the trained checkpoint.")
    p.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for the crack class.")
    p.add_argument("--output", type=str, default="logs/confusion_matrix.png",
                   help="Path for the saved confusion-matrix plot.")
    p.add_argument("--num_workers", type=int, default=0,
                   help="DataLoader worker processes.")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"], help="Compute device.")
    return p.parse_args()


def resolve_device(choice: str) -> torch.device:
    """Resolve the requested device string to a ``torch.device``."""
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_data_dir(data_dir: str) -> str:
    """Prefer a ``val/`` sub-folder if the given dir is a dataset root."""
    val_dir = os.path.join(data_dir, "val")
    if os.path.isdir(val_dir):
        return val_dir
    return data_dir


@torch.no_grad()
def collect_predictions(model, loader, device, threshold
                        ) -> Tuple[List[int], List[int], List[float]]:
    """Return ``(y_true, y_pred, y_prob)`` over the whole loader."""
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    for images, labels in loader:
        probs = model(images.to(device)).cpu()
        y_prob.extend(probs.tolist())
        y_pred.extend((probs >= threshold).long().tolist())
        y_true.extend(labels.long().tolist())
    return y_true, y_pred, y_prob


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[setup] device={device}")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    img_size = ckpt.get("img_size", 224)

    model = CrackDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    eval_dir = resolve_data_dir(args.data_dir)
    print(f"[data] evaluating on: {eval_dir}")
    dataset = CrackDataset(eval_dir, train=False, img_size=img_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    y_true, y_pred, _ = collect_predictions(model, loader, device, args.threshold)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print("\n===== Evaluation Report =====")
    print(f"Samples    : {len(y_true)}")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1-score   : {f1:.4f}")
    print("Confusion matrix (rows=true, cols=pred) [No Crack, Crack]:")
    print(cm)

    # Save the confusion-matrix plot.
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Crack", "Crack"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Crack Detection - Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    plt.close()
    print(f"\n[saved] confusion matrix -> {args.output}")


if __name__ == "__main__":
    main()
