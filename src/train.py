"""Training script for the binary crack-detection model.

Usage examples::

    # Pre-split layout: data_dir contains train/ and val/ sub-folders.
    python src/train.py --data_dir data --epochs 20 --batch_size 64

    # Flat layout: data_dir contains crack/ and no_crack/, 80/20 split applied.
    python src/train.py --data_dir data/all --epochs 20

The script trains with Adam + BCELoss, applies early stopping on the
validation loss, saves the best checkpoint, and logs per-epoch metrics
(train_loss, val_loss, val_accuracy, val_f1) to the console and to a CSV file
under ``--log_dir``.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Make sibling modules importable regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import CrackDataset  # noqa: E402
from model import CrackDetector  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train the crack-detection model.")
    p.add_argument("--data_dir", type=str, default="data",
                   help="Dataset root. Either contains train/ and val/ "
                        "sub-folders, or contains the class folders directly "
                        "(crack/ and no_crack/) for an 80/20 split.")
    p.add_argument("--epochs", type=int, default=20, help="Max training epochs.")
    p.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    p.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    p.add_argument("--save_dir", type=str, default="checkpoints",
                   help="Directory to save the best model checkpoint.")
    p.add_argument("--log_dir", type=str, default="logs",
                   help="Directory for the per-epoch CSV log.")
    p.add_argument("--img_size", type=int, default=224, help="Square image size.")
    p.add_argument("--patience", type=int, default=5,
                   help="Early-stopping patience (epochs without val_loss "
                        "improvement).")
    p.add_argument("--val_split", type=float, default=0.2,
                   help="Validation fraction when doing an 80/20 split.")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="Freeze the MobileNetV3 backbone and train only the "
                        "head (faster on CPU).")
    p.add_argument("--num_workers", type=int, default=2,
                   help="DataLoader worker processes.")
    p.add_argument("--limit_per_class", type=int, default=None,
                   help="Cap images per class (smoke testing).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="Compute device. 'auto' picks CUDA/MPS if available.")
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


def build_datasets(args: argparse.Namespace) -> Tuple[object, object]:
    """Build train/val datasets, honouring either layout.

    If ``data_dir`` contains both ``train/`` and ``val/`` sub-folders they are
    used directly. Otherwise ``data_dir`` is treated as a single labelled
    folder and split 80/20 (configurable via ``--val_split``).
    """
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        print(f"[data] Using pre-split layout: {train_dir} | {val_dir}")
        train_ds = CrackDataset(train_dir, train=True, img_size=args.img_size,
                                limit_per_class=args.limit_per_class)
        val_ds = CrackDataset(val_dir, train=False, img_size=args.img_size,
                              limit_per_class=args.limit_per_class)
        return train_ds, val_ds

    print(f"[data] Single folder; applying {1 - args.val_split:.0%}/"
          f"{args.val_split:.0%} train/val split on {args.data_dir}")
    # Two views over the same files: augmented for train, clean for val.
    train_view = CrackDataset(args.data_dir, train=True, img_size=args.img_size,
                              limit_per_class=args.limit_per_class)
    val_view = CrackDataset(args.data_dir, train=False, img_size=args.img_size,
                            limit_per_class=args.limit_per_class)

    n = len(train_view)
    n_val = int(round(n * args.val_split))
    generator = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=generator).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return Subset(train_view, train_idx), Subset(val_view, val_idx)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute accuracy, precision, recall and F1 from binary predictions."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    total = max(tp + tn + fp + fn, 1)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1}


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one epoch. Train when ``optimizer`` is given, else evaluate.

    Returns ``(mean_loss, metrics_dict)``.
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n_samples = 0.0, 0
    y_true: List[int] = []
    y_pred: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            probs = model(images)
            loss = criterion(probs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch = labels.size(0)
            total_loss += loss.item() * batch
            n_samples += batch
            preds = (probs >= 0.5).long().cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.long().cpu().tolist())

    mean_loss = total_loss / max(n_samples, 1)
    return mean_loss, compute_metrics(y_true, y_pred)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"[setup] device={device}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    train_ds, val_ds = build_datasets(args)
    print(f"[data] train={len(train_ds)} samples | val={len(val_ds)} samples")

    # On CPU, multiprocess workers add overhead; keep them only off-CPU.
    workers = args.num_workers if device.type != "cpu" else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")

    model = CrackDetector(pretrained=True,
                          freeze_backbone=args.freeze_backbone).to(device)
    criterion = nn.BCELoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    print(f"[model] trainable params: {sum(p.numel() for p in trainable):,} "
          f"(freeze_backbone={args.freeze_backbone})")

    log_path = os.path.join(args.log_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "val_accuracy", "val_f1"])

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_path = os.path.join(args.save_dir, "best.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device)

        print(f"[epoch {epoch:>3}/{args.epochs}] "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_metrics['accuracy']:.4f} "
              f"val_f1={val_metrics['f1']:.4f}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                f"{val_metrics['accuracy']:.6f}", f"{val_metrics['f1']:.6f}"])

        # Save best checkpoint by validation loss.
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "img_size": args.img_size,
                "threshold": 0.5,
                "arch": "mobilenet_v3_small",
                "freeze_backbone": args.freeze_backbone,
                "class_to_idx": {"no_crack": 0, "crack": 1},
                "created": datetime.now().isoformat(timespec="seconds"),
            }, best_path)
            print(f"         -> saved best checkpoint ({best_path})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[early-stop] no val_loss improvement for "
                      f"{args.patience} epochs; stopping.")
                break

    print(f"[done] best val_loss={best_val_loss:.4f} | checkpoint: {best_path}")
    print(f"[done] per-epoch log: {log_path}")


if __name__ == "__main__":
    main()
