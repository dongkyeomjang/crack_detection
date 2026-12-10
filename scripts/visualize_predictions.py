"""Render a grid of sample predictions for visual inspection.

Samples a handful of validation images (mixed crack / no_crack), runs the
trained model, and saves a grid PNG where each tile shows the image with its
true label, predicted label, probability, and a green/red border for
correct/incorrect.

Usage::

    python scripts/visualize_predictions.py \
        --data_dir data/val --checkpoint checkpoints/best.pth \
        --num 8 --output logs/sample_predictions.png
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

# Make src/ importable.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from dataset import IMAGE_EXTENSIONS, build_transforms  # noqa: E402
from model import CrackDetector  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualise sample predictions.")
    p.add_argument("--data_dir", type=str, default="data/val",
                   help="Folder with crack/ and no_crack/ sub-folders.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    p.add_argument("--num", type=int, default=8, help="Images per class to show.")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default="logs/sample_predictions.png")
    return p.parse_args()


def sample_images(class_dir: str, n: int, rng: random.Random):
    files = [f for f in os.listdir(class_dir)
             if f.lower().endswith(IMAGE_EXTENSIONS)]
    rng.shuffle(files)
    return [os.path.join(class_dir, f) for f in files[:n]]


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    img_size = ckpt.get("img_size", 224)
    model = CrackDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    transform = build_transforms(train=False, img_size=img_size)

    # Collect (path, true_label) pairs from both classes.
    samples = []
    for class_name, label in (("crack", 1), ("no_crack", 0)):
        class_dir = os.path.join(args.data_dir, class_name)
        for path in sample_images(class_dir, args.num, rng):
            samples.append((path, label))
    rng.shuffle(samples)

    cols = 4
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    axes = axes.flatten()

    with torch.no_grad():
        for ax, (path, true_label) in zip(axes, samples):
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                prob = model(transform(rgb).unsqueeze(0)).item()
            pred = 1 if prob >= args.threshold else 0
            correct = pred == true_label
            true_name = "crack" if true_label else "no_crack"
            pred_name = "crack" if pred else "no_crack"

            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"true: {true_name}\npred: {pred_name} (p={prob:.2f})",
                         fontsize=9,
                         color="green" if correct else "red")
            for spine in ax.spines.values():
                spine.set_edgecolor("green" if correct else "red")
                spine.set_linewidth(3)

    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle("Crack Detection - Sample Predictions "
                 "(green=correct, red=wrong)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=130)
    plt.close()
    print(f"[saved] {args.output}  ({len(samples)} images)")


if __name__ == "__main__":
    main()
