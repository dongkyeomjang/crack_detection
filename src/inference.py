"""Single-image inference for the crack-detection model.

Usage::

    python src/inference.py --image path/to/image.jpg \
        --checkpoint checkpoints/best.pth

Prints the crack probability and the binary decision (crack / no_crack) using
the decision threshold (default 0.5). Runs on CPU by default, so no GPU is
required.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build_transforms  # noqa: E402
from model import CrackDetector  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Run crack detection on one image.")
    p.add_argument("--image", type=str, required=True,
                   help="Path to the input image (jpg/png).")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best.pth",
                   help="Path to the trained checkpoint.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for the crack class.")
    p.add_argument("--device", type=str, default="cpu",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="Compute device (defaults to CPU).")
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


def load_model(checkpoint_path: str, device: torch.device):
    """Load a trained model and its stored image size from a checkpoint."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    img_size = ckpt.get("img_size", 224)
    model = CrackDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, img_size


@torch.no_grad()
def predict(model, image_path: str, img_size: int, device: torch.device) -> float:
    """Return the crack probability for a single image."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    transform = build_transforms(train=False, img_size=img_size)
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB"))
    tensor = tensor.unsqueeze(0).to(device)  # add batch dimension
    prob = model(tensor).item()
    return prob


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, img_size = load_model(args.checkpoint, device)

    prob = predict(model, args.image, img_size, device)
    label = 1 if prob >= args.threshold else 0
    label_name = "crack" if label == 1 else "no_crack"

    print(f"Image            : {args.image}")
    print(f"Crack probability: {prob:.4f}")
    print(f"Decision (>= {args.threshold:.2f}): {label} ({label_name})")


if __name__ == "__main__":
    main()
