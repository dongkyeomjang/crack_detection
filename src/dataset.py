"""Dataset utilities for binary crack detection.

The :class:`CrackDataset` loads RGB images from a directory that is organised
into one sub-folder per class, e.g.::

    root/
        crack/        # or "positive" (label 1)
        no_crack/     # or "negative" (label 0)

The pre-processing pipeline matches the project specification:

1. Resize to 224x224.
2. Normalise pixels from the 0-255 integer range to the 0.0-1.0 float range
   (handled by ``torchvision.transforms.ToTensor``).
3. Training-only augmentation: random horizontal flip and random
   brightness/contrast jitter.

The folder names are matched case-insensitively against a small set of
aliases so the loader works both with the spec layout (``crack`` /
``no_crack``) and with the reference dataset layout (``positive`` /
``negative``).
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Folder names that map to the positive ("crack", label 1) class.
POSITIVE_ALIASES = {"crack", "cracked", "positive", "pos"}
# Folder names that map to the negative ("no crack", label 0) class.
NEGATIVE_ALIASES = {"no_crack", "nocrack", "no-crack", "negative", "neg"}

# Image extensions the loader will pick up.
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Spec image size.
DEFAULT_IMG_SIZE = 224


def build_transforms(train: bool, img_size: int = DEFAULT_IMG_SIZE) -> Callable:
    """Build the pre-processing transform pipeline.

    Args:
        train: When ``True`` the augmentation transforms (random horizontal
            flip and random brightness/contrast) are added on top of the base
            resize + normalise pipeline.
        img_size: Target square size for the resize step.

    Returns:
        A ``torchvision`` transform callable that maps a PIL image to a
        ``float32`` tensor of shape ``(3, img_size, img_size)`` with values in
        ``[0.0, 1.0]``.
    """
    steps: List[Callable] = [transforms.Resize((img_size, img_size))]
    if train:
        # Augmentation requested by the spec (training only).
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    # ToTensor converts HWC uint8 [0, 255] -> CHW float [0.0, 1.0].
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


def _label_for_folder(folder_name: str) -> Optional[int]:
    """Return the integer label for a class folder name, or ``None``.

    ``None`` means the folder is not a recognised class folder and should be
    skipped.
    """
    name = folder_name.strip().lower()
    if name in POSITIVE_ALIASES:
        return 1
    if name in NEGATIVE_ALIASES:
        return 0
    return None


class CrackDataset(Dataset):
    """Binary crack-detection image dataset.

    Args:
        root_dir: Directory containing one sub-folder per class.
        train: Whether to apply training augmentation. Pass ``False`` for the
            validation/test/inference pipeline.
        img_size: Square resize target (default 224).
        transform: Optional custom transform. When provided it overrides the
            ``train``/``img_size`` driven default pipeline.
        limit_per_class: Optional cap on the number of images loaded per class.
            Useful for fast smoke tests; ``None`` loads everything.

    Each item is a tuple ``(image_tensor, label)`` where ``image_tensor`` has
    shape ``(3, img_size, img_size)`` and ``label`` is a scalar ``float32``
    tensor (``1.0`` for crack, ``0.0`` for no-crack) suitable for ``BCELoss``.
    """

    def __init__(
        self,
        root_dir: str,
        train: bool = False,
        img_size: int = DEFAULT_IMG_SIZE,
        transform: Optional[Callable] = None,
        limit_per_class: Optional[int] = None,
    ) -> None:
        self.root_dir = root_dir
        self.train = train
        self.img_size = img_size
        self.transform = transform or build_transforms(train, img_size)

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

        self.samples: List[Tuple[str, int]] = []
        self.class_to_idx = {"no_crack": 0, "crack": 1}

        found_classes = []
        for entry in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, entry)
            if not os.path.isdir(class_dir):
                continue
            label = _label_for_folder(entry)
            if label is None:
                continue
            found_classes.append(entry)
            files = sorted(
                f
                for f in os.listdir(class_dir)
                if f.lower().endswith(IMAGE_EXTENSIONS)
            )
            if limit_per_class is not None:
                files = files[:limit_per_class]
            for fname in files:
                self.samples.append((os.path.join(class_dir, fname), label))

        if not self.samples:
            raise RuntimeError(
                f"No class folders with images found under {root_dir!r}. "
                f"Expected sub-folders named one of "
                f"{sorted(POSITIVE_ALIASES | NEGATIVE_ALIASES)}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        # Always decode as RGB so grayscale / palette images become 3 channels.
        with Image.open(path) as img:
            image = img.convert("RGB")
        tensor = self.transform(image)
        return tensor, torch.tensor(label, dtype=torch.float32)

    @property
    def labels(self) -> List[int]:
        """List of integer labels aligned with ``self.samples`` order."""
        return [label for _, label in self.samples]
