"""Download and organise the Surface Crack Detection dataset.

Target layout (relative to the project root)::

    data/
        train/{crack,no_crack}/
        val/{crack,no_crack}/
        test/{crack,no_crack}/      # extra held-out set when available

Two sources are supported:

1. ``kaggle`` - download the Kaggle "Surface Crack Detection" dataset
   (``arunrk7/surface-crack-detection``) via ``kagglehub`` and split the flat
   ``Positive``/``Negative`` folders into train/val/test.
2. ``reference`` - reuse the already-split data shipped with the reference
   repo (``project-6__surface-crack-detection/data``), mapping
   ``positive -> crack`` and ``negative -> no_crack``.

With ``--source auto`` (the default) the script tries Kaggle first and falls
back to the reference repo on any failure.

Examples::

    python scripts/download_data.py                       # auto, symlink
    python scripts/download_data.py --source reference --method copy
    python scripts/download_data.py --source kaggle --dest data
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from typing import Dict, List, Optional

# Folder-name mapping from source datasets to the spec layout.
SRC_TO_DST: Dict[str, str] = {
    "positive": "crack",
    "negative": "no_crack",
    "crack": "crack",
    "no_crack": "no_crack",
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Project root = parent of this script's directory (crack_detection/).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Prepare the crack dataset.")
    p.add_argument("--source", choices=["auto", "kaggle", "reference"],
                   default="auto", help="Where to get the data from.")
    p.add_argument("--dest", type=str, default=os.path.join(PROJECT_ROOT, "data"),
                   help="Destination data directory.")
    p.add_argument("--method", choices=["symlink", "copy"], default="symlink",
                   help="Link or copy files into the destination layout.")
    p.add_argument("--reference_dir", type=str, default=None,
                   help="Path to the reference repo's data/ folder. "
                        "Auto-detected when omitted.")
    p.add_argument("--val_split", type=float, default=0.1,
                   help="Validation fraction (Kaggle source only).")
    p.add_argument("--test_split", type=float, default=0.1,
                   help="Test fraction (Kaggle source only).")
    p.add_argument("--seed", type=int, default=42, help="Shuffle seed.")
    return p.parse_args()


def _place(src: str, dst: str, method: str) -> None:
    """Place a single file at ``dst`` using symlink or copy."""
    if os.path.lexists(dst):
        return
    if method == "symlink":
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def _list_images(folder: str) -> List[str]:
    """Return sorted image filenames within ``folder``."""
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(IMAGE_EXTENSIONS))


# --------------------------------------------------------------------------- #
# Reference-repo source
# --------------------------------------------------------------------------- #
def find_reference_dir(explicit: Optional[str]) -> Optional[str]:
    """Locate the reference repo's ``data`` directory."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    repo = "project-6__surface-crack-detection"
    candidates += [
        os.path.join(PROJECT_ROOT, "..", repo, "data"),
        os.path.join(PROJECT_ROOT, repo, "data"),
        os.path.join(os.getcwd(), repo, "data"),
    ]
    for c in candidates:
        c = os.path.abspath(c)
        if os.path.isdir(c) and any(
            os.path.isdir(os.path.join(c, s)) for s in ("train", "val", "test")
        ):
            return c
    return None


def organize_from_reference(ref_dir: str, dest: str, method: str) -> None:
    """Build the spec layout from the already-split reference data."""
    print(f"[reference] source = {ref_dir}")
    for split in ("train", "val", "test"):
        split_src = os.path.join(ref_dir, split)
        if not os.path.isdir(split_src):
            continue
        for class_name in os.listdir(split_src):
            class_src = os.path.join(split_src, class_name)
            if not os.path.isdir(class_src):
                continue
            dst_name = SRC_TO_DST.get(class_name.lower())
            if dst_name is None:
                print(f"  ! skipping unrecognised class folder: {class_name}")
                continue
            class_dst = os.path.join(dest, split, dst_name)
            os.makedirs(class_dst, exist_ok=True)
            files = _list_images(class_src)
            for fname in files:
                _place(os.path.join(class_src, fname),
                       os.path.join(class_dst, fname), method)
            print(f"  {split}/{dst_name:<9}: {len(files):>6} images")


# --------------------------------------------------------------------------- #
# Kaggle source
# --------------------------------------------------------------------------- #
def organize_from_kaggle(dest: str, method: str, val_split: float,
                         test_split: float, seed: int) -> None:
    """Download from Kaggle and split into train/val/test."""
    import kagglehub  # raises ImportError if not installed

    print("[kaggle] downloading arunrk7/surface-crack-detection ...")
    path = kagglehub.dataset_download("arunrk7/surface-crack-detection")
    print(f"[kaggle] downloaded to {path}")

    # Find the Positive / Negative folders (case-insensitive, possibly nested).
    class_dirs: Dict[str, str] = {}
    for root, dirs, _ in os.walk(path):
        for d in dirs:
            if d.lower() in SRC_TO_DST:
                class_dirs[d.lower()] = os.path.join(root, d)
    if "positive" not in class_dirs or "negative" not in class_dirs:
        raise RuntimeError(
            f"Could not find Positive/Negative folders under {path}")

    rng = random.Random(seed)
    for src_name, src_path in class_dirs.items():
        dst_name = SRC_TO_DST[src_name]
        files = _list_images(src_path)
        rng.shuffle(files)
        n = len(files)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        partitions = {
            "test": files[:n_test],
            "val": files[n_test:n_test + n_val],
            "train": files[n_test + n_val:],
        }
        for split, split_files in partitions.items():
            class_dst = os.path.join(dest, split, dst_name)
            os.makedirs(class_dst, exist_ok=True)
            for fname in split_files:
                _place(os.path.join(src_path, fname),
                       os.path.join(class_dst, fname), method)
            print(f"  {split}/{dst_name:<9}: {len(split_files):>6} images")


def summarize(dest: str) -> None:
    """Print a count summary of the resulting layout."""
    print("\n[summary]")
    for split in ("train", "val", "test"):
        split_dir = os.path.join(dest, split)
        if not os.path.isdir(split_dir):
            continue
        for class_name in sorted(os.listdir(split_dir)):
            class_dir = os.path.join(split_dir, class_name)
            if os.path.isdir(class_dir):
                count = len(_list_images(class_dir))
                print(f"  {split}/{class_name:<9}: {count:>6} images")


def main() -> None:
    args = parse_args()
    os.makedirs(args.dest, exist_ok=True)

    if args.source in ("auto", "kaggle"):
        try:
            organize_from_kaggle(args.dest, args.method, args.val_split,
                                 args.test_split, args.seed)
            summarize(args.dest)
            return
        except Exception as exc:  # noqa: BLE001 - fall back on any failure
            if args.source == "kaggle":
                print(f"[error] Kaggle download failed: {exc}", file=sys.stderr)
                sys.exit(1)
            print(f"[auto] Kaggle unavailable ({exc}); "
                  f"falling back to reference repo.")

    ref_dir = find_reference_dir(args.reference_dir)
    if ref_dir is None:
        print("[error] Could not locate the reference repo's data/ folder. "
              "Clone https://github.com/jaeheonk817/"
              "project-6__surface-crack-detection next to this project, or "
              "pass --reference_dir.", file=sys.stderr)
        sys.exit(1)
    organize_from_reference(ref_dir, args.dest, args.method)
    summarize(args.dest)


if __name__ == "__main__":
    main()
