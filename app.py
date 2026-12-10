"""Streamlit web demo for the crack-detection model.

Drag-and-drop one or more images and the app shows, per image, the crack
probability and the binary decision (crack / no_crack).

Run::

    streamlit run app.py
    # then open the printed http://localhost:8501 URL in a browser.

The checkpoint path and decision threshold are configurable in the sidebar.
"""

from __future__ import annotations

import os
import sys

import streamlit as st
import torch
from PIL import Image

# Make src/ importable when run from the project root.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from dataset import build_transforms  # noqa: E402
from model import CrackDetector  # noqa: E402

DEFAULT_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "best.pth")


@st.cache_resource(show_spinner="Loading model...")
def load_model(checkpoint_path: str):
    """Load the model and its stored image size (cached across reruns)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    img_size = ckpt.get("img_size", 224)
    model = CrackDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, img_size


@torch.no_grad()
def predict(model, image: Image.Image, img_size: int) -> float:
    """Return the crack probability for a PIL image."""
    transform = build_transforms(train=False, img_size=img_size)
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    return float(model(tensor).item())


def main() -> None:
    st.set_page_config(page_title="Crack Detection", page_icon="🧱",
                       layout="centered")
    st.title("🧱 Crack Detection")
    st.caption("Drone-based building inspection · MobileNetV3-Small · binary "
               "crack / no_crack classifier")

    with st.sidebar:
        st.header("Settings")
        checkpoint_path = st.text_input("Checkpoint path", value=DEFAULT_CKPT)
        threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
        st.markdown("`probability ≥ threshold` → **crack**")

    if not os.path.isfile(checkpoint_path):
        st.error(f"Checkpoint not found: {checkpoint_path}\n\n"
                 "Train one with `python src/train.py` first.")
        st.stop()

    model, img_size = load_model(checkpoint_path)

    uploaded = st.file_uploader(
        "Upload image(s)", type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
    )
    if not uploaded:
        st.info("⬆️ Upload one or more surface images to run detection.")
        return

    for file in uploaded:
        image = Image.open(file)
        prob = predict(model, image, img_size)
        is_crack = prob >= threshold

        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.image(image, caption=file.name, use_container_width=True)
        with col_res:
            st.metric("Crack probability", f"{prob:.4f}")
            st.progress(min(max(prob, 0.0), 1.0))
            if is_crack:
                st.error(f"⚠️ CRACK detected (1) — p={prob:.2%}")
            else:
                st.success(f"✅ No crack (0) — p={prob:.2%}")
        st.divider()


if __name__ == "__main__":
    main()
