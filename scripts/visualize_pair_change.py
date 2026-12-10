"""쌍 기반 변화 탐지 결과를 히트맵으로 시각화한다 (spatial 아키텍처 전용).

공간 특징맵 차분 모델은 위치별 변화 로짓맵을 내부적으로 계산하므로,
"어디가 달라졌는지"를 그림으로 확인할 수 있다. 실제 도메인(석탑 모형)
검증 시 모델이 균열을 봤는지, 아니면 조명/그림자를 본 것인지 판별하는 데
쓴다.

사용 예::

    # 매니페스트에서 확률이 높은 순으로 6쌍 시각화
    python scripts/visualize_pair_change.py \
        --pairs data/pairs_real/test/manifest.csv \
        --checkpoint checkpoints/best_pair_spatial.pth \
        --num 6 --output logs/pair_change_map.png

    # 특정 쌍 하나
    python scripts/visualize_pair_change.py --image_t0 before.jpg \
        --image_t1 after.jpg --checkpoint checkpoints/best_pair_spatial.pth
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pair_dataset import PairTransform, load_pair_manifest  # noqa: E402
from siamese_model import build_from_checkpoint  # noqa: E402
from train import resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Visualise pair change-detection heatmaps.")
    p.add_argument("--pairs", type=str, default=None,
                   help="쌍 매니페스트 CSV (일괄 모드).")
    p.add_argument("--image_t0", type=str, default=None, help="t0 이미지.")
    p.add_argument("--image_t1", type=str, default=None, help="t1 이미지.")
    p.add_argument("--checkpoint", type=str,
                   default="checkpoints/best_pair_spatial.pth",
                   help="spatial 아키텍처 체크포인트.")
    p.add_argument("--num", type=int, default=6,
                   help="일괄 모드에서 그릴 쌍 개수.")
    p.add_argument("--select", type=str, default="top",
                   choices=["top", "first", "errors"],
                   help="top=확률 높은 순, first=매니페스트 순서, "
                        "errors=오답 우선 (label 필요).")
    p.add_argument("--tap", type=str, default="fine",
                   choices=["fused", "fine", "mid", "coarse"],
                   help="어느 스케일의 변화맵을 그릴지. fine(기본)=가장 "
                        "해상도 높은 탭(28x28)으로 미세 균열 위치가 가장 "
                        "또렷하다. fused=전 스케일 평균.")
    p.add_argument("--raw_scale", action="store_true",
                   help="표시용 대비 정규화를 끄고 확률값 0-1 그대로 표시.")
    p.add_argument("--output", type=str, default="logs/pair_change_map.png",
                   help="저장할 PNG 경로.")
    p.add_argument("--device", type=str, default="cpu",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="연산 디바이스.")
    args = p.parse_args()
    if (args.pairs is None) == (args.image_t0 is None):
        p.error("Give either --pairs or --image_t0/--image_t1.")
    if args.image_t0 and not args.image_t1:
        p.error("--image_t0 and --image_t1 must be given together.")
    return args


def stretch(heat: np.ndarray) -> np.ndarray:
    """표시용 대비 정규화 (2-98 백분위 스트레치).

    변화 확률은 대개 0.4-0.6의 좁은 구간에 몰려 있어 그대로 그리면 어디가
    변했는지 보이지 않는다. 순위 정보는 보존한 채 대비만 늘린다.
    """
    lo, hi = np.percentile(heat, [2, 98])
    if hi - lo < 1e-6:
        return np.zeros_like(heat)
    return np.clip((heat - lo) / (hi - lo), 0.0, 1.0)


def compute_heat(model, t0: torch.Tensor, t1: torch.Tensor, tap: str,
                 img_size: int) -> np.ndarray:
    """선택한 스케일의 변화맵을 입력 해상도로 올려 반환한다."""
    if tap == "fused":
        return model.change_heatmap(t0, t1)[0].cpu().numpy()
    index = {"fine": 0, "mid": 1, "coarse": 2}[tap]
    maps = model.change_logit_maps(t0, t1)
    index = min(index, len(maps) - 1)
    heat = torch.sigmoid(maps[index])
    heat = torch.nn.functional.interpolate(
        heat, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return heat[0, 0].cpu().numpy()


def load_tensors(path_t0: str, path_t1: str, img_size: int):
    """쌍 이미지를 모델 입력 텐서로 변환한다."""
    transform = PairTransform(train=False, img_size=img_size)
    with Image.open(path_t0) as img:
        image_t0 = img.convert("RGB")
    with Image.open(path_t1) as img:
        image_t1 = img.convert("RGB")
    t0, t1 = transform(image_t0, image_t1)
    return t0.unsqueeze(0), t1.unsqueeze(0)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, ckpt = build_from_checkpoint(args.checkpoint, device)
    if not hasattr(model, "change_heatmap"):
        raise SystemExit(
            f"{args.checkpoint} is a '{ckpt.get('arch')}' model; heatmaps "
            "need the spatial architecture (train with --arch spatial).")
    img_size = ckpt.get("img_size", 224)
    threshold = float(ckpt.get("threshold", 0.5))

    if args.pairs:
        pairs = load_pair_manifest(args.pairs, require_label=False)
    else:
        pairs = [(args.image_t0, args.image_t1, None)]

    # 먼저 전체 확률을 구해 어떤 쌍을 그릴지 고른다.
    scored = []
    for path_t0, path_t1, label in pairs:
        t0, t1 = load_tensors(path_t0, path_t1, img_size)
        with torch.no_grad():
            prob = float(model(t0.to(device), t1.to(device)).item())
        scored.append((prob, path_t0, path_t1, label))

    if args.select == "top":
        scored.sort(key=lambda r: r[0], reverse=True)
    elif args.select == "errors":
        scored = [r for r in scored if r[3] is not None]
        scored.sort(key=lambda r: abs((1 if r[0] >= threshold else 0) - r[3]),
                    reverse=True)
    chosen = scored[:max(1, args.num)]

    fig, axes = plt.subplots(len(chosen), 3,
                             figsize=(9, 3.1 * len(chosen)), squeeze=False)
    for row, (prob, path_t0, path_t1, label) in enumerate(chosen):
        t0, t1 = load_tensors(path_t0, path_t1, img_size)
        with torch.no_grad():
            heat = compute_heat(model, t0.to(device), t1.to(device),
                                args.tap, img_size)
        if not args.raw_scale:
            heat = stretch(heat)
        img_t0 = t0[0].permute(1, 2, 0).numpy()
        img_t1 = t1[0].permute(1, 2, 0).numpy()

        axes[row][0].imshow(img_t0)
        axes[row][0].set_title("t0", fontsize=10)
        axes[row][1].imshow(img_t1)
        pred = 1 if prob >= threshold else 0
        title = f"t1  |  p={prob:.3f} -> {'crack' if pred else 'no_change'}"
        if label is not None:
            title += f"  [label={label} {'O' if pred == label else 'X'}]"
        axes[row][1].set_title(title, fontsize=10)
        axes[row][2].imshow(img_t1)
        axes[row][2].imshow(heat, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        scale_note = "raw p" if args.raw_scale else "contrast-stretched"
        axes[row][2].set_title(f"change heatmap ({args.tap}, {scale_note})",
                               fontsize=10)
        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
    print(f"[saved] {args.output} ({len(chosen)} pair(s), "
          f"threshold={threshold:.2f})")


if __name__ == "__main__":
    main()
