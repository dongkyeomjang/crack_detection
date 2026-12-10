"""시계열 쌍 기반 크랙 변화 탐지 추론 스크립트.

사용 예::

    # 단일 쌍 추론
    python src/inference_pair.py --image_t0 site01_before.jpg \
        --image_t1 site01_after.jpg --checkpoint checkpoints/best_pair.pth

    # 매니페스트 CSV로 여러 쌍 일괄 추론 (label 컬럼은 없어도 됨)
    python src/inference_pair.py --pairs data/pairs_test.csv \
        --checkpoint checkpoints/best_pair.pth

각 쌍에 대해 크랙 발생(변화) 확률과 임계값(기본: 체크포인트에 저장된
검증셋 보정값) 기준 이진 판정
(crack / no_change)을 출력한다. 기본적으로 CPU에서 동작하므로 GPU가
필요 없다.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_dataset import PairTransform, load_pair_manifest  # noqa: E402
from siamese_model import build_from_checkpoint  # noqa: E402
from train import resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Run pair-based crack change detection.")
    p.add_argument("--image_t0", type=str, default=None,
                   help="이전 시점 이미지 경로 (단일 쌍 모드).")
    p.add_argument("--image_t1", type=str, default=None,
                   help="이후 시점 이미지 경로 (단일 쌍 모드).")
    p.add_argument("--pairs", type=str, default=None,
                   help="쌍 매니페스트 CSV 경로 (일괄 모드, "
                        "image_t0/image_t1 컬럼 필수, label은 선택).")
    p.add_argument("--checkpoint", type=str,
                   default="checkpoints/best_pair.pth",
                   help="학습된 쌍 모델 체크포인트 경로.")
    p.add_argument("--threshold", type=str, default="ckpt",
                   help="크랙(변화) 판정 임계값. 'ckpt'면 체크포인트에 "
                        "저장된 검증셋 보정값(없으면 0.5), 숫자면 그 값.")
    p.add_argument("--device", type=str, default="cpu",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="연산 디바이스 (기본 CPU).")
    args = p.parse_args()

    single = args.image_t0 is not None or args.image_t1 is not None
    if single and (args.image_t0 is None or args.image_t1 is None):
        p.error("--image_t0 and --image_t1 must be given together.")
    if single == (args.pairs is not None):
        p.error("Give either --image_t0/--image_t1 or --pairs (not both).")
    return args


def load_model(checkpoint_path: str, device: torch.device):
    """학습된 쌍 모델을 체크포인트에서 로드한다.

    체크포인트에 기록된 아키텍처(``gap``/``spatial``)를 그대로 복원하므로
    두 모델 어느 쪽이든 같은 명령으로 추론할 수 있다.

    Returns:
        ``(model, img_size, ckpt_threshold)``.
    """
    model, ckpt = build_from_checkpoint(checkpoint_path, device)
    return model, ckpt.get("img_size", 224), float(ckpt.get("threshold", 0.5))


@torch.no_grad()
def predict_pair(model, path_t0: str, path_t1: str, img_size: int,
                 device: torch.device) -> float:
    """이미지 쌍 하나에 대한 크랙 발생(변화) 확률을 반환한다."""
    for path in (path_t0, path_t1):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image not found: {path}")
    transform = PairTransform(train=False, img_size=img_size)
    with Image.open(path_t0) as img:
        image_t0 = img.convert("RGB")
    with Image.open(path_t1) as img:
        image_t1 = img.convert("RGB")
    tensor_t0, tensor_t1 = transform(image_t0, image_t1)
    tensor_t0 = tensor_t0.unsqueeze(0).to(device)  # 배치 차원 추가
    tensor_t1 = tensor_t1.unsqueeze(0).to(device)
    return float(model(tensor_t0, tensor_t1).item())


def report(path_t0: str, path_t1: str, prob: float, threshold: float,
           label: Optional[int] = None) -> None:
    """쌍 하나의 판정 결과를 출력한다."""
    pred = 1 if prob >= threshold else 0
    pred_name = "crack" if pred == 1 else "no_change"
    line = (f"t0={os.path.basename(path_t0)}  "
            f"t1={os.path.basename(path_t1)}  "
            f"p={prob:.4f}  -> {pred} ({pred_name})")
    if label is not None:
        mark = "O" if pred == label else "X"
        line += f"  [label={label} {mark}]"
    print(line)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, img_size, ckpt_threshold = load_model(args.checkpoint, device)
    threshold = (ckpt_threshold if args.threshold == "ckpt"
                 else float(args.threshold))

    if args.pairs:
        pairs = load_pair_manifest(args.pairs, require_label=False)
    else:
        pairs = [(args.image_t0, args.image_t1, None)]

    print(f"[inference] {len(pairs)} pair(s) | threshold={threshold:.2f} "
          f"| checkpoint={args.checkpoint}")
    results: List[Tuple[float, Optional[int]]] = []
    for path_t0, path_t1, label in pairs:
        prob = predict_pair(model, path_t0, path_t1, img_size, device)
        report(path_t0, path_t1, prob, threshold, label)
        results.append((prob, label))

    # 매니페스트에 label이 있으면 간단한 정확도 요약을 덧붙인다.
    labelled = [(p, l) for p, l in results if l is not None]
    if labelled:
        correct = sum(1 for p, l in labelled
                      if (1 if p >= threshold else 0) == l)
        print(f"[summary] accuracy: {correct}/{len(labelled)} "
              f"({correct / len(labelled):.2%})")


if __name__ == "__main__":
    main()
