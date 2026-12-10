"""단일 이미지 데이터셋으로부터 합성 시계열 쌍을 생성한다.

같은 위치를 두 시점에 촬영한 것처럼 보이는 (t0, t1) 쌍을 기존
no_crack 이미지에서 합성한다:

- **label 0 (변화 없음)**: t0 = 원본, t1 = 같은 이미지에 재촬영 차이 모사
  (밝기/대비/미세 이동/미세 회전) 적용.
- **label 1 (크랙 발생)**: t0 = 원본, t1 = 같은 이미지에 절차적 크랙
  (랜덤워크 기반의 어두운 균열선) 합성 + 재촬영 차이 모사.

두 시점이 "같은 배경"을 공유하므로 모델은 배경 차이가 아니라 크랙
발생이라는 변화 자체를 배우게 된다. 결과물은 이미지 쌍 디렉토리와
:mod:`pair_dataset` 형식의 매니페스트 CSV.

사용 예::

    python scripts/make_synthetic_pairs.py \
        --source_dir data/train/no_crack --out_dir data/pairs_synth/train \
        --num_pairs 2000

    python scripts/make_synthetic_pairs.py \
        --source_dir data/val/no_crack --out_dir data/pairs_synth/val \
        --num_pairs 400
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Synthesise temporal (t0, t1) crack pairs.")
    p.add_argument("--source_dir", type=str, required=True,
                   help="원본 no_crack 이미지 디렉토리.")
    p.add_argument("--out_dir", type=str, required=True,
                   help="쌍 이미지와 manifest.csv를 저장할 디렉토리.")
    p.add_argument("--num_pairs", type=int, default=2000,
                   help="생성할 총 쌍 수 (label 0/1 반반).")
    p.add_argument("--seed", type=int, default=42, help="랜덤 시드.")
    return p.parse_args()


def recapture_jitter(img: Image.Image, rng: random.Random) -> Image.Image:
    """재촬영 시 자연스럽게 생기는 차이(조명/미세 정렬 오차)를 모사한다."""
    # 밝기/대비 변화 (조명 차이).
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    # 미세 이동 + 회전 (촬영 위치가 완전히 같지 않음). 회전으로 생기는
    # 모서리 빈 영역은 중앙 크롭 후 원래 크기로 리사이즈해 제거한다.
    w, h = img.size
    angle = rng.uniform(-2.0, 2.0)
    dx, dy = rng.randint(-4, 4), rng.randint(-4, 4)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False,
                     translate=(dx, dy))
    margin_x, margin_y = int(w * 0.06), int(h * 0.06)
    img = img.crop((margin_x, margin_y, w - margin_x, h - margin_y))
    img = img.resize((w, h), Image.BILINEAR)
    # 살짝 다른 초점을 모사하는 약한 블러 (가끔만).
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return img


def draw_crack(img: Image.Image, rng: random.Random) -> Image.Image:
    """절차적 크랙(랜덤워크 균열선)을 이미지에 합성한다.

    어두운 지그재그 폴리라인을 두께를 바꿔가며 여러 겹 그리고, 확률적으로
    분기(branch)를 추가한 뒤 살짝 블러를 줘 실제 균열처럼 배경에 스며들게
    한다.
    """
    img = img.convert("RGB")
    w, h = img.size
    # 크랙 레이어를 알파 채널과 함께 별도로 그린 뒤 합성.
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def walk(x: float, y: float, angle: float, length: int,
             width: int) -> List[Tuple[float, float]]:
        """지그재그 랜덤워크 경로를 생성하고 그린다. 끝점 목록 반환."""
        points = [(x, y)]
        for _ in range(length):
            angle += rng.uniform(-0.5, 0.5)  # 방향을 조금씩 튼다
            step = rng.uniform(2.0, 5.0)
            x += step * math.cos(angle)
            y += step * math.sin(angle)
            points.append((x, y))
        # 균열 중심은 진하고 가장자리로 갈수록 옅어지도록 겹쳐 그린다.
        shade = rng.randint(15, 60)
        for k in range(width, 0, -1):
            alpha = int(255 * (0.35 + 0.5 * (width - k + 1) / width))
            draw.line(points, fill=(shade, shade, shade, alpha), width=k)
        return points

    # 본 균열: 화면 밖으로 바로 빠져나가지 않도록 안쪽에서 시작.
    start_x = rng.uniform(0.25, 0.75) * w
    start_y = rng.uniform(0.25, 0.75) * h
    main_angle = rng.uniform(0, 2 * math.pi)
    main_len = rng.randint(int(0.15 * (w + h) / 2), int(0.45 * (w + h) / 2))
    main_width = rng.randint(1, 3)
    points = walk(start_x, start_y, main_angle, main_len, main_width)

    # 확률적 분기 1~2개: 본 균열 중간에서 갈라져 나간다.
    for _ in range(rng.randint(0, 2)):
        bx, by = points[rng.randint(len(points) // 4, len(points) - 1)]
        walk(bx, by, rng.uniform(0, 2 * math.pi), main_len // 2,
             max(1, main_width - 1))

    # 균열 경계를 부드럽게 해 배경과 자연스럽게 섞는다.
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.6))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    sources = sorted(
        os.path.join(args.source_dir, f)
        for f in os.listdir(args.source_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS))
    if not sources:
        raise RuntimeError(f"No images found in {args.source_dir}")

    pairs_dir = os.path.join(args.out_dir, "images")
    os.makedirs(pairs_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.csv")

    rows = []
    for i in range(args.num_pairs):
        label = i % 2  # label 0/1 반반
        src_path = rng.choice(sources)
        with Image.open(src_path) as img:
            base = img.convert("RGB")

        t0 = recapture_jitter(base.copy(), rng)
        t1 = base.copy()
        if label == 1:
            t1 = draw_crack(t1, rng)
        t1 = recapture_jitter(t1, rng)

        name = f"pair_{i:05d}"
        path_t0 = os.path.join(pairs_dir, f"{name}_t0.jpg")
        path_t1 = os.path.join(pairs_dir, f"{name}_t1.jpg")
        t0.save(path_t0, quality=92)
        t1.save(path_t1, quality=92)
        rows.append((os.path.relpath(path_t0, args.out_dir),
                     os.path.relpath(path_t1, args.out_dir), label))
        if (i + 1) % 200 == 0:
            print(f"[gen] {i + 1}/{args.num_pairs} pairs")

    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_t0", "image_t1", "label"])
        writer.writerows(rows)

    n_pos = sum(1 for _, _, l in rows if l == 1)
    print(f"[done] {len(rows)} pairs ({n_pos} crack / {len(rows) - n_pos} "
          f"no_change) -> {manifest_path}")


if __name__ == "__main__":
    main()
