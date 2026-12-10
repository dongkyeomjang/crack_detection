"""석탑(파고다) 모형의 손상 전/후 촬영본으로 쌍 매니페스트를 만든다.

실제 도메인 검증용 스크립트다. 촬영이 끝나면 이 스크립트 한 번으로
학습/평가에 바로 쓸 수 있는 매니페스트가 생성된다.

기대하는 입력 레이아웃 (``--raw_dir``)::

    data/pagoda_raw/
      scene01/            # 하나의 촬영 위치(각도/거리 고정)
        before/  IMG_001.jpg IMG_002.jpg ...   # 손상 전 여러 장
        after/   IMG_010.jpg IMG_011.jpg ...   # 손상 후 여러 장
      scene02/
        before/ ...
        after/  ...

``before``/``after`` 대신 ``t0``/``t1``, ``normal``/``damaged`` 폴더 이름도
인식한다.

생성되는 쌍:

- **양성(label=1)**: ``before`` x ``after`` 조합 — 실제 손상 발생.
- **음성(label=0)**: 같은 상태 안에서의 서로 다른 촬영본 조합
  (``before_i`` x ``before_j``, ``after_i`` x ``after_j``) — 조명/미세 위치
  차이만 있고 구조 변화는 없는 쌍. 이 음성 쌍이 있어야 "촬영 조건 차이"를
  변화로 오판하지 않는지 검증할 수 있다.

상태별로 1장씩만 촬영했다면 음성 쌍을 만들 수 없으므로,
``--synth_negatives``로 밝기/미세 이동을 준 복제본을 만들어 음성 쌍을
구성할 수 있다(어디까지나 임시 방편이며, 실제 재촬영본이 훨씬 낫다).

분할은 **장면(scene) 단위**로 한다. 같은 장면의 쌍이 학습과 평가에 동시에
들어가면 성능이 부풀려지기 때문이다.

사용 예::

    python scripts/make_pagoda_pairs.py --raw_dir data/pagoda_raw \
        --out_dir data/pairs_pagoda --val_ratio 0.0 --test_ratio 1.0

    # 전량 평가용 매니페스트 하나만 만들기 (도메인 검증 시나리오)
    python scripts/make_pagoda_pairs.py --raw_dir data/pagoda_raw \
        --out_dir data/pairs_pagoda --single_manifest
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from itertools import combinations, product
from typing import Dict, List, Tuple

from PIL import Image, ImageEnhance

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
BEFORE_NAMES = ("before", "t0", "normal", "pre", "intact")
AFTER_NAMES = ("after", "t1", "damaged", "post", "crack")


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Build pagoda before/after pair manifests.")
    p.add_argument("--raw_dir", type=str, default="data/pagoda_raw",
                   help="장면별 before/after 폴더가 있는 최상위 디렉토리.")
    p.add_argument("--out_dir", type=str, default="data/pairs_pagoda",
                   help="매니페스트를 쓸 디렉토리.")
    p.add_argument("--val_ratio", type=float, default=0.0,
                   help="검증에 배정할 장면 비율.")
    p.add_argument("--test_ratio", type=float, default=1.0,
                   help="평가에 배정할 장면 비율 (나머지는 학습).")
    p.add_argument("--single_manifest", action="store_true",
                   help="분할 없이 manifest.csv 하나만 생성.")
    p.add_argument("--max_pos_per_scene", type=int, default=40,
                   help="장면당 양성 쌍 상한.")
    p.add_argument("--max_neg_per_scene", type=int, default=40,
                   help="장면당 음성 쌍 상한.")
    p.add_argument("--include_reverse", action="store_true",
                   help="(after, before) 순서의 양성 쌍도 추가.")
    p.add_argument("--synth_negatives", action="store_true",
                   help="상태별 촬영본이 1장뿐일 때 밝기/미세 이동 복제본을 "
                        "만들어 음성 쌍을 구성.")
    p.add_argument("--seed", type=int, default=42, help="랜덤 시드.")
    return p.parse_args()


def list_images(folder: str) -> List[str]:
    """폴더 안의 이미지 파일 경로를 정렬해 반환한다."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name) for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS)


def find_state_dir(scene_dir: str, names: Tuple[str, ...]) -> str:
    """``before``/``after``에 해당하는 하위 폴더를 이름 후보로 찾는다."""
    for entry in sorted(os.listdir(scene_dir)):
        if entry.lower() in names and os.path.isdir(
                os.path.join(scene_dir, entry)):
            return os.path.join(scene_dir, entry)
    return ""


def collect_scenes(raw_dir: str) -> Dict[str, Dict[str, List[str]]]:
    """장면별 before/after 이미지 목록을 수집한다."""
    if not os.path.isdir(raw_dir):
        raise SystemExit(
            f"raw_dir not found: {raw_dir}\n"
            "촬영 데이터를 docs/PAGODA_PAIR_PROTOCOL.md의 레이아웃대로 "
            "배치한 뒤 다시 실행하세요.")
    scenes: Dict[str, Dict[str, List[str]]] = {}
    for scene in sorted(os.listdir(raw_dir)):
        scene_dir = os.path.join(raw_dir, scene)
        if not os.path.isdir(scene_dir) or scene.startswith("."):
            continue
        before_dir = find_state_dir(scene_dir, BEFORE_NAMES)
        after_dir = find_state_dir(scene_dir, AFTER_NAMES)
        before, after = list_images(before_dir), list_images(after_dir)
        if not before or not after:
            print(f"[skip] {scene}: before={len(before)} after={len(after)} "
                  "(both states required)")
            continue
        scenes[scene] = {"before": before, "after": after}
    if not scenes:
        raise SystemExit(f"No usable scenes under {raw_dir}")
    return scenes


def make_augmented_copy(path: str, out_dir: str, rng: random.Random) -> str:
    """밝기/미세 이동을 준 복제본을 저장하고 그 경로를 반환한다."""
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{name}_aug.jpg")
    if os.path.isfile(out_path):
        return out_path
    with Image.open(path) as img:
        image = img.convert("RGB")
        w, h = image.size
        dx = rng.randint(-int(w * 0.01) - 1, int(w * 0.01) + 1)
        dy = rng.randint(-int(h * 0.01) - 1, int(h * 0.01) + 1)
        # 이동 후 검은 테두리가 남지 않도록 이동량만큼 잘라낸다.
        shifted = image.transform(
            (w, h), Image.AFFINE, (1, 0, dx, 0, 1, dy),
            resample=Image.BILINEAR)
        pad = max(abs(dx), abs(dy)) + 1
        shifted = shifted.crop((pad, pad, w - pad, h - pad))
        factor = rng.uniform(0.85, 1.15)
        ImageEnhance.Brightness(shifted).enhance(factor).save(
            out_path, quality=95)
    return out_path


def build_scene_pairs(scene: str, images: Dict[str, List[str]],
                      args: argparse.Namespace,
                      rng: random.Random) -> List[Tuple[str, str, int]]:
    """한 장면에서 양성/음성 쌍 목록을 만든다."""
    before, after = images["before"], images["after"]

    positives = [(b, a, 1) for b, a in product(before, after)]
    if args.include_reverse:
        positives += [(a, b, 1) for b, a in product(before, after)]
    rng.shuffle(positives)
    positives = positives[:args.max_pos_per_scene]

    negatives: List[Tuple[str, str, int]] = []
    for state_images in (before, after):
        negatives += [(x, y, 0) for x, y in combinations(state_images, 2)]

    if not negatives and args.synth_negatives:
        aug_dir = os.path.join(os.path.dirname(before[0]), "_aug")
        for src in before + after:
            negatives.append((src, make_augmented_copy(src, aug_dir, rng), 0))
        print(f"[synth] {scene}: 상태별 촬영본이 1장뿐이라 증강 복제본으로 "
              f"음성 쌍 {len(negatives)}개 생성")
    rng.shuffle(negatives)
    negatives = negatives[:args.max_neg_per_scene]

    if not negatives:
        print(f"[warn] {scene}: 음성 쌍 없음 (같은 상태를 2장 이상 찍거나 "
              "--synth_negatives 사용)")
    return positives + negatives


def split_scenes(scenes: List[str], args: argparse.Namespace
                 ) -> Dict[str, List[str]]:
    """장면 목록을 train/val/test로 나눈다 (장면 단위, 누수 방지)."""
    rng = random.Random(args.seed)
    shuffled = sorted(scenes)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(n * args.test_ratio))
    n_val = int(round(n * args.val_ratio))
    n_test = min(n_test, n)
    n_val = min(n_val, n - n_test)
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def write_manifest(path: str, rows: List[Tuple[str, str, int]]) -> None:
    """쌍 목록을 매니페스트 CSV로 저장한다 (경로는 절대 경로)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_t0", "image_t1", "label"])
        for t0, t1, label in rows:
            writer.writerow([os.path.abspath(t0), os.path.abspath(t1), label])


def summarise(name: str, rows: List[Tuple[str, str, int]]) -> None:
    """분할별 쌍 개수를 출력한다."""
    n_pos = sum(1 for *_, label in rows if label == 1)
    print(f"  {name:<6}: {len(rows):>5} pairs (crack={n_pos}, "
          f"no_change={len(rows) - n_pos})")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    scenes = collect_scenes(args.raw_dir)
    print(f"[scan] {len(scenes)} scene(s) under {args.raw_dir}")
    for scene, images in scenes.items():
        print(f"  {scene}: before={len(images['before'])} "
              f"after={len(images['after'])}")

    per_scene = {scene: build_scene_pairs(scene, images, args, rng)
                 for scene, images in scenes.items()}

    if args.single_manifest:
        rows = [row for scene in sorted(per_scene) for row in per_scene[scene]]
        path = os.path.join(args.out_dir, "manifest.csv")
        write_manifest(path, rows)
        print("\n[done] single manifest")
        summarise("all", rows)
        print(f"  -> {path}")
        return

    splits = split_scenes(list(per_scene), args)
    print("\n[done] scene-level split")
    for split_name in ("train", "val", "test"):
        scene_names = splits[split_name]
        rows = [row for scene in scene_names for row in per_scene[scene]]
        if not rows:
            continue
        path = os.path.join(args.out_dir, split_name, "manifest.csv")
        write_manifest(path, rows)
        summarise(split_name, rows)
        print(f"          scenes={scene_names}")
        print(f"          -> {path}")


if __name__ == "__main__":
    main()
