"""Zenodo Multi-temporal Crack Segmentation 데이터셋을 시계열 쌍으로 변환한다.

데이터셋(zenodo.org/records/15187675)은 콘크리트 슬래브의 같은 위치를
32시점 연속 촬영한 시퀀스(``multi_image_XXXX.npy``, (32,128,128,3))와
시점별 균열 마스크(``multi_target_XXXX.npy``, (32,128,128,1))로 구성된다.

각 시퀀스에서 (t_i, t_j) (i < j) 조합을 뽑아 마스크로 label을 부여한다:

- **label 1 (크랙 발생)**: t_i 마스크가 사실상 비어 있고 t_j 마스크에
  유의미한 균열 픽셀이 있는 쌍.
- **label 0 (변화 없음)**: 두 시점의 균열 픽셀 수 차이가 무시할 수준인 쌍
  (둘 다 균열 없음, 또는 균열이 그대로인 경우).

전체를 풀면 17.8GB라 디스크에 맞지 않으므로, zip에서 시퀀스를 배치
단위로 추출해 JPEG 쌍으로 변환한 뒤 npy를 즉시 삭제하는 스트리밍
방식으로 동작한다. 결과물은 :mod:`pair_dataset` 형식의 매니페스트 CSV.

사용 예::

    python scripts/convert_multitemporal_pairs.py \
        --zip data/multitemporal/crackseq_patches.zip \
        --out_dir data/pairs_real
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np
from PIL import Image

# zip 내부 경로 형식.
IMG_MEMBER = "data/multi-temporal/images/multi_image_{sid}.npy"
TGT_MEMBER = "data/multi-temporal/targets/multi_target_{sid}.npy"
SPLIT_MEMBER = "data/train_val_test_split.json"

# label 판정 기준 (128x128 패치 기준 균열 픽셀 수).
EMPTY_MAX_PX = 5      # 이 이하면 "균열 없음"으로 간주
CRACK_MIN_PX = 50     # 이 이상이어야 "유의미한 균열"로 간주
STABLE_MAX_DIFF = 5   # 두 시점 차이가 이 이하면 "변화 없음"
MIN_TIME_GAP = 4      # 쌍의 최소 시점 간격


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Convert the multi-temporal crack dataset to pairs.")
    p.add_argument("--zip", dest="zip_path", type=str, required=True,
                   help="crackseq_patches.zip 경로.")
    p.add_argument("--out_dir", type=str, required=True,
                   help="분할별 쌍 이미지/매니페스트 출력 루트.")
    p.add_argument("--batch_size", type=int, default=40,
                   help="한 번에 추출할 시퀀스 수 (디스크 사용량 제어).")
    p.add_argument("--pairs_per_seq", type=int, default=2,
                   help="시퀀스당 label별 최대 쌍 수.")
    p.add_argument("--seed", type=int, default=42, help="랜덤 시드.")
    return p.parse_args()


def extract_members(zip_path: str, members: List[str], dest: str) -> None:
    """zip에서 지정 멤버들만 추출한다 (없는 멤버는 무시)."""
    subprocess.run(["unzip", "-o", "-q", zip_path, *members, "-d", dest],
                   check=False, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def choose_pairs(counts: List[int], pairs_per_label: int,
                 rng: random.Random) -> List[Tuple[int, int, int]]:
    """시점별 균열 픽셀 수로부터 (i, j, label) 쌍 후보를 고른다."""
    n = len(counts)
    crack_candidates = [
        (i, j) for i in range(n) for j in range(i + MIN_TIME_GAP, n)
        if counts[i] <= EMPTY_MAX_PX and counts[j] >= CRACK_MIN_PX]
    stable_candidates = [
        (i, j) for i in range(n) for j in range(i + MIN_TIME_GAP, n)
        if abs(counts[j] - counts[i]) <= STABLE_MAX_DIFF]

    chosen: List[Tuple[int, int, int]] = []
    if crack_candidates:
        for i, j in rng.sample(crack_candidates,
                               min(pairs_per_label, len(crack_candidates))):
            chosen.append((i, j, 1))
    if stable_candidates:
        for i, j in rng.sample(stable_candidates,
                               min(pairs_per_label, len(stable_candidates))):
            chosen.append((i, j, 0))
    return chosen


def to_jpeg(frame: np.ndarray, path: str) -> None:
    """(128,128,3) float [0,1] 프레임을 JPEG로 저장한다."""
    arr = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=92)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    # 공식 분할 정보를 zip에서 읽는다.
    with tempfile.TemporaryDirectory() as tmp:
        extract_members(args.zip_path, [SPLIT_MEMBER], tmp)
        with open(os.path.join(tmp, SPLIT_MEMBER)) as f:
            split = json.load(f)

    split_names = {"train": "train", "validation": "val", "test": "test"}
    writers = {}
    files = {}
    totals = {name: [0, 0] for name in split_names.values()}
    for src_name, out_name in split_names.items():
        out_split = os.path.join(args.out_dir, out_name)
        os.makedirs(os.path.join(out_split, "images"), exist_ok=True)
        f = open(os.path.join(out_split, "manifest.csv"), "w", newline="")
        w = csv.writer(f)
        w.writerow(["image_t0", "image_t1", "label"])
        writers[src_name], files[src_name] = w, f

    for src_name, out_name in split_names.items():
        ids = split[src_name]
        out_split = os.path.join(args.out_dir, out_name)
        for start in range(0, len(ids), args.batch_size):
            batch = ids[start:start + args.batch_size]
            with tempfile.TemporaryDirectory() as tmp:
                members = []
                for sid in batch:
                    members.append(IMG_MEMBER.format(sid=sid))
                    members.append(TGT_MEMBER.format(sid=sid))
                extract_members(args.zip_path, members, tmp)

                for sid in batch:
                    img_path = os.path.join(tmp, IMG_MEMBER.format(sid=sid))
                    tgt_path = os.path.join(tmp, TGT_MEMBER.format(sid=sid))
                    if not (os.path.isfile(img_path)
                            and os.path.isfile(tgt_path)):
                        continue
                    images = np.load(img_path)
                    targets = np.load(tgt_path)
                    counts = [int((targets[t] > 0).sum())
                              for t in range(targets.shape[0])]
                    for i, j, label in choose_pairs(counts,
                                                    args.pairs_per_seq, rng):
                        name = f"seq{sid}_t{i:02d}_t{j:02d}"
                        p0 = os.path.join(out_split, "images",
                                          f"{name}_t0.jpg")
                        p1 = os.path.join(out_split, "images",
                                          f"{name}_t1.jpg")
                        to_jpeg(images[i], p0)
                        to_jpeg(images[j], p1)
                        writers[src_name].writerow([
                            os.path.relpath(p0, out_split),
                            os.path.relpath(p1, out_split), label])
                        totals[out_name][label] += 1
                    # 처리 즉시 npy 삭제 (TemporaryDirectory가 정리하지만
                    # 배치 내 누적을 줄이기 위해 명시적으로 지운다).
                    os.remove(img_path)
                    os.remove(tgt_path)
            files[src_name].flush()
            done = min(start + args.batch_size, len(ids))
            print(f"[{out_name}] {done}/{len(ids)} sequences "
                  f"(pairs so far: no_change={totals[out_name][0]}, "
                  f"crack={totals[out_name][1]})", flush=True)

    for f in files.values():
        f.close()
    for out_name, (n0, n1) in totals.items():
        print(f"[done] {out_name}: {n0 + n1} pairs "
              f"(crack={n1}, no_change={n0})")


if __name__ == "__main__":
    main()
