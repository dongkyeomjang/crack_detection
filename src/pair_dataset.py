"""시계열 이미지 쌍 데이터셋 유틸리티 (변화 기반 크랙 탐지).

같은 위치를 서로 다른 시점(t0, t1)에 촬영한 이미지 쌍을 CSV 매니페스트로
지정받아 로드한다. 매니페스트 형식(헤더 필수)::

    image_t0,image_t1,label
    pairs/site01_t0.jpg,pairs/site01_t1.jpg,1
    pairs/site02_t0.jpg,pairs/site02_t1.jpg,0

- ``image_t0`` / ``image_t1``: 이미지 경로. 상대 경로면 매니페스트 파일이
  있는 디렉토리를 기준으로 해석한다.
- ``label``: ``1`` = 크랙 발생(변화 있음), ``0`` = 변화 없음.
  추론 전용 매니페스트에서는 생략 가능하다.

전처리 파이프라인은 프로젝트 사양을 따른다:

1. 크기 정규화: 224x224 리사이즈.
2. 픽셀 정규화: 0-255 정수 → 0.0-1.0 실수 (``ToTensor``).
3. 학습 전용 증강: 랜덤 좌우 반전(쌍에 동일하게 적용), 밝기/대비 지터
   (시점 간 조명 차이를 모사하도록 이미지별 독립 적용), 그리고 선택적
   미세 정합 오차 모사(``shift_aug``: 이미지별 독립 평행이동/회전/스케일).

주의: 좌우 반전을 쌍에 동일하게 적용하지 않으면 반전 자체가 가짜 "변화"로
학습되므로, 반전 여부는 쌍 단위로 한 번만 결정한다. 반대로 조명 지터와
미세 정합 오차는 "시점 간에 실제로 달라지는 요소"이므로 이미지별로 독립
적용해야 모델이 그 차이를 변화로 오인하지 않도록 학습된다.
"""

from __future__ import annotations

import csv
import os
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

# 사양 이미지 크기 (dataset.py와 동일).
DEFAULT_IMG_SIZE = 224

# 매니페스트에서 인식하는 컬럼 이름.
COL_T0 = "image_t0"
COL_T1 = "image_t1"
COL_LABEL = "label"


class PairTransform:
    """이미지 쌍 공용 전처리 파이프라인.

    Args:
        train: ``True``면 증강(쌍 동기화 반전 + 독립 밝기/대비 지터) 적용.
        img_size: 리사이즈 목표 크기(정사각형).
        shift_aug: 시점 간 미세 정합 오차를 모사하는 독립 평행이동/회전/
            스케일 증강의 세기(이미지 크기 대비 비율). ``0``이면 미적용.
            공간 특징맵 차분 모델은 위치 오차에 민감하므로 이 증강으로
            "몇 픽셀 어긋남 != 변화"를 학습시킨다.

    호출 시 PIL 이미지 쌍을 받아 ``(3, img_size, img_size)`` float 텐서
    쌍(값 범위 0.0-1.0)을 반환한다.
    """

    def __init__(self, train: bool, img_size: int = DEFAULT_IMG_SIZE,
                 shift_aug: float = 0.0) -> None:
        self.train = train
        self.img_size = img_size
        self.shift_aug = shift_aug
        self.resize = transforms.Resize((img_size, img_size))
        self.jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2)
        self.to_tensor = transforms.ToTensor()

    def _misalign(self, img: Image.Image) -> Image.Image:
        """이미지 하나에 미세한 평행이동/회전/스케일 오차를 준다."""
        max_shift = self.shift_aug * self.img_size
        dx = float(torch.empty(1).uniform_(-max_shift, max_shift).item())
        dy = float(torch.empty(1).uniform_(-max_shift, max_shift).item())
        angle = float(torch.empty(1).uniform_(-2.0, 2.0).item())
        scale = 1.0 + float(
            torch.empty(1).uniform_(-self.shift_aug, self.shift_aug).item())
        return TF.affine(img, angle=angle, translate=[dx, dy], scale=scale,
                         shear=[0.0, 0.0],
                         interpolation=TF.InterpolationMode.BILINEAR)

    def __call__(
        self, img_t0: Image.Image, img_t1: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        misalign = self.train and self.shift_aug > 0
        if misalign:
            # 이동/회전 후 잘라낼 여백을 두고 크게 리사이즈해야 가장자리에
            # 검은 띠(패딩)가 생기지 않는다.
            margin = int(round(self.img_size * (1.0 + 2 * self.shift_aug
                                                + 0.05)))
            img_t0 = TF.resize(img_t0, [margin, margin])
            img_t1 = TF.resize(img_t1, [margin, margin])
        else:
            img_t0 = self.resize(img_t0)
            img_t1 = self.resize(img_t1)

        if self.train:
            # 반전은 쌍 단위로 한 번만 결정해 두 이미지에 동일 적용.
            if torch.rand(1).item() < 0.5:
                img_t0 = TF.hflip(img_t0)
                img_t1 = TF.hflip(img_t1)
            # 조명 변화 모사: 지터는 이미지별로 독립 적용.
            img_t0 = self.jitter(img_t0)
            img_t1 = self.jitter(img_t1)
            # 미세 정합 오차 모사도 이미지별 독립 적용 후 중앙 크롭.
            if misalign:
                img_t0 = TF.center_crop(self._misalign(img_t0), self.img_size)
                img_t1 = TF.center_crop(self._misalign(img_t1), self.img_size)
        return self.to_tensor(img_t0), self.to_tensor(img_t1)


def load_pair_manifest(
    manifest_path: str, require_label: bool = True
) -> List[Tuple[str, str, Optional[int]]]:
    """쌍 매니페스트 CSV를 읽어 ``(t0경로, t1경로, label)`` 목록을 반환한다.

    상대 경로는 매니페스트 파일이 위치한 디렉토리를 기준으로 해석한다.
    ``require_label=False``면 label 컬럼이 없어도 되고, 그 경우 ``None``.
    """
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Pair manifest not found: {manifest_path}")
    base_dir = os.path.dirname(os.path.abspath(manifest_path))

    def resolve(path: str) -> str:
        path = path.strip()
        return path if os.path.isabs(path) else os.path.join(base_dir, path)

    pairs: List[Tuple[str, str, Optional[int]]] = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if COL_T0 not in fields or COL_T1 not in fields:
            raise ValueError(
                f"Manifest must have '{COL_T0}' and '{COL_T1}' columns; "
                f"got {fields}")
        has_label = COL_LABEL in fields
        if require_label and not has_label:
            raise ValueError(
                f"Manifest must have a '{COL_LABEL}' column for training; "
                f"got {fields}")
        for row_no, row in enumerate(reader, start=2):
            t0 = resolve(row[COL_T0])
            t1 = resolve(row[COL_T1])
            for path in (t0, t1):
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"Image not found (manifest line {row_no}): {path}")
            label: Optional[int] = None
            if has_label and (row[COL_LABEL] or "").strip() != "":
                label = int(row[COL_LABEL])
                if label not in (0, 1):
                    raise ValueError(
                        f"Label must be 0 or 1 (manifest line {row_no}): "
                        f"{label}")
            elif require_label:
                raise ValueError(f"Missing label at manifest line {row_no}")
            pairs.append((t0, t1, label))

    if not pairs:
        raise RuntimeError(f"No pairs found in manifest: {manifest_path}")
    return pairs


class CrackPairDataset(Dataset):
    """시계열 쌍 기반 크랙 변화 탐지 데이터셋.

    Args:
        manifest_path: 쌍 목록 CSV 경로 (모듈 docstring의 형식 참고).
        train: 학습 증강 적용 여부. 검증/추론에는 ``False``.
        img_size: 리사이즈 목표 크기 (기본 224).
        shift_aug: 학습 시 미세 정합 오차 증강 세기 (기본 0 = 미적용).
        transform: 커스텀 :class:`PairTransform`. 지정 시 기본 파이프라인 대체.

    각 아이템은 ``(tensor_t0, tensor_t1, label)`` 튜플이며 label은
    ``BCELoss``용 스칼라 ``float32`` 텐서다.
    """

    def __init__(
        self,
        manifest_path: str,
        train: bool = False,
        img_size: int = DEFAULT_IMG_SIZE,
        shift_aug: float = 0.0,
        transform: Optional[PairTransform] = None,
    ) -> None:
        self.manifest_path = manifest_path
        self.img_size = img_size
        self.transform = transform or PairTransform(train, img_size,
                                                    shift_aug=shift_aug)
        self.pairs = load_pair_manifest(manifest_path, require_label=True)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path_t0, path_t1, label = self.pairs[index]
        # 그레이스케일/팔레트 이미지도 3채널이 되도록 항상 RGB로 디코드.
        with Image.open(path_t0) as img:
            image_t0 = img.convert("RGB")
        with Image.open(path_t1) as img:
            image_t1 = img.convert("RGB")
        tensor_t0, tensor_t1 = self.transform(image_t0, image_t1)
        return tensor_t0, tensor_t1, torch.tensor(label, dtype=torch.float32)

    @property
    def labels(self) -> List[int]:
        """``self.pairs`` 순서와 정렬된 정수 label 목록."""
        return [label for _, _, label in self.pairs]
