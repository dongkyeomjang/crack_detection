"""시계열 쌍 기반 크랙 변화 탐지 모델 (Siamese MobileNetV3-Small).

같은 위치의 두 시점 이미지 (t0, t1)를 가중치를 공유하는 MobileNetV3-Small
백본에 각각 통과시켜 임베딩을 뽑고, 두 임베딩의 절대 차분(|f_t1 - f_t0|)을
변화 특징으로 사용한다. 이 차분 벡터를 분류 헤드에 넣어 크랙 발생(변화)
확률을 출력한다::

    x_t0 ─┐
          ├─ shared MobileNetV3-Small ─ f_t0 ─┐
    x_t1 ─┘                          ─ f_t1 ─┴─ |f_t1 - f_t0|
                                               └─ FC -> ReLU -> Dropout(0.3)
                                                  -> FC -> Sigmoid

``forward``는 크랙 발생 확률을 ``[0.0, 1.0]`` 범위로 반환한다.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:  # torchvision >= 0.13 weights enum API
    from torchvision.models import MobileNet_V3_Small_Weights

    _HAS_WEIGHTS_ENUM = True
except ImportError:  # pragma: no cover - 구버전 torchvision 폴백
    _HAS_WEIGHTS_ENUM = False


class SiameseCrackDetector(nn.Module):
    """공유 백본 + 특징 차분 기반 이진 변화(크랙) 분류기.

    Args:
        pretrained: ImageNet 사전학습 백본 가중치 로드 여부.
        freeze_backbone: ``True``면 백본을 동결하고 분류 헤드만 학습
            (전이학습 모드, CPU에서 훨씬 빠름).
        dropout: 헤드의 드롭아웃 확률 (사양값 0.3).
        hidden_dim: 헤드 첫 FC 레이어 폭.
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()

        if pretrained and _HAS_WEIGHTS_ENUM:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone = models.mobilenet_v3_small(weights=weights)
        elif pretrained:  # pragma: no cover - 레거시 API 경로
            backbone = models.mobilenet_v3_small(pretrained=True)
        else:
            backbone = models.mobilenet_v3_small(weights=None)

        # 특징 추출기와 전역 풀링만 유지하고 원래 1000-클래스 헤드는 제거.
        # 두 시점 이미지가 같은 features/avgpool을 통과하므로 가중치 공유.
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # MobileNetV3-Small은 분류기 직전 576차원 특징을 생성.
        in_features = backbone.classifier[0].in_features

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        # 차분 특징(576차원)을 받는 이진 분류 헤드 (사양).
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """단일 시점 배치를 임베딩 벡터로 인코딩한다.

        Args:
            x: ``(N, 3, H, W)`` 형태의 입력 배치.

        Returns:
            ``(N, 576)`` 형태의 임베딩 텐서.
        """
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x_t0: torch.Tensor, x_t1: torch.Tensor) -> torch.Tensor:
        """쌍 배치에 대해 순전파를 수행한다.

        Args:
            x_t0: 이전 시점 배치, ``(N, 3, H, W)``.
            x_t1: 이후 시점 배치, ``(N, 3, H, W)``.

        Returns:
            ``(N,)`` 형태의 크랙 발생(변화) 확률 텐서, 값 범위 ``[0, 1]``.
        """
        f_t0 = self.encode(x_t0)
        f_t1 = self.encode(x_t1)
        diff = torch.abs(f_t1 - f_t0)  # 변화량을 담는 차분 특징
        return self.classifier(diff).squeeze(1)

    def load_backbone_from_checkpoint(self, checkpoint_path: str,
                                      device: Optional[torch.device] = None
                                      ) -> int:
        """단일 이미지 모델 체크포인트에서 백본 가중치만 이식한다.

        기존 :class:`~model.CrackDetector` 체크포인트(``best.pth``)의
        ``features.*`` 키를 그대로 복사해 웜스타트한다. 헤드는 입력 의미가
        다르므로(단일 임베딩 vs 차분 특징) 가져오지 않는다.

        Returns:
            로드된 파라미터 텐서 개수.
        """
        ckpt = torch.load(checkpoint_path, map_location=device or "cpu")
        state = ckpt.get("model_state_dict", ckpt)
        backbone_state = {
            k[len("features."):]: v
            for k, v in state.items() if k.startswith("features.")
        }
        if not backbone_state:
            raise ValueError(
                f"No 'features.*' weights found in {checkpoint_path}")
        self.features.load_state_dict(backbone_state)
        return len(backbone_state)

    def set_backbone_trainable(self, unfreeze_from: Optional[int] = None
                               ) -> int:
        """백본 학습 가능 범위를 설정한다 (점진적 미세조정용).

        Args:
            unfreeze_from: 이 인덱스 이상의 ``features`` 블록만 학습 가능하게
                한다. ``None``이면 전체 동결, ``0``이면 전체 학습.

        Returns:
            학습 가능해진 백본 파라미터 개수.
        """
        trainable = 0
        for idx, layer in enumerate(self.features):
            requires = unfreeze_from is not None and idx >= unfreeze_from
            for param in layer.parameters():
                param.requires_grad = requires
                if requires:
                    trainable += param.numel()
        return trainable


# ---------------------------------------------------------------------------
# 공간 특징맵 차분(Spatial feature-map differencing) 아키텍처
# ---------------------------------------------------------------------------
#
# 기존 SiameseCrackDetector는 전역 평균 풀링(7x7 -> 1)을 먼저 수행한 뒤
# 차분하므로, 화면의 일부에만 나타나는 미세 균열 신호가 576차원 평균에
# 희석되어 재현율이 낮았다. 아래 모델은 순서를 뒤집는다:
#
#   1) 풀링 이전 공간 특징맵끼리 차분        (국소 변화 보존)
#   2) 다중 스케일(stride 8/16/32) 탭 사용    (미세 균열은 얕은 층이 유리)
#   3) 이동 허용 차분(shift-tolerant diff)   (미세 위치 오차 흡수)
#   4) Top-k 공간 풀링으로 집계              (소수 위치의 강한 변화를 유지)
#
# 부산물로 위치별 변화 로짓맵이 나오므로 변화 히트맵 시각화가 가능하다.

# MobileNetV3-Small features의 기본 탭 인덱스: stride 8 / 16 / 32 출력.
DEFAULT_TAPS = (3, 8, 12)


def shift_tolerant_absdiff(f_t0: torch.Tensor, f_t1: torch.Tensor,
                           radius: int = 1) -> torch.Tensor:
    """미세 위치 오차를 흡수하는 절대 차분을 계산한다.

    각 위치 p마다 ``f_t1``의 ±radius 이웃 중 ``f_t0(p)``와 가장 잘 맞는
    위치를 골라 그 채널별 절대 차분을 반환한다. 촬영 시점 간 몇 픽셀
    수준의 정합 오차가 그대로 "변화"로 잡히는 것을 막는다.

    Args:
        f_t0: ``(N, C, H, W)`` 이전 시점 특징맵.
        f_t1: ``(N, C, H, W)`` 이후 시점 특징맵.
        radius: 탐색 반경(특징맵 격자 기준). ``0``이면 단순 절대 차분.

    Returns:
        ``(N, C, H, W)`` 형태의 차분 특징맵.
    """
    if radius <= 0:
        return torch.abs(f_t1 - f_t0)

    _, _, h, w = f_t0.shape
    padded = F.pad(f_t1, (radius,) * 4, mode="replicate")
    best_cost = None
    best_diff = None
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            shifted = padded[:, :, dy:dy + h, dx:dx + w]
            diff = torch.abs(shifted - f_t0)
            # 채널 평균 비용으로 위치별 최적 시프트를 하나만 고른다
            # (채널마다 다른 시프트를 고르면 변화가 과소평가됨).
            cost = diff.mean(dim=1, keepdim=True)
            if best_cost is None:
                best_cost, best_diff = cost, diff
            else:
                better = cost < best_cost
                best_cost = torch.where(better, cost, best_cost)
                best_diff = torch.where(better, diff, best_diff)
    return best_diff


def topk_pool(score_map: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
    """로짓맵을 상위 k개 위치의 평균으로 집계한다.

    전역 평균은 국소 변화를 희석하고 전역 최대는 노이즈에 취약하므로,
    상위 ``ratio`` 비율 위치의 평균이라는 절충안을 쓴다.

    Args:
        score_map: ``(N, 1, H, W)`` 위치별 변화 로짓.
        ratio: 상위 몇 비율을 평균할지 (0 < ratio <= 1).

    Returns:
        ``(N,)`` 형태의 집계 로짓.
    """
    n, _, h, w = score_map.shape
    flat = score_map.view(n, h * w)
    k = max(1, int(round(ratio * h * w)))
    topk = flat.topk(k, dim=1).values
    return topk.mean(dim=1)


class _DiffBlock(nn.Module):
    """차분 특징맵을 위치별 변화 로짓맵으로 변환하는 작은 컨볼루션 블록."""

    def __init__(self, in_channels: int, proj_dim: int = 64) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, proj_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=3, padding=1,
                      bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.ReLU(inplace=True),
        )
        self.score = nn.Conv2d(proj_dim, 1, kernel_size=1)

    def forward(self, diff: torch.Tensor) -> torch.Tensor:
        """``(N, C, H, W)`` 차분맵 -> ``(N, 1, H, W)`` 변화 로짓맵."""
        return self.score(self.block(diff))


class SpatialSiameseCrackDetector(nn.Module):
    """풀링 이전 공간 특징맵 차분 기반 변화(크랙) 분류기.

    ::

        x_t0 ─┐                      ┌─ tap3 (24ch, 28x28)
              ├─ shared MobileNetV3 ─┼─ tap8 (48ch, 14x14)
        x_t1 ─┘                      └─ tap12(576ch, 7x7)
                    │
                    ├─ 각 탭: shift-tolerant |f_t1 - f_t0| -> DiffBlock
                    │          -> 위치별 변화 로짓맵 -> (topk, max, mean)
                    └─ 전역: |GAP(f_t1) - GAP(f_t0)| -> Linear -> ReLU
                    │
                    └─ concat -> Dropout -> Linear -> logit -> Sigmoid

    Args:
        pretrained: ImageNet 사전학습 백본 로드 여부.
        freeze_backbone: ``True``면 백본 전체 동결(헤드만 학습).
        dropout: 최종 헤드의 드롭아웃 확률.
        taps: 특징맵을 뽑을 ``backbone.features`` 인덱스들.
        proj_dim: DiffBlock 내부 채널 폭.
        topk_ratio: Top-k 공간 풀링 비율.
        shift_radius: 이동 허용 차분 탐색 반경 (특징맵 격자 기준).
        global_dim: 전역 차분 경로의 출력 폭.
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3,
        taps: Sequence[int] = DEFAULT_TAPS,
        proj_dim: int = 64,
        topk_ratio: float = 0.1,
        shift_radius: int = 1,
        global_dim: int = 32,
    ) -> None:
        super().__init__()

        if pretrained and _HAS_WEIGHTS_ENUM:
            backbone = models.mobilenet_v3_small(
                weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        elif pretrained:  # pragma: no cover - 레거시 API 경로
            backbone = models.mobilenet_v3_small(pretrained=True)
        else:
            backbone = models.mobilenet_v3_small(weights=None)

        self.features = backbone.features
        self.taps = tuple(sorted(taps))
        self.topk_ratio = topk_ratio
        self.shift_radius = shift_radius

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        tap_channels = self._probe_tap_channels()
        self.diff_blocks = nn.ModuleList(
            [_DiffBlock(c, proj_dim) for c in tap_channels])

        # 전역 경로: 기존 모델과 같은 GAP 차분(문맥/전체 밝기 변화 담당).
        self.global_proj = nn.Sequential(
            nn.Linear(tap_channels[-1], global_dim),
            nn.ReLU(inplace=True),
        )

        # 탭당 3개 통계(topk/max/mean) + 전역 경로.
        head_in = 3 * len(self.taps) + global_dim
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(head_in, 1)

    def _probe_tap_channels(self) -> List[int]:
        """더미 입력을 흘려 각 탭의 채널 수를 알아낸다."""
        was_training = self.features.training
        self.features.eval()
        channels: List[int] = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64)
            for idx, layer in enumerate(self.features):
                x = layer(x)
                if idx in self.taps:
                    channels.append(x.shape[1])
        self.features.train(was_training)
        return channels

    def encode_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """입력 배치를 탭별 공간 특징맵 리스트로 인코딩한다 (풀링 없음)."""
        maps: List[torch.Tensor] = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self.taps:
                maps.append(x)
        return maps

    def _forward_paths(
        self, x_t0: torch.Tensor, x_t1: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """탭별 변화 로짓맵과 마지막 탭의 원본 특징맵 쌍을 함께 반환한다."""
        maps_t0 = self.encode_maps(x_t0)
        maps_t1 = self.encode_maps(x_t1)
        score_maps: List[torch.Tensor] = []
        for block, f_t0, f_t1 in zip(self.diff_blocks, maps_t0, maps_t1):
            diff = shift_tolerant_absdiff(f_t0, f_t1, self.shift_radius)
            score_maps.append(block(diff))
        return score_maps, maps_t0[-1], maps_t1[-1]

    def change_logit_maps(self, x_t0: torch.Tensor,
                          x_t1: torch.Tensor) -> List[torch.Tensor]:
        """탭별 위치 변화 로짓맵 ``(N, 1, H, W)`` 목록을 반환한다."""
        return self._forward_paths(x_t0, x_t1)[0]

    def forward_logits(self, x_t0: torch.Tensor, x_t1: torch.Tensor,
                       return_aux: bool = False):
        """``(N,)`` 형태의 변화 로짓(시그모이드 적용 전)을 반환한다.

        Args:
            return_aux: ``True``면 ``(logit, aux_logits)``를 반환한다.
                ``aux_logits``는 스케일별 Top-k 집계 로짓 목록으로, 각
                스케일의 변화맵이 그 자체로 판별력을 갖도록 보조 손실
                (deep supervision)을 걸 때 쓴다. 이 압력이 없으면 헤드가
                여러 스케일 통계를 섞어 맞히기만 하고 변화맵은 흐려진다.
        """
        score_maps, f_t0, f_t1 = self._forward_paths(x_t0, x_t1)

        stats: List[torch.Tensor] = []
        aux_logits: List[torch.Tensor] = []
        for score_map in score_maps:
            n = score_map.shape[0]
            flat = score_map.view(n, -1)
            topk = topk_pool(score_map, self.topk_ratio)
            aux_logits.append(topk)
            stats.append(torch.stack([
                topk,
                flat.max(dim=1).values,
                flat.mean(dim=1),
            ], dim=1))

        g_t0 = torch.flatten(F.adaptive_avg_pool2d(f_t0, 1), 1)
        g_t1 = torch.flatten(F.adaptive_avg_pool2d(f_t1, 1), 1)
        stats.append(self.global_proj(torch.abs(g_t1 - g_t0)))

        feat = torch.cat(stats, dim=1)
        logit = self.head(self.dropout(feat)).squeeze(1)
        return (logit, aux_logits) if return_aux else logit

    def forward(self, x_t0: torch.Tensor,
                x_t1: torch.Tensor) -> torch.Tensor:
        """``(N,)`` 크랙 발생 확률 ``[0, 1]`` (기존 모델과 동일한 인터페이스)."""
        return torch.sigmoid(self.forward_logits(x_t0, x_t1))

    @torch.no_grad()
    def change_heatmap(self, x_t0: torch.Tensor, x_t1: torch.Tensor,
                       out_size: Optional[int] = None) -> torch.Tensor:
        """입력 해상도로 업샘플한 융합 변화 히트맵 ``(N, H, W)``를 반환한다.

        탭별 로짓맵에 시그모이드를 씌워 입력 크기로 올린 뒤 평균한다.
        값이 클수록 그 위치에서 변화(크랙 발생) 가능성이 높다.
        """
        size = out_size or x_t0.shape[-1]
        maps = self.change_logit_maps(x_t0, x_t1)
        ups = [F.interpolate(torch.sigmoid(m), size=(size, size),
                             mode="bilinear", align_corners=False)
               for m in maps]
        return torch.stack(ups, dim=0).mean(dim=0).squeeze(1)

    def load_backbone_from_checkpoint(self, checkpoint_path: str,
                                      device: Optional[torch.device] = None
                                      ) -> int:
        """단일 이미지/쌍 체크포인트에서 ``features.*`` 가중치만 이식한다."""
        ckpt = torch.load(checkpoint_path, map_location=device or "cpu")
        state = ckpt.get("model_state_dict", ckpt)
        backbone_state = {
            k[len("features."):]: v
            for k, v in state.items() if k.startswith("features.")
        }
        if not backbone_state:
            raise ValueError(
                f"No 'features.*' weights found in {checkpoint_path}")
        self.features.load_state_dict(backbone_state)
        return len(backbone_state)

    def set_backbone_trainable(self, unfreeze_from: Optional[int] = None
                               ) -> int:
        """백본 학습 가능 범위를 설정한다 (점진적 미세조정용).

        Args:
            unfreeze_from: 이 인덱스 이상의 ``features`` 블록만 학습 가능하게
                한다. ``None``이면 전체 동결, ``0``이면 전체 학습.

        Returns:
            학습 가능해진 백본 파라미터 개수.
        """
        trainable = 0
        for idx, layer in enumerate(self.features):
            requires = unfreeze_from is not None and idx >= unfreeze_from
            for param in layer.parameters():
                param.requires_grad = requires
                if requires:
                    trainable += param.numel()
        return trainable


# 아키텍처 이름 -> 클래스 매핑 (학습/추론 스크립트에서 공용으로 사용).
ARCHS = {
    "siamese_mobilenet_v3_small": SiameseCrackDetector,
    "spatial_siamese_mobilenet_v3_small": SpatialSiameseCrackDetector,
}
ARCH_ALIASES = {"gap": "siamese_mobilenet_v3_small",
                "spatial": "spatial_siamese_mobilenet_v3_small"}


def build_model(arch: str = "spatial", **kwargs) -> nn.Module:
    """아키텍처 이름(``gap``/``spatial`` 또는 정식 이름)으로 모델을 만든다."""
    name = ARCH_ALIASES.get(arch, arch)
    if name not in ARCHS:
        raise ValueError(f"Unknown arch '{arch}'; "
                         f"choose from {sorted(ARCH_ALIASES)} or {sorted(ARCHS)}")
    return ARCHS[name](**kwargs)


def build_from_checkpoint(checkpoint_path: str,
                          device: Optional[torch.device] = None):
    """체크포인트에 기록된 아키텍처로 모델을 복원한다.

    Returns:
        ``(model, checkpoint_dict)``. 모델은 ``eval()`` 상태로 반환된다.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device or "cpu")
    arch = ckpt.get("arch", "siamese_mobilenet_v3_small")
    kwargs = dict(ckpt.get("model_kwargs", {}))
    kwargs["pretrained"] = False
    model = build_model(arch, **kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device or torch.device("cpu"))
    model.eval()
    return model, ckpt
