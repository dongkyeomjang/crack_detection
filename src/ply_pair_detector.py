"""PLY 쌍 → 균열 판정: 정합 후 같은 가상 카메라로 두 PLY를 렌더링해 사진 쌍 모델에 넣는다.

왜 가우시안을 직접 비교하지 않는가: 3DGS에는 표면 뒤에 가려진 어두운 가우시안이
어디에나 있어서(렌더링에는 안 보임) 가우시안/복셀 단위 밝기 비교는 잡음 바닥이 균열
신호보다 크다(`ply_change.py` 실험). 렌더링은 가시성을 해결해 주므로, "PLY를 사진
쌍으로 바꾼 뒤" 이미 검증된 쌍 모델을 쓰는 것이 가장 견고했다.

흐름:
  1. 두 PLY 로드 → 표면 가우시안 → ICP로 t1을 t0 좌표계에 정합
  2. t0 표면을 FPS(최원점 샘플링)로 K개 패치로 덮는 **고정 검사 카메라 세트** 생성
     (패치 바깥 법선 방향, 거리 dist, 가림 검사)
  3. 카메라마다 t0/t1 렌더 → 쌍 모델 확률 p_k, 변화 히트맵
  4. 장면 점수 = max_k p_k. 최고 뷰의 히트맵 피크를 depth로 역투영해 3D 균열 위치 산출
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gs_crack as gc  # noqa: E402
import ply_change as pc  # noqa: E402
from pair_dataset import PairTransform  # noqa: E402
from siamese_model import build_from_checkpoint  # noqa: E402


# --------------------------------------------------------------------------- 카메라 세트
def farthest_point_sampling(pts: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(pts)
    sel = [int(rng.integers(n))]
    d = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(pts - pts[j], axis=1))
    return np.array(sel)


@dataclass
class View:
    center: np.ndarray
    normal: np.ndarray
    eye: np.ndarray
    R: np.ndarray
    t: np.ndarray


def build_camera_set(g0: gc.Gaussians, k: int = 96, dist: float = 0.3, fov: float = 25.0,
                     seed: int = 0, max_scale: float = 4e-3) -> List[View]:
    """t0 표면을 고르게 덮는 K개 검사 카메라. 가려진 패치는 건너뛴다."""
    surf = gc.Surface(g0)
    rng = np.random.default_rng(seed)
    cand = np.nonzero(surf.scale < max_scale)[0]
    sub = cand[rng.choice(len(cand), min(20000, len(cand)), replace=False)]
    fps = farthest_point_sampling(surf.pts[sub], k * 2, seed)  # 가림으로 탈락할 몫까지 넉넉히
    views: List[View] = []
    for j in fps:
        p = surf.pts[sub[j]]
        c, n, _, _ = surf.local_frame(p, k=80)
        n = surf.outward(c, n)
        for tilt in (0.0, 20.0):
            eye = gc.camera_for_seed(c, n, rng, dist=dist, tilt_deg=tilt) if tilt else c + n * dist
            R, t = gc.look_at(eye, c)
            if gc.visible(g0, c, eye, R, t, fov):
                views.append(View(center=c, normal=n, eye=eye, R=R, t=t))
                break
        if len(views) >= k:
            break
    return views


# --------------------------------------------------------------------------- 탐지기
@dataclass
class ViewResult:
    idx: int
    prob: float
    peak_xyz: Optional[np.ndarray] = None
    peak_uv: Optional[Tuple[int, int]] = None


@dataclass
class PairDetection:
    score: float
    views: List[ViewResult]
    rigid: Tuple[np.ndarray, np.ndarray]
    icp_residual: float
    renders: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def top(self) -> ViewResult:
        return max(self.views, key=lambda v: v.prob)


class PlyPairDetector:
    def __init__(self, checkpoint: str, device: str = "cpu", img_size: int = 256,
                 fov: float = 25.0, dist: float = 0.3, k_views: int = 96):
        self.device = torch.device(device)
        self.model, self.ckpt = build_from_checkpoint(checkpoint, self.device)
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        self.transform = PairTransform(train=False)
        self.img_size, self.fov, self.dist, self.k_views = img_size, fov, dist, k_views
        self.views: List[View] = []
        self._t0_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def set_reference(self, g0: gc.Gaussians, seed: int = 0) -> None:
        """t0 PLY로 카메라 세트를 만들고 t0 렌더를 캐시한다(같은 t0에 여러 t1 비교 시 재사용)."""
        self.g0 = g0
        self.views = build_camera_set(g0, self.k_views, self.dist, self.fov, seed)
        self._t0_cache = {}
        for i, v in enumerate(self.views):
            img, depth, _ = gc.render(g0, v.R, v.t, W=self.img_size, H=self.img_size,
                                      fov_deg=self.fov, return_aux=True)
            self._t0_cache[i] = (img, depth)

    @torch.no_grad()
    def _score_pair(self, img0: np.ndarray, img1: np.ndarray):
        pil0 = Image.fromarray((img0 * 255).astype(np.uint8))
        pil1 = Image.fromarray((img1 * 255).astype(np.uint8))
        x0, x1 = self.transform(pil0, pil1)
        x0, x1 = x0[None].to(self.device), x1[None].to(self.device)
        prob = float(self.model(x0, x1)[0])
        heat = None
        if hasattr(self.model, "change_heatmap"):
            heat = self.model.change_heatmap(x0, x1, out_size=self.img_size)[0].cpu().numpy()
        return prob, heat

    def detect(self, g1: gc.Gaussians, register: bool = True, keep_renders: int = 3,
               view_subset: Optional[List[int]] = None) -> PairDetection:
        """t1 PLY를 정합·렌더·판정한다. keep_renders: 상위 N개 뷰의 (t0, t1) 렌더를 보관."""
        i0 = pc.surface_subset(self.g0)
        i1 = pc.surface_subset(g1)
        R, t, med = np.eye(3), np.zeros(3), 0.0
        if register:
            R, t, med = pc.icp(g1["xyz"][i1], self.g0["xyz"][i0])
            g1 = pc.apply_rigid(g1, R, t)
        fx = 0.5 * self.img_size / np.tan(np.deg2rad(self.fov) / 2)
        results: List[ViewResult] = []
        renders: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        ids = view_subset if view_subset is not None else range(len(self.views))
        for i in ids:
            v = self.views[i]
            img0, _ = self._t0_cache[i]
            img1, depth1, _ = gc.render(g1, v.R, v.t, W=self.img_size, H=self.img_size,
                                        fov_deg=self.fov, return_aux=True)
            prob, heat = self._score_pair(img0, img1)
            vr = ViewResult(idx=i, prob=prob)
            if heat is not None:
                py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
                z = depth1[py, px]
                if z > 0:
                    cam = np.array([(px + 0.5 - self.img_size / 2) / fx * z,
                                    (py + 0.5 - self.img_size / 2) / fx * z, z])
                    vr.peak_xyz = v.R.T @ (cam - v.t)
                    vr.peak_uv = (int(px), int(py))
            results.append(vr)
            renders[i] = (img0, img1)
        results.sort(key=lambda r: -r.prob)
        keep = {r.idx for r in results[:keep_renders]}
        renders = {k: v for k, v in renders.items() if k in keep}
        return PairDetection(score=results[0].prob if results else 0.0, views=results,
                             rigid=(R, t), icp_residual=med, renders=renders)
