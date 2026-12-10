"""PLY(3DGS) 쌍을 직접 비교해 균열(국소 변화)을 탐지한다.

입력은 같은 물체를 두 시점에 재구성한 PLY 두 개(t0, t1). 사진 쌍 모델과 달리
카메라를 맞출 필요가 없고, 결과로 변화의 3D 위치가 나온다.

흐름:
  1. 표면 가우시안만 추림(불투명도/중심 박스 필터)
  2. 정합: 다운샘플 점군에 대한 절사(trimmed) ICP로 t1 → t0 강체 변환
  3. 가우시안별 잔차 (양방향, t1→t0 과 t0→t1):
       geo   = 최근접 거리 / 국소 가우시안 크기        (새로 생기거나 사라진 기하)
       dark  = 이웃 평균 밝기 - 자기 밝기 (양수 = 더 어두움) (균열 틈의 그림자)
       color = 이웃 평균색과의 색 거리
  4. 장면별 robust z-점수(중앙값/MAD)로 정규화 → 재구성 잡음 수준에 자가 보정
  5. 표면 셀(기본 0.01 단위) 단위로 상위 잔차를 모아 셀 점수 계산.
     장면 점수 = 최대 셀 점수. 셀 좌표가 곧 균열 위치 후보.

규칙 기반이라 학습이 필요 없다. 합성 벤치마크(`scripts/eval_ply_change.py`)로
재구성 잡음 대비 신호가 충분한지 먼저 확인하는 용도다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

import gs_crack as gc

Gaussians = gc.Gaussians


# --------------------------------------------------------------------------- 전처리
def surface_subset(g: Gaussians, opacity_min: float = 0.4, box: float = 0.6) -> np.ndarray:
    """표면으로 볼 가우시안 인덱스 (floater·반투명 제거)."""
    m = (g["opacity"] > opacity_min) & (np.abs(g["xyz"]).max(1) < box)
    return np.nonzero(m)[0]


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


# --------------------------------------------------------------------------- 정합
def kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """P를 Q에 맞추는 강체 (R, t): Q ≈ P @ R.T + t."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - pc @ R.T


def icp(src: np.ndarray, dst: np.ndarray, iters: int = 80, trim: float = 0.7,
        n_sample: int = 30000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, float]:
    """절사 ICP. 반환 (R, t, 최종 중앙 잔차). src @ R.T + t ≈ dst."""
    rng = np.random.default_rng(seed)
    if len(src) > n_sample:
        src = src[rng.choice(len(src), n_sample, replace=False)]
    if len(dst) > n_sample * 2:
        dst = dst[rng.choice(len(dst), n_sample * 2, replace=False)]
    tree = cKDTree(dst)
    R = np.eye(3)
    t = np.zeros(3)
    cur = src.copy()
    med = np.inf
    for _ in range(iters):
        d, nn = tree.query(cur)
        keep = d <= np.quantile(d, trim)
        R_i, t_i = kabsch(cur[keep], dst[nn[keep]])
        cur = cur @ R_i.T + t_i
        R = R_i @ R
        t = R_i @ t + t_i
        new_med = float(np.median(d))
        if abs(med - new_med) < 1e-9:
            break
        med = new_med
    return R, t, med


def apply_rigid(g: Gaussians, R: np.ndarray, t: np.ndarray) -> Gaussians:
    g = {k: v.copy() for k, v in g.items()}
    g["xyz"] = (g["xyz"] @ R.T + t).astype(np.float32)
    # 쿼터니언 회전도 같이 돌린다 (w,x,y,z)
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_matrix(R)
    q = g["quat"][:, [1, 2, 3, 0]]
    q = (rot * Rotation.from_quat(q)).as_quat()
    g["quat"] = q[:, [3, 0, 1, 2]].astype(np.float32)
    return g


# --------------------------------------------------------------------------- 잔차
def residuals(gA: Gaussians, iA: np.ndarray, gB: Gaussians, iB: np.ndarray,
              k: int = 12) -> Dict[str, np.ndarray]:
    """A의 각 표면 가우시안을 B의 이웃과 비교한 잔차들."""
    pA, pB = gA["xyz"][iA], gB["xyz"][iB]
    tree = cKDTree(pB)
    d, nn = tree.query(pA, k=k)
    sB = gB["scale"][iB].max(1)
    local_scale = np.median(sB[nn], axis=1) + 1e-5
    geo = d[:, 0] / local_scale
    w = np.exp(-0.5 * (d / (local_scale[:, None] * 2)) ** 2) + 1e-6
    w /= w.sum(1, keepdims=True)
    lumB = luminance(gB["rgb"][iB])
    rgbB = gB["rgb"][iB]
    nb_lum = (w * lumB[nn]).sum(1)
    nb_rgb = np.einsum("nk,nkc->nc", w, rgbB[nn])
    lumA = luminance(gA["rgb"][iA])
    dark = nb_lum - lumA
    color = np.linalg.norm(gA["rgb"][iA] - nb_rgb, axis=1)
    # match: 이웃 중 "비슷한 색이 비슷한 자리에" 있는 가장 좋은 짝과의 비용.
    # 질감 경계(밝은 옆에 어두운 가우시안)는 상대 PLY에도 같은 자리에 같은 색이
    # 있으므로 0에 가깝고, 새로 생긴 균열 가우시안은 짝이 없어 커진다.
    cost = (np.linalg.norm(rgbB[nn] - gA["rgb"][iA][:, None, :], axis=2)
            + 0.3 * d / local_scale[:, None])
    match = cost.min(1)
    return {"geo": geo, "dark": dark, "color": color, "match": match, "nn_dist": d[:, 0]}


def robust_z(x: np.ndarray, mad_floor: float = 0.0) -> np.ndarray:
    """중앙값/MAD z-점수. 두 PLY가 거의 같을 때 MAD→0으로 발산하지 않게 바닥값을 둔다."""
    med = np.median(x)
    mad = max(np.median(np.abs(x - med)) * 1.4826, mad_floor)
    return (x - med) / mad


# --------------------------------------------------------------------------- 집계
@dataclass
class ChangeResult:
    score: float
    cells: List[Dict] = field(default_factory=list)   # 상위 셀 (center, score, n)
    icp_residual: float = 0.0
    rigid: Tuple[np.ndarray, np.ndarray] = (np.eye(3), np.zeros(3))
    per_gaussian: Optional[Dict] = None               # 디버그/시각화용


def aggregate_cells(pts: np.ndarray, z: np.ndarray, cell: float, top_m: int,
                    z_min: float) -> List[Dict]:
    """셀별 점수 = 셀 안 상위 top_m z-점수의 평균(개수 미달 시 0으로 패딩)."""
    key = np.floor(pts / cell).astype(np.int64)
    # 셀 키를 1차원으로
    kmin = key.min(0)
    key -= kmin
    dims = key.max(0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    order = np.argsort(flat, kind="stable")
    flat_s, z_s, pts_s = flat[order], z[order], pts[order]
    bounds = np.flatnonzero(np.diff(flat_s)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(flat_s)]])
    out = []
    for s, e in zip(starts, ends):
        zz = z_s[s:e]
        zz = zz[zz > z_min]
        if len(zz) == 0:
            continue
        top = np.sort(zz)[::-1][:top_m]
        sc = float(top.sum() / top_m)
        out.append({"center": pts_s[s:e].mean(0), "score": sc, "n": int(len(zz)),
                    "n_total": int(e - s)})
    out.sort(key=lambda c: -c["score"])
    return out


def detect_change(g0: Gaussians, g1: Gaussians, register: bool = True, cell: float = 0.01,
                  top_m: int = 8, z_min: float = 2.0, k: int = 12, z_cap: float = 12.0,
                  combine: str = "and", keep_debug: bool = False) -> ChangeResult:
    """t0(g0) 대비 t1(g1)의 국소 변화 점수와 위치를 구한다.

    가우시안 점수 = combine 방식으로 잔차 z-점수를 결합:
      "and": sqrt(z_geo * z_match) — 기하가 바뀌었고 **동시에** 같은 색 짝이 없는
             가우시안만 높다. 복제/탈락 잡음(기하만)과 질감 경계(색만)를 억제한다.
      "sum": z_geo + z_dark + 0.5 z_color (초기 버전, 비교용)
    z는 z_cap으로 클리핑해 고립된 극단값 하나가 셀 점수를 지배하지 못하게 한다.
    양방향 잔차를 모두 모아 셀 집계하므로 추가와 소실 둘 다 잡는다.
    """
    i0 = surface_subset(g0)
    i1 = surface_subset(g1)
    R, t, med = np.eye(3), np.zeros(3), 0.0
    if register:
        R, t, med = icp(g1["xyz"][i1], g0["xyz"][i0])
        g1 = apply_rigid(g1, R, t)
    pts_all, z_all, tag_all = [], [], []
    for (gA, iA, gB, iB, tag) in [(g1, i1, g0, i0, "t1"), (g0, i0, g1, i1, "t0")]:
        r = residuals(gA, iA, gB, iB, k=k)
        zg = np.clip(robust_z(r["geo"], 0.05), 0, z_cap)
        zm = np.clip(robust_z(r["match"], 0.01), 0, z_cap)
        if combine == "and":
            z = np.sqrt(zg * zm)
        else:
            z = (zg + np.clip(robust_z(r["dark"], 0.01), 0, z_cap)
                 + 0.5 * np.clip(robust_z(r["color"], 0.01), 0, z_cap))
        pts_all.append(gA["xyz"][iA])
        z_all.append(z)
        tag_all.append(np.full(len(z), tag == "t1"))
    pts = np.concatenate(pts_all)
    z = np.concatenate(z_all)
    cells = aggregate_cells(pts, z, cell, top_m, z_min)
    res = ChangeResult(score=cells[0]["score"] if cells else 0.0, cells=cells[:20],
                       icp_residual=med, rigid=(R, t))
    if keep_debug:
        res.per_gaussian = {"pts": pts, "z": z, "is_t1": np.concatenate(tag_all),
                            "idx_t1": i1, "idx_t0": i0}
    return res


# --------------------------------------------------------------------------- 재구성 차이 모사
def simulate_rereconstruction(g: Gaussians, rng: np.random.Generator, level: str = "light"
                              ) -> Gaussians:
    """같은 물체를 다시 촬영·재구성했을 때의 PLY 차이를 흉내 낸다.

    가우시안 일부 탈락/복제, 위치·크기·색·불투명도 잡음, 작은 강체 변환(좌표계
    차이). 'light' < 'heavy'. 실제 재구성 차이의 크기는 알 수 없으므로 두 수준을
    모두 돌려 민감도를 본다.
    """
    cfg = {
        "none": dict(drop=0.0, dup=0.0, pos=0.0, scale=0.0, col=0.0, op=0.0, rot=0.0, tr=0.0),
        "light": dict(drop=0.05, dup=0.05, pos=0.15, scale=0.10, col=0.02, op=0.05, rot=0.5, tr=0.003),
        "heavy": dict(drop=0.20, dup=0.15, pos=0.40, scale=0.25, col=0.05, op=0.10, rot=2.0, tr=0.01),
    }[level]
    g = {k: v.copy() for k, v in g.items()}
    n = len(g["xyz"])
    keep = rng.random(n) >= cfg["drop"]
    g = {k: v[keep] for k, v in g.items()}
    if cfg["dup"] > 0:
        idx = rng.choice(len(g["xyz"]), int(len(g["xyz"]) * cfg["dup"]), replace=False)
        dup = {k: v[idx].copy() for k, v in g.items()}
        s = dup["scale"].max(1, keepdims=True)
        dup["xyz"] += rng.normal(0, 1, dup["xyz"].shape).astype(np.float32) * s * 0.5
        g = gc.concat(g, dup)
    s = g["scale"].max(1, keepdims=True)
    g["xyz"] += rng.normal(0, 1, g["xyz"].shape).astype(np.float32) * s * cfg["pos"]
    g["scale"] *= rng.uniform(1 - cfg["scale"], 1 + cfg["scale"], g["scale"].shape).astype(np.float32)
    g["rgb"] = np.clip(g["rgb"] * rng.uniform(1 - cfg["col"], 1 + cfg["col"], (len(g["rgb"]), 1)),
                       0, 1).astype(np.float32)
    g["opacity"] = np.clip(g["opacity"] * rng.uniform(1 - cfg["op"], 1 + cfg["op"], len(g["opacity"])),
                           0, 1).astype(np.float32)
    if cfg["rot"] > 0 or cfg["tr"] > 0:
        from scipy.spatial.transform import Rotation
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = Rotation.from_rotvec(axis * np.deg2rad(rng.uniform(0, cfg["rot"]))).as_matrix()
        t = rng.normal(0, cfg["tr"], 3)
        g = apply_rigid(g, R, t)
    return g


# --------------------------------------------------------------------------- 복셀 기반 (v2)
def voxelize(g: Gaussians, idx: np.ndarray, voxel: float, origin: np.ndarray, dims: np.ndarray):
    """표면 가우시안을 복셀 격자에 불투명도 가중 누적. 반환 (weight, lum, rgb) 밀집 배열."""
    key = np.floor((g["xyz"][idx] - origin) / voxel).astype(np.int64)
    ok = np.all((key >= 0) & (key < dims), axis=1)
    key = key[ok]
    w = g["opacity"][idx][ok].astype(np.float64)
    rgb = g["rgb"][idx][ok].astype(np.float64)
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    n = int(np.prod(dims))
    W = np.bincount(flat, weights=w, minlength=n)
    lum = luminance(rgb.astype(np.float32)).astype(np.float64)
    L = np.bincount(flat, weights=w * lum, minlength=n)
    # 복셀 안 최소 밝기(불투명도 0.5 이상만): 가는 균열 가우시안이 평균에 희석되지 않게
    M = np.full(n, np.inf)
    solid = w > 0.5
    np.minimum.at(M, flat[solid], lum[solid])
    return W.reshape(dims), L.reshape(dims), M.reshape(dims)


def _neighborhood_reduce(A: np.ndarray, valid: np.ndarray, radius: int, fn) -> np.ndarray:
    """26-이웃(반경 radius) 안의 유효 복셀에 대해 fn(min/max) 집계. 무효는 NaN 처리."""
    from scipy.ndimage import minimum_filter, maximum_filter
    size = 2 * radius + 1
    if fn == "min":
        filled = np.where(valid, A, np.inf)
        out = minimum_filter(filled, size=size, mode="nearest")
        out[~np.isfinite(out)] = np.nan
    else:
        filled = np.where(valid, A, -np.inf)
        out = maximum_filter(filled, size=size, mode="nearest")
        out[~np.isfinite(out)] = np.nan
    return out


def detect_change_voxel(g0: Gaussians, g1: Gaussians, register: bool = True, voxel: float = 0.003,
                        w_min: float = 0.5, z_min: float = 3.0, z_cap: float = 10.0,
                        nb_radius: int = 1, stat: str = "min",
                        keep_debug: bool = False) -> ChangeResult:
    """복셀 외관 차분 기반 변화 탐지. stat="min"이면 복셀 최소 밝기, "mean"이면 가중 평균.

    가우시안 하나하나는 재구성마다 달라지므로, 두 PLY를 각각 복셀 격자에 불투명도
    가중으로 누적해 "그 자리의 밝기"로 바꾼 뒤 비교한다.
      dark(v)   = min_{u ∈ N(v)} lum0(u) - lum1(v)   : t1 복셀이 주변 t0 어느 복셀보다 어두움
      bright(v) = lum0(v) - max_{u ∈ N(v)} lum1(u)   : (대칭) t0가 더 어두웠던 곳이 사라짐
    이웃 N(v)을 쓰므로 가우시안 위치 잡음으로 질감 경계가 한 복셀 밀린 것은 상쇄되고,
    새로 생긴 어두운 선만 남는다. z-점수(MAD) 임계 후 연결요소로 묶어, 요소 점수 =
    클리핑된 z의 합(길게 이어진 선일수록 큼). 장면 점수 = 최대 요소 점수.
    """
    from scipy.ndimage import label, find_objects
    i0 = surface_subset(g0)
    i1 = surface_subset(g1)
    R, t, med = np.eye(3), np.zeros(3), 0.0
    if register:
        R, t, med = icp(g1["xyz"][i1], g0["xyz"][i0])
        g1 = apply_rigid(g1, R, t)
    p0 = g0["xyz"][i0]
    origin = p0.min(0) - voxel * 2
    dims = np.ceil((p0.max(0) - origin) / voxel).astype(int) + 3
    W0, L0, M0 = voxelize(g0, i0, voxel, origin, dims)
    W1, L1, M1 = voxelize(g1, i1, voxel, origin, dims)
    v0, v1 = (W0 > w_min) & np.isfinite(M0), (W1 > w_min) & np.isfinite(M1)
    if stat == "min":
        lum0 = np.where(v0, M0, np.nan)
        lum1 = np.where(v1, M1, np.nan)
    else:
        lum0 = np.where(v0, L0 / np.maximum(W0, 1e-9), np.nan)
        lum1 = np.where(v1, L1 / np.maximum(W1, 1e-9), np.nan)
    min0 = _neighborhood_reduce(lum0, v0, nb_radius, "min")
    min1 = _neighborhood_reduce(lum1, v1, nb_radius, "min")
    dark = min0 - lum1          # t1에 새로 생긴 어두운 곳 (t0 주변엔 그만큼 어두운 곳 없음)
    gone = min1 - lum0          # t0에 있던 어두운 곳이 t1엔 없음
    scores = {}
    for name, D in (("dark", dark), ("gone", gone)):
        valid = np.isfinite(D)
        vals = D[valid]
        med_v = np.median(vals)
        mad = max(np.median(np.abs(vals - med_v)) * 1.4826, 0.01)
        Z = np.zeros_like(D)
        Z[valid] = np.clip((vals - med_v) / mad, 0, z_cap)
        scores[name] = Z
    Z = np.maximum(scores["dark"], scores["gone"])
    mask = Z > z_min
    lab, n = label(mask, structure=np.ones((3, 3, 3)))
    cells = []
    if n > 0:
        sums = np.bincount(lab.ravel(), weights=Z.ravel(), minlength=n + 1)[1:]
        counts = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        order = np.argsort(-sums)[:20]
        objs = find_objects(lab)
        for j in order:
            sl = objs[j]
            sub = lab[sl] == (j + 1)
            ijk = np.argwhere(sub) + np.array([s.start for s in sl])
            center = origin + (ijk.mean(0) + 0.5) * voxel
            cells.append({"center": center, "score": float(sums[j]), "n": int(counts[j]),
                          "extent": float(np.linalg.norm(ijk.max(0) - ijk.min(0)) * voxel)})
    res = ChangeResult(score=cells[0]["score"] if cells else 0.0, cells=cells,
                       icp_residual=med, rigid=(R, t))
    if keep_debug:
        res.per_gaussian = {"Z": Z, "origin": origin, "voxel": voxel, "lab": lab,
                            "idx_t1": i1, "idx_t0": i0}
    return res
