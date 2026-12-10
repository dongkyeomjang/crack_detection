"""3D Gaussian Splatting(PLY) 기반 균열 합성 라이브러리.

렌더링 산출물인 3DGS PLY(Nerfstudio splatfacto 내보내기 형식)를 읽어,
표면 위에 물리적 균열을 재현한 사본을 만들고, 같은 카메라에서 변형 전/후를
렌더링해 시계열 쌍(t0, t1)을 얻기 위한 구성 요소.

구성:
  - PLY 입출력        : :func:`read_ply`, :func:`write_ply`, :func:`unpack`, :func:`pack`
  - CPU 스플랫 렌더러 : :func:`render` (EWA 근사, 프론트-투-백 알파 합성, SH 0차 색만 사용)
  - 표면 균열 경로    : :func:`pick_seed`, :func:`make_crack_path` (kNN 접평면 랜덤워크)
  - 가우시안 변형     : :func:`apply_crack` — 모드별 알고리즘
        darken   : 경로 주변 가우시안 색을 어둡게 (외관만)
        insert   : 경로를 따라 가늘고 긴 어두운 가우시안 삽입 (균열 틈의 그림자)
        displace : 경로 주변 가우시안을 수직 방향으로 밀어 틈을 벌리고 틈 속을 어두운 가우시안으로 채움
        remove   : 경로 주변 가우시안의 불투명도를 떨어뜨려 탈락(spalling)
        combo    : displace + 가장자리 요철(스케일/색 교란)
  - 음성 쌍용 교란    : :func:`perturb_gaussians` (재구성 잡음 모사)

외부 의존성은 numpy/scipy뿐이다. 렌더러는 가우시안 단위 파이썬 루프라
320x320 근접 뷰 기준 1~3초 걸린다(데이터 생성용으로 충분, 실시간 아님).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

C0 = 0.28209479177387814  # SH 0차 계수
Gaussians = Dict[str, np.ndarray]
MODES = ("darken", "insert", "displace", "remove", "combo")


# --------------------------------------------------------------------------- PLY I/O
def read_ply(path: str) -> Tuple[List[str], np.ndarray]:
    """binary_little_endian 3DGS PLY를 (헤더 줄 목록, structured array)로 읽는다."""
    with open(path, "rb") as f:
        header: List[str] = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        n = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
        props = [l.split()[-1] for l in header if l.startswith("property")]
        dtype = np.dtype([(p, "<f4") for p in props])
        data = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype).copy()
    return header, data


def write_ply(path: str, header: List[str], data: np.ndarray) -> None:
    """structured array를 같은 헤더 형식으로 저장한다(vertex 수는 갱신)."""
    hdr = [f"element vertex {len(data)}" if l.startswith("element vertex") else l
           for l in header]
    with open(path, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode("ascii"))
        f.write(data.tobytes())


def unpack(data: np.ndarray) -> Gaussians:
    """structured array -> 활성화된 파라미터 딕셔너리(xyz/rgb/opacity/scale/quat)."""
    g: Gaussians = {}
    g["xyz"] = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float32)
    g["rgb"] = (0.5 + C0 * np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], 1)
                ).astype(np.float32)
    g["opacity"] = (1.0 / (1.0 + np.exp(-data["opacity"]))).astype(np.float32)
    g["scale"] = np.exp(np.stack([data["scale_0"], data["scale_1"], data["scale_2"]], 1)
                        ).astype(np.float32)
    q = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], 1)
    g["quat"] = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    return g


def pack(g: Gaussians, template: np.ndarray, n_original: int) -> np.ndarray:
    """딕셔너리를 PLY structured array로 되돌린다.

    처음 ``n_original``개는 원본 행을 복사한 뒤 갱신하고(SH 고차 계수 유지),
    새로 추가된 가우시안은 고차 SH를 0으로 둔다. 변경된 가우시안의 고차 SH는
    색 변화가 다른 렌더러에서도 유지되도록 0으로 지운다.
    """
    n = len(g["xyz"])
    out = np.zeros(n, dtype=template.dtype)
    out[:n_original] = template[:n_original]
    out["x"], out["y"], out["z"] = g["xyz"].T
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = ((g["rgb"] - 0.5) / C0).T
    op = np.clip(g["opacity"], 1e-5, 1 - 1e-5)
    out["opacity"] = np.log(op / (1 - op))
    out["scale_0"], out["scale_1"], out["scale_2"] = np.log(np.maximum(g["scale"], 1e-7)).T
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = g["quat"].T
    return out


def zero_sh_rest(data: np.ndarray, idx: np.ndarray) -> None:
    """idx 행의 고차 SH(f_rest_*)를 0으로 만든다(색을 바꾼 가우시안용)."""
    for name in data.dtype.names:
        if name.startswith("f_rest_"):
            data[name][idx] = 0.0


# --------------------------------------------------------------------------- 기하 유틸
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        1).reshape(-1, 3, 3)


def covariance(g: Gaussians) -> np.ndarray:
    M = quat_to_rot(g["quat"]) * g["scale"][:, None, :]
    return M @ M.transpose(0, 2, 1)


def rot_from_frame(t: np.ndarray, b: np.ndarray, n: np.ndarray) -> np.ndarray:
    """열벡터 (t, b, n)로 이루어진 회전 행렬의 쿼터니언(w, x, y, z)."""
    q = Rotation.from_matrix(np.stack([t, b, n], 1)).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], np.float32)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> Tuple[np.ndarray, np.ndarray]:
    """월드->카메라 (R, t). 카메라 좌표: x 오른쪽, y 아래, z 전방."""
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    up = np.asarray(up, np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:  # 정확히 위/아래를 볼 때
        r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f], 0)
    return R.astype(np.float32), (-R @ eye).astype(np.float32)


def concat(g: Gaussians, h: Optional[Gaussians]) -> Gaussians:
    if h is None:
        return g
    return {k: np.concatenate([g[k], h[k]], 0) for k in g}


# --------------------------------------------------------------------------- 렌더러
def render(g: Gaussians, R: np.ndarray, t: np.ndarray, W: int = 320, H: int = 320,
           fov_deg: float = 30.0, bg: float = 1.0, return_aux: bool = False):
    """단순 CPU 스플랫 렌더러.

    3D 공분산을 투영 자코비안으로 2D 공분산으로 바꾸고(EWA 근사), 깊이순으로
    각 가우시안의 3-sigma 박스 안 픽셀에 프론트-투-백 알파 합성한다. 색은
    SH 0차(f_dc)만 쓰므로 시점 의존 색은 없다.

    반환: 이미지 (H, W, 3) float [0,1]. ``return_aux``면 (img, depth, alpha).
    """
    xyz, rgb, op = g["xyz"], g["rgb"], g["opacity"]
    cov = covariance(g)
    fx = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2)
    cx, cy = W / 2.0, H / 2.0
    pc = xyz @ R.T + t
    z = pc[:, 2]
    keep = z > 0.05
    pc, rgb, op, cov, z = pc[keep], rgb[keep], op[keep], cov[keep], z[keep]
    x, y = pc[:, 0], pc[:, 1]
    u = fx * x / z + cx
    v = fx * y / z + cy
    J = np.zeros((len(z), 2, 3), np.float32)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / z ** 2
    J[:, 1, 1] = fx / z
    J[:, 1, 2] = -fx * y / z ** 2
    covc = R @ cov @ R.T
    cov2 = J @ covc @ J.transpose(0, 2, 1)
    cov2[:, 0, 0] += 0.3  # 원 구현과 같은 저역 필터
    cov2[:, 1, 1] += 0.3
    det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] ** 2
    inv = np.stack([cov2[:, 1, 1], -cov2[:, 0, 1], cov2[:, 0, 0]], 1) / det[:, None]
    rad = 3.0 * np.sqrt(np.maximum(np.maximum(cov2[:, 0, 0], cov2[:, 1, 1]), 1e-9))
    inside = ((u + rad > 0) & (u - rad < W) & (v + rad > 0) & (v - rad < H)
              & (det > 0) & (rad < max(W, H)) & (op > 1.0 / 255))
    idx = np.nonzero(inside)[0]
    order = idx[np.argsort(z[idx], kind="stable")]

    img = np.full((H, W, 3), bg, np.float32)
    T = np.ones((H, W), np.float32)
    depth = np.zeros((H, W), np.float32)
    for i in order:
        r = rad[i]
        x0, x1 = max(int(u[i] - r), 0), min(int(u[i] + r) + 1, W)
        y0, y1 = max(int(v[i] - r), 0), min(int(v[i] + r) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        Tp = T[y0:y1, x0:x1]
        if Tp.max() < 0.01:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx = xs + 0.5 - u[i]
        dy = ys + 0.5 - v[i]
        a, b, c = inv[i]
        power = -0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy)
        alpha = np.minimum(0.99, op[i] * np.exp(power))
        alpha[power > 0] = 0.0
        w = Tp * alpha
        img[y0:y1, x0:x1] += w[..., None] * (rgb[i][None, None, :] - bg)
        depth[y0:y1, x0:x1] += w * z[i]
        T[y0:y1, x0:x1] = Tp * (1.0 - alpha)
    acc = 1.0 - T
    img = np.clip(img, 0, 1)
    if return_aux:
        depth = np.where(acc > 0.5, depth / np.maximum(acc, 1e-6), 0.0)
        return img, depth, acc
    return img


# --------------------------------------------------------------------------- 표면 모델
class Surface:
    """불투명하고 중심부에 있는 가우시안만 모은 kNN 표면 모델."""

    def __init__(self, g: Gaussians, opacity_min: float = 0.5, box: float = 0.6):
        xyz = g["xyz"]
        mask = (g["opacity"] > opacity_min) & (np.abs(xyz).max(1) < box)
        self.idx = np.nonzero(mask)[0]
        self.pts = xyz[self.idx].astype(np.float64)
        self.scale = g["scale"][self.idx].max(1)
        self.tree = cKDTree(self.pts)
        self.center = self.pts.mean(0)

    def local_frame(self, p, k: int = 24):
        """kNN PCA: (표면 중심, 법선, 두께 sigma, 평탄도 비율)."""
        _, nn = self.tree.query(p, k=k)
        P = self.pts[nn]
        c = P.mean(0)
        w, v = np.linalg.eigh(np.cov((P - c).T))
        return c, v[:, 0], float(np.sqrt(max(w[0], 0))), float(np.sqrt(max(w[0], 0)) / (np.sqrt(w[1]) + 1e-9))

    def outward(self, c, n, probe=0.02, r=0.01):
        """법선 부호를 가우시안이 적은 쪽(바깥)으로 맞춘다."""
        a = len(self.tree.query_ball_point(c + n * probe, r))
        b = len(self.tree.query_ball_point(c - n * probe, r))
        return n if a <= b else -n


def pick_seed(surf: Surface, rng: np.random.Generator, max_scale: float = 3.5e-3,
              max_thick: float = 0.005, max_flat_ratio: float = 0.6,
              y_range: Optional[Tuple[float, float]] = None, n_strata: int = 4,
              tries: int = 300):
    """세부가 살아 있고(작은 가우시안) 비교적 평탄한 표면 점을 시드로 고른다.

    ``y_range`` 안을 ``n_strata``개 구간으로 나눠 구간을 먼저 균등하게 뽑은 뒤
    그 안에서 후보를 고르므로(층화 추출), 통과율이 높은 한 부위에 시드가
    몰리지 않는다. 반환 (c, 바깥 법선, 국소 두께) 또는 None.
    """
    y = surf.pts[:, 1]
    lo = y.min() if y_range is None or not np.isfinite(y_range[0]) else y_range[0]
    hi = y.max() + 1e-6 if y_range is None or not np.isfinite(y_range[1]) else y_range[1]
    in_range = np.nonzero((y >= lo) & (y < hi))[0]
    edges = np.quantile(y[in_range], np.linspace(0, 1, n_strata + 1))
    strata = [in_range[(y[in_range] >= edges[k]) & (y[in_range] <= edges[k + 1])]
              for k in range(n_strata)]
    strata = [s for s in strata if len(s) > 0]
    for _ in range(tries):
        pool = strata[rng.integers(len(strata))]
        i = pool[rng.integers(len(pool))]
        if surf.scale[i] > max_scale:
            continue
        c, n, thick, ratio = surf.local_frame(surf.pts[i], k=24)
        _, nn = surf.tree.query(c, k=24)
        if np.median(surf.scale[nn]) > max_scale:
            continue
        c2, n2, thick2, ratio2 = surf.local_frame(c, k=80)
        if thick2 < max_thick and ratio2 < max_flat_ratio:
            return c, surf.outward(c, n2), max(thick2, 0.001)
    return None


def camera_for_seed(c, n, rng, dist: float = 0.5, tilt_deg: float = 30.0):
    """시드의 바깥 법선 주위로 임의 기울기(tilt)만큼 기울여 바라보는 카메라 위치."""
    a = rng.normal(size=3)
    a -= n * np.dot(a, n)
    a /= np.linalg.norm(a)
    th = np.deg2rad(rng.uniform(0, tilt_deg))
    return c + (np.cos(th) * n + np.sin(th) * a) * dist


def visible(g: Gaussians, c, eye, R, t, fov: float) -> bool:
    """저해상도 depth로 시드가 다른 부재에 가려지지 않는지 확인한다."""
    _, depth, acc = render(g, R, t, W=64, H=64, fov_deg=fov, return_aux=True)
    return acc[32, 32] > 0.8 and depth[32, 32] > np.linalg.norm(eye - c) - 0.015


# --------------------------------------------------------------------------- 균열 경로
def _walk(surf: Surface, seed, n0, rng, direction, length, step, turn_sigma, kink_prob):
    p = np.asarray(seed, np.float64)
    n = n0 / np.linalg.norm(n0)
    d = np.asarray(direction, np.float64)
    d -= n * np.dot(d, n)
    d /= np.linalg.norm(d)
    path, normals = [p.copy()], [n.copy()]
    for _ in range(int(length / step)):
        ang = rng.normal(0, turn_sigma)
        if rng.random() < kink_prob:
            ang += rng.choice([-1, 1]) * rng.uniform(0.4, 0.9)
        b = np.cross(n, d)
        d = np.cos(ang) * d + np.sin(ang) * b
        p = path[-1] + d * step
        c, n2, _, _ = surf.local_frame(p)
        if np.dot(n2, n) < 0:
            n2 = -n2
        if np.dot(n2, n) < 0.7:  # 급격한 면 꺾임(모서리) → 종료
            break
        n = n2
        p = p - n * np.dot(p - c, n)  # 접평면으로 재투영
        d -= n * np.dot(d, n)
        d /= np.linalg.norm(d)
        if surf.tree.query(p)[0] > step * 1.5:  # 표면 밖으로 나감
            break
        path.append(p.copy())
        normals.append(n.copy())
    return np.array(path), np.array(normals)


def make_crack_path(surf: Surface, c, n, rng, length: float = 0.1, step: float = 0.003,
                    turn_sigma: float = 0.12, kink_prob: float = 0.08,
                    max_branches: int = 2, min_frac: float = 0.6):
    """시드에서 양방향으로 뻗는 본 균열 + 0~max_branches개의 분기.

    반환 (path(M,3), normals(M,3), [(bpath, bnormals), ...]) 또는 길이 부족 시 None.
    """
    d = rng.normal(size=3)
    d -= n * np.dot(d, n)
    d /= np.linalg.norm(d)
    p1, n1 = _walk(surf, c, n, rng, d, length / 2, step, turn_sigma, kink_prob)
    p2, n2 = _walk(surf, c, n, rng, -d, length / 2, step, turn_sigma, kink_prob)
    if len(p1) + len(p2) < min_frac * length / step:
        return None
    path = np.concatenate([p2[::-1], p1[1:]])
    normals = np.concatenate([n2[::-1], n1[1:]])
    if (normals @ (n / np.linalg.norm(n))).mean() < 0.85:  # 모서리/굴곡 위를 지나는 경로 거부
        return None
    branches = []
    for _ in range(rng.integers(0, max_branches + 1)):
        k = rng.integers(len(path) // 5, len(path) - len(path) // 5)
        bp, bn = _walk(surf, path[k], normals[k], rng, rng.normal(size=3),
                       length * rng.uniform(0.2, 0.45), step, turn_sigma, kink_prob)
        if len(bp) > 4:
            branches.append((bp, bn))
    return path, normals, branches


# --------------------------------------------------------------------------- 변형 알고리즘
def _dist_to_polyline(X: np.ndarray, P: np.ndarray):
    """X 각 점에서 폴리라인 P까지 최소 거리와 수직 벡터(점 - 최근접점)."""
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = (AB ** 2).sum(1) + 1e-12
    best = np.full(len(X), np.inf)
    perp = np.zeros((len(X), 3))
    for j in range(len(A)):
        tt = np.clip(((X - A[j]) @ AB[j]) / L2[j], 0, 1)
        v = X - (A[j] + tt[:, None] * AB[j])
        d = np.linalg.norm(v, axis=1)
        m = d < best
        best[m] = d[m]
        perp[m] = v[m]
    return best, perp


def _size_weight(g: Gaussians, gi: np.ndarray, width: float) -> np.ndarray:
    """균열 폭보다 훨씬 큰 가우시안은 변형 영향을 줄인다(큰 얼룩 방지)."""
    s = g["scale"][gi].max(1)
    return np.clip((width * 3) / np.maximum(s, 1e-6), 0, 1).astype(np.float32)


def _crack_gaussians(g: Gaussians, surf: Surface, path, normals, width, rng,
                     depth_offset, density=3, darkness=0.25, opacity=0.97,
                     scale_len=0.75) -> Optional[Gaussians]:
    """경로를 따라 접선 방향으로 길쭉한 어두운 가우시안을 만든다.

    색은 국소 표면색 * darkness (재질에 맞춰 어둡게), 두께 방향 스케일은 폭의
    1/4로 얇게 해 표면에 붙은 선처럼 보이게 한다.
    """
    _, nn = surf.tree.query(path, k=16)
    cols = g["rgb"][surf.idx[nn]].mean(1)
    rows = []
    for j in range(len(path) - 1):
        seg = path[j + 1] - path[j]
        L = np.linalg.norm(seg)
        if L < 1e-6:
            continue
        tdir = seg / L
        n = normals[j]
        b = np.cross(n, tdir)
        b /= np.linalg.norm(b)
        q = rot_from_frame(tdir, b, n)
        for _ in range(density):
            pos = (path[j] + tdir * rng.uniform(0, 1) * L + n * depth_offset
                   + b * rng.normal(0, width * 0.15))
            w = width * rng.uniform(0.7, 1.3)
            rows.append((pos.astype(np.float32),
                         np.clip(cols[j] * darkness * rng.uniform(0.7, 1.3), 0, 1).astype(np.float32),
                         np.float32(opacity),
                         np.array([L * scale_len, w * 0.5, w * 0.25], np.float32), q))
    if not rows:
        return None
    pos, col, op, sc, q = zip(*rows)
    return {"xyz": np.array(pos), "rgb": np.array(col), "opacity": np.array(op, np.float32),
            "scale": np.array(sc), "quat": np.array(q)}


def apply_crack(g: Gaussians, surf: Surface, path, normals, branches, mode: str,
                rng: np.random.Generator, width: float = 0.002, gap: Optional[float] = None,
                local_thick: float = 0.002, darkness: float = 0.25
                ) -> Tuple[Gaussians, np.ndarray, int]:
    """균열 경로 주변 가우시안에 ``mode`` 변형을 적용한다.

    반환 (변형된 가우시안, 변경 마스크(bool, 새 가우시안 포함), 원본 개수).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}; choose from {MODES}")
    g = {k: v.copy() for k, v in g.items()}
    pts = g["xyz"]
    gap = gap if gap is not None else width * 1.5
    influence = width * 3
    changed = np.zeros(len(pts), bool)
    new: Optional[Gaussians] = None

    def add(h):
        nonlocal new
        if h is not None:
            new = h if new is None else concat(new, h)

    for P, N in [(path, normals)] + list(branches):
        if len(P) < 2:
            continue
        cand = np.unique(np.concatenate(surf.tree.query_ball_point(P, influence))).astype(int)
        if len(cand) == 0:
            continue
        gi = surf.idx[cand]
        d, perp = _dist_to_polyline(pts[gi], P)
        near = d < influence
        gi, d, perp = gi[near], d[near], perp[near]
        fall = np.exp(-0.5 * (d / (influence * 0.5)) ** 2) * _size_weight(g, gi, width)
        if mode == "darken":
            g["rgb"][gi] *= (1 - (1 - darkness) * fall)[:, None]
            changed[gi] |= fall > 0.3
        elif mode == "insert":
            add(_crack_gaussians(g, surf, P, N, width, rng, depth_offset=local_thick,
                                 darkness=darkness))
        elif mode in ("displace", "combo"):
            nrm = np.array([N[np.argmin(np.linalg.norm(P - x, axis=1))] for x in pts[gi]])
            perp_t = perp - nrm * (perp * nrm).sum(1, keepdims=True)
            side = perp_t / (np.linalg.norm(perp_t, axis=1, keepdims=True) + 1e-9)
            g["xyz"][gi] += side * (gap * 0.6 * fall)[:, None]   # 수직 방향으로 벌림
            g["xyz"][gi] -= nrm * (gap * 0.3 * fall)[:, None]    # 가장자리를 살짝 꺼트림
            changed[gi] |= fall > 0.3
            add(_crack_gaussians(g, surf, P, N, gap * 1.5, rng, depth_offset=-local_thick * 0.5,
                                 darkness=darkness * 1.3))        # 틈 속 어두운 채움
            add(_crack_gaussians(g, surf, P, N, width * 0.9, rng, depth_offset=local_thick,
                                 density=2, darkness=darkness * 0.8))  # 표면 위 얇은 그림자선
            if mode == "combo":
                g["scale"][gi] *= rng.uniform(0.85, 1.2, size=(len(gi), 1)).astype(np.float32)
                g["rgb"][gi] *= (1 - 0.3 * fall * rng.uniform(0, 1, len(gi)))[:, None]
        elif mode == "remove":
            g["opacity"][gi] *= (1 - 0.98 * fall)
            changed[gi] |= fall > 0.3
    n_old = len(pts)
    if new is not None:
        g = concat(g, new)
        changed = np.concatenate([changed, np.ones(len(new["xyz"]), bool)])
    return g, changed, n_old


def perturb_gaussians(g: Gaussians, rng: np.random.Generator, pos_sigma_rel: float = 0.1,
                      opacity_jitter: float = 0.05, color_jitter: float = 0.02) -> Gaussians:
    """재구성 잡음 모사(음성 쌍용): 위치/불투명도/색을 구조 변화 없이 살짝 교란한다.

    같은 물체를 다시 촬영해 재구성했을 때 생기는 가우시안 단위 차이를 흉내 낸다.
    위치 잡음 크기는 각 가우시안 자기 스케일에 비례한다.
    """
    g = {k: v.copy() for k, v in g.items()}
    s = g["scale"].max(1, keepdims=True)
    g["xyz"] += rng.normal(0, 1, g["xyz"].shape).astype(np.float32) * s * pos_sigma_rel
    g["opacity"] = np.clip(g["opacity"] * rng.uniform(1 - opacity_jitter, 1 + opacity_jitter,
                                                      len(g["opacity"])), 0, 1).astype(np.float32)
    g["rgb"] = np.clip(g["rgb"] * rng.uniform(1 - color_jitter, 1 + color_jitter,
                                              (len(g["rgb"]), 1)), 0, 1).astype(np.float32)
    return g
