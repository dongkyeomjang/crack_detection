"""3DGS PLY 한 장면에서 균열 전/후 시계열 쌍 데이터셋을 생성한다.

같은 카메라에서 원본(t0)과 가우시안 변형으로 균열을 넣은 사본(t1)을
렌더링하므로, "같은 화각의 두 시점" 조건을 정확히 만족하는 쌍을 무한정
만들 수 있다. 결과는 :mod:`pair_dataset` 형식(images/ + manifest.csv).

쌍 구성:
  - label 1 (균열 발생): t0 = 원본 렌더, t1 = 균열 변형본 렌더 (+ 재촬영 교란)
  - label 0 (변화 없음): t0 = 원본 렌더, t1 = 원본 재렌더 (+ 재촬영 교란).
    절반은 가우시안 단위 재구성 잡음(:func:`gs_crack.perturb_gaussians`)도 섞어,
    "다시 재구성해서 생긴 차이"를 변화로 오판하지 않게 한다.

재촬영 교란 = 카메라 위치/시선 미세 이동(3D) + 밝기/대비 변화 + 가끔 약한 블러.
교란 정책은 쌍마다 none/t1만/둘 다 중 하나를 뽑아(``--jitter_probs``) 교란의 유무가
라벨 단서가 되지 않게 하고, 균열은 화면 중앙에서 벗어난 위치에도 놓인다(``--max_offset``).

분할은 **표면 영역(y축 범위) 기준**이다. 장면이 하나뿐이므로 같은 부위가
학습/평가에 동시에 들어가는 누수를 막으려면 공간을 나눠야 한다.
  train: y < q55, val: q55 <= y < q70, test: y >= q70  (q = 표면 점 y 분위수)

사용 예::

    python scripts/make_gs_crack_pairs.py --split train --num_pairs 600 \
        --out_dir data/pairs_gs/train --workers 8
    python scripts/make_gs_crack_pairs.py --split test --num_pairs 250 \
        --out_dir data/pairs_gs/test --workers 8
    # 변형 모드 비교 그림만
    python scripts/make_gs_crack_pairs.py --demo_grid logs/gs_crack_modes.png --num_pairs 3
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gs_crack as gc  # noqa: E402
import ply_change as pc  # noqa: E402

DEFAULT_PLY = "data/ply/M60_test03_th07.ply"
SPLIT_Q = {"train": (None, 0.55), "val": (0.55, 0.70), "test": (0.70, None), "all": (None, None)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate crack pairs from a 3DGS PLY.")
    p.add_argument("--ply", type=str, default=DEFAULT_PLY, help="입력 3DGS PLY.")
    p.add_argument("--out_dir", type=str, default="data/pairs_gs/train")
    p.add_argument("--num_pairs", type=int, default=400, help="총 쌍 수 (label 0/1 반반).")
    p.add_argument("--split", type=str, default="all", choices=list(SPLIT_Q),
                   help="표면 영역 기준 분할. 시드 위치를 해당 y 범위로 제한한다.")
    p.add_argument("--modes", type=str, default="insert,displace,combo",
                   help="양성 쌍에 쓸 변형 모드(쉼표 구분). 가능: " + ",".join(gc.MODES))
    p.add_argument("--img_size", type=int, default=320, help="렌더 해상도(정사각형).")
    p.add_argument("--fov", type=float, default=25.0, help="카메라 수직 화각(도).")
    p.add_argument("--dist", type=str, default="0.22,0.4", help="카메라 거리 범위.")
    p.add_argument("--width", type=str, default="0.001,0.0025", help="균열 폭 범위(장면 단위).")
    p.add_argument("--length", type=str, default="0.05,0.12", help="균열 길이 범위(장면 단위).")
    p.add_argument("--darkness", type=str, default="0.15,0.4", help="균열 색 = 표면색 x darkness.")
    p.add_argument("--seed_max_scale", type=float, default=3.5e-3,
                   help="시드 후보 가우시안 최대 크기. 물체 재구성 해상도에 맞춰 조정(가우시안 중앙값의 ~1.5배).")
    p.add_argument("--seed_max_thick", type=float, default=0.005,
                   help="시드 주변 표면 두께(법선 방향 sigma) 상한.")
    p.add_argument("--neg_noise_frac", type=float, default=0.5,
                   help="음성 쌍 중 가우시안 재구성 잡음을 섞을 비율.")
    p.add_argument("--recon_level", type=str, default="none", choices=["none", "light", "heavy"],
                   help="t1을 모의 재구성(탈락/복제/위치·크기·색 잡음/강체)에 통과시키는 수준. "
                        "none이면 기존 방식(음성 일부에만 약한 가우시안 잡음). "
                        "지정하면 양성·음성 모두 t1이 '다른 재구성'이 되고 ICP로 재정합한다.")
    p.add_argument("--no_jitter", action="store_true", help="재촬영 교란 끄기(디버그용).")
    p.add_argument("--jitter_probs", type=str, default="0.3,0.35,0.35",
                   help="교란 정책 none/t1/both 확률.")
    p.add_argument("--max_offset", type=float, default=0.6,
                   help="균열 시드가 화면 중앙에서 벗어나는 최대 거리(화면 반폭 대비 비율).")
    p.add_argument("--save_mask", action="store_true", help="양성 쌍의 변화 마스크 PNG 저장.")
    p.add_argument("--save_ply", type=int, default=0, help="앞쪽 N개 양성 쌍의 변형 PLY도 저장.")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--demo_grid", type=str, default=None,
                   help="모드 비교 그림 경로. 지정하면 데이터셋 대신 그림만 만든다.")
    return p.parse_args()


def frange(s: str):
    a, b = (float(x) for x in s.split(","))
    return a, b


# ----------------------------------------------------------------------- 워커 상태
_G: Dict = {}


def _init_worker(ply: str, args_dict: Dict) -> None:
    try:
        import torch  # noqa: F401  (존재하면 스레드 과점 방지)
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    except Exception:
        pass
    header, data = gc.read_ply(ply)
    g = gc.unpack(data)
    surf = gc.Surface(g)
    _G.update(header=header, data=data, g=g, surf=surf, args=args_dict,
              y_range=args_dict["y_range"])


def to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def recapture_image_jitter(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """조명/초점 차이 모사 (기하 차이는 3D 카메라 교란으로 처리)."""
    img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.88, 1.12)))
    img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.9, 1.1)))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.7))))
    return img


def point_visible(g, p, eye, R, t, fov, W=64) -> bool:
    """임의 3D 점 p가 카메라에서 가려지지 않고 프레임 안에 보이는지."""
    _, depth, acc = gc.render(g, R, t, W=W, H=W, fov_deg=fov, return_aux=True)
    fx = 0.5 * W / np.tan(np.deg2rad(fov) / 2)
    pc = R @ p + t
    if pc[2] <= 0.05:
        return False
    u, v = int(fx * pc[0] / pc[2] + W / 2), int(fx * pc[1] / pc[2] + W / 2)
    if not (2 <= u < W - 2 and 2 <= v < W - 2):
        return False
    return acc[v, u] > 0.8 and depth[v, u] > np.linalg.norm(eye - p) - 0.015


def sample_scene(rng: np.random.Generator, a: Dict):
    """시드/카메라/경로를 유효할 때까지 샘플링한다. 반환 dict 또는 None.

    카메라 시선은 시드가 아니라 접평면 안에서 임의로 비낀 점을 향한다(``--max_offset``,
    화면 반폭 대비 비율). 그래야 균열이 화면 중앙에만 있지 않다.
    """
    g, surf = _G["g"], _G["surf"]
    for attempt in range(60):
        s = gc.pick_seed(surf, rng, max_scale=a["seed_max_scale"], max_thick=a["seed_max_thick"],
                         y_range=_G["y_range"])
        if s is None:
            continue
        c, n, thick = s
        dist = rng.uniform(*a["dist"])
        half_w = dist * np.tan(np.deg2rad(a["fov"]) / 2)
        tang = rng.normal(size=3)
        tang -= n * np.dot(tang, n)
        tang /= np.linalg.norm(tang)
        offset = rng.uniform(0, a["max_offset"]) * half_w
        target = c + tang * offset
        eye = gc.camera_for_seed(target, n, rng, dist=dist, tilt_deg=30)
        R, t = gc.look_at(eye, target)
        if not point_visible(g, c, eye, R, t, a["fov"]):
            continue
        res = gc.make_crack_path(surf, c, n, rng, length=rng.uniform(*a["length"]), step=0.003)
        if res is None:
            continue
        path, normals, branches = res
        return dict(c=c, n=n, thick=thick, dist=dist, eye=eye, R=R, t=t, path=path,
                    normals=normals, branches=branches, attempts=attempt, target=target,
                    offset=offset / half_w)
    return None


def make_pair(i: int) -> Optional[Dict]:
    a = _G["args"]
    rng = np.random.default_rng(a["seed"] * 1_000_003 + i)
    g, surf = _G["g"], _G["surf"]
    S = a["img_size"]
    label = i % 2
    sc = sample_scene(rng, a)
    if sc is None:
        return None
    R, t, eye, c = sc["R"], sc["t"], sc["eye"], sc["c"]
    img0 = gc.render(g, R, t, W=S, H=S, fov_deg=a["fov"])

    meta: Dict = dict(label=label, mode="", neg_type="", width=0.0, darkness=0.0,
                      length_pts=0, n_branches=0, n_changed=0, n_new=0, diff_px=0,
                      seed_x=c[0], seed_y=c[1], seed_z=c[2], dist=sc["dist"],
                      eye_x=eye[0], eye_y=eye[1], eye_z=eye[2], attempts=sc["attempts"])
    g1 = g
    if label == 1:
        mode = a["modes"][rng.integers(len(a["modes"]))]
        width = rng.uniform(*a["width"])
        darkness = rng.uniform(*a["darkness"])
        g1, changed, n_old = gc.apply_crack(g, surf, sc["path"], sc["normals"], sc["branches"],
                                            mode, rng, width=width, local_thick=sc["thick"],
                                            darkness=darkness)
        meta.update(mode=mode, width=width, darkness=darkness, length_pts=len(sc["path"]),
                    n_branches=len(sc["branches"]), n_changed=int(changed[:n_old].sum()),
                    n_new=int(len(g1["xyz"]) - n_old))
    else:
        if a["recon_level"] == "none" and rng.random() < a["neg_noise_frac"]:
            g1 = gc.perturb_gaussians(g, rng)
            meta["neg_type"] = "gsnoise"
        else:
            meta["neg_type"] = "rerender"
    if a["recon_level"] != "none":
        # t1을 독립 재구성처럼 만들고(강체 포함) ICP로 t0 좌표계에 되돌린다 — 운용 파이프라인과 동일
        g1 = pc.simulate_rereconstruction(g1, rng, a["recon_level"])
        i0 = pc.surface_subset(g); i1 = pc.surface_subset(g1)
        Rr, tr, _ = pc.icp(g1["xyz"][i1], g["xyz"][i0])
        g1 = pc.apply_rigid(g1, Rr, tr)
        meta["neg_type"] = (meta["neg_type"] + "+" if meta["neg_type"] else "") + "recon_" + a["recon_level"]

    # 변화 마스크: 교란 없는 동일 카메라 렌더 차이
    img1_clean = gc.render(g1, R, t, W=S, H=S, fov_deg=a["fov"])
    diff = np.abs(img1_clean - img0).sum(2)
    meta["diff_px"] = int((diff > 0.15).sum())

    # 재촬영 교란 정책 (교란 유무/크기가 라벨의 단서가 되지 않도록 섞는다):
    #   none : 둘 다 교란 없음 (정합·노출이 완벽한 쌍, PLY 렌더 비교 상황)
    #   t1   : t1만 카메라 미세 이동 + 이미지 교란
    #   both : t1 카메라 미세 이동, 이미지 교란은 t0/t1에 독립 적용
    jitter_mode = "none" if a["no_jitter"] else rng.choice(
        ["none", "t1", "both"], p=a["jitter_probs"])
    meta["jitter_mode"] = jitter_mode
    if jitter_mode == "none":
        img1 = img1_clean
    else:
        eye_j = eye + rng.normal(0, 0.003 * sc["dist"], 3)
        tgt_j = sc["target"] + rng.normal(0, 0.002 * sc["dist"], 3)
        Rj, tj = gc.look_at(eye_j, tgt_j)
        img1 = gc.render(g1, Rj, tj, W=S, H=S, fov_deg=a["fov"])

    name = f"pair_{i:05d}"
    out = a["out_dir"]
    p0 = os.path.join("images", f"{name}_t0.jpg")
    p1 = os.path.join("images", f"{name}_t1.jpg")
    pil0, pil1 = to_pil(img0), to_pil(img1)
    if jitter_mode in ("t1", "both"):
        pil1 = recapture_image_jitter(pil1, rng)
    if jitter_mode == "both":
        pil0 = recapture_image_jitter(pil0, rng)
    pil0.save(os.path.join(out, p0), quality=92)
    pil1.save(os.path.join(out, p1), quality=92)
    if a["save_mask"] and label == 1:
        Image.fromarray(((diff > 0.15) * 255).astype(np.uint8)).save(
            os.path.join(out, "masks", f"{name}.png"))
    if label == 1 and i < 2 * a["save_ply"]:
        data1 = gc.pack(g1, _G["data"], n_old)
        gc.zero_sh_rest(data1, np.nonzero(changed)[0])
        gc.write_ply(os.path.join(out, "ply", f"{name}_crack.ply"), _G["header"], data1)
    meta.update(name=name, image_t0=p0, image_t1=p1, offset=sc["offset"])
    return meta


def demo_grid(args, a: Dict, path: str) -> None:
    """같은 장면에 모든 모드를 적용한 비교 그림(행 = 장면, 열 = 원본 + 모드)."""
    from PIL import ImageDraw
    _init_worker(args.ply, a)
    g, surf, S = _G["g"], _G["surf"], a["img_size"]
    rows = []
    for i in range(args.num_pairs):
        rng = np.random.default_rng(a["seed"] * 7 + i)
        sc = sample_scene(rng, a)
        if sc is None:
            continue
        width = rng.uniform(*a["width"])
        tiles = [(gc.render(g, sc["R"], sc["t"], W=S, H=S, fov_deg=a["fov"]), "original")]
        for mode in gc.MODES:
            g1, _, _ = gc.apply_crack(g, surf, sc["path"], sc["normals"], sc["branches"], mode,
                                      rng, width=width, local_thick=sc["thick"], darkness=0.25)
            tiles.append((gc.render(g1, sc["R"], sc["t"], W=S, H=S, fov_deg=a["fov"]), mode))
        rows.append(tiles)
        print(f"[demo] scene {i}: seed={np.round(sc['c'], 3)} width={width:.4f}")
    canvas = Image.new("RGB", (S * len(rows[0]), S * len(rows)), "white")
    d = ImageDraw.Draw(canvas)
    for r, tiles in enumerate(rows):
        for k, (im, name) in enumerate(tiles):
            canvas.paste(to_pil(im), (k * S, r * S))
            d.text((k * S + 6, r * S + 6), name, fill=(255, 40, 40))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas.save(path)
    print(f"[demo] saved {path}")


def main() -> None:
    args = parse_args()
    header, data = gc.read_ply(args.ply)
    surf = gc.Surface(gc.unpack(data))
    ys = surf.pts[:, 1]
    lo_q, hi_q = SPLIT_Q[args.split]
    y_range = (float(np.quantile(ys, lo_q)) if lo_q is not None else -np.inf,
               float(np.quantile(ys, hi_q)) if hi_q is not None else np.inf)
    print(f"[split] {args.split}: seed y in [{y_range[0]:.3f}, {y_range[1]:.3f}) "
          f"(surface y range {ys.min():.3f}..{ys.max():.3f}, n={len(ys)})")
    a = dict(seed=args.seed, img_size=args.img_size, fov=args.fov, dist=frange(args.dist),
             width=frange(args.width), length=frange(args.length), darkness=frange(args.darkness),
             modes=[m.strip() for m in args.modes.split(",") if m.strip()],
             neg_noise_frac=args.neg_noise_frac, no_jitter=args.no_jitter,
             jitter_probs=[float(x) for x in args.jitter_probs.split(",")],
             max_offset=args.max_offset, recon_level=args.recon_level,
             seed_max_scale=args.seed_max_scale, seed_max_thick=args.seed_max_thick,
             save_mask=args.save_mask, save_ply=args.save_ply, out_dir=args.out_dir,
             y_range=y_range)
    for m in a["modes"]:
        if m not in gc.MODES:
            raise SystemExit(f"unknown mode {m}")
    if args.demo_grid:
        demo_grid(args, a, args.demo_grid)
        return

    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    if args.save_mask:
        os.makedirs(os.path.join(args.out_dir, "masks"), exist_ok=True)
    if args.save_ply:
        os.makedirs(os.path.join(args.out_dir, "ply"), exist_ok=True)

    t0 = time.time()
    rows: List[Dict] = []
    ids = list(range(args.num_pairs))
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.ply, a)) as pool:
            for k, r in enumerate(pool.imap_unordered(make_pair, ids, chunksize=2)):
                if r is not None:
                    rows.append(r)
                if (k + 1) % 50 == 0:
                    print(f"[gen] {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)")
    else:
        _init_worker(args.ply, a)
        for k, i in enumerate(ids):
            r = make_pair(i)
            if r is not None:
                rows.append(r)
            if (k + 1) % 20 == 0:
                print(f"[gen] {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)")
    rows.sort(key=lambda r: r["name"])

    with open(os.path.join(args.out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_t0", "image_t1", "label"])
        for r in rows:
            w.writerow([r["image_t0"], r["image_t1"], r["label"]])
    keys = ["name", "label", "mode", "neg_type", "width", "darkness", "length_pts", "n_branches",
            "n_changed", "n_new", "diff_px", "seed_x", "seed_y", "seed_z", "dist",
            "eye_x", "eye_y", "eye_z", "attempts", "jitter_mode", "offset"]
    with open(os.path.join(args.out_dir, "meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_pos = sum(r["label"] for r in rows)
    print(f"[done] {len(rows)} pairs ({n_pos} crack / {len(rows) - n_pos} no_change) "
          f"in {time.time() - t0:.0f}s -> {args.out_dir}/manifest.csv")


if __name__ == "__main__":
    main()
