"""PLY 두 개(t0, t1)를 받아 균열 발생 여부와 3D 위치를 출력한다.

    python scripts/detect_ply_pair.py --t0 a.ply --t1 b.ply \
        --checkpoint checkpoints/best_pair_realgs.pth --out logs/ply_pair_result.json \
        --montage logs/ply_pair_montage.png

결과 JSON: 장면 점수(최대 뷰 확률), 임계값, 판정, 상위 뷰별 확률과 히트맵 피크 3D 좌표.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gs_crack as gc  # noqa: E402
from ply_pair_detector import PlyPairDetector  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--t0", required=True)
    p.add_argument("--t1", required=True)
    p.add_argument("--checkpoint", default="checkpoints/best_pair_realgs.pth")
    p.add_argument("--k_views", type=int, default=96)
    p.add_argument("--dist", type=float, default=0.3)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--no_register", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="logs/ply_pair_result.json")
    p.add_argument("--montage", default=None, help="상위 뷰 (t0 | t1 | 히트맵 피크) 그림 경로.")
    return p.parse_args()


def montage(det, out_path, n=4):
    from PIL import Image, ImageDraw
    S = next(iter(det.renders.values()))[0].shape[0]
    rows = det.views[:n]
    canvas = Image.new("RGB", (S * 2, S * len(rows)), "white")
    d = ImageDraw.Draw(canvas)
    for r, vr in enumerate(rows):
        img0, img1 = det.renders[vr.idx]
        canvas.paste(Image.fromarray((img0 * 255).astype(np.uint8)), (0, r * S))
        canvas.paste(Image.fromarray((img1 * 255).astype(np.uint8)), (S, r * S))
        if vr.peak_uv:
            x, y = vr.peak_uv
            d.ellipse((S + x - 8, r * S + y - 8, S + x + 8, r * S + y + 8), outline=(255, 0, 0), width=2)
        d.text((4, r * S + 4), f"view {vr.idx} t0", fill=(255, 255, 0))
        d.text((S + 4, r * S + 4), f"t1 p={vr.prob:.2f}", fill=(255, 255, 0))
    canvas.save(out_path)


def main():
    a = parse_args()
    t_start = time.time()
    _, d0 = gc.read_ply(a.t0)
    _, d1 = gc.read_ply(a.t1)
    g0, g1 = gc.unpack(d0), gc.unpack(d1)
    det_model = PlyPairDetector(a.checkpoint, device=a.device, img_size=a.img_size,
                                dist=a.dist, k_views=a.k_views)
    det_model.set_reference(g0)
    print(f"[setup] {len(det_model.views)} views, t0 cached ({time.time() - t_start:.0f}s)")
    det = det_model.detect(g1, register=not a.no_register, keep_renders=4)
    top = det.top
    result = {
        "t0": a.t0, "t1": a.t1, "checkpoint": a.checkpoint,
        "score": det.score, "threshold": det_model.threshold,
        "crack": bool(det.score >= det_model.threshold),
        "icp_residual_m": det.icp_residual,
        "n_views": len(det.views),
        "n_views_above_threshold": int(sum(v.prob >= det_model.threshold for v in det.views)),
        "top_views": [{"view": v.idx, "prob": v.prob,
                       "peak_xyz": None if v.peak_xyz is None else [float(x) for x in v.peak_xyz],
                       "camera_center": [float(x) for x in det_model.views[v.idx].center]}
                      for v in det.views[:5]],
        "seconds": time.time() - t_start,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[result] score={det.score:.3f} thr={det_model.threshold:.2f} crack={result['crack']} "
          f"views>=thr: {result['n_views_above_threshold']}/{len(det.views)} | "
          f"top view {top.idx} peak_xyz={None if top.peak_xyz is None else np.round(top.peak_xyz, 3)}")
    if a.montage:
        montage(det, a.montage)
        print(f"[saved] {a.montage}")
    print(f"[saved] {a.out} ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
