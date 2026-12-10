"""PLY 대 PLY 변화 탐지기의 합성 벤치마크.

원본 PLY 하나에서
  양성: t1 = 재구성차이( 균열변형(t0) )
  음성: t1 = 재구성차이( t0 )
쌍을 메모리에서 만들어 :func:`ply_change.detect_change` 점수를 매기고,
재구성 차이 수준(none/light/heavy)별로 AP·AUC와 **위치 적중률**(최고 셀이 실제
균열 경로 2cm 이내)을 보고한다.

사용 예::

    python scripts/eval_ply_change.py --num_pairs 60 --levels light,heavy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gs_crack as gc  # noqa: E402
import ply_change as pc  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ply", default="data/ply/M60_test03_th07.ply")
    p.add_argument("--num_pairs", type=int, default=60, help="수준별 쌍 수 (양/음 반반).")
    p.add_argument("--levels", default="none,light,heavy")
    p.add_argument("--modes", default="insert,displace,combo")
    p.add_argument("--width", default="0.001,0.0025")
    p.add_argument("--length", default="0.05,0.12")
    p.add_argument("--cell", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="logs/ply_change_bench.json")
    p.add_argument("--viz", type=int, default=0, help="앞쪽 N개 양성 쌍 탐지 결과 렌더 저장.")
    return p.parse_args()


def path_min_dist(point, paths):
    return min(np.linalg.norm(P - point, axis=1).min() for P in paths)


def main():
    a = parse_args()
    header, data = gc.read_ply(a.ply)
    g0 = gc.unpack(data)
    surf = gc.Surface(g0)
    modes = a.modes.split(",")
    wlo, whi = (float(x) for x in a.width.split(","))
    llo, lhi = (float(x) for x in a.length.split(","))
    results = {}
    rows = []
    t_start = time.time()
    for level in a.levels.split(","):
        ys, ps, hits, meta = [], [], [], []
        for i in range(a.num_pairs):
            rng = np.random.default_rng(a.seed * 100003 + i)
            label = i % 2
            paths = None
            g_mod = g0
            info = {"mode": "", "width": 0.0}
            if label == 1:
                for _ in range(50):
                    s = gc.pick_seed(surf, rng)
                    if s is None:
                        continue
                    c, n, thick = s
                    res = gc.make_crack_path(surf, c, n, rng, length=rng.uniform(llo, lhi))
                    if res is not None:
                        break
                path, normals, branches = res
                mode = modes[rng.integers(len(modes))]
                width = rng.uniform(wlo, whi)
                g_mod, _, _ = gc.apply_crack(g0, surf, path, normals, branches, mode, rng,
                                             width=width, local_thick=thick)
                paths = [path] + [b[0] for b in branches]
                info = {"mode": mode, "width": width, "n_path": len(path)}
            g1 = pc.simulate_rereconstruction(g_mod, rng, level)
            t0 = time.time()
            r = pc.detect_change(g0, g1, register=(level != "none"), cell=a.cell,
                                 keep_debug=(label == 1 and i < 2 * a.viz))
            dt = time.time() - t0
            hit = None
            if label == 1 and r.cells:
                # 변화 셀은 정합 후 t0 좌표계. 균열 경로도 t0 좌표계라 바로 비교 가능.
                hit = path_min_dist(r.cells[0]["center"], paths) < 0.02
                hits.append(hit)
            ys.append(label)
            ps.append(r.score)
            rows.append({"level": level, "i": i, "label": label, "score": round(r.score, 3),
                         "hit": hit, "icp_med": round(r.icp_residual, 5), "sec": round(dt, 1), **info})
            print(f"[{level}] {i:3d} label={label} score={r.score:6.2f} "
                  f"{'hit=' + str(hit) if hit is not None else ''} {info.get('mode', '')} "
                  f"icp_med={r.icp_residual:.4f} ({dt:.1f}s)")
            if label == 1 and i < 2 * a.viz:
                visualize(g0, g1, r, paths, rng, f"logs/ply_change_viz_{level}_{i:03d}.png")
        ys, ps = np.array(ys), np.array(ps)
        neg = ps[ys == 0]
        thr = np.quantile(neg, 0.9) if len(neg) else 0.0
        results[level] = {
            "n": int(len(ys)), "AP": float(average_precision_score(ys, ps)),
            "AUC": float(roc_auc_score(ys, ps)),
            "recall@spec0.9": float((ps[ys == 1] >= thr).mean()),
            "loc_hit_rate": float(np.mean(hits)) if hits else None,
            "neg_score_median": float(np.median(neg)), "pos_score_median": float(np.median(ps[ys == 1])),
        }
        print(f"== {level}: {json.dumps(results[level])}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    with open(a.out.replace(".json", ".csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(rows)} pairs in {time.time() - t_start:.0f}s -> {a.out}")


def visualize(g0, g1, r, paths, rng, out_path):
    """t1을 렌더하고, 탐지된 상위 셀의 이상 가우시안을 빨갛게 칠해 같은 시점에서 비교."""
    from PIL import Image, ImageDraw
    dbg = r.per_gaussian
    c = r.cells[0]["center"]
    # 상위 3개 셀 안의 높은 z 가우시안을 표시
    hi = np.zeros(len(dbg["z"]), bool)
    for cell in r.cells[:3]:
        hi |= (np.abs(dbg["pts"] - cell["center"]).max(1) < 0.0075) & (dbg["z"] > 3.0)
    g1r = pc.apply_rigid(g1, *r.rigid)
    i1 = dbg["idx_t1"]
    g_mark = {k: v.copy() for k, v in g1r.items()}
    mark_idx = i1[hi[dbg["is_t1"]]]
    g_mark["rgb"][mark_idx] = np.array([1.0, 0.1, 0.1], np.float32)
    # 카메라: 실제 균열 중심의 바깥 방향에서
    surf = gc.Surface(g0)
    pc0 = np.concatenate(paths).mean(0)
    _, n, _, _ = surf.local_frame(pc0, k=80)
    n = surf.outward(pc0, n)
    eye = pc0 + n * 0.35
    R, t = gc.look_at(eye, pc0)
    S = 288
    tiles = [gc.render(g0, R, t, W=S, H=S, fov_deg=25), gc.render(g1r, R, t, W=S, H=S, fov_deg=25),
             gc.render(g_mark, R, t, W=S, H=S, fov_deg=25)]
    canvas = Image.new("RGB", (S * 3, S), "white")
    d = ImageDraw.Draw(canvas)
    for k, (im, name) in enumerate(zip(tiles, ["t0", "t1 (registered)",
                                               f"detected (score={r.score:.1f}, top cell {np.linalg.norm(c - pc0) * 100:.1f}cm from crack)"])):
        canvas.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)), (k * S, 0))
        d.rectangle((k * S, 0, k * S + 6 * len(name) + 8, 14), fill=(0, 0, 0))
        d.text((k * S + 4, 2), name, fill=(255, 255, 80))
    canvas.save(out_path)


if __name__ == "__main__":
    main()
