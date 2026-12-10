"""PLY 쌍 탐지기(:mod:`ply_pair_detector`)의 합성 벤치마크.

원본 PLY에서 양성(균열 + 재구성 차이) / 음성(재구성 차이만) PLY 쌍을 메모리에서
만들어 점수를 매긴다. 재구성 차이 수준(light/heavy)별 AP·AUC, 임계값 기준
재현율/특이도, 위치 적중률(최고 뷰 히트맵 피크가 균열 경로 3cm 이내)을 보고한다.
t0 렌더는 카메라 세트가 고정이라 워커당 한 번만 한다.

    python scripts/eval_ply_pair.py --num_pairs 20 --levels light,heavy --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gs_crack as gc  # noqa: E402
import ply_change as pc  # noqa: E402

_G = {}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ply", default="data/ply/M60_test03_th07.ply")
    p.add_argument("--checkpoints", default="checkpoints/best_pair_realgs.pth,checkpoints/best_pair_gs.pth")
    p.add_argument("--num_pairs", type=int, default=20, help="수준별 쌍 수 (양/음 반반).")
    p.add_argument("--levels", default="light,heavy")
    p.add_argument("--modes", default="insert,displace,combo")
    p.add_argument("--width", default="0.001,0.0025")
    p.add_argument("--length", default="0.05,0.12")
    p.add_argument("--k_views", type=int, default=96)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="logs/ply_pair_bench.json")
    return p.parse_args()


def _init(ply, ckpts, k_views, img_size):
    import torch
    torch.set_num_threads(1)
    from ply_pair_detector import PlyPairDetector
    _, d = gc.read_ply(ply)
    g0 = gc.unpack(d)
    _G["g0"] = g0
    _G["surf"] = gc.Surface(g0)
    dets = []
    for c in ckpts:
        det = PlyPairDetector(c, img_size=img_size, k_views=k_views)
        if dets:  # 카메라 세트/t0 캐시 공유
            det.g0, det.views, det._t0_cache = dets[0].g0, dets[0].views, dets[0]._t0_cache
        else:
            det.set_reference(g0)
        dets.append(det)
    _G["dets"] = dets
    _G["ckpts"] = ckpts


def run_pair(task):
    level, i, a = task
    rng = np.random.default_rng(a["seed"] * 100003 + i)
    label = i % 2
    g0, surf = _G["g0"], _G["surf"]
    g_mod, paths, info = g0, None, {"mode": "", "width": 0.0}
    if label == 1:
        for _ in range(50):
            s = gc.pick_seed(surf, rng)
            if s is None:
                continue
            c, n, thick = s
            res = gc.make_crack_path(surf, c, n, rng, length=rng.uniform(*a["length"]))
            if res is not None:
                break
        path, normals, branches = res
        mode = a["modes"][rng.integers(len(a["modes"]))]
        width = rng.uniform(*a["width"])
        g_mod, _, _ = gc.apply_crack(g0, surf, path, normals, branches, mode, rng,
                                     width=width, local_thick=thick)
        paths = [path] + [b[0] for b in branches]
        info = {"mode": mode, "width": width}
    g1 = pc.simulate_rereconstruction(g_mod, rng, level)
    t0 = time.time()
    out = []
    for det, ck in zip(_G["dets"], _G["ckpts"]):
        r = det.detect(g1, register=True, keep_renders=0)
        top = r.top
        hit = None
        if label == 1 and top.peak_xyz is not None:
            hit = bool(min(np.linalg.norm(P - top.peak_xyz, axis=1).min() for P in paths) < 0.03)
        probs = np.array([v.prob for v in r.views])
        out.append({"level": level, "i": i, "label": label, "ckpt": os.path.basename(ck),
                    "score": r.score, "thr": det.threshold, "hit": hit,
                    "p_median": float(np.median(probs)), "p_p90": float(np.percentile(probs, 90)),
                    "rel_score": float(r.score - np.median(probs)),
                    "n_above": int(sum(v.prob >= det.threshold for v in r.views)),
                    "icp_med": r.icp_residual, "sec": time.time() - t0, **info})
    return out


def main():
    a = parse_args()
    cfg = dict(seed=a.seed, modes=a.modes.split(","),
               width=tuple(float(x) for x in a.width.split(",")),
               length=tuple(float(x) for x in a.length.split(",")))
    ckpts = a.checkpoints.split(",")
    tasks = [(lv, i, cfg) for lv in a.levels.split(",") for i in range(a.num_pairs)]
    rows = []
    t_start = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.ply, ckpts, a.k_views, a.img_size)) as pool:
        for k, out in enumerate(pool.imap_unordered(run_pair, tasks)):
            rows.extend(out)
            r = out[0]
            print(f"[{r['level']}] {r['i']:3d} label={r['label']} " +
                  " | ".join(f"{o['ckpt']}: {o['score']:.3f}{' hit=' + str(o['hit']) if o['hit'] is not None else ''}" for o in out)
                  + f"  ({k + 1}/{len(tasks)}, {time.time() - t_start:.0f}s)", flush=True)
    from sklearn.metrics import average_precision_score, roc_auc_score
    results = {}
    for ck in ckpts:
        for lv in a.levels.split(","):
            sel = [r for r in rows if r["ckpt"] == os.path.basename(ck) and r["level"] == lv]
            y = np.array([r["label"] for r in sel])
            p = np.array([r["score"] for r in sel])
            thr = sel[0]["thr"]
            hits = [r["hit"] for r in sel if r["hit"] is not None]
            prel = np.array([r["rel_score"] for r in sel])
            results[f"{os.path.basename(ck)}/{lv}"] = {
                "n": int(len(y)), "AP": float(average_precision_score(y, p)),
                "AUC": float(roc_auc_score(y, p)),
                "AP_rel": float(average_precision_score(y, prel)),
                "AUC_rel": float(roc_auc_score(y, prel)),
                "recall@thr": float((p[y == 1] >= thr).mean()),
                "specificity@thr": float((p[y == 0] < thr).mean()),
                "threshold": thr, "loc_hit_rate": float(np.mean(hits)) if hits else None,
                "neg_score_median": float(np.median(p[y == 0])), "pos_score_median": float(np.median(p[y == 1])),
            }
    for k, v in results.items():
        print(f"== {k}: {json.dumps(v)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=2)
    with open(a.out.replace(".json", ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(tasks)} pairs in {time.time() - t_start:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
