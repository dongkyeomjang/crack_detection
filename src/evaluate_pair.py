"""시계열 쌍 기반 크랙 변화 탐지 모델 평가 스크립트.

임계값 하나의 정확도만으로는 변화 탐지 성능을 판단할 수 없다(정상 쌍이
다수라 "전부 정상"이라고만 해도 정확도가 높게 나온다). 그래서 다음을
함께 보고한다:

- **Recall(민감도)**: 실제 크랙 발생 쌍 중 잡아낸 비율 — 안전 점검의 핵심.
- **Specificity(정상 상태 분류 정확도)**: 변화 없는 쌍을 정상이라 판정한 비율.
- **AP / ROC-AUC**: 임계값과 무관한 순위 품질.
- **임계값 스윕**: 운용 임계값을 고르기 위한 표.

사용 예::

    python src/evaluate_pair.py --manifest data/pairs_real/test/manifest.csv \
        --checkpoint checkpoints/best_pair_spatial.pth --plot

    # 체크포인트에 저장된 보정 임계값 대신 0.5 고정으로 평가
    python src/evaluate_pair.py --manifest data/pairs_real/test/manifest.csv \
        --checkpoint checkpoints/best_pair.pth --threshold 0.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_dataset import CrackPairDataset  # noqa: E402
from siamese_model import build_from_checkpoint  # noqa: E402
from train import resolve_device  # noqa: E402
from train_pair import THRESHOLD_GRID, average_precision  # noqa: E402


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Evaluate a pair-based crack change-detection model.")
    p.add_argument("--manifest", type=str, required=True,
                   help="평가할 쌍 매니페스트 CSV (label 컬럼 필수).")
    p.add_argument("--checkpoint", type=str,
                   default="checkpoints/best_pair.pth",
                   help="평가할 체크포인트 경로.")
    p.add_argument("--threshold", type=str, default="ckpt",
                   help="판정 임계값. 'ckpt'=체크포인트에 저장된 보정값, "
                        "'auto'=이 데이터셋에서 F1 최대화(상한 확인용), "
                        "숫자면 그 값.")
    p.add_argument("--batch_size", type=int, default=32, help="배치 크기.")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="연산 디바이스.")
    p.add_argument("--num_workers", type=int, default=2,
                   help="DataLoader 워커 프로세스 수 (CPU에서는 0).")
    p.add_argument("--plot", action="store_true",
                   help="혼동행렬 + PR 곡선 PNG를 --out_dir에 저장.")
    p.add_argument("--out_dir", type=str, default="logs",
                   help="플롯/결과 JSON 저장 디렉토리.")
    p.add_argument("--tag", type=str, default=None,
                   help="저장 파일 이름에 붙일 태그 (기본: 체크포인트 이름).")
    p.add_argument("--save_scores", action="store_true",
                   help="쌍별 확률을 CSV로 저장 (오답 분석용).")
    p.add_argument("--save_threshold", action="store_true",
                   help="이 데이터셋에서 정한 임계값을 체크포인트에 다시 "
                        "저장한다. **검증(val) 매니페스트에만 사용할 것** — "
                        "테스트셋으로 임계값을 고르면 성능이 부풀려진다.")
    p.add_argument("--target_specificity", type=float, default=None,
                   help="이 특이도 이상을 유지하면서 재현율을 최대화하는 "
                        "임계값을 함께 보고한다 (운용 기준 선택용).")
    return p.parse_args()


def confusion(y_true: List[int], y_pred: List[int]) -> Dict[str, int]:
    """혼동행렬 4칸을 센다."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def metrics_at(y_true: List[int], y_prob: List[float],
               threshold: float) -> Dict[str, float]:
    """임계값 하나에 대한 전체 지표를 계산한다."""
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    cm = confusion(y_true, y_pred)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = max(tp + tn + fp + fn, 1)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        **{k: float(v) for k, v in cm.items()},
    }


def roc_auc(y_true: List[int], y_prob: List[float]) -> float:
    """ROC 곡선 아래 면적 (동점 처리를 위해 순위 기반 공식 사용)."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = sorted(range(len(y_prob)), key=lambda i: y_prob[i])
    ranks = [0.0] * len(y_prob)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and y_prob[order[j + 1]] == y_prob[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 동점 구간은 평균 순위 부여
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(r for r, t in zip(ranks, y_true) if t == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@torch.no_grad()
def collect_scores(model, loader, device) -> Tuple[List[int], List[float]]:
    """데이터셋 전체의 ``(정답, 예측 확률)``을 모은다."""
    y_true: List[int] = []
    y_prob: List[float] = []
    for images_t0, images_t1, labels in loader:
        probs = model(images_t0.to(device), images_t1.to(device))
        y_prob.extend(probs.float().cpu().tolist())
        y_true.extend(labels.long().tolist())
    return y_true, y_prob


def resolve_threshold(spec: str, ckpt: dict, y_true: List[int],
                      y_prob: List[float]) -> Tuple[float, str]:
    """``--threshold`` 문자열을 실제 값으로 해석한다."""
    if spec == "ckpt":
        return float(ckpt.get("threshold", 0.5)), "checkpoint-calibrated"
    if spec == "auto":
        best_t, best_f1 = 0.5, -1.0
        for t in THRESHOLD_GRID:
            m = metrics_at(y_true, y_prob, t)
            if m["f1"] > best_f1:
                best_t, best_f1 = t, m["f1"]
        return best_t, "oracle (this dataset)"
    return float(spec), "user-specified"


def threshold_for_specificity(y_true: List[int], y_prob: List[float],
                              target: float) -> Optional[Dict[str, float]]:
    """주어진 특이도 이상을 만족하는 지점 중 재현율이 최대인 것을 찾는다."""
    candidates = [metrics_at(y_true, y_prob, t) for t in THRESHOLD_GRID]
    feasible = [m for m in candidates if m["specificity"] >= target]
    if not feasible:
        return None
    return max(feasible, key=lambda m: m["recall"])


def print_report(name: str, m: Dict[str, float]) -> None:
    """지표 하나를 사람이 읽기 좋은 형태로 출력한다."""
    print(f"\n[{name}] threshold={m['threshold']:.2f}")
    print(f"  Accuracy            : {m['accuracy']:.4f}")
    print(f"  Precision           : {m['precision']:.4f}")
    print(f"  Recall (민감도)      : {m['recall']:.4f}")
    print(f"  Specificity (정상)   : {m['specificity']:.4f}")
    print(f"  F1-score            : {m['f1']:.4f}")
    print(f"  Balanced accuracy   : {m['balanced_accuracy']:.4f}")
    print("  Confusion matrix              Predicted")
    print("                          no_change   crack")
    print(f"    Actual no_change      {int(m['tn']):>8}  {int(m['fp']):>6}")
    print(f"           crack          {int(m['fn']):>8}  {int(m['tp']):>6}")


def save_plots(y_true: List[int], y_prob: List[float], m: Dict[str, float],
               out_dir: str, tag: str) -> str:
    """혼동행렬 + PR 곡선을 한 장의 PNG로 저장한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    cm = [[int(m["tn"]), int(m["fp"])], [int(m["fn"]), int(m["tp"])]]
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["no_change", "crack"])
    ax.set_yticks([0, 1], ["no_change", "crack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (t={m['threshold']:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="black", fontsize=13)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ax = axes[1]
    ax.plot(recall, precision, lw=2)
    ax.scatter([m["recall"]], [m["precision"]], color="red", zorder=5,
               label=f"operating point (t={m['threshold']:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"PR curve (AP={average_precision(y_true, y_prob):.4f})")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, f"pair_eval_{tag}.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, ckpt = build_from_checkpoint(args.checkpoint, device)
    arch = ckpt.get("arch", "siamese_mobilenet_v3_small")
    img_size = ckpt.get("img_size", 224)
    print(f"[eval] checkpoint={args.checkpoint} | arch={arch} | "
          f"epoch={ckpt.get('epoch', '?')} | device={device}")

    dataset = CrackPairDataset(args.manifest, train=False, img_size=img_size)
    workers = args.num_workers if device.type != "cpu" else 0
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=workers)
    n_pos = sum(dataset.labels)
    print(f"[eval] {args.manifest}: {len(dataset)} pairs "
          f"(crack={n_pos}, no_change={len(dataset) - n_pos})")

    y_true, y_prob = collect_scores(model, loader, device)

    ap = average_precision(y_true, y_prob)
    auc = roc_auc(y_true, y_prob)
    print(f"\n[ranking] AP (PR-AUC) = {ap:.4f} | ROC-AUC = {auc:.4f}")

    threshold, origin = resolve_threshold(args.threshold, ckpt, y_true, y_prob)
    main_metrics = metrics_at(y_true, y_prob, threshold)
    print_report(f"{origin} threshold", main_metrics)

    if args.target_specificity is not None:
        target = threshold_for_specificity(y_true, y_prob,
                                           args.target_specificity)
        if target is None:
            print(f"\n[target] specificity >= {args.target_specificity:.4f} "
                  "를 만족하는 임계값이 없습니다.")
        else:
            print_report(f"specificity >= {args.target_specificity:.4f} "
                         "제약하 최대 재현율", target)

    print("\n[sweep] threshold별 지표")
    print("  thr    acc    prec    rec    spec     f1")
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = metrics_at(y_true, y_prob, t)
        print(f"  {t:.2f}  {m['accuracy']:.4f}  {m['precision']:.4f}  "
              f"{m['recall']:.4f}  {m['specificity']:.4f}  {m['f1']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or os.path.splitext(os.path.basename(args.checkpoint))[0]

    result = {
        "checkpoint": args.checkpoint,
        "arch": arch,
        "manifest": args.manifest,
        "n_pairs": len(dataset),
        "n_crack": n_pos,
        "average_precision": ap,
        "roc_auc": auc,
        "threshold_origin": origin,
        "metrics": main_metrics,
        "sweep": [metrics_at(y_true, y_prob, t) for t in THRESHOLD_GRID],
    }
    json_path = os.path.join(args.out_dir, f"pair_eval_{tag}.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[saved] metrics JSON: {json_path}")

    if args.save_scores:
        import csv as _csv
        scores_path = os.path.join(args.out_dir, f"pair_scores_{tag}.csv")
        with open(scores_path, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["image_t0", "image_t1", "label", "prob", "pred"])
            for (t0, t1, label), prob in zip(dataset.pairs, y_prob):
                w.writerow([t0, t1, label, f"{prob:.6f}",
                            1 if prob >= threshold else 0])
        print(f"[saved] per-pair scores: {scores_path}")

    if args.plot:
        print(f"[saved] plots: "
              f"{save_plots(y_true, y_prob, main_metrics, args.out_dir, tag)}")

    if args.save_threshold:
        # 체크포인트의 운용 임계값을 이 데이터셋 기준으로 갱신한다.
        full = torch.load(args.checkpoint, map_location="cpu")
        previous = full.get("threshold", 0.5)
        full["threshold"] = threshold
        full["threshold_calibration"] = {
            "manifest": os.path.abspath(args.manifest),
            "origin": origin,
            "metrics": main_metrics,
        }
        torch.save(full, args.checkpoint)
        print(f"[saved] checkpoint threshold {previous:.2f} -> "
              f"{threshold:.2f} ({args.checkpoint})")


if __name__ == "__main__":
    main()
