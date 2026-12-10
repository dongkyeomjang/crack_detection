"""시계열 쌍 기반 크랙 변화 탐지 모델 학습 스크립트.

두 가지 아키텍처를 지원한다 (``--arch``):

- ``gap``     : 전역 평균 풀링 후 차분 (초기 버전, :class:`SiameseCrackDetector`)
- ``spatial`` : 풀링 이전 공간 특징맵 차분 + 다중 스케일 + Top-k 풀링
  (:class:`SpatialSiameseCrackDetector`, 기본값). 국소 미세 균열에 대한
  민감도(재현율)를 높이기 위한 구조.

사용 예::

    # 1단계(헤드 워밍업) + 2단계(백본 부분 미세조정)를 한 번에
    python src/train_pair.py \
        --train_manifest data/pairs_combined/train.csv \
        --val_manifest data/pairs_combined/val.csv \
        --arch spatial --epochs 20 --freeze_epochs 3 --unfreeze_from 9

    # 기존 단일 이미지 모델(best.pth)의 백본으로 웜스타트
    python src/train_pair.py --train_manifest data/pairs.csv \
        --init_backbone checkpoints/best.pth

매니페스트 CSV 형식은 :mod:`pair_dataset` docstring 참고
(``image_t0,image_t1,label`` 헤더 필수).

Adam + BCE로 학습하며, 클래스 불균형(정상 쌍이 다수)을 ``--pos_weight``로
보정하고, 검증 지표 기준 최적 체크포인트 저장(``checkpoints/best_pair.pth``),
검증셋 기반 임계값 보정, 에폭별 지표 CSV 로깅을 수행한다.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# 현재 작업 디렉토리와 무관하게 형제 모듈을 임포트할 수 있게 한다.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_dataset import CrackPairDataset  # noqa: E402
from siamese_model import build_model  # noqa: E402
from train import compute_metrics, resolve_device  # noqa: E402

# 임계값 보정 시 훑어볼 후보 범위.
THRESHOLD_GRID = [i / 100 for i in range(5, 96)]


def parse_args() -> argparse.Namespace:
    """명령행 인자를 파싱한다."""
    p = argparse.ArgumentParser(
        description="Train the pair-based crack change-detection model.")
    p.add_argument("--train_manifest", type=str, required=True,
                   help="학습 쌍 매니페스트 CSV (image_t0,image_t1,label).")
    p.add_argument("--val_manifest", type=str, default=None,
                   help="검증 쌍 매니페스트 CSV. 생략 시 학습 매니페스트를 "
                        "80/20으로 분할.")
    p.add_argument("--arch", type=str, default="spatial",
                   choices=["spatial", "gap"],
                   help="spatial=풀링 이전 공간 특징맵 차분(기본), "
                        "gap=전역 풀링 후 차분(초기 버전).")
    p.add_argument("--epochs", type=int, default=20, help="최대 학습 에폭.")
    p.add_argument("--batch_size", type=int, default=32, help="배치 크기.")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Adam 학습률 (헤드 기준).")
    p.add_argument("--backbone_lr_mult", type=float, default=0.1,
                   help="백본 파라미터의 학습률 배수 (미세조정 안정화).")
    p.add_argument("--save_dir", type=str, default="checkpoints",
                   help="최적 체크포인트 저장 디렉토리.")
    p.add_argument("--ckpt_name", type=str, default="best_pair.pth",
                   help="저장할 체크포인트 파일 이름.")
    p.add_argument("--log_dir", type=str, default="logs",
                   help="에폭별 CSV 로그 디렉토리.")
    p.add_argument("--log_name", type=str, default="train_pair_log.csv",
                   help="에폭별 CSV 로그 파일 이름.")
    p.add_argument("--img_size", type=int, default=224,
                   help="정사각 리사이즈 크기.")
    p.add_argument("--patience", type=int, default=5,
                   help="조기 종료 인내 에폭 수 (선택 지표 개선 없음 기준).")
    p.add_argument("--val_split", type=float, default=0.2,
                   help="80/20 분할 시 검증 비율.")
    p.add_argument("--shift_aug", type=float, default=0.03,
                   help="학습 시 시점 간 미세 정합 오차 증강 세기 "
                        "(이미지 크기 대비 비율, 0이면 미적용).")
    p.add_argument("--pos_weight", type=str, default="auto",
                   help="양성(크랙) 클래스 손실 가중치. 'auto'면 학습셋의 "
                        "음성/양성 비율, 'none'이면 미적용, 숫자면 그 값.")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="백본을 끝까지 동결하고 헤드만 학습.")
    p.add_argument("--freeze_epochs", type=int, default=2,
                   help="백본을 동결한 채 헤드만 학습할 워밍업 에폭 수. "
                        "이후 --unfreeze_from 부터 미세조정.")
    p.add_argument("--unfreeze_from", type=int, default=9,
                   help="미세조정 시 학습 가능하게 풀 features 블록 시작 "
                        "인덱스 (0이면 백본 전체, MobileNetV3-Small은 0-12).")
    p.add_argument("--bn_mode", type=str, default="freeze",
                   choices=["freeze", "train"],
                   help="미세조정 중 백본 BatchNorm 처리. freeze(기본)는 "
                        "이동 통계를 고정한 채 가중치만 갱신한다. 동결 단계에서 "
                        "학습한 헤드가 보던 특징 분포가 유지되므로 백본 해제 "
                        "직후 성능이 무너지는 것을 막는다.")
    p.add_argument("--aux_weight", type=float, default=0.0,
                   help="스케일별 변화맵에 거는 보조 손실 가중치 "
                        "(spatial 전용, MIL 방식 deep supervision). >0이면 "
                        "각 스케일 맵이 단독으로도 판별력을 갖도록 학습돼 "
                        "변화 히트맵의 위치 선택성이 좋아진다.")
    p.add_argument("--topk_ratio", type=float, default=0.1,
                   help="spatial 아키텍처의 Top-k 공간 풀링 비율.")
    p.add_argument("--shift_radius", type=int, default=1,
                   help="spatial 아키텍처의 이동 허용 차분 반경(특징맵 격자).")
    p.add_argument("--select_metric", type=str, default="val_ap",
                   choices=["val_loss", "val_f1", "val_ap"],
                   help="최적 체크포인트 선택 기준. val_ap=평균 정밀도(PR-AUC) "
                        "로 임계값과 무관하게 민감도를 보는 기본값.")
    p.add_argument("--init_backbone", type=str, default=None,
                   help="기존 단일 이미지 체크포인트(best.pth)에서 백본 "
                        "가중치를 이식해 웜스타트.")
    p.add_argument("--resume", type=str, default=None,
                   help="쌍 모델 체크포인트의 전체 가중치를 불러와 학습을 "
                        "이어간다 (--init_backbone보다 우선).")
    p.add_argument("--num_workers", type=int, default=2,
                   help="DataLoader 워커 프로세스 수.")
    p.add_argument("--seed", type=int, default=42, help="랜덤 시드.")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="연산 디바이스. 'auto'는 CUDA/MPS 가용 시 사용.")
    return p.parse_args()


def build_datasets(args: argparse.Namespace) -> Tuple[object, object]:
    """train/val 데이터셋을 구성한다.

    ``--val_manifest``가 있으면 그대로 사용하고, 없으면 학습 매니페스트를
    80/20(``--val_split`` 설정 가능)으로 분할한다.
    """
    if args.val_manifest:
        print(f"[data] Using manifests: {args.train_manifest} | "
              f"{args.val_manifest}")
        train_ds = CrackPairDataset(args.train_manifest, train=True,
                                    img_size=args.img_size,
                                    shift_aug=args.shift_aug)
        val_ds = CrackPairDataset(args.val_manifest, train=False,
                                  img_size=args.img_size)
        return train_ds, val_ds

    print(f"[data] Single manifest; applying {1 - args.val_split:.0%}/"
          f"{args.val_split:.0%} train/val split on {args.train_manifest}")
    # 같은 쌍 목록에 대한 두 뷰: 학습용은 증강, 검증용은 클린 파이프라인.
    train_view = CrackPairDataset(args.train_manifest, train=True,
                                  img_size=args.img_size,
                                  shift_aug=args.shift_aug)
    val_view = CrackPairDataset(args.train_manifest, train=False,
                                img_size=args.img_size)

    n = len(train_view)
    n_val = int(round(n * args.val_split))
    generator = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=generator).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return Subset(train_view, train_idx), Subset(val_view, val_idx)


def dataset_labels(dataset) -> List[int]:
    """``Subset``으로 감싸였을 수도 있는 데이터셋에서 label 목록을 얻는다."""
    if isinstance(dataset, Subset):
        base = dataset.dataset.labels
        return [base[i] for i in dataset.indices]
    return dataset.labels


def resolve_pos_weight(spec: str, labels: List[int]) -> Optional[float]:
    """``--pos_weight`` 문자열을 실제 가중치 값으로 해석한다."""
    if spec.lower() in ("none", "off", "0"):
        return None
    if spec.lower() == "auto":
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos == 0:
            return None
        return n_neg / n_pos
    return float(spec)


def average_precision(y_true: List[int], y_prob: List[float]) -> float:
    """평균 정밀도(PR 곡선 아래 면적)를 계산한다.

    임계값을 고정하지 않고 순위만으로 민감도를 평가하므로, 양성이 적은
    변화 탐지에서 정확도보다 훨씬 신뢰할 만한 모델 선택 기준이다.
    """
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0
    order = sorted(range(len(y_prob)), key=lambda i: y_prob[i], reverse=True)
    tp = 0
    score = 0.0
    for rank, idx in enumerate(order, start=1):
        if y_true[idx] == 1:
            tp += 1
            score += tp / rank  # 이 지점의 정밀도를 재현율 증가분마다 누적
    return score / n_pos


def best_threshold(y_true: List[int], y_prob: List[float]) -> Tuple[float, Dict[str, float]]:
    """검증셋에서 F1을 최대화하는 임계값과 그때의 지표를 찾는다."""
    best_t, best_f1, best_metrics = 0.5, -1.0, {}
    for t in THRESHOLD_GRID:
        preds = [1 if p >= t else 0 for p in y_prob]
        metrics = compute_metrics(y_true, preds)
        if metrics["f1"] > best_f1:
            best_t, best_f1, best_metrics = t, metrics["f1"], metrics
    return best_t, best_metrics


def forward_probs(model, x_t0, x_t1, return_aux: bool = False):
    """``(logits, probs[, aux_logits])``를 반환한다.

    로짓을 직접 내놓는 모델(spatial)은 ``BCEWithLogitsLoss``를 쓸 수 있어
    수치적으로 안정적이고 ``pos_weight``를 그대로 지원한다. 시그모이드가
    내장된 기존 모델(gap)은 확률에서 로짓을 되돌리지 않고 확률만 쓴다.
    """
    if hasattr(model, "forward_logits"):
        if return_aux:
            logits, aux = model.forward_logits(x_t0, x_t1, return_aux=True)
            return logits, torch.sigmoid(logits), aux
        logits = model.forward_logits(x_t0, x_t1)
        return logits, torch.sigmoid(logits)
    probs = model(x_t0, x_t1)
    return (probs, probs, []) if return_aux else (probs, probs)


def make_criterion(model, pos_weight: Optional[float], device):
    """아키텍처에 맞는 손실 함수를 만든다 (양성 가중치 반영)."""
    if hasattr(model, "forward_logits"):
        weight = (torch.tensor([pos_weight], device=device)
                  if pos_weight else None)
        return nn.BCEWithLogitsLoss(pos_weight=weight)

    bce = nn.BCELoss(reduction="none")

    def weighted_bce(probs: torch.Tensor, labels: torch.Tensor):
        # 확률 출력 모델에는 샘플별 가중치로 동일 효과를 낸다.
        loss = bce(probs.clamp(1e-7, 1 - 1e-7), labels)
        if pos_weight:
            loss = loss * (1.0 + (pos_weight - 1.0) * labels)
        return loss.mean()

    return weighted_bce


def run_epoch(model, loader, criterion, device, optimizer=None,
              freeze_backbone_bn: bool = False, aux_weight: float = 0.0):
    """한 에폭을 수행한다. ``optimizer``가 주어지면 학습, 아니면 평가.

    Args:
        freeze_backbone_bn: ``True``면 백본을 eval 모드로 두어 BatchNorm의
            이동 통계를 고정한다. 백본 동결 단계에서는 물론, 미세조정
            단계에서도 (``--bn_mode freeze``) 특징 분포를 안정적으로 유지해
            헤드가 학습한 전제가 깨지지 않게 한다.

    Returns:
        ``(mean_loss, y_true, y_prob)``.
    """
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and freeze_backbone_bn:
        model.features.eval()

    total_loss, n_samples = 0.0, 0
    y_true: List[int] = []
    y_prob: List[float] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images_t0, images_t1, labels in loader:
            images_t0 = images_t0.to(device)
            images_t1 = images_t1.to(device)
            labels = labels.to(device)
            use_aux = is_train and aux_weight > 0
            if use_aux:
                outputs, probs, aux_logits = forward_probs(
                    model, images_t0, images_t1, return_aux=True)
            else:
                outputs, probs = forward_probs(model, images_t0, images_t1)
                aux_logits = []
            loss = criterion(outputs, labels)
            for aux in aux_logits:
                # 각 스케일 맵의 Top-k 집계만으로도 쌍 라벨을 맞히도록 압력.
                loss = loss + aux_weight * criterion(aux, labels) / len(
                    aux_logits)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch = labels.size(0)
            total_loss += loss.item() * batch
            n_samples += batch
            y_prob.extend(probs.detach().float().cpu().tolist())
            y_true.extend(labels.long().cpu().tolist())

    return total_loss / max(n_samples, 1), y_true, y_prob


def build_optimizer(model, args: argparse.Namespace):
    """헤드와 백본에 서로 다른 학습률을 주는 옵티마이저를 만든다."""
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        (backbone_params if name.startswith("features.")
         else head_params).append(param)
    groups = [{"params": head_params, "lr": args.lr}]
    if backbone_params:
        groups.append({"params": backbone_params,
                       "lr": args.lr * args.backbone_lr_mult})
    # requires_grad=False인 파라미터는 grad가 None이라 Adam이 건너뛰므로,
    # 워밍업 단계에서도 그룹 구성을 바꿀 필요가 없다.
    return torch.optim.Adam(groups)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"[setup] device={device} | arch={args.arch}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    train_ds, val_ds = build_datasets(args)
    train_labels = dataset_labels(train_ds)
    n_pos = sum(train_labels)
    print(f"[data] train={len(train_ds)} pairs "
          f"(crack={n_pos}, no_change={len(train_labels) - n_pos}) | "
          f"val={len(val_ds)} pairs | shift_aug={args.shift_aug}")

    # CPU에서는 멀티프로세스 워커가 오버헤드만 더하므로 GPU에서만 사용.
    workers = args.num_workers if device.type != "cpu" else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=workers,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=workers,
                            pin_memory=device.type == "cuda")

    model_kwargs: Dict[str, object] = {}
    if args.arch == "spatial":
        model_kwargs = {"topk_ratio": args.topk_ratio,
                        "shift_radius": args.shift_radius}
    model = build_model(args.arch, pretrained=True,
                        freeze_backbone=True, **model_kwargs).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[model] resumed full weights from {args.resume} "
              f"(epoch {ckpt.get('epoch', '?')})")
    elif args.init_backbone:
        n_loaded = model.load_backbone_from_checkpoint(args.init_backbone,
                                                       device)
        print(f"[model] warm-started backbone from {args.init_backbone} "
              f"({n_loaded} tensors)")

    pos_weight = resolve_pos_weight(args.pos_weight, train_labels)
    criterion = make_criterion(model, pos_weight, device)
    optimizer = build_optimizer(model, args)
    print(f"[train] pos_weight={pos_weight} | head_lr={args.lr} | "
          f"backbone_lr={args.lr * args.backbone_lr_mult} | "
          f"bn_mode={args.bn_mode} | select_metric={args.select_metric}")

    # 백본 동결/해제 스케줄: 항상 헤드 워밍업으로 시작한다. 무작위 초기화된
    # 차분 헤드의 큰 그래디언트가 사전학습 백본을 망가뜨리는 것을 막는다.
    if args.freeze_backbone:
        unfreeze_epoch = None
        print("[train] backbone frozen for the whole run (--freeze_backbone)")
    else:
        unfreeze_epoch = max(1, args.freeze_epochs + 1)
        print(f"[train] head warm-up for {args.freeze_epochs} epoch(s), "
              f"then unfreeze features[{args.unfreeze_from}:]")

    log_path = os.path.join(args.log_dir, args.log_name)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "stage", "train_loss", "val_loss", "val_accuracy",
             "val_precision", "val_recall", "val_f1", "val_ap",
             "val_f1_at_best_t", "best_t"])

    best_score = float("-inf")
    epochs_no_improve = 0
    best_path = os.path.join(args.save_dir, args.ckpt_name)
    backbone_frozen = True

    for epoch in range(1, args.epochs + 1):
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            n_unfrozen = model.set_backbone_trainable(args.unfreeze_from)
            backbone_frozen = False
            print(f"[train] epoch {epoch}: unfroze backbone from "
                  f"features[{args.unfreeze_from}] "
                  f"({n_unfrozen:,} params)")

        stage = "warmup" if backbone_frozen else "finetune"
        freeze_bn = backbone_frozen or args.bn_mode == "freeze"
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device,
                                     optimizer,
                                     freeze_backbone_bn=freeze_bn,
                                     aux_weight=args.aux_weight)
        val_loss, y_true, y_prob = run_epoch(model, val_loader, criterion,
                                             device)

        preds = [1 if p >= 0.5 else 0 for p in y_prob]
        metrics = compute_metrics(y_true, preds)
        val_ap = average_precision(y_true, y_prob)
        cal_t, cal_metrics = best_threshold(y_true, y_prob)

        print(f"[epoch {epoch:>3}/{args.epochs}] ({stage}) "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"acc={metrics['accuracy']:.4f} rec={metrics['recall']:.4f} "
              f"f1={metrics['f1']:.4f} AP={val_ap:.4f} "
              f"| best_t={cal_t:.2f} f1@t={cal_metrics['f1']:.4f}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, stage, f"{train_loss:.6f}", f"{val_loss:.6f}",
                f"{metrics['accuracy']:.6f}", f"{metrics['precision']:.6f}",
                f"{metrics['recall']:.6f}", f"{metrics['f1']:.6f}",
                f"{val_ap:.6f}", f"{cal_metrics['f1']:.6f}", f"{cal_t:.2f}"])

        score = {"val_loss": -val_loss, "val_f1": metrics["f1"],
                 "val_ap": val_ap}[args.select_metric]
        if score > best_score + 1e-6:
            best_score = score
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_metrics": metrics,
                "val_ap": val_ap,
                "val_metrics_at_threshold": cal_metrics,
                "img_size": args.img_size,
                "threshold": cal_t,
                "arch": ("spatial_siamese_mobilenet_v3_small"
                         if args.arch == "spatial"
                         else "siamese_mobilenet_v3_small"),
                "model_kwargs": model_kwargs,
                "pos_weight": pos_weight,
                "stage": stage,
                "bn_mode": args.bn_mode,
                "aux_weight": args.aux_weight,
                "labels": {"no_change": 0, "crack": 1},
                "created": datetime.now().isoformat(timespec="seconds"),
            }, best_path)
            print(f"         -> saved best checkpoint ({best_path}, "
                  f"{args.select_metric}={score:.4f}, "
                  f"calibrated threshold={cal_t:.2f})")
        else:
            epochs_no_improve += 1
            # 백본을 아직 풀지 않았다면 조기 종료를 미룬다 (본 학습은 이제부터).
            if backbone_frozen and unfreeze_epoch is not None:
                epochs_no_improve = 0
            elif epochs_no_improve >= args.patience:
                print(f"[early-stop] no {args.select_metric} improvement for "
                      f"{args.patience} epochs; stopping.")
                break

    print(f"[done] best {args.select_metric}={best_score:.4f} | "
          f"checkpoint: {best_path}")
    print(f"[done] per-epoch log: {log_path}")


if __name__ == "__main__":
    main()
