# Crack Detection — 3DGS (PLY) Pair-based Change Detection

Detects newly formed cracks on an object by comparing two **3D Gaussian
Splatting reconstructions (`.ply`)** of it taken at different times (t0, t1).
The system input is a pair of PLY files, not camera photos: both models are
registered, rendered from the same virtual cameras, and each rendered
(t0, t1) image pair is scored by a Siamese change-detection network.

The network uses a shared **MobileNetV3-Small** backbone (ImageNet-pretrained,
via `torchvision`) and is lightweight enough to run **on CPU** — no GPU
required.

The repository contains three stages that build on each other:

| Stage | Input | What it does | Section |
|-------|-------|--------------|---------|
| Single-image baseline | one RGB image | crack / no-crack classifier (the original starting point) | 1–5 |
| Pair model | rendered or photographed (t0, t1) image pair | change detection with a spatial-difference Siamese head | 6 |
| **PLY pipeline (current)** | two 3DGS `.ply` files | registration → rendering → pair model → verdict + 3D location | 7 |

---

## Architecture Overview

```
        Input: 3DGS model t0 (.ply)      3DGS model t1 (.ply)
                       │                          │
                       ▼                          ▼
   ┌───────────────────────────────────────────────────────┐
   │ Registration                                           │
   │  surface Gaussians -> ICP aligns t1 to t0 coordinates   │
   └───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────┐
   │ Fixed inspection camera set                            │
   │  farthest-point sampling -> K surface patches (K = 96)  │
   │  camera on each patch's outward normal, occlusion check │
   └───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────┐
   │ Rendering (numpy CPU splat renderer)                   │
   │  same camera renders t0 and t1 -> K RGB image pairs     │
   └───────────────────────────────────────────────────────┘
                       │  K x (t0, t1) images, resized, pixels 0..1
                       ▼
   ┌───────────────────────────────────────────────────────┐
   │ Pair model: shared MobileNetV3-Small backbone          │
   │  multi-scale taps (28x28, 14x14, 7x7)                   │
   │  shift-tolerant |f_t1 - f_t0| -> change logit map       │
   │  Top-k spatial pooling -> p_k (crack probability)       │
   └───────────────────────────────────────────────────────┘
                       │  per-view probability + change heatmap
                       ▼
   ┌───────────────────────────────────────────────────────┐
   │ Decision                                               │
   │  scene score = max_k p_k, compared with the calibrated  │
   │  threshold; heatmap peak of the top view is             │
   │  back-projected through depth to a 3D crack location    │
   └───────────────────────────────────────────────────────┘
                       │
                       ▼
     Output: crack verdict + scene score + 3D location (JSON)
```

Training pairs for the pair model are also generated from PLY: the Gaussians
themselves are deformed to insert a crack, and the model is rendered before
and after from the same camera (`docs/GS_CRACK_SYNTH.md`).

### Project layout

```
crack_detection/
├── data/                          # not tracked in git
│   ├── ply/                       # input 3DGS models (.ply)
│   ├── pairs_*/                   # image-pair datasets + manifest.csv
│   └── {train,val,test}/{crack,no_crack}/   # single-image baseline data
├── src/
│   ├── gs_crack.py                # PLY I/O, CPU splat renderer, crack synthesis
│   ├── ply_pair_detector.py       # PLY pair -> registration -> render -> pair model
│   ├── ply_change.py              # ICP registration, direct Gaussian/voxel comparison
│   ├── siamese_model.py           # pair models (gap / spatial)
│   ├── pair_dataset.py            # pair manifest dataset + paired transforms
│   ├── train_pair.py              # pair training (warm-up + fine-tuning)
│   ├── evaluate_pair.py           # pair metrics, threshold calibration
│   ├── inference_pair.py          # image-pair prediction
│   ├── dataset.py, model.py       # single-image baseline: data + model
│   └── train.py, evaluate.py, inference.py   # single-image baseline
├── scripts/
│   ├── detect_ply_pair.py         # main entry: two PLY files -> verdict + 3D location
│   ├── eval_ply_pair.py           # synthetic benchmark of the PLY pair detector
│   ├── eval_ply_change.py         # benchmark of direct PLY comparison
│   ├── make_gs_crack_pairs.py     # pair dataset from a PLY (Gaussian deformation)
│   ├── make_synthetic_pairs.py    # 2D synthetic pairs from single images
│   ├── make_pagoda_pairs.py       # manifest from before/after photos
│   ├── convert_multitemporal_pairs.py   # Zenodo multi-temporal set -> pairs
│   ├── visualize_pair_change.py   # t0 / t1 / change heatmap figure
│   ├── visualize_predictions.py   # single-image prediction grid
│   └── download_data.py           # single-image dataset download
├── docs/                          # GS_CRACK_SYNTH, PAGODA_PAIR_PROTOCOL, CODE_STRUCTURE
├── checkpoints/                   # model checkpoints (*.pth, not tracked in git)
├── logs/                          # metrics, figures (not tracked in git)
├── app.py                         # Streamlit demo (single-image baseline)
├── requirements.txt               # pinned dependencies
└── README.md
```

---

## Setup

Requires **Python 3.9+** (verified on Python 3.13, macOS arm64).

```bash
cd crack_detection
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 1. Prepare the dataset

The target layout is `data/{train,val,test}/{crack,no_crack}/`. The helper
script can build it from two sources:

```bash
# Auto: try Kaggle first, fall back to the reference repo (recommended).
python scripts/download_data.py

# Explicitly from Kaggle (needs the Kaggle API / kagglehub credentials):
python scripts/download_data.py --source kaggle

# Explicitly from the reference repo's pre-split data (no credentials needed):
python scripts/download_data.py --source reference --method symlink
```

**Kaggle source** — downloads
[Surface Crack Detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection)
(20,000 crack + 20,000 no-crack images) and splits it into train/val/test.

**Reference source** — reuses the already-split data shipped in
[`jaeheonk817/project-6__surface-crack-detection`](https://github.com/jaeheonk817/project-6__surface-crack-detection),
mapping its `positive -> crack` and `negative -> no_crack` folders. Clone that
repo next to this project, or pass `--reference_dir /path/to/data`.

`--method symlink` (default) links files instead of copying them (instant, no
extra disk). Use `--method copy` for a standalone copy.

> The loader (`CrackDataset`) recognises both `crack`/`no_crack` and
> `positive`/`negative` folder names, so it works with either layout directly.

---

## 2. Train

```bash
python src/train.py --data_dir data --epochs 20 --batch_size 64 --lr 1e-4
```

Behaviour:
- If `--data_dir` contains `train/` and `val/` sub-folders, they are used
  directly. Otherwise the folder is treated as a single labelled set and split
  **80/20** (configurable via `--val_split`).
- Optimizer **Adam** (`--lr`, default `1e-4`), loss **BCELoss**.
- **Early stopping** on validation loss (`--patience`, default `5`).
- Best checkpoint saved to `checkpoints/best.pth`.
- Per-epoch metrics (`train_loss, val_loss, val_accuracy, val_f1`) printed and
  written to `logs/train_log.csv`.

Useful flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--freeze_backbone` | off | Train only the head (much faster on CPU). |
| `--limit_per_class` | none | Cap images per class (fast smoke tests). |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps`. |
| `--img_size` | `224` | Square input size. |

Quick smoke test (a couple of minutes on CPU):

```bash
python src/train.py --data_dir data --epochs 3 --batch_size 32 \
    --limit_per_class 300 --freeze_backbone --device cpu
```

---

## 3. Evaluate

```bash
python src/evaluate.py --data_dir data --checkpoint checkpoints/best.pth
```

Reports **Accuracy, Precision, Recall, F1-score** and the **confusion matrix**,
and saves the confusion-matrix plot to `logs/confusion_matrix.png`.
`--data_dir` may point at the dataset root (a `val/` sub-folder is used
automatically) or directly at a folder of class sub-folders.

---

## 4. Inference (single image)

```bash
python src/inference.py --image path/to/image.jpg --checkpoint checkpoints/best.pth
```

Output:

```
Image            : path/to/image.jpg
Crack probability: 0.9873
Decision (>= 0.50): 1 (crack)
```

Runs on CPU by default. Use `--threshold` to change the decision boundary.

---

## 5. Interactive web demo (Streamlit)

Drag-and-drop one or more images and see the crack probability + decision in
the browser:

```bash
streamlit run app.py
# open the printed http://localhost:8501 URL
```

The checkpoint path and decision threshold are adjustable in the sidebar.

## 6. Temporal pair change detection (시계열 쌍 기반 크랙 탐지)

같은 위치를 두 시점(t0, t1)에 촬영한 이미지 쌍으로부터 크랙 발생(변화)
여부를 판정하는 별도 플로우. 두 가지 아키텍처를 제공한다 (`--arch`).

**(a) `gap` — 전역 풀링 후 차분 (초기 버전)**

```
resize 224x224 + pixel [0,1] → shared MobileNetV3-Small → GAP → |f_t1 - f_t0|
                                → FC(576→256) → ReLU → Dropout(0.3)
                                → FC(256→1) → Sigmoid → p(crack)
```

전역 평균으로 압축한 뒤 차분하므로, 화면 일부에만 생긴 미세 균열의 신호가
576차원 평균에 희석된다. 정상 상태는 잘 맞히지만(specificity 0.988) 크랙
재현율이 0.176에 그친 원인이다.

**(b) `spatial` — 풀링 이전 공간 특징맵 차분 (기본값)**

```
                    ┌─ tap3  (24ch, 28x28)  ┐
shared MobileNetV3 ─┼─ tap8  (48ch, 14x14)  ├─ 각 탭마다
                    └─ tap12 (576ch, 7x7)   ┘   shift-tolerant |f_t1 - f_t0|
                                                → Conv 1x1/3x3 → 변화 로짓맵
                                                → (Top-k, max, mean) 통계
                            + 전역 경로 |GAP(f_t1) - GAP(f_t0)| → FC
                            → concat → Dropout → FC → Sigmoid → p(crack)
```

순서를 뒤집은 것이 핵심이다 — **차분을 먼저, 풀링을 나중에**.

- **다중 스케일 탭**: 미세 균열은 stride 8의 얕은 특징맵에서 훨씬 잘 남는다.
- **이동 허용 차분(shift-tolerant diff)**: 각 위치마다 상대 특징맵의 ±1칸
  이웃 중 가장 잘 맞는 곳과 비교한다. 시점 간 몇 픽셀 정합 오차가 그대로
  "변화"로 잡히는 것을 막는다.
- **Top-k 공간 풀링**: 상위 10% 위치의 평균으로 집계. 전역 평균처럼
  희석되지도, 전역 최대처럼 노이즈에 흔들리지도 않는다.
- **부산물**: 위치별 변화 로짓맵 → 변화 히트맵 시각화가 가능하다.

쌍은 CSV 매니페스트로 지정한다 (상대 경로는 CSV 위치 기준):

```csv
image_t0,image_t1,label
pairs/site01_t0.jpg,pairs/site01_t1.jpg,1
pairs/site02_t0.jpg,pairs/site02_t1.jpg,0
```

`label`: `1` = 크랙 발생(변화 있음), `0` = 변화 없음. 추론용 매니페스트에서는
생략 가능.

### 학습

```bash
python src/train_pair.py \
    --train_manifest data/pairs_combined/train.csv \
    --val_manifest data/pairs_combined/val.csv \
    --arch spatial --epochs 12 --freeze_epochs 2 --unfreeze_from 4
```

학습은 **2단계**로 진행된다.

1. **헤드 워밍업** (`--freeze_epochs`): 백본을 동결하고 차분 헤드만 학습.
   무작위 초기화된 헤드의 큰 그래디언트가 사전학습 백본을 망가뜨리는 것을 막는다.
2. **백본 미세조정** (`--unfreeze_from`): 지정 인덱스부터 백본을 풀고
   백본 학습률을 `--backbone_lr_mult`(기본 0.1)배로 낮춰 함께 학습.

| Flag | Default | Description |
|------|---------|-------------|
| `--arch` | `spatial` | `spatial`(공간 차분) / `gap`(전역 풀링 후 차분) |
| `--freeze_epochs` | `2` | 헤드만 학습하는 워밍업 에폭 수 |
| `--unfreeze_from` | `9` | 미세조정할 `features` 블록 시작 인덱스 (0-12) |
| `--backbone_lr_mult` | `0.1` | 백본 학습률 배수 |
| `--bn_mode` | `freeze` | 미세조정 중 백본 BatchNorm 이동 통계 고정 여부 |
| `--shift_aug` | `0.03` | 시점 간 미세 정합 오차 증강 세기 |
| `--pos_weight` | `auto` | 양성(크랙) 손실 가중치, `auto`=음성/양성 비율 |
| `--aux_weight` | `0.0` | 스케일별 변화맵 보조 손실 (히트맵 선명도 향상) |
| `--select_metric` | `val_ap` | 체크포인트 선택 기준 (`val_ap`/`val_f1`/`val_loss`) |

> **`--bn_mode freeze`가 중요한 이유**: 워밍업 동안 백본은 eval 모드라
> BatchNorm이 저장된 이동 통계를 쓴다. 미세조정에서 이를 배치 통계로 바꾸면
> 헤드가 학습한 입력 분포가 통째로 흔들려 성능이 무너진다(실측: 백본 해제
> 직후 val AP 0.943 → 0.856). BN 통계를 고정한 채 가중치만 갱신하면
> 같은 지점에서 0.943 → 0.961로 이어진다.

학습 종료 시 검증셋에서 F1을 최대화하는 임계값이 자동 보정되어 체크포인트에
저장되고, 추론/평가에서 기본값으로 쓰인다.

### 평가

```bash
python src/evaluate_pair.py --manifest data/pairs_real/test/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth --plot --save_scores
```

정확도만이 아니라 **Recall(민감도)**, **Specificity(정상 상태 분류 정확도)**,
**AP/ROC-AUC**, 임계값 스윕 표를 함께 출력한다. 변화 탐지는 정상 쌍이
다수라 정확도 하나로는 성능을 판단할 수 없기 때문이다.
`--threshold auto`를 주면 해당 데이터셋에서의 상한(오라클 임계값)을 확인할 수 있다.

### 추론

```bash
# 단일 쌍
python src/inference_pair.py --image_t0 before.jpg --image_t1 after.jpg \
    --checkpoint checkpoints/best_pair_spatial.pth

# 매니페스트 일괄 (label이 있으면 정확도 요약 출력)
python src/inference_pair.py --pairs data/pairs_test.csv \
    --checkpoint checkpoints/best_pair_spatial.pth
```

체크포인트에 기록된 아키텍처를 자동 인식하므로 `gap`/`spatial` 어느 쪽이든
같은 명령으로 동작한다. 임계값 기본값은 체크포인트의 보정값이다.

### 변화 히트맵 시각화 (spatial 전용)

```bash
python scripts/visualize_pair_change.py \
    --pairs data/pairs_real/test/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth \
    --num 6 --select top --output logs/pair_change_map.png
```

t0 / t1 / 변화 히트맵을 나란히 그린다. 모델이 실제 균열을 보고 판단했는지,
아니면 조명·그림자를 본 것인지 확인하는 용도다.

### 데이터 증강 규칙

학습 시 랜덤 좌우 반전은 **쌍에 동일하게** 적용되고(반전이 가짜 "변화"로
학습되는 것 방지), 밝기/대비 지터와 미세 정합 오차(`--shift_aug`)는 시점 간
실제 차이를 모사하도록 **이미지별로 독립** 적용된다.

### 실제 도메인(석탑 모형) 검증

손상 전/후 촬영 규격과 검증 절차는 `docs/PAGODA_PAIR_PROTOCOL.md` 참고.
촬영 후 매니페스트 생성은 다음 한 줄이다.

```bash
python scripts/make_pagoda_pairs.py --raw_dir data/pagoda_raw \
    --out_dir data/pairs_pagoda --single_manifest
```


### 검증 결과 (2026-09-09)

학습: `data/pairs_combined`(합성 3,825 + 실측 쌍, val 1,005) / 평가: 실측
시계열 테스트셋 `data/pairs_real/test` 614쌍(크랙 131, 정상 483)과 합성
테스트셋 400쌍. 임계값은 실측 val에서 F1 기준으로 보정된 값.

| 모델 | 실측 AP | 실측 AUC | acc | recall | specificity | F1 | 합성 AP |
|------|--------:|---------:|----:|-------:|------------:|---:|--------:|
| `gap` (기존, 전역 풀링 후 차분) | 0.429 | 0.634 | 0.814 | 0.176 | 0.988 | 0.288 | 0.978 |
| `spatial` (백본 동결) | 0.796 | 0.878 | 0.906 | 0.618 | 0.983 | 0.736 | 0.999 |
| **`spatial` + 백본 미세조정** | **0.848** | **0.919** | 0.914 | 0.741 | 0.961 | **0.785** | 1.000 |
| `spatial` + 미세조정 + `--aux_weight 0.3` | 0.806 | 0.859 | 0.910 | 0.657 | 0.979 | 0.758 | 0.998 |

**동일 오탐율(specificity ≈ 0.988) 기준 비교** — 정상 상태 분류 정확도를
기존과 똑같이 유지했을 때 미세 균열을 얼마나 더 잡는가:

| 모델 | threshold | recall | specificity | precision |
|------|----------:|-------:|------------:|----------:|
| `gap` (기존) | 0.51 | 0.176 | 0.990 | 0.821 |
| `spatial` (백본 동결) | 0.57 | 0.595 | 0.992 | 0.951 |
| `spatial` + 미세조정 | 0.79 | 0.595 | 0.990 | 0.940 |
| `spatial` + 미세조정 + aux | 0.82 | **0.611** | 0.992 | 0.952 |

**정리**

- 오탐을 전혀 늘리지 않고도 **재현율 0.176 → 0.611 (3.5배)**. 풀링 이전
  공간 차분이 기여의 대부분이고(0.176 → 0.595), 백본 미세조정은 순위 품질
  (AP 0.796 → 0.848)과 F1 최적 지점의 재현율(0.618 → 0.741)을 더 끌어올린다.
- `--aux_weight`(스케일별 변화맵 보조 손실)는 분류 AP는 조금 낮지만
  **변화 히트맵의 위치 선택성이 확연히 좋다**(`logs/pair_change_map.png`).
  판단 근거를 눈으로 확인해야 하는 실제 도메인 검증에는 이쪽이 낫다.

**체크포인트 선택 가이드**

| 파일 | 용도 |
|------|------|
| `checkpoints/best_pair_spatial.pth` | 기본 탐지용 (AP/F1 최고) |
| `checkpoints/best_pair_spatial_aux.pth` | 히트맵 근거가 필요한 검증·시연용 |
| `checkpoints/best_pair_spatial_frozen.pth` | 아키텍처 기여도만 보는 ablation 대조군 |
| `checkpoints/best_pair.pth` | 기존 `gap` 베이스라인 |

**재현**

```bash
# 1) 헤드 워밍업 + 백본 미세조정
python src/train_pair.py \
    --train_manifest data/pairs_combined/train.csv \
    --val_manifest data/pairs_combined/val.csv \
    --arch spatial --epochs 12 --freeze_epochs 2 --unfreeze_from 4 \
    --backbone_lr_mult 0.1 --bn_mode freeze --pos_weight auto \
    --ckpt_name best_pair_spatial.pth

# 2) 실측 검증셋에서 운용 임계값 보정 (테스트셋으로 하면 안 됨)
python src/evaluate_pair.py --manifest data/pairs_real/val/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth \
    --threshold auto --save_threshold --target_specificity 0.9876

# 3) 실측 테스트셋 평가
python src/evaluate_pair.py --manifest data/pairs_real/test/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth --plot --save_scores
```

`--target_specificity`를 주면 "정상 오탐율을 이 수준으로 유지할 때의 최대
재현율" 지점을 함께 보고한다. 안전 점검 운용에서는 F1 최적점보다 이쪽이
기준이 되는 경우가 많다.

## 7. PLY pair detection (3DGS 모델 쌍 기반 크랙 탐지)

현재 파이프라인의 입력은 사진이 아니라 **같은 물체를 두 시점에 재구성한 3DGS
모델(`.ply`) 두 개**다. 6절의 쌍 모델은 그대로 쓰고, 그 앞에 "PLY를 사진 쌍으로
바꾸는" 단계를 둔다.

```bash
python scripts/detect_ply_pair.py --t0 before.ply --t1 after.ply \
    --checkpoint checkpoints/best_pair_realgs.pth \
    --out logs/ply_pair_result.json --montage logs/ply_pair_montage.png
```

1. 두 PLY에서 표면 가우시안을 추려 ICP로 t1을 t0 좌표계에 정합한다
   (`--no_register`로 생략 가능).
2. t0 표면을 최원점 샘플링으로 `--k_views`(기본 96)개 패치로 덮고, 패치마다
   바깥 법선 방향 `--dist` 거리에 **고정 검사 카메라**를 둔다.
3. 카메라마다 t0/t1을 렌더링해 쌍 모델에 넣는다 → 뷰별 확률과 변화 히트맵.
4. 장면 점수 = 뷰 확률의 최대값. 최고 뷰의 히트맵 피크를 depth로 역투영해
   균열의 3D 위치를 낸다.

결과 JSON에는 장면 점수, 임계값, 판정, 상위 뷰별 확률과 히트맵 피크 3D 좌표가
들어간다. `--montage`는 상위 뷰의 t0 / t1 / 히트맵 피크 그림을 저장한다.

가우시안을 직접 비교하지 않고 렌더링을 거치는 이유: 3DGS에는 표면 뒤에 가려진
어두운 가우시안이 어디에나 있어서 가우시안·복셀 단위 밝기 비교는 잡음이 균열
신호보다 크다(`src/ply_change.py`, `scripts/eval_ply_change.py` 실험). 렌더링이
가시성을 해결해 준다.

### 학습 데이터도 PLY에서 만든다

```bash
python scripts/make_gs_crack_pairs.py --ply data/ply/M60_test03_th07.ply \
    --split train --num_pairs 600 --out_dir data/pairs_gs/train --save_mask
```

가우시안 자체를 변형해 균열을 넣고(`insert` / `displace` / `combo`), 같은
카메라로 변형 전·후를 렌더링해 "같은 화각, 균열만 다른" 쌍을 만든다. 분할은
표면 위치 기준 공간 분할이라 같은 부위가 학습과 평가에 함께 들어가지 않는다.

### 결과 요약

| 평가 | 결과 |
|------|------|
| 석탑 PLY 합성 균열 test (`best_pair_all.pth`) | AP 0.995 |
| M60 PLY 합성 균열 test (`best_pair_all.pth`) | AP 0.868 |
| 실측 시계열 test (`best_pair_all.pth`) | AP 0.845 |
| PLY 쌍 직접 입력 벤치마크 (모의 재구성 차이, 16쌍) | AP 0.83 |

PLY 쌍 직접 입력에서는 재구성 간 질감 차이가 오탐으로 이어지는 부분이 남은
과제다. 실험 설계, 세부 수치, 다음 단계는 `docs/GS_CRACK_SYNTH.md` 참고.

```bash
# PLY 쌍 탐지기 합성 벤치마크
python scripts/eval_ply_pair.py --num_pairs 20 --levels light,heavy --workers 6
```

## Extra: visualise sample predictions

Render a grid of validation images with predicted label/probability
(green border = correct, red = wrong):

```bash
python scripts/visualize_predictions.py --data_dir data/val \
    --checkpoint checkpoints/best.pth --num 6 --output logs/sample_predictions.png
```

## Verified Results (single-image baseline)

End-to-end run confirmed on the Surface Crack Detection dataset (CPU, frozen
backbone, head-only training, `--limit_per_class 2000`, 8 epochs):

| Metric | Value (full 4,000-image val set) |
|--------|----------------------------------|
| Accuracy  | 0.9922 |
| Precision | 0.9930 |
| Recall    | 0.9915 |
| F1-score  | 0.9922 |

Confusion matrix (`logs/confusion_matrix.png`):

```
                Predicted
                No Crack  Crack
Actual No Crack    1986      14
       Crack         17    1983
```

Reproduce:

```bash
python src/train.py --data_dir data --epochs 8 --batch_size 64 \
    --lr 5e-4 --limit_per_class 2000 --freeze_backbone --device cpu
python src/evaluate.py --data_dir data --checkpoint checkpoints/best.pth
```

Training on the full 32,000-image train set (and/or dropping `--freeze_backbone`
to fine-tune) pushes accuracy higher still.

## Notes

- **Normalization**: per spec, inputs are scaled to `[0, 1]` only (no ImageNet
  mean/std). The pretrained backbone still transfers well on this dataset; for
  maximum accuracy you may add channel normalization and drop `--freeze_backbone`
  to fine-tune the whole network.
- The included `requirements.txt` is fully pinned to versions verified on
  Python 3.13. The code also runs on Python 3.9+.
- **Reference**: data pipeline, normalization, training/evaluation patterns are
  adapted from
  [jaeheonk817/project-6__surface-crack-detection](https://github.com/jaeheonk817/project-6__surface-crack-detection)
  (Keras/TensorFlow); here the backbone is replaced with MobileNetV3-Small and
  the stack is reimplemented in **PyTorch**.
