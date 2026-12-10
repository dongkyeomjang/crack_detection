# 석탑(파고다) 모형 손상 전/후 Pair 구축 & 실제 도메인 검증 프로토콜

공개 데이터(합성 쌍 + Zenodo 실측 시계열 쌍)로 학습·검증한 쌍 모델을
**실제 대상 도메인(3D 프린팅 석탑 모형)** 에서 검증하기 위한 촬영 규격과
실행 절차. 코드는 이미 준비되어 있으므로, 이 문서대로 촬영해서 폴더에
넣기만 하면 매니페스트 생성 → 평가 → 히트맵 확인이 명령 3줄로 끝난다.

> 왜 별도 촬영이 필요한가: 기존 단일 이미지 모델(`best.pth`)은 석탑 도메인
> 이미지 19장을 전부 crack으로 오판했다(19/19 FP). 표면 질감·조형 자체가
> 학습 데이터(콘크리트 벽면)와 다르기 때문이다. 쌍 방식은 "같은 장소의
> 시간 차이"만 보므로 도메인 이동에 강할 것으로 기대되지만, **그 기대는
> 실제 대상에서 측정되기 전까지는 가설**이다.

---

## 1. 촬영 세팅

| 항목 | 규격 | 이유 |
|------|------|------|
| 카메라 고정 | 삼각대 필수. 손상 유도 전후로 **카메라를 옮기지 않는다** | 쌍 모델의 전제는 "같은 시점(視點)" |
| 초점/줌 | 수동 고정 (AF 잠금) | 초점 변화가 가짜 변화로 잡힘 |
| 거리 | 균열 예상 폭이 **최소 2~3 px** 이상 되도록 근접 | 224×224 리사이즈 후에도 남아야 함 |
| 노출 | 자동으로 두되, **상태별로 여러 장** 찍어 조명 변화를 포함 | 조명 강건성 검증용 음성 쌍의 재료 |
| 배경 | 손상 유도 중 배경 물체를 움직이지 않기 | 배경 변화가 오탐 원인이 됨 |

**촬영 순서 (장면 1개 기준)**

1. 삼각대 고정 → 손상 **전** 상태로 **3~5장** 촬영.
   - 이때 조명을 살짝 바꾸거나(창가 커튼, 조명 각도) 시간 간격을 두고 찍는다.
   - 이 장들끼리의 조합이 **"변화 없음(label=0)" 정답 쌍**이 된다. 가장 중요한 데이터다.
2. 카메라를 건드리지 않고 손상 유도(균열 생성/부재 파손).
3. 손상 **후** 상태로 **3~5장** 촬영 (역시 조명 조건을 조금씩 다르게).
4. 다음 장면으로 이동 → 1번부터 반복.

**장면 수 권장: 최소 8~10개.** 각도(정면/측면/상단), 부위(옥개석, 탑신, 기단),
균열 크기(육안 명확 / 미세)를 섞는다. 장면 단위로 분할하므로 장면 수가
곧 평가의 통계적 신뢰도다.

**균열 크기 기록**: 가능하면 자/스케일바를 함께 찍거나, 장면별 균열 폭(mm)을
메모해 둔다. "몇 mm까지 잡히는가"가 이 검증의 핵심 결론이 된다.

---

## 2. 폴더 레이아웃

```
data/pagoda_raw/
  scene01/                  # 촬영 위치 1
    before/  IMG_001.jpg IMG_002.jpg IMG_003.jpg
    after/   IMG_010.jpg IMG_011.jpg IMG_012.jpg
  scene02/
    before/  ...
    after/   ...
  ...
```

`before`/`after` 대신 `t0`/`t1`, `normal`/`damaged`, `pre`/`post`,
`intact`/`crack` 폴더명도 인식한다.

---

## 3. 실행 (촬영 후 3단계)

```bash
# (1) 쌍 매니페스트 생성 — 전량 평가용 단일 매니페스트
python scripts/make_pagoda_pairs.py --raw_dir data/pagoda_raw \
    --out_dir data/pairs_pagoda --single_manifest

# (2) 실제 도메인 성능 측정
python src/evaluate_pair.py --manifest data/pairs_pagoda/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth \
    --tag pagoda --plot --save_scores

# (3) 근거 확인 — 모델이 진짜 균열 위치를 보고 있는지
#     히트맵은 보조 손실로 학습한 aux 체크포인트가 위치 선택성이 좋다.
python scripts/visualize_pair_change.py \
    --pairs data/pairs_pagoda/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial_aux.pth \
    --num 8 --select top --tap fine --output logs/pagoda_change_map.png
```

장면이 충분히 많아 **미세조정까지 할 경우**에는 장면 단위로 분할해서
누수 없이 학습한다:

```bash
python scripts/make_pagoda_pairs.py --raw_dir data/pagoda_raw \
    --out_dir data/pairs_pagoda --val_ratio 0.2 --test_ratio 0.3

python src/train_pair.py \
    --train_manifest data/pairs_pagoda/train/manifest.csv \
    --val_manifest data/pairs_pagoda/val/manifest.csv \
    --arch spatial --resume checkpoints/best_pair_spatial.pth \
    --epochs 8 --lr 5e-5 --freeze_epochs 1 --unfreeze_from 4 \
    --ckpt_name best_pair_pagoda.pth --log_name train_pair_pagoda.csv
```

상태별로 1장씩만 찍은 경우 `--synth_negatives`로 밝기/미세 이동 복제본을
만들어 음성 쌍을 구성할 수 있지만, **실제 재촬영본이 훨씬 낫다**. 증강
복제본은 진짜 조명·정합 변동을 대표하지 못해 특이도(specificity)를
낙관적으로 부풀린다.

---

## 4. 무엇을 보고 성공/실패를 판단하는가

| 지표 | 의미 | 목표 |
|------|------|------|
| **Specificity** | 변화 없는 쌍(같은 상태 두 장)을 정상으로 판정한 비율 | 도메인 이동에도 오탐이 폭증하지 않는지 — 여기가 무너지면 쌍 방식 자체의 근거가 흔들린다 |
| **Recall** | 손상 쌍을 잡아낸 비율 | 육안 명확 균열은 근접, 미세 균열에서 얼마나 떨어지는지 기록 |
| **AP / ROC-AUC** | 임계값과 무관한 순위 품질 | 임계값 재보정만으로 쓸 만해지는지 판단 |
| **히트맵** | 변화 위치 근거 | 균열 위에 떠야 한다. 그림자/배경에 뜨면 정합·조명 문제 |

공개 데이터(실측 시계열) 기준 현재 성능은 AP 0.848, 동일 오탐율
(specificity 0.99)에서 재현율 0.60 수준이다. 파고다 도메인에서 이 수치가
얼마나 유지되는지가 검증의 핵심 질문이다.

임계값은 공개 데이터 검증셋에서 보정된 값이 체크포인트에 들어 있다.
파고다 데이터가 충분하면 `--threshold auto`로 이 도메인에서의 상한을
확인하고, 그 차이만큼이 "도메인 재보정으로 회복 가능한 성능"이다. 장면을
학습/검증/평가로 나눴다면 **검증 매니페스트**에서 임계값을 정하고
체크포인트에 저장한 뒤 평가하는 것이 정석이다.

```bash
python src/evaluate_pair.py --manifest data/pairs_pagoda/val/manifest.csv \
    --checkpoint checkpoints/best_pair_spatial.pth \
    --threshold auto --save_threshold --target_specificity 0.99
```

---

## 5. 흔한 실패와 대처

| 증상 | 원인 | 대처 |
|------|------|------|
| 같은 상태 쌍도 crack으로 판정 | 촬영 간 카메라가 밀림 / 각도 변화 | 재촬영. 모델은 특징맵 격자 ±1칸(≈16~32 px) 수준의 오차만 흡수한다 |
| 손상 쌍을 전부 놓침 | 균열이 224 리사이즈에서 소실 | 더 근접 촬영, 또는 `--img_size 320`으로 재학습 |
| 히트맵이 배경/그림자에 뜸 | 조명 조건이 상태 간 계통적으로 다름 | before/after를 같은 조명 조건 세트로 섞어 촬영 |
| 전반적으로 확률이 한쪽으로 쏠림 | 도메인 이동에 따른 캘리브레이션 붕괴 | 소량 파인튜닝(위 명령) 또는 임계값 재보정 |
