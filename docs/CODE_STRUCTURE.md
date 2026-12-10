# 코드 구조 상세 설명

> 드론 기반 건물 외벽 균열 탐지 프로젝트의 코드 구조를, 컴퓨터공학과 학부생이
> 이해할 수 있는 수준으로 설명한 문서입니다.
> **전체 구조 → 데이터 흐름 → 파일별 상세 → 핵심 개념** 순서로 읽으면 됩니다.

---

## 1. 전체 구조 한눈에 보기

```
crack_detection/
├── src/
│   ├── dataset.py   ← 이미지 폴더를 PyTorch가 읽을 수 있는 "데이터셋"으로 변환
│   ├── model.py     ← 신경망 구조 정의 (입력 이미지 → 균열 확률)
│   ├── train.py     ← 모델을 학습시키는 메인 스크립트
│   ├── evaluate.py  ← 학습된 모델 성능 측정 (정확도, 혼동행렬)
│   └── inference.py ← 이미지 1장 넣으면 판정 결과 출력
├── scripts/
│   ├── download_data.py         ← 데이터 폴더 구조 정리
│   └── visualize_predictions.py ← 예측 결과를 그림으로 시각화
├── app.py           ← Streamlit 웹 데모
├── checkpoints/     ← 학습된 모델 가중치(best.pth) 저장
├── logs/            ← 학습 기록(csv), 그래프 이미지
└── requirements.txt ← 필요한 라이브러리 버전 고정
```

핵심은 **`src/` 안의 5개 파일**이고, 이들은 명확한 **의존 관계**로 연결됩니다:

```
        dataset.py  ─┐         model.py ─┐
                     ├──→ train.py ──→ checkpoints/best.pth
                     │                      │
                     ├──→ evaluate.py ←─────┤  (저장된 모델을 불러와 사용)
                     └──→ inference.py ←────┘
```

- `dataset.py`, `model.py` 는 **부품**(재료)
- `train.py` 는 부품을 조립해 **모델을 만들고 학습 → 파일로 저장**
- `evaluate.py`, `inference.py` 는 그 **저장된 파일을 불러와 사용**

이렇게 "데이터 / 모델 / 학습 / 평가 / 추론"을 파일로 분리한 것이 좋은 구조의 핵심입니다.
각 부분을 독립적으로 수정·테스트할 수 있기 때문이죠.

---

## 2. 데이터가 흐르는 길 (가장 중요)

딥러닝 코드를 이해하는 가장 빠른 길은 **"이미지 한 장이 숫자로 바뀌어 모델을 통과해
확률이 나오는 과정"**을 따라가는 것입니다. 텐서(tensor = 다차원 배열)의 **모양(shape)**
변화를 보세요:

```
디스크의 JPG 파일 (예: 227×227, RGB)
   │  dataset.py 가 PIL로 열고 transform 적용
   ▼
텐서 (3, 224, 224)       ← (채널=RGB 3, 높이 224, 너비 224), 값 0.0~1.0
   │  DataLoader 가 여러 장을 묶음(batch)
   ▼
텐서 (64, 3, 224, 224)   ← 64장을 한 번에 (N=배치크기)
   │  model.py 의 backbone(특징 추출)
   ▼
(64, 576, 7, 7)          ← 이미지의 "특징 지도" 576종류
   │  avgpool (공간 평균)
   ▼
(64, 576, 1, 1) → flatten → (64, 576)   ← 한 장당 576개 숫자로 요약
   │  분류 헤드 (FC → ReLU → Dropout → FC → Sigmoid)
   ▼
(64, 1) → squeeze → (64,)   ← 64장 각각의 "균열 확률" (0.0~1.0)
```

이 흐름만 머릿속에 있으면 모든 파일이 어디에 끼는지 보입니다.
y
---

## 3. 파일별 상세 설명

### `src/dataset.py` — 폴더 속 이미지를 PyTorch에 먹여주는 어댑터

PyTorch는 데이터를 `Dataset`이라는 규격으로 다룹니다. `Dataset`은 딱 **두 가지 질문**에
답할 수 있으면 됩니다:

- "데이터가 총 몇 개야?" → `__len__()`
- "n번째 데이터 줘" → `__getitem__(n)`

```python
class CrackDataset(Dataset):
    def __init__(self, root_dir, train=False, ...):
        # crack/ , no_crack/ 폴더를 훑어서
        # [(이미지경로, 라벨), ...] 리스트를 미리 만들어 둔다
        self.samples = [("data/train/crack/00001.jpg", 1), ...]

    def __len__(self):
        return len(self.samples)          # 데이터 개수

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")  # 이미지 열기
        tensor = self.transform(image)            # 숫자 텐서로 변환
        return tensor, torch.tensor(label, dtype=torch.float32)
```

**알아둘 점 3가지:**

1. **폴더 이름 = 정답 라벨(label).** `crack/` 안의 이미지는 라벨 1, `no_crack/`는 0.
   우리 코드는 레퍼런스 데이터의 `positive`/`negative` 이름도 인식하도록
   `POSITIVE_ALIASES`, `NEGATIVE_ALIASES` 집합을 둬서 두 명명 규칙 모두 처리합니다.

2. **`transform` (전처리 파이프라인)** — `build_transforms()` 함수가 만듭니다:

   ```python
   # 학습용
   Resize((224,224)) → RandomHorizontalFlip → ColorJitter(밝기/대비) → ToTensor()
   # 검증/추론용 (증강 없음)
   Resize((224,224)) → ToTensor()
   ```

   여기서 **`ToTensor()`가 두 가지 일을 동시에** 합니다: ① 이미지를 텐서로 바꾸고
   ② **픽셀값을 0~255에서 0.0~1.0으로 자동 정규화**합니다. 스펙의 "정규화" 요구사항이
   이 한 줄로 처리되는 것이죠.

3. **증강(augmentation)은 학습 때만.** 좌우 반전·밝기 변화를 주면 같은 이미지가 매번
   조금씩 달라져서, 모델이 "암기"하지 않고 일반화하도록 돕습니다. 검증/추론 때는 공정한
   측정을 위해 끕니다.

---

### `src/model.py` — 신경망 구조 (전이학습의 핵심)

```python
class CrackDetector(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=False, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=...)  # 사전학습 모델 로드
        self.features = backbone.features   # 특징 추출부만 떼어옴
        self.avgpool  = backbone.avgpool
        # 원래 달려있던 1000개 분류 헤드는 버림

        self.classifier = nn.Sequential(    # 우리만의 헤드를 새로 붙임
            nn.Linear(576, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1),   nn.Sigmoid(),
        )

    def forward(self, x):                   # 순전파: 입력 → 출력
        x = self.features(x)                # (N,3,224,224) → (N,576,7,7)
        x = self.avgpool(x)                 # → (N,576,1,1)
        x = torch.flatten(x, 1)             # → (N,576)
        x = self.classifier(x)              # → (N,1)
        return x.squeeze(1)                 # → (N,)  확률
```

**컴공 학부생이 꼭 알아야 할 개념:**

- **`nn.Module`** = 모든 PyTorch 신경망의 부모 클래스. `__init__`에서 **레이어를 정의**하고,
  `forward()`에서 **데이터가 흐르는 순서**를 적습니다. `model(x)`라고 호출하면 PyTorch가
  내부적으로 `forward(x)`를 불러줍니다.

- **전이학습(Transfer Learning)** = 이 프로젝트의 핵심 아이디어. MobileNetV3-Small은
  ImageNet(120만 장)으로 미리 학습돼 "이미지에서 모서리·질감·패턴을 뽑는 능력"을 이미
  갖췄습니다. 우리는 그 **특징 추출부(`features`)를 그대로 빌려 쓰고**, 마지막 "1000개 사물
  분류" 헤드만 떼어내 **"균열이냐 아니냐" 2지선다 헤드로 교체**합니다. 그래서 적은 데이터·
  짧은 학습으로도 99% 정확도가 나옵니다.

- **`freeze_backbone`** = 빌려온 특징 추출부의 가중치를 **고정(학습 안 함)**할지 결정.
  `True`면 새로 붙인 헤드(약 14.8만 개 파라미터)만 학습 → CPU에서도 빠름.

- **헤드 구조 해부:**
  - `Linear(576, 256)`: 576개 특징을 256개로 압축 (FC = 완전연결층)
  - `ReLU`: 음수를 0으로 (비선형성 추가 → 복잡한 패턴 학습 가능)
  - `Dropout(0.3)`: 학습 중 뉴런 30%를 무작위로 끔 (과적합 방지)
  - `Linear(256, 1)`: 최종적으로 숫자 1개 출력
  - `Sigmoid`: 그 숫자를 **0~1 사이 확률**로 변환

---

### `src/train.py` — 모델을 학습시키는 메인 (가장 분량이 많음)

학습 스크립트의 뼈대는 다음과 같습니다.

**(1) 설정 받기 — `argparse`**

```bash
python src/train.py --data_dir data --epochs 20 --batch_size 64 --lr 1e-4
```

명령줄 옵션을 파싱해서 학습률·에폭 수 등을 코드 수정 없이 바꿀 수 있게 합니다.

**(2) 데이터 준비 — `build_datasets()`**

두 가지 폴더 구조를 모두 지원합니다:

- `data/`에 `train/`과 `val/`이 따로 있으면 → 그대로 사용
- 한 폴더에 `crack/`, `no_crack/`만 있으면 → **80/20으로 자동 분할**
  (`torch.randperm`으로 인덱스를 섞어 나눔)

그리고 `DataLoader`로 감쌉니다:

```python
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
```

`DataLoader`는 `Dataset`에서 데이터를 **배치 단위로 묶고, 섞어주는** 역할을 합니다.
for문으로 돌면 `(이미지64장, 라벨64개)`가 한 번에 나옵니다.

**(3) 핵심 — 학습 1에폭을 도는 `run_epoch()` 함수**

학습과 검증 로직이 거의 같아서 **한 함수로 통합**한 게 이 코드의 깔끔한 점입니다
(`optimizer`를 넘기면 학습 모드, 안 넘기면 검증 모드):

```python
for images, labels in loader:
    probs = model(images)              # 순전파: 예측 확률
    loss  = criterion(probs, labels)   # 예측이 정답과 얼마나 틀렸나

    if is_train:                       # 학습일 때만:
        optimizer.zero_grad()          # ① 이전 기울기 초기화
        loss.backward()                # ② 역전파: 기울기 계산
        optimizer.step()               # ③ 가중치 업데이트
```

이 **`zero_grad → backward → step` 3단 콤보**가 딥러닝 학습의 심장입니다:

- `loss.backward()`: "이 오차를 줄이려면 각 가중치를 어느 방향으로 바꿔야 하나?"를
  미분(기울기)으로 계산
- `optimizer.step()`: 그 방향으로 가중치를 살짝 이동 (Adam이 이동량을 똑똑하게 조절)
- `zero_grad()`: PyTorch는 기울기를 누적하므로, 매 배치마다 0으로 리셋해야 함

**손실함수와 최적화기:**

- `nn.BCELoss()` (Binary Cross Entropy): 0~1 확률을 정답(0 또는 1)과 비교하는
  이진 분류 표준 손실
- `torch.optim.Adam(..., lr=1e-4)`: 가중치를 갱신하는 알고리즘

**(4) Early Stopping & 체크포인트 저장**

```python
if val_loss < best_val_loss:        # 검증 손실이 개선되면
    best_val_loss = val_loss
    torch.save({...}, "best.pth")   # 모델 가중치 저장
    epochs_no_improve = 0
else:
    epochs_no_improve += 1
    if epochs_no_improve >= patience:  # 5에폭 연속 개선 없으면
        break                          # 학습 조기 종료 (과적합 방지)
```

저장하는 `best.pth`에는 가중치(`model_state_dict`)뿐 아니라 **이미지 크기, 임계값,
클래스 매핑** 같은 메타데이터도 함께 담아, 나중에 추론할 때 설정을 재현할 수 있게 합니다.

**(5) 로깅** — 매 에폭의 `train_loss, val_loss, val_accuracy, val_f1`을 콘솔과
`logs/train_log.csv`에 기록합니다.

---

### `src/evaluate.py` — 성능 측정

학습된 모델을 불러와 검증셋 전체에 대해 지표를 계산합니다.

```python
ckpt = torch.load("checkpoints/best.pth")     # 저장된 가중치 로드
model.load_state_dict(ckpt["model_state_dict"])

@torch.no_grad()                                # 기울기 계산 끔 (추론 전용, 빠름)
def collect_predictions(...):
    model.eval()                                # 평가 모드 (Dropout 끔)
    ...                                          # 모든 예측 모으기
```

그다음 **scikit-learn**으로 지표를 계산합니다:

```python
accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
```

- **Accuracy**: 전체 중 맞춘 비율
- **Precision**(정밀도): "균열이라고 한 것 중 진짜 균열 비율"
- **Recall**(재현율): "진짜 균열 중 잡아낸 비율" — 안전 점검에선 이게 중요(놓치면 위험)
- **F1**: 정밀도와 재현율의 조화평균
- **Confusion Matrix**: 맞춤/틀림을 2×2 표로 시각화 → `logs/confusion_matrix.png`로 저장

> `model.eval()`과 `torch.no_grad()`가 평가에서 꼭 필요한 이유: ① `eval()`은 Dropout 같은
> "학습 전용 동작"을 끄고, ② `no_grad()`는 학습용 미분 정보를 만들지 않아 메모리·속도를
> 아낍니다.

---

### `src/inference.py` — 이미지 1장 판정

가장 단순합니다. 실제 서비스에서 쓰일 부분이죠.

```python
tensor = transform(image).unsqueeze(0)   # (3,224,224) → (1,3,224,224)
prob = model(tensor).item()              # 확률 1개 추출
label = 1 if prob >= 0.5 else 0          # 임계값으로 판정
```

**핵심 포인트 — `unsqueeze(0)`:** 모델은 항상 "배치"를 기대합니다. 이미지 1장도
`(1, 3, 224, 224)`처럼 맨 앞에 **배치 차원**을 붙여줘야 합니다. `.item()`은 텐서에서
파이썬 숫자 하나를 꺼내는 함수입니다.

---

### `scripts/` 와 `app.py` (보조)

- **`download_data.py`**: 레퍼런스 데이터(`positive`/`negative`)를 스펙 구조
  (`crack`/`no_crack`)로 정리. **심볼릭 링크(symlink)**를 써서 40,000장을 복사 없이 즉시
  연결합니다(디스크 절약). Kaggle 다운로드 우선 시도 → 실패 시 레퍼런스로 자동 fallback.
- **`visualize_predictions.py`**: 검증 이미지 여러 장에 예측 결과를 표시한 격자 이미지
  생성(맞으면 초록, 틀리면 빨강 테두리).
- **`app.py`**: Streamlit 웹앱. `inference.py`와 같은 로직을 브라우저 UI로 감싼 것.
  `@st.cache_resource`로 모델을 한 번만 로드해 재사용합니다.

---

## 4. 핵심 개념 요약 (시험에 나온다면 이것들)

| 개념 | 한 줄 정리 |
|------|-----------|
| **Dataset / DataLoader** | Dataset=데이터 1개씩 꺼내는 규격, DataLoader=배치로 묶고 섞어주는 도구 |
| **Tensor shape (N,C,H,W)** | 배치·채널·높이·너비 순서. 모든 데이터가 이 4차원 텐서로 흐름 |
| **nn.Module / forward** | 신경망 정의 단위. `__init__`=레이어, `forward`=데이터 흐름 |
| **전이학습** | 사전학습 모델의 특징추출부를 빌리고 헤드만 교체 → 적은 데이터로 고성능 |
| **순전파/역전파** | forward=예측, backward=오차 줄일 방향 계산 |
| **zero_grad→backward→step** | 학습 1스텝의 3단 콤보 (초기화→기울기→갱신) |
| **train() vs eval()** | Dropout 등의 동작을 켜고/끄는 모드 전환 |
| **torch.no_grad()** | 추론 시 미분 정보 생략 → 빠르고 메모리 절약 |
| **Sigmoid + 임계값 0.5** | 출력을 0~1 확률로 만들고, 0.5 기준으로 이진 판정 |

---

## 5. 이 구조가 좋은 이유

이 구조의 가장 큰 장점은 **관심사의 분리(separation of concerns)**입니다.
데이터를 바꾸고 싶으면 `dataset.py`만, 모델을 바꾸고 싶으면(예: MobileNet → ResNet)
`model.py`만 건드리면 되고, 나머지는 그대로 동작합니다.

---

## 6. 시계열 쌍(Pair) 모듈 — 왜 구조를 바꿨나

단일 이미지 모델은 "이 사진에 균열이 있나?"를 묻는다. 시계열 쌍 모델은
"이 자리가 **전에 비해** 달라졌나?"를 묻는다. 질문이 다르니 구조도 다르다.

### `src/pair_dataset.py` — 쌍을 다루는 데이터셋

`dataset.py`는 폴더 이름이 라벨이었지만, 여기서는 **CSV 매니페스트**가
"어떤 두 장이 한 쌍인지"를 알려준다. 폴더 구조로는 쌍 관계를 표현할 수
없기 때문이다.

증강에서 딱 하나만 기억하면 된다 — **무엇을 쌍에 같이 걸고, 무엇을 따로 거는가**.

```python
if torch.rand(1).item() < 0.5:      # 좌우 반전: 쌍에 "같이"
    img_t0 = TF.hflip(img_t0)
    img_t1 = TF.hflip(img_t1)
img_t0 = self.jitter(img_t0)        # 밝기/대비: 이미지마다 "따로"
img_t1 = self.jitter(img_t1)
```

반전을 따로 걸면 뒤집힌 것 자체가 "변화"로 학습된다(실제로는 변화가 아닌데).
반대로 조명은 시점 간에 실제로 달라지는 것이므로 따로 걸어야 "밝기가 변한
것은 균열이 아니다"를 배운다. `shift_aug`(미세 평행이동/회전)도 같은 이유로
따로 건다.

### `src/siamese_model.py` — 두 가지 차분 방식

**(a) `SiameseCrackDetector` (gap)** — 먼저 뭉개고 나중에 뺀다.

```python
f_t0 = self.encode(x_t0)          # (N, 576)  ← 7x7을 평균내 뭉갬
f_t1 = self.encode(x_t1)
diff = torch.abs(f_t1 - f_t0)     # (N, 576)
```

문제는 `avgpool`이다. 49개 위치의 특징을 평균내므로, 한두 위치에만 생긴
미세 균열은 1/49로 희석된다. 실제로 이 모델은 정상 쌍은 98.8% 맞혔지만
크랙 재현율이 17.6%에 그쳤다.

**(b) `SpatialSiameseCrackDetector` (spatial)** — 먼저 빼고 나중에 뭉갠다.

```python
maps_t0 = self.encode_maps(x_t0)  # [(N,24,28,28), (N,48,14,14), (N,576,7,7)]
maps_t1 = self.encode_maps(x_t1)
diff = shift_tolerant_absdiff(f_t0, f_t1, radius=1)   # 위치를 살린 차분
score_map = block(diff)                                # (N, 1, H, W) 변화 로짓맵
logit = topk_pool(score_map, ratio=0.1)                # 상위 10%만 평균
```

세 가지 설계 결정이 들어 있다.

1. **다중 스케일**: 28x28 특징맵은 한 칸이 원본 8px에 대응한다. 얇은 균열이
   살아남는 해상도다. 7x7(한 칸 = 32px)만 쓰면 균열이 배경에 묻힌다.
2. **이동 허용 차분**: 삼각대를 써도 시점 간 몇 px은 어긋난다. 그냥 빼면
   그 어긋남이 전부 "변화"로 잡힌다. 그래서 각 위치마다 상대 쪽 ±1칸
   이웃 중 **가장 잘 맞는 곳**과 비교한다.

   ```python
   cost = diff.mean(dim=1, keepdim=True)   # 채널 평균 비용
   better = cost < best_cost               # 위치별로 최적 시프트 하나 선택
   ```

   채널마다 따로 고르면 안 된다 — 채널별로 제일 작은 차이만 모으면 진짜
   변화까지 지워진다.
3. **Top-k 풀링**: 전역 평균은 (a)와 같은 희석 문제를 반복하고, 전역 최대는
   노이즈 한 점에 흔들린다. 상위 10% 위치의 평균이 그 중간이다.

덤으로 `score_map` 자체가 **"어디가 변했나"** 지도라서 히트맵을 그릴 수 있다.

### `src/train_pair.py` — 2단계 학습이 필요한 이유

```
1단계 (warmup)  : 백본 동결, 차분 헤드만 학습
2단계 (finetune): features[4:] 해제, 백본 학습률은 1/10
```

무작위로 초기화된 헤드는 처음에 엉뚱한 큰 그래디언트를 낸다. 이때 백본이
열려 있으면 ImageNet에서 배워온 좋은 특징이 망가진다. 그래서 헤드가 자리를
잡은 뒤에 백본을 연다.

그리고 백본을 열 때 **BatchNorm을 어떻게 다루느냐가 성능을 갈랐다**.

| BN 처리 | 백본 해제 직후 val AP |
|---------|----------------------|
| 배치 통계로 전환 (`--bn_mode train`) | 0.943 → **0.856** (붕괴) |
| 이동 통계 고정 (`--bn_mode freeze`) | 0.943 → **0.961** |

1단계에서 백본은 `eval()` 모드였으므로 BN은 저장된 이동 통계를 썼고, 헤드는
그 통계로 만들어진 특징 분포에 맞춰 학습됐다. 2단계에서 BN을 배치 통계로
바꾸면 헤드가 보던 세상이 통째로 바뀐다. 그래서 통계는 고정하고 가중치만
미세조정한다.

또 하나 — **모델 선택 기준**을 val_loss에서 **val_ap(평균 정밀도)** 로 바꿨다.
정상 쌍이 다수인 데이터에서는 "전부 정상"이라고만 해도 손실과 정확도가
그럴듯하게 나온다. AP는 임계값과 무관하게 "크랙 쌍을 위로 잘 올렸는가"만
보므로 민감도를 키우려는 목적에 맞는 기준이다.

### `src/evaluate_pair.py` — 정확도 하나만 보면 속는다

614개 쌍 중 483개가 정상인 실측 테스트셋에서, 전부 "정상"이라 답해도
정확도는 78.7%다. 그래서 이 스크립트는 네 가지를 함께 본다.

| 지표 | 질문 |
|------|------|
| Recall (민감도) | 진짜 균열 중 몇 %를 잡았나 — 놓치면 위험 |
| Specificity | 멀쩡한 곳을 몇 % 멀쩡하다고 했나 — 오탐이 많으면 아무도 안 씀 |
| AP / ROC-AUC | 임계값을 바꿔서 해결될 문제인가, 모델 자체의 한계인가 |
| 임계값 스윕 | 운용 임계값을 어디에 둘 것인가 |

## 7. 3DGS 기반 균열 합성 모듈 — 데이터가 없으면 만든다

쌍 모델의 병목은 "같은 화각, 다른 시점" 데이터다. 탐지에 쓰는 원본 이미지가
3DGS PLY에서 렌더링된다는 점을 이용해, **가우시안 자체를 변형해 균열을 넣고 같은
카메라로 전/후를 렌더링**하는 생성기를 추가했다. 자세한 알고리즘과 실험 결과는
`docs/GS_CRACK_SYNTH.md`.

### `src/gs_crack.py` — PLY 입출력, CPU 스플랫 렌더러, 표면 랜덤워크, 변형 모드

- `read_ply/unpack/pack/write_ply`: Nerfstudio 3DGS PLY ↔ numpy 딕셔너리.
- `render`: 외부 의존성 없는 numpy 렌더러(EWA 근사, 프론트-투-백 알파 합성).
  320px 근접 뷰 1~3초. 데이터 생성용이지 실시간용이 아니다.
- `Surface` + `pick_seed` + `make_crack_path`: kNN 접평면 위 랜덤워크로 표면에 붙는
  3D 균열 경로. 시드는 y축 층화 추출로 한 부위에 몰리지 않게 한다.
- `apply_crack(mode=...)`: `darken / insert / displace / remove / combo`. 데이터셋에는
  `insert/displace/combo`만 쓴다(`darken`은 얼룩, `remove`는 배경이 비침).
- `perturb_gaussians`: 음성 쌍용 재구성 잡음.

### `scripts/make_gs_crack_pairs.py` — 쌍 데이터셋 생성기

`pair_dataset` 형식(images/ + manifest.csv)에 더해 `meta.csv`(모드/폭/시드 위치/변화
픽셀 수), `masks/`(변화 마스크), 선택적으로 변형된 PLY를 저장한다. 분할은 표면 y
분위수 기준 **공간 분할**(`--split train|val|test`)이라 같은 부위가 학습과 평가에
동시에 들어가지 않는다. `--demo_grid`로 모드 비교 그림을 만든다.
