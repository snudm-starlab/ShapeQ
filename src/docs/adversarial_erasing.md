# CAM-Guided Adversarial Erasing

## 1. Challenge: Lack of Local Shape

Zero-Shot Quantization에서 합성 이미지를 생성할 때, BN Statistics Matching만으로는 **객체의 local shape**이 형성되지 않는다.

### 문제의 구조

BN matching + classification loss의 조합은 teacher를 속이는 **최소 저항 경로(path of least resistance)**를 만든다:

1. **BN loss**는 feature의 통계량(mean, variance)만 맞추면 된다 -> 공간 구조 무관
2. **Classification loss**는 softmax confidence만 높이면 된다 -> discriminative한 **한 부분**만 잘 그리면 충분

이 두 loss의 교집합이 만드는 최적해는:
- Teacher가 가장 민감하게 반응하는 **단일 discriminative region**만 정교하게 생성
- 나머지 영역은 BN 통계량만 맞추는 noise/texture로 채움
- 결과: **머리만 있는 새**, **바퀴만 있는 자동차** 같은 불완전한 객체

### 왜 Local Shape이 없으면 문제인가?

Quantized model의 fine-tuning에서 teacher와 student 간 knowledge distillation이 일어난다.
합성 이미지에 **객체의 일부만** 존재하면:
- Student는 "부분 -> 전체" 추론을 학습하지 못함
- Real data에서 객체의 다양한 부위(부분)가 등장할 때 대응 불가
- **Quantization 후 정확도 하락**의 직접적 원인

---

## 2. Idea: 가장 중요한 부분을 지우면, 나머지도 중요해진다

### 2.1 What: CAM-Guided Adversarial Erasing이란?

Teacher가 **가장 의존하는 영역**(CAM 활성 상위 영역)을 지운 뒤, 나머지만으로 **여전히 올바르게 분류하도록** 요구하는 loss이다.

구체적으로:
1. Teacher forward -> CAM heatmap 계산 (어디를 가장 많이 보는지)
2. CAM 상위 영역을 마스킹 (가장 중요한 부분 제거)
3. 마스킹된 이미지를 다시 Teacher에 넣어 분류를 요구 (CE loss)

### 2.2 Why: 왜 이 방법이 객체 completeness를 만드는가?

이것은 사람의 학습 과정과 유사하다:
- 새의 **머리**만 보고 종을 구별하던 학생에게, 머리를 가리고 "이제 맞춰봐"라고 하면
- 학생은 **날개 형태**, **꼬리 패턴**, **몸통 비율** 등 다른 단서도 학습하게 된다

합성 이미지 생성에서도 동일한 원리:
- Optimizer가 discriminative region 하나에 의존하려 하면
- 그 영역을 지운 뒤에도 분류를 요구하면
- Optimizer는 **여러 영역에 걸쳐** 분류에 필요한 구조를 형성할 수밖에 없다
- 결과: 객체의 **completeness** (머리 + 몸통 + 다리 + ...) 향상

### 2.3 How: 4x4 예시 매트릭스로 보는 연산 과정

실제 코드는 224x224 이미지에서 동작하지만, 원리를 보기 위해 **4x4 이미지, 2x2 CAM feature map**으로 축소하여 설명한다.

---

**[Step 1] Teacher Forward -> CAM Heatmap 계산**

Teacher의 last conv layer에서 feature map을 캡처하고, FC weight로 class-specific CAM을 계산한다.

```
Feature Map (last conv output, 2 channels, 2x2):
  Channel 0:        Channel 1:
  [0.8  0.1]       [0.3  0.6]
  [0.2  0.5]       [0.9  0.1]

FC weights for target class (2 channels):
  [0.7,  0.4]

CAM = ReLU(0.7 * Channel0 + 0.4 * Channel1):

  0.7*[0.8  0.1] + 0.4*[0.3  0.6]   [0.56+0.12  0.07+0.24]   [0.68  0.31]
  0.7*[0.2  0.5] + 0.4*[0.9  0.1] = [0.14+0.36  0.35+0.04] = [0.50  0.39]
```

**[Step 2] CAM Upsample + 상위 활성 영역 선택**

2x2 CAM을 4x4 이미지 해상도로 bilinear upsample한다.

```
CAM (2x2):                    CAM upsampled (4x4):
[0.68  0.31]     bilinear     [0.68  0.59  0.40  0.31]
[0.50  0.39]   ==========>   [0.63  0.55  0.39  0.33]
                              [0.54  0.48  0.38  0.37]
                              [0.50  0.45  0.38  0.39]
```

`erase_ratio = 0.5` (상위 50%) -> 16 pixels 중 상위 8개를 마스킹.
Flatten하여 정렬: `[0.68, 0.63, 0.59, 0.55, 0.54, 0.50, 0.48, 0.45, 0.40, 0.39, ...]`
8번째 값 = 0.45 -> **threshold = 0.45**

```
Mask (1 = 유지, 0 = 제거):
  CAM >= 0.45 인 곳이 0:

  [0  0  1  1]      "X" = 지워진 영역 (CAM 활성 높은 곳)
  [0  0  1  1]      "." = 남은 영역
  [0  0  1  1]
  [0  1  1  1]
```

좌상단 = Teacher가 가장 중요하게 보는 영역 -> 제거 대상.

**[Step 3] Mean Filling으로 마스킹 적용**

마스킹된 영역을 0이 아닌 **channel-wise mean**으로 채운다.

```
Original Image (1 channel, 간략화):

  [0.9  0.7  0.2  0.1]
  [0.8  0.6  0.3  0.1]
  [0.5  0.4  0.2  0.0]
  [0.3  0.2  0.1  0.0]

Channel mean = mean(all pixels) = 0.325

Erased Image = Original * Mask + Mean * (1 - Mask):

  [.325 .325  0.2  0.1]     좌상단의 객체 핵심 부위가
  [.325 .325  0.3  0.1]     mean(회색)으로 대체됨.
  [.325 .325  0.2  0.0]     우측/하단의 나머지 영역만 남음.
  [.325  0.2  0.1  0.0]
```

**[Step 4] Erased Image로 분류 요구**

```
Teacher(erased_image) -> softmax -> CE loss with original label

이 loss가 높다면:
  -> "핵심 부위를 지우니 분류 불가" = 나머지 영역에 구조가 없음
  -> Gradient가 나머지 영역에 유의미한 구조를 만들도록 유도

이 loss가 낮다면:
  -> "핵심 부위 없이도 분류 가능" = 나머지 영역에도 충분한 구조 있음
  -> 이미 completeness 달성, gradient 약함
```

**전체 흐름 요약:**

```
CAM (2x2)       Upsample     Threshold      Mask          Erase           Teacher
[0.68 0.31]  -> [4x4 CAM] -> top 50% ->  [0 0 1 1]  ->  image *  ->  CE loss
[0.50 0.39]                               [0 0 1 1]      mask +       (erased)
                                          [0 0 1 1]      mean*(1-mask)
                                          [0 1 1 1]
```

---

## 3. How: CAM-Guided Masking + Separate Backward Pass

### 3.1 전체 흐름

```
[ Backward Pass 1: Main Losses ]
    latent -> tanh -> upsample -> image_224
                                    |
                                    v
                              teacher(image)
                                    |
                         +----------+----------+
                         |          |          |
                    CE loss    BN loss    CAM/TV/Edge/...
                         |          |          |
                         +----------+----------+
                                    |
                              main_loss.backward()

[ Backward Pass 2: Adversarial Erasing ]  (독립 computation graph)
    latent -> tanh -> upsample -> image2_224
                                    |
                              CAM heatmap (from Pass 1, detached)
                                    |
                                    v
                           cam_guided_erasing
                           (상위 30% 활성 영역 마스킹)
                                    |
                                    v
                           teacher(erased_image)
                                    |
                                    v
                              CE loss (erased)
                                    |
                              adv_erase_loss.backward()
```

### 3.2 CAM-Guided Erasing 상세

**Step 1. CAM Heatmap 계산**
```
features = last_conv_output          # [B, C, 7, 7] (e.g., ResNet50)
weights  = FC_layer.weight[labels]   # [B, C]
CAM = ReLU(sum(features * weights))  # [B, 7, 7]
```
- Teacher forward (Pass 1)에서 캡처된 feature map 사용
- `.detach()`로 gradient 차단 -> 마스크 자체는 최적화 대상이 아님

**Step 2. 상위 활성 영역 마스킹**
```
CAM_upsampled = bilinear_upsample(CAM, size=224)  # [B, 224, 224]
threshold = top erase_ratio percentile             # e.g., 상위 30%
mask = (CAM < threshold)                           # 1 = 유지, 0 = 제거
```

**Step 3. Mean Filling (not Zero Filling)**
```
erased_image = image * mask + channel_mean * (1 - mask)
```
- 마스킹 영역을 **0이 아닌 channel-wise mean**으로 채움
- 0으로 채우면 Conv 경계에서 극단적 gradient spike -> NaN 발생
- Mean filling은 "정보 없음"을 자연스럽게 표현

**Step 4. 독립 Backward Pass**
```python
image2 = self._latent_to_image(latent)          # 새 computation graph
erased_image = cam_guided_erasing(image2, cam)   # 마스킹
output_erased = teacher(erased_image)             # BN 수집 OFF
adv_erase_loss = CE(output_erased, labels)
(lambda * adv_erase_loss).backward()              # latent에 gradient 누적
```

### 3.3 왜 독립 Backward Pass인가?

단일 graph에 teacher를 2회 forward하면:
1. 1차 forward의 output -> CAM -> mask 생성
2. mask의 경계(0/1 불연속) -> 2차 forward -> loss
3. **mask 경계의 불연속 gradient**가 깊은 teacher 네트워크를 역전파하며 **gradient explosion -> NaN**

해결: Pass 1의 CAM을 `.detach()`하고, Pass 2에서 새로운 `latent -> image` graph를 구성.
두 pass의 gradient는 `latent.grad`에 **누적**되어 하나의 optimizer step으로 반영된다.

---

## 4. Hyperparameters

| Parameter | Default | 역할 |
|-----------|---------|------|
| `--use_cam_erasing` | `False` | 기능 토글 (flag) |
| `--lambda_adv_erase` | `0.1` | Erased image CE loss의 가중치. 너무 크면 main loss 방해 |
| `--cam_erase_ratio` | `0.3` | 마스킹할 CAM 상위 영역 비율. 0.3 = 상위 30% 제거 |

**Tuning 가이드:**
- `cam_erase_ratio`를 높이면 (e.g., 0.5) 더 넓은 영역을 지워서 completeness를 더 강하게 유도하지만, 남은 영역이 너무 적으면 분류 자체가 불가능해져 gradient 신호가 약해짐
- `lambda_adv_erase`는 main loss 대비 0.1~0.3 수준이 적절. CE loss 스케일이 main losses와 다르므로 작은 값으로 시작

---

## 5. 다른 Loss들과의 역할 분담

```
Lack of Local Shape
    |
    +-- 객체가 어디에? ---------> CAM Compactness Loss (활성 위치 수 제한)
    |                            CAM Compact Loss (활성 위치 공간 집중)
    |
    +-- 객체가 하나로 뭉쳐있나? -> Shape Shuffle Loss (셔플 시 confidence 하락 유도)
    |
    +-- 객체가 완전한가? -------> Adversarial Erasing (핵심 부위 제거 후 분류 요구)
    |
    +-- 경계가 선명한가? -------> Edge Concentration Loss (edge entropy 최소화)
    |                            Total Variation Loss (noise 억제, 매끄러운 경계)
```

- **CAM Compactness/Compact**: "어디에 객체가 있는지" (위치 + 집중)
- **Shape Shuffle**: "공간 구조에 의존하는지" (응집성)
- **Adversarial Erasing**: "객체의 여러 부위가 모두 있는지" (completeness)
- **Edge/TV**: "경계가 명확한지" (선명도)

Adversarial Erasing은 이 중에서 **유일하게 completeness를 직접 유도하는 loss**이다.
다른 loss들이 "하나의 덩어리를 만들어라"고 한다면, Adversarial Erasing은 "그 덩어리 안에 **내용물**이 있어야 한다"고 요구한다.
