# Compact Loss vs CAM Compactness Loss 비교

## 1. 공통 목표

두 방법 모두 **teacher의 spatial attention이 이미지 전체에 흩어지지 않고 특정 영역에 집중되도록 유도**한다. 흩어진 activation은 객체 없이 texture가 산재한 상태를 의미하므로, attention을 집중시키면 객체 형태의 구조가 형성될 가능성이 높아진다.

---

## 2. Compact Loss (Two-Phase)

### 2.1 무엇을 측정하는가

**중간 layer(layer2) feature activation의 무게중심 대비 분산.**

```python
# layer2 output에서 activation magnitude 계산
activation = features.pow(2).mean(dim=1)  # [B, Hf, Wf]

# Adaptive threshold로 soft FG mask 생성
soft_fg = sigmoid((activation - threshold) / temperature)

# 무게중심 계산
center_y = Σ(y * soft_fg) / Σ(soft_fg)
center_x = Σ(x * soft_fg) / Σ(soft_fg)

# 무게중심 대비 가중 분산 = compact loss
loss = Σ(soft_fg * dist_to_center²) / Σ(soft_fg)
```

### 2.2 특성

| 항목 | 내용 |
|------|------|
| **사용하는 feature** | 중간 layer (layer2) output |
| **Class 정보 사용** | 사용하지 않음 — class와 무관한 전체 activation magnitude |
| **측정 대상** | 무게중심 대비 spatial 분산 (2차 모멘트) |
| **목표 함수** | 분산 최소화 (항상 작을수록 좋음, 하한 없음) |
| **기하학적 의미** | activation이 **한 점 주위에 원형으로 뭉치도록** 유도 |
| **FG mask** | activation에서 adaptive threshold로 직접 생성 |

### 2.3 문제점

1. **Class-agnostic**: 닭을 생성하든 자동차를 생성하든, 어떤 class에 중요한 activation인지 구분하지 않고 전부 뭉친다. 다른 class에 대한 spurious activation도 포함될 수 있다.

2. **무게중심 편향**: 분산을 최소화하면 activation이 이미지 내 한 점에 집중된다. 이는 center bias를 유발하거나, 객체의 한 부분(가장 discriminative한 곳)에만 activation이 몰리게 할 수 있다.

3. **항상 작을수록 좋음**: 하한이 없으므로, 극단적으로 1개 pixel에 모든 activation이 집중되는 것도 loss 관점에서는 최적이다. 이는 비현실적이다.

4. **중간 layer 사용**: Layer2는 네트워크의 중간 단계로, 최종 분류 결정에 직접적으로 기여하는 feature가 아닐 수 있다.

---

## 3. CAM Compactness Loss (Coarse-to-Fine)

### 3.1 무엇을 측정하는가

**마지막 Conv layer의 Class Activation Map(CAM) spatial entropy.**

```python
# 마지막 Conv layer feature map + FC weights → class-specific CAM
features = last_conv_output          # [B, C, 7, 7]
weights = fc_layer.weight[labels]    # [B, C] — 해당 class의 weights
cam = ReLU(Σ(weights * features))    # [B, 7, 7]

# Spatial probability distribution으로 정규화
cam_prob = cam / Σ(cam)

# Spatial entropy 계산
entropy = -Σ(cam_prob * log(cam_prob))

# Margin 방식: entropy가 target 이하이면 loss = 0
loss = max(0, entropy - target_entropy)
```

### 3.2 수치 예시 (3x3 단순화)

실제로는 7x7이지만, 이해를 위해 3x3(9개 위치)로 단순화한다.

#### Case A: 활성이 흩어진 경우 (texture-like)

**Step 1: Feature map + FC weights → CAM**

마지막 Conv layer output이 채널 2개, 3x3이라 하자:

```
features (ch0):     features (ch1):
[0.5  0.1  0.8]    [0.2  0.6  0.1]
[0.1  0.3  0.1]    [0.7  0.1  0.5]
[0.6  0.1  0.4]    [0.1  0.4  0.3]
```

Target class의 FC weights: `w = [0.8, 0.6]`

CAM = ReLU(w[0] * ch0 + w[1] * ch1):

```
= ReLU(0.8 * ch0 + 0.6 * ch1)

[0.8*0.5+0.6*0.2  0.8*0.1+0.6*0.6  0.8*0.8+0.6*0.1]   [0.52  0.44  0.70]
[0.8*0.1+0.6*0.7  0.8*0.3+0.6*0.1  0.8*0.1+0.6*0.5] = [0.50  0.30  0.38]
[0.8*0.6+0.6*0.1  0.8*0.1+0.6*0.4  0.8*0.4+0.6*0.3]   [0.54  0.32  0.50]
```

활성이 여러 위치에 분산되어 있다.

**Step 2: Spatial probability distribution 정규화**

합계 = 0.52+0.44+0.70+0.50+0.30+0.38+0.54+0.32+0.50 = 4.20

```
cam_prob:
[0.124  0.105  0.167]
[0.119  0.071  0.090]
[0.129  0.076  0.119]
```

9개 위치에 비교적 고르게 분포. 균등 분포라면 각각 0.111.

**Step 3: Entropy 계산**

```
entropy = -Σ(p * log(p))
        = -(0.124*ln(0.124) + 0.105*ln(0.105) + 0.167*ln(0.167)
          + 0.119*ln(0.119) + 0.071*ln(0.071) + 0.090*ln(0.090)
          + 0.129*ln(0.129) + 0.076*ln(0.076) + 0.119*ln(0.119))
        ≈ 2.15
```

3x3 최대 entropy = ln(9) ≈ 2.20. 거의 최대에 가깝다.

**Step 4: Margin 적용** (target_entropy = 1.5 기준)

```
cam_loss = max(0, 2.15 - 1.5) = 0.65  ← loss 발생! "너무 흩어져 있다"
```

---

#### Case B: 활성이 집중된 경우 (shape-like)

```
features (ch0):     features (ch1):
[0.1  0.1  0.1]    [0.1  0.1  0.1]
[0.1  0.9  0.8]    [0.1  0.8  0.7]
[0.1  0.7  0.6]    [0.1  0.6  0.5]
```

CAM = ReLU(0.8 * ch0 + 0.6 * ch1):

```
[0.14  0.14  0.14]
[0.14  1.20  1.06]
[0.14  0.92  0.78]
```

우하단 2x2 블록에 활성이 집중.

**정규화:**

합계 = 0.14*5 + 1.20 + 1.06 + 0.92 + 0.78 = 4.66

```
cam_prob:
[0.030  0.030  0.030]
[0.030  0.257  0.227]
[0.030  0.197  0.167]
```

4개 위치에 약 85%의 확률이 집중.

**Entropy:**

```
entropy ≈ -(5*0.030*ln(0.030) + 0.257*ln(0.257) + 0.227*ln(0.227)
          + 0.197*ln(0.197) + 0.167*ln(0.167))
        ≈ 1.72
```

**Margin:**

```
cam_loss = max(0, 1.72 - 1.5) = 0.22  ← 약간의 loss. 조금 더 집중하면 0이 됨
```

---

#### Case C: 활성이 충분히 집중된 경우

```
CAM:
[0.01  0.01  0.01]
[0.01  1.50  1.20]
[0.01  0.01  0.01]
```

2개 위치에 대부분의 활성이 집중.

```
cam_prob:
[0.004  0.004  0.004]
[0.004  0.541  0.433]
[0.004  0.004  0.004]
```

**Entropy:**

```
entropy ≈ -(7*0.004*ln(0.004) + 0.541*ln(0.541) + 0.433*ln(0.433))
        ≈ 0.88
```

**Margin:**

```
cam_loss = max(0, 0.88 - 1.5) = 0  ← loss 없음! 충분히 집중됨
```

---

#### 요약: entropy 값과 의미

| Entropy | 활성 분포 | cam_loss (target=1.5) | 의미 |
|---------|----------|----------------------|------|
| 2.20 (=ln9) | 9개 위치 균등 | 0.70 | 흩어짐 → loss 큼 |
| 2.15 | Case A (분산) | 0.65 | 흩어짐 → loss 발생 |
| 1.72 | Case B (약간 집중) | 0.22 | 거의 집중 → 약간의 loss |
| 1.50 | 경계 (~4개 위치) | 0 | 충분히 집중 → **loss 사라짐** |
| 0.88 | Case C (2개 위치) | 0 | 과집중이어도 **추가 penalty 없음** |
| 0 | 1개 위치만 | 0 | margin 덕분에 강제 안함 |

핵심: target_entropy가 "이 정도면 충분하다"는 기준선 역할을 한다. 이 기준을 넘기면(흩어지면) loss가 발생하고, 기준 이하이면(집중되면) 더 이상 집중을 강제하지 않는다. Compact loss에는 이런 기준선이 없어서 끝없이 한 점으로 수렴한다.

### 3.3 특성

| 항목 | 내용 |
|------|------|
| **사용하는 feature** | 마지막 Conv layer output (ResNet-50: layer4) |
| **Class 정보 사용** | 사용함 — FC weights[target_class]로 가중합 |
| **측정 대상** | Spatial entropy (정보 이론) |
| **목표 함수** | Margin 방식: target entropy 이하이면 loss = 0 |
| **기하학적 의미** | 활성 영역의 **개수**를 제한 (위치 무관) |
| **FG mask** | 불필요 |

### 3.3 장점

1. **Class-specific**: FC weights를 사용하여 해당 class의 분류에 기여하는 spatial 위치만 측정한다. Class 7(cock)을 생성할 때, cock 분류에 중요한 영역만 고려한다.

2. **Margin 방식으로 과도한 집중 방지**: `target_entropy = 1.5`이면 약 4~5개 위치가 활성화된 상태에서 loss가 0이 된다. 더 집중시키라는 pressure가 없으므로, 1개 점에 몰리는 극단을 피한다.

3. **위치 무관**: Entropy는 활성 영역의 **개수**만 측정하고 **위치**는 측정하지 않는다. 객체가 이미지의 어디에 있든, 활성 영역의 수가 적당하면 loss = 0이다. Center bias가 없다.

4. **최종 layer 사용**: 마지막 Conv layer는 분류 결정에 직접 기여하는 feature를 담고 있다. 여기서의 spatial attention이 곧 "teacher가 어디를 보고 분류하는가"이다.

### 3.4 CAM Entropy의 한계: 공간적 연결성 부재

CAM entropy는 활성 위치의 **개수**만 측정하고, 그 위치들이 **붙어있는지 흩어져있는지**는 구분하지 못한다.

```
Case 1: 뭉침 (원하는 상태)      Case 2: 흩어짐 (문제)
. . . . . . .                  . . . . . ● .
. . . . . . .                  . . . . . . .
. . ● ● . . .                  . . . . . . .
. . ● ● ● . .                  . ● . . . . .
. . . . . . .                  . . . . . . .
. . . . . . .                  . . . . ● . .
. . . . . . .                  ● . . . . . .

활성 5개, entropy ≈ 1.6        활성 5개, entropy ≈ 1.6
→ cam_loss ≈ 동일!             → cam_loss ≈ 동일!
```

두 상태의 entropy가 같으므로 CAM entropy loss만으로는 Case 2를 penalty할 수 없다. 실제로 생성된 이미지에서 객체의 부분(머리, 깃털, 볏 등)이 이미지 여기저기에 흩어지는 현상이 이 한계에서 비롯된다.

### 3.5 CAM Smoothness Loss: 공간적 연결성 보장

CAM entropy의 한계를 보완하기 위해, CAM heatmap 자체에 **인접 위치 간 값의 차이를 줄이는** loss를 추가한다. 이미지에 적용하는 TV loss와 동일한 원리인데, 대상이 이미지가 아니라 **CAM heatmap**이다.

$$\mathcal{L}_{\text{cam\_smooth}} = \frac{1}{N}\sum_{h,w} \left[ (\text{CAM}_{h+1,w} - \text{CAM}_{h,w})^2 + (\text{CAM}_{h,w+1} - \text{CAM}_{h,w})^2 \right]$$

```python
cam_smooth = (cam[:, 1:, :] - cam[:, :-1, :]).pow(2).mean() + \
             (cam[:, :, 1:] - cam[:, :, :-1]).pow(2).mean()
```

#### 왜 뭉치게 되는가

핵심은 **경계 수의 차이**이다.

활성(■) 위치와 비활성(.) 위치가 인접하면 값의 차이가 크므로 loss가 발생한다. 이 차이가 큰 경계의 수가 곧 loss의 크기를 결정한다.

```
흩어진 경우: 활성 4개가 따로따로
    각 ■마다 상하좌우 4면이 모두 .과 접함
    → ■-. 경계 = 4개 × 4면 = 16개
    → loss 큼

뭉친 경우: 활성 4개가 2×2 블록
    ■끼리 접하는 면은 차이 ≈ 0
    → ■-. 경계 = 외곽 8면만
    → loss = 절반
```

| 배치 | 활성 수 | ■-. 경계 수 | 상대 loss |
|------|--------|------------|----------|
| 4개 따로따로 | 4 | ~16 | 1.0x |
| 2개+2개 | 4 | ~12 | 0.75x |
| 2×2 블록 | 4 | ~8 | **0.5x** |

**같은 활성 개수에서 뭉칠수록 loss가 줄어드므로**, optimizer는 자연스럽게 활성을 한 덩어리로 모은다.

#### CAM Entropy + CAM Smoothness 조합

| | CAM entropy만 | CAM smoothness만 | **둘 다** |
|---|---|---|---|
| 활성 개수 제한 | O | X | O |
| 공간적 연결 강제 | **X** | O | O |
| Center bias | 없음 | 없음 | 없음 |
| 과집중 방지 | O (margin) | X | O (margin) |

- **CAM entropy**: "활성 위치를 5개 이하로" (개수 제한)
- **CAM smoothness**: "그 5개가 서로 붙어있어야 함" (연결성)
- **둘의 조합**: "5개 이하의 연결된 영역" = compact한 객체 영역

---

## 4. 핵심 차이 요약

| 관점 | Compact Loss (Two-Phase) | CAM Loss (Coarse-to-Fine) |
|------|--------------------------|---------------------------|
| **측정 대상** | 무게중심 대비 분산 | Spatial entropy |
| **Class 정보** | 미사용 (class-agnostic) | 사용 (class-specific CAM) |
| **Feature layer** | 중간 (layer2) | 마지막 Conv layer |
| **위치 편향** | 있음 (무게중심으로 몰림) | 없음 (위치 무관, 개수만 제한) |
| **과집중 방지** | 없음 (작을수록 좋음) | 있음 (margin: target 이하이면 loss=0) |
| **의미** | "activation을 한 곳에 모아라" | "분류 근거가 되는 영역이 너무 많지 않게 하라" |

---

## 5. 직관적 비유

**Compact Loss**: "사람들을 광장 중앙으로 모여라."
- 모든 사람(activation)이 한 점으로 모인다. 누가 중요한 사람인지 구분하지 않는다.
- 끝까지 밀어붙이면 모든 사람이 한 점에 겹친다.

**CAM Loss**: "이 회의에 참석할 사람은 5명 이하로 하라. 어디서 회의하든 상관없다."
- 회의 주제(class)에 관련된 사람만 고려한다.
- 5명이 참석하면 더 이상 줄이라는 요구가 없다.
- 회의실 위치(이미지 내 위치)는 자유다.

---

## 6. 왜 CAM Loss가 이 문제에 더 적합한가

Zero-Shot Quantization에서 합성 이미지의 목적은 **teacher의 분류 결정을 재현하는 것**이다. 중요한 것은:
- Teacher가 **어떤 class로** 분류하는가 (OneHot loss)
- Teacher의 **feature 분포**가 실제 데이터와 일치하는가 (BN loss)
- Teacher의 **분류 근거**가 공간적으로 적절히 집중되어 있는가 (CAM loss)

Compact loss는 세 번째 요구를 "activation을 한 곳에 모아라"로 해석한다. 이는 class와 무관하고, 중간 layer 기준이며, 과도한 집중을 허용한다.

CAM loss는 "해당 class의 분류 근거가 적당한 수의 위치에 분포하라"로 해석한다. 이는 분류 결정에 직접 연결되고, 위치 편향이 없으며, margin으로 적정선을 제공한다.

---

---

## Part 2. CAM Compactness Loss (What → Why → How)

---

### What: 무엇을 하는가

합성 이미지 최적화 시 teacher의 **class-specific spatial attention이 적정 크기의 영역에 집중되도록** 제약하는 loss이다.

Teacher의 마지막 Conv layer feature map과 classifier weights로 Class Activation Map(CAM)을 계산하고, 이 CAM의 spatial entropy가 target 이하가 되도록 유도한다.

**한 문장:** "Teacher가 이 이미지를 class $c$로 분류할 때, 그 근거가 이미지 전체에 흩어져 있지 않고 제한된 영역에 집중되어 있어야 한다."

---

### Why: 왜 필요한가

#### 문제: Discriminative feature의 공간적 산포

합성 이미지 최적화의 주된 loss는 BN matching과 classification(OneHot)이다. 이 두 loss만으로 최적화하면:

1. **BN matching**: 각 BN layer의 batch mean/variance가 running statistics와 일치하도록 유도한다. 이것은 **feature의 통계적 분포**만 맞추며, 그 feature가 공간적으로 어디에 있는지는 관여하지 않는다.

2. **Classification loss**: Teacher가 해당 class로 분류하면 된다. CNN은 spatially scattered된 discriminative feature들로도 분류가 가능하므로, 이미지 곳곳에 작은 discriminative fragment를 흩뿌리는 것도 유효한 해이다.

결과: Teacher를 분류시키고 BN statistics도 맞추지만, 이미지에 **spatially coherent한 객체가 없는** 상태가 발생할 수 있다. Teacher의 attention(CAM)이 이미지 전체에 고르게 분포하며, 이는 하나의 객체가 아니라 산재된 texture fragment의 집합이다.

#### CAM entropy가 이 문제를 포착하는 이유

CAM은 "teacher가 class $c$로 분류하기 위해 **어디를 보는가**"를 spatial heatmap으로 나타낸다.

- **Entropy 높음** → teacher가 여러 위치를 고르게 보고 있음 → 분류 근거가 흩어져 있음 → 객체가 아닌 산재된 패턴
- **Entropy 낮음** → teacher가 소수의 위치를 집중적으로 보고 있음 → 분류 근거가 한 영역에 모여 있음 → 객체일 가능성 높음

따라서 CAM entropy에 upper bound를 걸면, "분류 근거를 한 곳에 모아라" = "객체 형태의 구조를 만들어라"로 작용한다.

#### 왜 단순 분산이 아닌 entropy인가

| 측정 방식 | 문제 |
|----------|------|
| **분산 (Compact loss)** | 무게중심으로 모이도록 강제 → 위치 편향 (center bias). "어디에 모아라"를 지정함 |
| **Entropy (CAM loss)** | 활성 영역의 **개수**만 제한 → 위치 자유. "몇 곳에 모여라"만 지정하고 "어디에"는 자유 |

#### 왜 margin이 필요한가

Entropy를 무조건 최소화하면 1개 위치에 모든 활성이 몰린다. 이는 "이미지의 단 하나의 32x32 영역만으로 분류하라"는 뜻이며, 비현실적으로 작은 객체를 강제한다.

Margin(`target_entropy`)은 **"이 정도면 충분히 집중됐다"**는 기준선이다:
- Entropy > target → loss 발생 → 더 집중하라
- Entropy ≤ target → loss = 0 → 현재 상태 유지, 추가 집중 강제 없음

이로써 적정 크기의 객체가 형성되면 CAM loss가 꺼지고, 다른 loss들(BN, OneHot)이 객체 내부의 detail을 채우는 데 집중할 수 있다.

---

### How: 어떻게 동작하는가

#### Step 1: CAM 계산

Teacher forward 시 마지막 Conv layer에 등록된 hook이 feature map을 캡처한다.

```
Teacher forward:
    input (224x224) → ... → last Conv → feature map F [B, C, 7, 7] → ... → FC → logits
                                ↑ hook이 F를 저장
```

FC layer의 weight 중 target class $c$에 해당하는 row $w_c \in \mathbb{R}^C$를 가져온다.

```python
features = last_conv_output       # [B, 2048, 7, 7] (ResNet-50)
weights = fc_layer.weight[labels] # [B, 2048]
```

CAM = 채널별 가중합 후 ReLU:

$$\text{CAM}(h, w) = \text{ReLU}\left(\sum_{k=1}^{C} w_c^k \cdot F^k(h, w)\right)$$

```python
cam = ReLU(Σ_k weights[k] * features[:, k, :, :])  # [B, 7, 7]
```

이것은 "7x7의 각 위치가 class $c$ 분류에 얼마나 기여하는가"를 나타내는 heatmap이다.

**핵심**: Forward pass만으로 계산 가능하다 (backward 불필요). Hook이 feature map을 캡처하고, FC weights는 모델 파라미터에서 직접 참조한다.

#### Step 2: Spatial probability distribution

CAM을 확률 분포로 정규화한다:

$$p_i = \frac{\text{CAM}_i}{\sum_j \text{CAM}_j + \epsilon}$$

```python
cam_flat = cam.view(B, -1)                          # [B, 49]
cam_prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)  # [B, 49]
```

각 위치의 값이 0~1이고 합이 1인 분포가 된다. "teacher가 분류 시 각 위치를 볼 확률"로 해석할 수 있다.

#### Step 3: Spatial entropy

이 확률 분포의 entropy를 계산한다:

$$H(p) = -\sum_{i=1}^{49} p_i \log p_i$$

```python
entropy = -(cam_prob * torch.log(cam_prob + 1e-8)).sum(dim=1)  # [B]
```

7x7 = 49개 위치에서의 entropy 범위:
- **최소 0**: 1개 위치에 확률 1.0이 집중 (나머지 0)
- **최대 ln(49) ≈ 3.89**: 49개 위치에 균등 분포 (각 1/49)

$e^H$는 "실효 활성 위치 수"로 해석 가능:

| Entropy $H$ | $e^H$ (실효 위치 수) | 49개 중 비율 | 224x224 이미지에서의 대략적 영역 |
|---|---|---|---|
| 0 | 1개 | 2% | 32x32 |
| 1.0 | 2.7개 | 6% | 54x54 |
| **1.5** | **4.5개** | **9%** | **~67x67** |
| 2.0 | 7.4개 | 15% | 87x87 |
| 2.5 | 12.2개 | 25% | 112x112 |
| 3.0 | 20.1개 | 41% | 144x144 |
| 3.89 | 49개 | 100% | 224x224 |

#### Step 4: Margin 적용

$$\mathcal{L}_{\text{cam}} = \max(0, \ H(p) - H_t)$$

```python
cam_loss = torch.clamp(entropy - target_entropy, min=0)  # [B]
cam_loss = cam_loss.mean()  # scalar
```

`target_entropy = 1.5` (기본값)이면:

```
entropy = 2.5  →  loss = 2.5 - 1.5 = 1.0   (흩어짐 → penalty)
entropy = 1.8  →  loss = 1.8 - 1.5 = 0.3   (약간 흩어짐 → 약한 penalty)
entropy = 1.5  →  loss = 0                   (기준선 도달 → penalty 없음)
entropy = 0.5  →  loss = 0                   (과집중이어도 추가 penalty 없음)
```

#### Gradient의 의미

$\mathcal{L}_{\text{cam}}$은 미분 가능하다 (entropy → log/sum → cam → features → image → latent). Backward 시:

- Entropy가 target 초과인 경우: CAM이 집중되는 방향으로 latent를 업데이트
- Entropy가 target 이하인 경우: gradient = 0 (다른 loss에 양보)

이로써 CAM loss는 **"객체 영역이 충분히 형성될 때까지만 작동하고, 형성되면 자동으로 꺼지는"** 동작을 한다.

#### target_entropy 선택 가이드

목표로 하는 객체 크기에 따라 설정한다:

$$H_t = \ln(k), \quad k = \text{목표 활성 위치 수}$$

| 목표 | k | $H_t = \ln(k)$ | 224x224에서의 대략적 영역 |
|------|---|---|---|
| 매우 작은 객체 | 3 | 1.10 | ~50x50 |
| 작은 객체 | 5 | 1.61 | ~67x67 |
| 중간 객체 | 10 | 2.30 | ~90x90 |
| 큰 객체 (40%) | 20 | 3.00 | ~144x144 |

기본값 1.5는 약 4~5개 위치(7x7의 ~10%)에 해당하며, ImageNet에서 일반적인 객체 크기에 대응한다.
