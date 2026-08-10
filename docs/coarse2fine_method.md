# Coarse-to-Fine Synthetic Image Generation for Zero-Shot Quantization

## 1. Overview

Zero-Shot Quantization(ZSQ)은 원본 학습 데이터 없이 pre-trained teacher model만으로 합성 데이터를 생성하고, 이를 이용해 quantized student model을 학습하는 방법이다. 기존 ZSQ 방법들은 합성 이미지를 **full resolution(224x224)**에서 직접 pixel-level 최적화하는데, 이 경우 teacher의 classification loss를 빠르게 줄이기 위해 **texture shortcut**에 빠지는 문제가 발생한다. 즉, 인간이 인식할 수 있는 global shape 대신 high-frequency texture pattern만으로 teacher를 속이는 이미지가 생성된다.

본 방법은 **latent 해상도를 점진적으로 높여가는 Coarse-to-Fine 전략**으로 이 문제를 해결한다. 핵심 아이디어는 다음과 같다:

> 저해상도 latent를 최적화 변수로 사용하고, bilinear upsampling을 통해 teacher의 입력 해상도(224x224)로 변환한다. 저해상도에서는 Nyquist 한계로 인해 high-frequency 성분(texture, noise, adversarial pattern)의 생성이 **물리적으로 불가능**하므로, teacher를 올바르게 분류시키려면 coarse spatial structure(shape)만 형성할 수 있다.

이는 loss function이 아닌 **parameter space 제약**으로 shape bias를 강제하는 접근이다.

---

## 2. Pipeline Architecture

전체 파이프라인은 아래와 같이 구성된다.

```
Input:  Pre-trained Teacher Model (frozen)
Output: Shape-aware Synthetic Images (224x224)

┌─────────────────────────────────────────────────────────┐
│  Stage 0: latent 28x28 (RGB)  ──┐                       │
│  Stage 1: latent 56x56 (RGB)  ──┤  Coarse-to-Fine       │
│  Stage 2: latent 112x112 (RGB)──┤  Resolution           │
│  Stage 3: latent 224x224 (RGB)──┘  Progression          │
│                                                         │
│  각 Stage 내부:                                           │
│    latent ─→ tanh soft clamp ─→ bilinear upsample(224)  │
│          ─→ random jitter ─→ teacher forward            │
│          ─→ loss 계산 ─→ latent gradient update          │
│                                                         │
│  Stage 전환:                                             │
│    latent bilinear upsample + transition noise          │
│    optimizer reset                                      │
└─────────────────────────────────────────────────────────┘
```

### 2.1 Resolution Progression

| Stage | Latent 해상도 | 역할 | 표현 가능 범위 |
|-------|-------------|------|--------------|
| 0 | 28x28 | Coarse shape 형성 | 전체 윤곽, 대략적 위치 |
| 1 | 56x56 | 부위 분화 | 머리/몸통 구분 등 |
| 2 | 112x112 | 경계 선명화 | Contour refinement |
| 3 | 224x224 | 최종 detail 추가 | Fine texture, edge |

각 stage에서 latent는 bilinear interpolation으로 항상 224x224로 upsampling된 후 teacher에 입력된다. 따라서 teacher의 BN statistics에는 영향을 주지 않는다.

### 2.2 Stage 전환 메커니즘

Stage $s$에서 $s+1$로 전환 시:

1. **Bilinear upsample**: 현재 latent를 다음 stage 해상도로 확대
2. **Transition noise**: $\sigma$ 크기의 Gaussian noise를 추가하여 local optima 탈출 유도
3. **Optimizer reset**: Adam의 momentum state를 초기화하여 새로운 해상도에서 fresh start

```python
latent_data = F.interpolate(latent_data, size=next_res, mode='bilinear')
latent_data += torch.randn_like(latent_data) * noise_sigma  # transition noise
latent = latent_data.requires_grad_(True)
optimizer = torch.optim.Adam([latent], lr=lr)  # optimizer reset
```

---

## 3. Latent-to-Image Conversion

### 3.1 Soft Clamping via tanh

Latent 값을 직접 pixel로 사용하는 대신, tanh를 통한 soft clamping을 적용한다:

$$\text{image} = \alpha \cdot \tanh(\text{latent})$$

여기서 $\alpha$는 `tanh_scale` (기본값: 3.0)이다.

**장점:**
- 출력 범위가 $(-\alpha, +\alpha)$로 자연스럽게 bounded
- 극단값으로 갈수록 gradient가 자연스럽게 감소하여 값 폭발(spike) 방지
- Hard clamp(`torch.clamp`)와 달리 gradient가 0이 되지 않음

### 3.2 Bilinear Upsampling

latent 해상도가 target 해상도(224)보다 작은 경우, `F.interpolate(mode='bilinear')`로 upsampling한다. Bilinear interpolation은 미분 가능하므로 gradient가 teacher output에서 latent까지 정상적으로 흐른다.

```
Gradient 경로:
  loss → output → teacher(image_224) → bilinear_upsample → latent
```

---

## 4. Loss Functions

총 loss는 6개 항의 가중합으로 구성된다:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{oh}} \mathcal{L}_{\text{oh}} + \lambda_{\text{bn}} \mathcal{L}_{\text{bn}} + \lambda_{\text{tv}} \mathcal{L}_{\text{tv}} + \lambda_{\text{cam}} \mathcal{L}_{\text{cam}} + \lambda_{\text{edge}} \mathcal{L}_{\text{edge}} + \lambda_{\text{l2}} \mathcal{L}_{\text{l2}}$$

### 4.1 Classification Loss ($\mathcal{L}_{\text{oh}}$)

Teacher의 출력이 할당된 label을 올바르게 분류하도록 유도하는 Cross-Entropy loss:

$$\mathcal{L}_{\text{oh}} = \text{CrossEntropy}(f_T(\text{image}), y)$$

여기서 $y$는 배치 생성 시 random으로 할당된 class label이다.

### 4.2 BN Statistics Matching Loss ($\mathcal{L}_{\text{bn}}$)

Teacher의 모든 BatchNorm layer에서 합성 데이터의 batch statistics(mean, variance)가 pre-trained된 running statistics와 일치하도록 유도한다.

$$\mathcal{L}_{\text{bn}} = \frac{1}{L} \sum_{l=1}^{L} \left[ \text{MSE}(\mu_l^{\text{batch}}, \mu_l^{\text{running}}) + \text{MSE}(\sigma_l^{2,\text{batch}}, \sigma_l^{2,\text{running}}) \right]$$

- $L$: BatchNorm layer 수 (ResNet-18 기준 약 20개, ResNet-50 기준 약 53개)
- Forward hook으로 각 BN layer의 input에서 batch mean/variance를 캡처
- **역할**: 합성 데이터의 feature distribution을 실제 학습 데이터의 분포와 정렬. 53개 layer에서 dense gradient를 제공하는 핵심 supervision signal

### 4.3 Total Variation Loss ($\mathcal{L}_{\text{tv}}$)

Latent space에서 인접 픽셀 간 차이를 최소화하여 noise를 억제한다:

$$\mathcal{L}_{\text{tv}} = \frac{1}{N} \sum_{i,j} \left( |z_{i+1,j} - z_{i,j}| + |z_{i,j+1} - z_{i,j}| \right)$$

여기서 $z$는 latent tensor이다. Image space가 아닌 **latent space**에서 계산하므로, 각 stage의 해상도에 적합한 smoothness를 적용한다.

### 4.4 CAM Compactness Loss ($\mathcal{L}_{\text{cam}}$)

Teacher의 Class Activation Map(CAM)이 공간적으로 집중되도록 유도한다.

**계산 과정:**
1. Teacher의 마지막 Conv layer에서 feature map $F \in \mathbb{R}^{C \times H \times W}$ 캡처
2. FC layer weights에서 해당 class의 channel weights $w_c \in \mathbb{R}^C$ 추출
3. CAM 계산: $\text{CAM} = \text{ReLU}\left(\sum_k w_c^k \cdot F^k\right) \in \mathbb{R}^{H \times W}$
4. Spatial probability distribution으로 정규화
5. Spatial entropy 계산: $H_{\text{cam}} = -\sum_p p \log p$

**Margin 방식:**

$$\mathcal{L}_{\text{cam}} = \max(0, \ H_{\text{cam}} - H_{\text{target}})$$

- Entropy가 target 이하이면 loss = 0 (이미 충분히 집중)
- 7x7 feature map 기준: entropy 0 (1개 위치) ~ 3.89 (49개 전부 균등)
- 기본 target: 1.5 (약 4~5개 위치 활성에 해당)

### 4.5 Edge Concentration Loss ($\mathcal{L}_{\text{edge}}$)

이미지의 edge가 특정 위치에 집중되도록 유도한다. TV loss와의 차이는:
- **TV loss**: edge 자체를 줄임 (전체 smooth)
- **Edge concentration**: edge는 허용하되 공간적으로 한 곳에 모이도록 유도

**계산 과정:**
1. 인접 픽셀 차이의 제곱으로 edge magnitude 계산: $E_{i,j} = (I_{i+1,j} - I_{i,j})^2 + (I_{i,j+1} - I_{i,j})^2$
2. Spatial probability distribution으로 정규화
3. Spatial entropy 계산
4. Margin 적용: $\mathcal{L}_{\text{edge}} = \max(0, \ H_{\text{edge}} - H_{\text{target}})$

- 224x224 이미지의 edge entropy 최대값: $\log(223 \times 223) \approx 10.9$
- 기본 target: 7.5

### 4.6 L2 Regularization ($\mathcal{L}_{\text{l2}}$)

Latent 값이 과도하게 커지는 것을 억제하여 tanh 포화 영역 진입을 방지한다:

$$\mathcal{L}_{\text{l2}} = \frac{1}{N} \sum z^2$$

---

## 5. Data Augmentation

### Random Jitter

224x224로 upsampling된 이미지에 random translation을 적용한다:

1. Reflect padding (기본 16px)
2. Random crop으로 원래 크기 복원

**목적**: Translation invariance를 유도하여 특정 위치에 대한 overfitting을 방지하고, 더 robust한 spatial structure 형성을 촉진한다.

---

## 6. Hyperparameters

### 6.1 기본 설정

| Parameter | Default | 설명 |
|-----------|---------|------|
| `model_name` | resnet50 | Teacher model |
| `img_size` | 224 | Teacher 입력 해상도 |
| `batch_size` | 64 | 배치 크기 |
| `total_images` | 64 | 생성할 총 이미지 수 |

### 6.2 Coarse-to-Fine 설정

| Parameter | Default | 설명 |
|-----------|---------|------|
| `resolutions` | [28, 56, 112, 224] | Stage별 latent 해상도 |
| `iters_per_stage` | [5000] | Stage당 iteration 수 |
| `stage_transition_noise` | 0.1 | 전환 시 noise sigma |
| `lr` | 0.01 | Adam learning rate |

### 6.3 Loss Weights

| Parameter | Default | 역할 |
|-----------|---------|------|
| `lambda_onehot` | 0.1 | Classification guidance |
| `lambda_bn` | 1.0 | BN statistics alignment (핵심) |
| `lambda_tv` | 0.1 | Latent smoothness |
| `lambda_cam` | 0.5 | CAM spatial compactness |
| `lambda_edge` | 0.1 | Edge spatial concentration |
| `lambda_l2` | 0.01 | Latent magnitude 억제 |
| `cam_target_entropy` | 1.5 | CAM entropy margin target |
| `edge_target_entropy` | 7.5 | Edge entropy margin target |

### 6.4 Regularization

| Parameter | Default | 설명 |
|-----------|---------|------|
| `tanh_scale` | 3.0 | Soft clamp 범위: $(-3, +3)$ |
| `jitter_padding` | 16 | Random jitter 크기 |

---

## 7. Implementation Details

### 7.1 BN Statistics Matcher

`BNStatisticsMatcher` 클래스가 teacher의 모든 `BatchNorm2d` layer에 forward hook을 등록한다. 매 iteration마다:

1. Teacher forward 전에 `clear()` 호출 (이전 statistics 초기화)
2. Forward 시 각 BN layer의 input에서 batch mean/variance 캡처
3. `compute_loss()`로 running statistics와의 MSE 계산

### 7.2 CAM 계산

마지막 `Conv2d` layer에 forward hook을 등록하여 feature map을 캡처하고, 마지막 `Linear`(FC) layer의 weight를 참조하여 class-specific CAM을 계산한다. 별도의 backward pass 없이 forward pass만으로 CAM을 얻는 효율적 구현이다.

### 7.3 Optimization Loop

```
for batch_idx in range(num_batches):
    labels = random_labels(batch_size, num_classes)
    latent = random_init(batch_size, 3, first_resolution)

    for stage_idx, (resolution, num_iters) in enumerate(stages):
        optimizer = Adam([latent], lr=lr)  # 매 stage 리셋

        for iter in range(num_iters):
            image = tanh_scale * tanh(latent)
            image = bilinear_upsample(image, 224)
            image = random_jitter(image)
            output = teacher(image)           # BN stats 자동 캡처
            loss = compute_total_loss()
            loss.backward()
            optimizer.step()

        # Stage 전환
        latent = upsample(latent, next_resolution)
        latent += noise * sigma
```

---

## 8. Texture Shortcut 방지 원리

기존 방법이 texture shortcut에 빠지는 이유와 본 방법의 해결 원리:

| | 기존 방법 (Full-res 직접 최적화) | Coarse-to-Fine |
|---|---|---|
| **최적화 변수** | 224x224 pixel (150K params) | 28x28 → 224x224 latent |
| **표현 가능 범위** | 모든 frequency 성분 | 저해상도에서 high-freq 불가 |
| **Shape bias 강제** | Loss function 추가 (간접적) | Parameter space 제약 (직접적) |
| **Texture 방지** | 추가 regularization 필요 | 해상도 제약으로 자동 방지 |

28x28 latent를 bilinear upsample하면 Nyquist 한계에 의해 high-frequency 성분 생성이 불가능하다. Teacher가 올바르게 분류하려면 coarse spatial structure(shape)만 형성할 수 있다. 이후 해상도를 점진적으로 높이면서 이미 형성된 coarse shape 위에 fine detail을 추가하므로, texture shortcut 없이 shape-aware 이미지가 생성된다.
