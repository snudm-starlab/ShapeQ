# 합성 이미지 생성 방법론 비교: Two-Phase vs Coarse-to-Fine

## Part 1. Two-Phase와 Coarse-to-Fine 비교

---

### 1. 문제 정의

Zero-Shot Quantization에서 합성 이미지를 생성할 때, optimizer는 teacher를 분류시키는 가장 쉬운 경로를 택한다. Full-resolution(224x224)에서 직접 최적화하면 인간이 인식 가능한 global shape 대신 **high-frequency texture pattern(texture shortcut)**을 생성한다. 두 방법 모두 이 문제를 해결하려 하지만, 접근 방식이 근본적으로 다르다.

---

### 2. Two-Phase 방법 (`generate_synthetic_images.py`)

#### 2.1 구조

```
Phase 1 (0 ~ phase1_iters): Activation Warm-up
    224x224 pixel 직접 최적화
    Loss = OneHot + BN + Compact + TV
    → random noise에서 teacher activation이 의미 있는 상태로 전환

                    ↓ FG mask 추출 (feature activation threshold)

Phase 2 (phase1_iters ~ end): Region-based Selective Update
    FG(foreground) 영역의 pixel만 선택적 업데이트
    Loss = OneHot + BN + Boundary + Shape + Diversity
    → FG 내부에 local shape 구조를 강제
```

#### 2.2 Shape Bias를 유도하는 방식

**Loss function으로 간접 유도:**

| Loss | 역할 |
|------|------|
| `Compact Loss` | Feature activation의 무게중심 대비 분산 최소화 → FG가 한 곳에 뭉치도록 |
| `Boundary Sharpness` | FG-BG 경계의 pixel 차이를 최대화 → 경계를 sharp하게 |
| `Local Shape Loss` | FG 패치를 shuffle한 이미지의 분류 실패 유도 → local shape 의존성 강제 |
| `Feature Diversity` | FG 내부 패치간 feature 다양성 유도 |
| `TV Loss` | 인접 pixel 차이 최소화 → high-frequency noise 억제 |

**Gradient masking으로 영역 제한:**
```python
# Phase 2: BG gradient를 0으로 마스킹
self.synthetic_images.grad *= self.fixed_fg_mask
```

#### 2.3 한계

1. **Phase 1에서 이미 texture shortcut 발생**: Phase 1은 224x224에서 아무 제약 없이 최적화한다. Teacher accuracy가 빠르게 올라가지만 이미 texture에 의존하는 상태가 된다.

2. **FG mask의 quality가 Phase 1에 의존**: Phase 2의 FG mask는 Phase 1 결과의 feature activation에서 추출한다. Phase 1이 texture를 생성했으면, FG mask도 texture 영역을 가리킨다.

3. **Phase 전환이 단절적**: Phase 1 → Phase 2 전환 시 loss 구성이 완전히 바뀌고, FG mask는 고정된다(`fixed_fg_mask`). Phase 1의 문제가 Phase 2로 전파된다.

4. **Loss 기반 soft constraint**: TV loss, Compact loss 등은 texture를 penalty로 억제하지만 제거하지 못한다. Optimizer는 penalty와 task loss 사이의 trade-off를 찾으며, 소량의 texture를 투입하는 것이 항상 가능하다.

5. **FG shuffle의 gradient 불안정**: FG 패치를 shuffle하여 재조합하는 과정에서 패치 경계의 불연속이 gradient 문제를 야기한다.

---

### 3. Coarse-to-Fine 방법 (`generate_synthetic_images_coarse2fine.py`)

#### 3.1 구조

```
Stage 0: latent 28x28  ─→ bilinear upsample ─→ 224x224 ─→ teacher
Stage 1: latent 56x56  ─→ bilinear upsample ─→ 224x224 ─→ teacher
Stage 2: latent 112x112 ─→ bilinear upsample ─→ 224x224 ─→ teacher
Stage 3: latent 224x224 ─→ (identity)        ─→ 224x224 ─→ teacher

모든 Stage에서 동일한 Loss:
    OneHot + BN + TV + CAM + Edge + L2 (+ AdvErase)
```

#### 3.2 Shape Bias를 유도하는 방식

**Parameter space 제약으로 직접 강제:**

28x28 latent를 bilinear upsample하면, 생성 가능한 이미지는 150,528차원 공간 중 **2,352차원 submanifold**에 한정된다. Nyquist 한계에 의해 fine-scale high-frequency 성분(1~3 pixel 스케일)의 생성이 **물리적으로 불가능**하다.

```
28x28 latent가 표현 가능한 것:
    ✓ 전체 윤곽, 대략적 위치, 색상 분포, coarse pattern (8+ pixel 스케일)
    ✗ Fine texture (털, 깃털), fine pattern, adversarial noise, edge detail
```

Fine-scale texture shortcut이 구조적으로 차단되므로, teacher를 분류시키기 위한 경로가 coarse spatial structure 쪽으로 편향된다. 단, 8+ pixel 스케일의 coarse pattern을 통한 shortcut 가능성은 완전히 배제되지 않으며, BN matching과 CAM loss가 이를 보조적으로 억제한다. 이후 resolution을 높이며 이미 형성된 coarse structure 위에 fine detail을 추가한다.

#### 3.3 Loss의 역할 변화

Two-Phase에서 loss가 shape bias의 **주된 수단**이었다면, Coarse-to-Fine에서 loss는 **보조 수단**이다:

| Loss | Two-Phase에서의 역할 | Coarse-to-Fine에서의 역할 |
|------|---------------------|-------------------------|
| BN | Feature 분포 정렬 | Feature 분포 정렬 (동일) |
| OneHot | 분류 유도 | 분류 유도 (동일) |
| TV | **Texture 억제 (핵심)** | Latent smoothness (보조) |
| Compact/CAM | **FG 뭉침 (핵심)** | Spatial attention 집중 (보조) |
| Boundary | FG-BG 경계 sharp | 불필요 (해상도가 제어) |
| Shape/AdvErase | **Local shape 강제 (핵심)** | 객체 completeness 보조 |

---

### 4. 핵심 차이 요약

| 관점 | Two-Phase | Coarse-to-Fine |
|------|-----------|----------------|
| **Texture 방지 메커니즘** | Loss penalty (soft) | 해상도 제약 (hard) |
| **최적화 변수** | 224x224 pixel (150K params) | 28x28 → 224x224 latent (점진적) |
| **탐색 공간** | 항상 150,528차원 (full) | 2,352 → 9,408 → 37,632 → 150,528 (점진적) |
| **Phase/Stage 전환** | Loss 구성 자체가 변경 (단절적) | 동일 loss, 해상도만 변경 (연속적) |
| **FG mask 필요성** | Phase 2의 핵심 (mask 품질에 의존) | 불필요 |
| **구현 복잡도** | 높음 (FG mask, shuffle, boundary, ...) | 낮음 (resolution만 변경) |
| **$\lambda \to \infty$ 극한** | Trivial solution (uniform image) | Bandwidth-limited solution |
| **수학적 보장** | 없음 (heuristic) | Nyquist theorem (물리 법칙) |

---

### 5. 왜 Coarse-to-Fine이 더 나은가

Two-Phase의 근본적 문제는 **Phase 1에서 이미 texture shortcut이 발생한다**는 것이다. Phase 2에서 아무리 정교한 loss를 설계해도, Phase 1이 만든 texture 기반 solution 위에서 시작해야 한다.

Coarse-to-Fine은 **fine-scale texture가 물리적으로 존재할 수 없는 공간에서 시작**한다. 28x28 latent를 bilinear upsample하면 1~3 pixel 스케일의 fine texture, adversarial noise, edge detail의 생성이 불가능하다. 단, 8+ pixel 스케일의 coarse pattern은 여전히 생성 가능하므로, texture shortcut이 완전히 배제되는 것은 아니다. 그러나 full-resolution 대비 **texture shortcut의 가능성이 크게 축소**되며, BN matching과 CAM loss가 보조적으로 coarse-scale shortcut도 억제한다. 이것은 loss의 크기를 조절하는 문제가 아니라, **탐색 공간의 차원이 다른** 문제다.

---

---

## Part 2. Coarse-to-Fine 방법론 (What → Why → How)

---

### What: 무엇을 하는가

Zero-Shot Quantization을 위한 합성 이미지를 생성한다. Pre-trained teacher model만 사용하며 원본 학습 데이터에 접근하지 않는다. 생성된 합성 이미지는 quantized student model의 fine-tuning에 사용된다.

핵심 특징: **저해상도 latent를 점진적으로 고해상도로 올려가며 최적화**하여, 인간이 인식 가능한 global shape을 가진 합성 이미지를 생성한다.

---

### Why: 왜 이렇게 하는가

#### Problem: Texture Shortcut

기존 방법들은 224x224에서 직접 pixel을 최적화한다. Optimizer는 teacher의 classification loss를 가장 빠르게 줄이는 경로를 택하는데, 그것이 high-frequency texture pattern이다.

CNN은 texture만으로도 분류가 가능하기 때문에 (Geirhos et al., 2019), optimizer 입장에서 texture는 shape보다 훨씬 효율적인 shortcut이다:
- Texture: 소수의 pixel만 바꿔도 classification score가 크게 변함
- Shape: 전체적인 구조를 형성해야 하므로 수렴이 느림

이렇게 생성된 texture 의존 합성 이미지로 quantized model을 학습하면, quantization에 의한 feature 변화에 취약해져 정확도가 떨어진다.

#### Insight: 해상도가 곧 frequency bandwidth

28x28 latent를 bilinear upsample하면 spatial frequency가 Nyquist 한계(1/16 cycles/pixel)를 넘는 성분을 생성할 수 없다. 이것은 loss function의 penalty와 근본적으로 다르다:

- **Loss penalty (soft constraint)**: optimizer가 penalty와 task loss의 trade-off를 찾음. Texture 투입이 항상 가능
- **해상도 제약 (hard constraint)**: parameter space 자체가 low-dimensional submanifold로 제한됨. High-frequency 성분이 구조적으로 존재 불가

이 제약은 대체 불가능하다. 어떤 미분 가능한 loss function을 사용하더라도, full-resolution에서의 sub-level set은 항상 full-dimensional이다 (Implicit Function Theorem). 반면 coarse latent의 reachable set은 $3r^2$-차원 manifold이다.

---

### How: 어떻게 동작하는가

#### 1. Pipeline 구조

```
Input:  Pre-trained Teacher Model (frozen)
Output: Shape-aware Synthetic Images (224x224)

for each batch:
    latent = random_init(batch_size, 3, 28, 28)  ← RGB latent

    for stage in [28, 56, 112, 224]:
        optimizer = Adam([latent], lr=0.01)       ← 매 stage 리셋

        for iter in range(iters_per_stage):
            image = tanh_scale * tanh(latent)      ← soft clamp
            image = bilinear_upsample(image, 224)  ← teacher 입력 크기
            image = random_jitter(image)           ← translation augment
            output = teacher(image)                ← BN stats 자동 캡처
            loss = compute_total_loss()
            loss.backward()
            optimizer.step()

        latent = upsample(latent, next_resolution)
        latent += noise * sigma                    ← local optima 탈출
```

#### 2. Resolution Progression

| Stage | Latent 해상도 | 탐색 공간 차원 | 역할 |
|-------|-------------|--------------|------|
| 0 | 28x28 | 2,352 | Coarse shape (전체 윤곽, 위치) |
| 1 | 56x56 | 9,408 | 부위 분화 (머리/몸통 구분) |
| 2 | 112x112 | 37,632 | 경계 선명화 (contour refinement) |
| 3 | 224x224 | 150,528 | 최종 detail (fine texture, edge) |

각 stage에서 latent는 bilinear interpolation으로 항상 224x224로 upsampling된 후 teacher에 입력된다. Teacher는 항상 같은 해상도를 보므로 BN statistics에 영향이 없다.

#### 3. Latent → Image 변환

```python
image = tanh_scale * tanh(latent)
```

- tanh로 soft clamp: 출력 범위 $(-\alpha, +\alpha)$, 기본 $\alpha = 3.0$
- 극단값에서 gradient가 자연스럽게 감소 → 값 폭발 방지
- Hard clamp(`torch.clamp`)와 달리 gradient가 0이 되지 않음

#### 4. Stage 전환

```python
# 현재 latent를 다음 해상도로 확대
latent = bilinear_upsample(latent, next_resolution)
# Transition noise: local optima 탈출
latent += randn_like(latent) * noise_sigma
# Optimizer reset: 새 해상도에서 fresh start
optimizer = Adam([latent], lr=lr)
```

#### 5. Loss Functions

모든 stage에서 동일한 loss 구성:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{oh}} \mathcal{L}_{\text{oh}} + \lambda_{\text{bn}} \mathcal{L}_{\text{bn}} + \lambda_{\text{tv}} \mathcal{L}_{\text{tv}} + \lambda_{\text{cam}} \mathcal{L}_{\text{cam}} + \lambda_{\text{edge}} \mathcal{L}_{\text{edge}} + \lambda_{\text{l2}} \mathcal{L}_{\text{l2}}$$

| Loss | 수식 | 역할 |
|------|------|------|
| $\mathcal{L}_{\text{oh}}$ | $\text{CE}(f_T(\text{image}), y)$ | Teacher가 올바른 class로 분류하도록 유도 |
| $\mathcal{L}_{\text{bn}}$ | $\frac{1}{L}\sum_l \text{MSE}(\mu_l, \hat\mu_l) + \text{MSE}(\sigma_l^2, \hat\sigma_l^2)$ | 합성 데이터의 feature 분포를 실제 데이터 분포와 정렬. 53개 BN layer에서 dense gradient 제공 |
| $\mathcal{L}_{\text{tv}}$ | $\frac{1}{N}\sum \|\nabla z\|$ | Latent의 인접 pixel smoothness (noise 억제) |
| $\mathcal{L}_{\text{cam}}$ | $\max(0, H_{\text{cam}} - H_{\text{target}})$ | CAM의 spatial entropy를 target 이하로. Attention이 한 곳에 집중되도록 유도 |
| $\mathcal{L}_{\text{edge}}$ | $\max(0, H_{\text{edge}} - H_{\text{target}})$ | Edge의 spatial entropy를 target 이하로. Edge가 특정 위치에 집중되도록 유도 |
| $\mathcal{L}_{\text{l2}}$ | $\frac{1}{N}\sum z^2$ | Latent magnitude 억제. tanh 포화 방지 |

#### 6. CAM-guided Adversarial Erasing (선택적)

`--use_cam_erasing` flag로 활성화. 객체의 completeness를 유도한다.

**동기**: CAM + BN loss 조합은 teacher가 가장 discriminative한 부분만 생성하도록 유도할 수 있다. 예를 들어 닭의 벼슬만 생성해도 분류에 성공한다. 이를 방지하기 위해:

1. CAM 활성화가 높은 상위 k%를 마스킹 (channel-wise mean으로 채움)
2. 마스킹된 이미지로 teacher forward
3. 나머지 영역만으로도 분류 가능하도록 유도

이 과정은 **별도의 computation graph**에서 수행된다:

```python
# Backward 1: main losses (단일 teacher forward graph)
main_loss.backward()

# Backward 2: erasing (독립 graph)
image2 = latent_to_image(latent)       # 새 graph
erased = mask(image2)
adv_loss = CE(teacher(erased), labels)
(λ * adv_loss).backward()              # latent.grad에 누적

optimizer.step()                       # 합산된 gradient로 업데이트
```

단일 graph에 teacher 2회 forward를 넣으면 mask 경계의 불연속 gradient가 깊은 네트워크를 역전파하며 NaN을 유발하므로 graph를 분리한다.

#### 7. Default Hyperparameters

| Parameter | 값 | 비고 |
|-----------|---|------|
| `resolutions` | [28, 56, 112, 224] | 4-stage progression |
| `iters_per_stage` | 5000 | 총 20,000 iterations |
| `lr` | 0.01 | Adam |
| `tanh_scale` | 3.0 | image 범위: (-3, +3) |
| `jitter_padding` | 16 | random translation |
| `lambda_bn` | 1.0 | 핵심 supervision signal |
| `lambda_onehot` | 0.1 | |
| `lambda_tv` | 0.1 | |
| `lambda_cam` | 0.5 | |
| `lambda_edge` | 0.1 | |
| `lambda_l2` | 0.01 | |
| `cam_target_entropy` | 1.5 | 7x7 중 4~5개 위치 |
| `edge_target_entropy` | 7.5 | |
| `stage_transition_noise` | 0.1 | |
