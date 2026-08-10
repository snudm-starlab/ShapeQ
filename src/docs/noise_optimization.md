# Noise Optimization (Input-Space Optimization)

## 1. What: 입력 공간 최적화를 통한 합성 데이터 생성

**Noise Optimization**은 Random Noise Tensor를 **학습 가능한 파라미터(Learnable Parameter)**로 취급하고, Teacher Model의 내부 통계량과 출력을 기준으로 **Noise 자체를 직접 최적화(Gradient Descent)**하여 합성 이미지를 생성하는 방법이다.

> Generator Network 없이, **Noise Tensor 한 장 한 장을 직접 갈아 끼우듯이 다듬어** 합성 이미지로 만드는 방식.

---

## 2. Why: Generator-Based 방식의 한계 극복

### **Background: Data-Free Synthetic Data Generation**

Model Compression(Quantization, Pruning 등) 시, 원본 학습 데이터(Real Data)에 접근할 수 없는 경우가 빈번하다 (보안, 개인정보, 용량 등). 이때 **Pre-trained Teacher Model만으로 합성 데이터를 만들어** Student Model 학습에 활용하는 것이 Data-Free 방법론의 핵심이다.

### **두 가지 접근법**

합성 데이터 생성 방식은 크게 두 갈래로 나뉜다.

| 구분 | Generator-Based | Noise Optimization |
|---|---|---|
| **최적화 대상** | Generator Network의 Weight ($\theta_G$) | Noise Tensor 자체 ($I$) |
| **생성 방식** | $G(z; \theta_G) \rightarrow I$ | $I \leftarrow I - \eta \nabla_I \mathcal{L}$ |
| **대표 방식** | GDFQ, ZeroQ | **HAST**, DeepInversion, SynQ |
| **학습 비용** | Generator 학습 필요 (높음) | 이미지당 개별 최적화 (낮음) |
| **다양성** | Latent $z$로 다양성 확보 용이 | 초기 Noise에 의존 |

### **Generator-Based의 한계**

1. **Mode Collapse**: Generator가 소수의 패턴에만 수렴하여 다양성이 떨어진다.
2. **학습 불안정**: GAN 구조 특유의 학습 불안정 문제가 존재한다.
3. **추가적인 모델 필요**: Generator Network 자체가 추가 파라미터 부담이 된다.

### **Noise Optimization의 장점**

1. **직접 제어**: 이미지 픽셀을 직접 최적화하므로, 원하는 Loss를 자유롭게 조합할 수 있다.
2. **구조적 단순성**: Generator 없이 Teacher + Noise만으로 동작한다.
3. **Loss 유연성**: BN Matching, Compact Loss, Shape Loss 등 다양한 정규화를 쉽게 추가할 수 있다.

---

## 3. How: Noise에서 합성 이미지까지의 최적화 파이프라인

### **전체 흐름 (Top-Down)**

```mermaid
graph TD
    A["1. Random Noise 초기화<br/>I ~ N(0, 1)"] --> B["2. Teacher Forward Pass<br/>Teacher(I) → Logits, Features, BN Stats"]
    B --> C["3. Loss 계산<br/>L = L_BN + L_CE + L_reg"]
    C --> D["4. Gradient 계산<br/>dL/dI"]
    D --> E["5. Noise 업데이트<br/>I ← I - lr * dL/dI"]
    E --> F{수렴?}
    F -->|No| B
    F -->|Yes| G["6. 합성 이미지 저장"]

    style A fill:#f9f,stroke:#333
    style G fill:#f96,stroke:#333
```

---

### **Step 1: Random Noise 초기화**

합성 이미지의 시작점을 생성한다. 이것이 최적화의 **출발 지점**이 된다.

```python
# 학습 가능한 텐서로 초기화 (requires_grad=True)
synthetic_images = torch.randn(batch_size, 3, 224, 224, requires_grad=True)
```

- **핵심**: `requires_grad=True`로 설정하여 이미지 텐서 자체가 Gradient를 받을 수 있게 한다.
- **의미**: 일반적인 학습에서는 Model Weight가 학습 대상이지만, 여기서는 **Input Image가 학습 대상**이다.

---

### **Step 2: Teacher Forward Pass**

초기화된 Noise를 Teacher Model에 통과시켜 세 가지 정보를 추출한다.

```python
# Teacher Model을 eval 모드로 고정 (Weight 업데이트 없음)
teacher.eval()
for param in teacher.parameters():
    param.requires_grad = False

# Forward Pass: Noise → Teacher → 출력
logits = teacher(synthetic_images)
# Hook을 통해 중간 Feature Map, BN Statistics도 함께 수집
```

| 추출 정보 | 설명 | 용도 |
|---|---|---|
| **Logits** | 최종 분류 출력 | One-Hot (CE) Loss |
| **BN Statistics** | 각 BN Layer의 Mean/Var | BN Matching Loss |
| **Feature Maps** | 중간 Layer 출력 | Compact Loss, Shape Loss 등 |

---

### **Step 3: Loss 계산**

추출된 정보를 기반으로 복합 Loss를 구성한다. 각 Loss는 합성 이미지가 갖춰야 할 서로 다른 특성을 유도한다.

$$\mathcal{L}_{total} = \lambda_{bn} \mathcal{L}_{bn} + \lambda_{ce} \mathcal{L}_{ce} + \lambda_{reg} \mathcal{L}_{reg}$$

#### **Loss 1: BN Statistics Matching Loss ($\mathcal{L}_{bn}$)**

합성 이미지가 Teacher의 학습 데이터 **분포(Distribution)**와 유사한 통계적 특성을 갖도록 한다.

$$\mathcal{L}_{bn} = \sum_l \left[ \| \mu_l^{syn} - \mu_l^{bn} \|^2 + \| \sigma_l^{syn} - \sigma_l^{bn} \|^2 \right]$$

- $\mu_l^{bn}, \sigma_l^{bn}$: Teacher의 BN Layer $l$에 저장된 Running Mean/Var (사전 학습 시 축적된 통계량).
- $\mu_l^{syn}, \sigma_l^{syn}$: 현재 합성 이미지 배치가 BN Layer를 통과할 때 계산된 Mean/Var.
- **역할**: 합성 이미지가 "Teacher가 학습했던 데이터의 채널별 분포"를 따르도록 유도한다.

#### **Loss 2: Classification Loss ($\mathcal{L}_{ce}$)**

합성 이미지가 특정 Class로 **확실하게** 분류되도록 한다.

$$\mathcal{L}_{ce} = -\log p(y_{target} | I)$$

- Teacher의 Softmax 출력에서 Target Class의 확률을 최대화한다.
- 이를 통해 "아무 이미지"가 아닌, **특정 클래스에 대응하는 의미 있는 이미지**가 생성된다.

#### **Loss 3: Regularization Loss ($\mathcal{L}_{reg}$)**

생성 이미지의 시각적 품질을 높이기 위한 정규화 항이다. 방법론마다 사용하는 정규화가 다르며, 대표적인 예시는 아래와 같다.

| 정규화 | 수식 | 효과 |
|---|---|---|
| Total Variation (TV) | $\sum \|\nabla_x I\| + \|\nabla_y I\|$ | 인접 픽셀 간 급격한 변화 억제 (노이즈 감소) |
| Image Prior ($\ell_2$) | $\|I\|^2$ | 픽셀 값이 극단으로 발산하는 것 방지 |
| Compact Loss | $\sigma^2_{spatial}$ (위치 분산) | Activation이 한 곳에 뭉치도록 유도 |
| Shape Loss | $-\text{CE}(T(S(I)), y)$ | 형태 정보 생성 강제 |

---

### **Step 4-5: Gradient 계산 및 Noise 업데이트**

Loss를 Noise Tensor에 대해 역전파(Backpropagation)하여 **픽셀 단위로** 업데이트한다.

```python
optimizer = torch.optim.Adam([synthetic_images], lr=0.05)

for iteration in range(num_iterations):
    optimizer.zero_grad()

    # Step 2: Forward
    logits = teacher(synthetic_images)

    # Step 3: Loss
    loss = compute_total_loss(...)

    # Step 4: Backward (dL/dI 계산)
    loss.backward()

    # Step 5: Update (I <- I - lr * dL/dI)
    optimizer.step()
```

- **일반 학습과의 차이**: 일반 학습에서는 $\frac{\partial \mathcal{L}}{\partial \theta}$를 계산하여 Model Weight $\theta$를 업데이트하지만, Noise Optimization에서는 $\frac{\partial \mathcal{L}}{\partial I}$를 계산하여 **Image Tensor $I$를 업데이트**한다.
- Teacher Model의 Weight는 **완전히 고정(Frozen)**된 상태이며, Gradient가 Teacher를 거쳐 Input까지 역전파되는 구조이다.

---

### **Step 6: 수렴 후 저장**

지정된 Iteration만큼 최적화가 완료되면, 최종 Noise Tensor가 곧 합성 이미지가 된다.

```python
# 최적화 완료 후 저장
final_images = synthetic_images.detach().clamp(0, 1)
save(final_images, path)
```

---

## 4. HAST의 Noise Optimization 특징

HAST(Hierarchical Activation Statistics Transfer)는 위 Noise Optimization 프레임워크를 기반으로 하되, 다음의 특징을 추가한다.

| 특징 | 설명 |
|---|---|
| **Multi-Layer BN Matching** | 단일 Layer가 아닌 모든 BN Layer의 Statistics를 동시에 Matching |
| **Hierarchical Feature Alignment** | 얕은 Layer(Low-level Texture)부터 깊은 Layer(High-level Semantic)까지 계층적으로 정렬 |
| **Class-Conditional Generation** | 랜덤 Label이 아닌 특정 Class 조건부로 생성하여 Class 균형 보장 |

---

## 5. Summary: 핵심 비교

```mermaid
graph LR
    subgraph "Generator-Based"
        Z[Latent z] --> G["Generator G(z)"] --> I1[Synthetic Image]
        G -.->|Weight 업데이트| G
    end

    subgraph "Noise Optimization"
        N["Random Noise I"] --> T["Teacher T(I)"]
        T --> L["Loss L"]
        L -.->|Gradient dL/dI| N
    end

    style G fill:#bbf,stroke:#333
    style N fill:#f9f,stroke:#333
    style T fill:#bfb,stroke:#333
```

| 관점 | Generator-Based | Noise Optimization |
|---|---|---|
| 최적화 대상 | Generator Weight $\theta_G$ | Noise Tensor $I$ |
| 학습 후 재사용 | 새로운 $z$로 즉시 생성 가능 | 매번 처음부터 최적화 필요 |
| Image당 품질 | Generator 능력에 제한됨 | 개별 최적화로 높은 품질 가능 |
| Loss 확장성 | Generator 구조에 종속 | 자유로운 Loss 조합 가능 |
