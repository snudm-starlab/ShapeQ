# Coarse-to-Fine Synthetic Image Generation for Zero-Shot Quantization

> 본 문서는 `ShapeQ/src/generate_synthetic_images_twostage.py`에 구현된 **Coarse-to-Fine 합성 이미지 생성** 방법을 논문 서술 형태로 정리한 것이다. Top-down으로 **What → Why → How** 순서를 따른다.

---

## What — 무엇을 제안하는가

본 연구는 Zero-Shot Quantization을 위한 합성 이미지 생성에서 **Coarse-to-Fine 전략**을 제안한다. 핵심 아이디어는 다음과 같다:

> **저해상도 latent에서 시작해 점진적으로 해상도를 올려가며 합성 이미지를 최적화한다.** 저해상도 단계에서는 고주파 성분의 생성이 물리적으로 불가능하므로, 자연스럽게 저주파 중심의 이미지(coarse shape)가 먼저 형성된다. 이후 고해상도 단계에서 그 위에 fine detail을 보완한다.

이를 구체적으로 **2-Stage** 구조로 구현한다:

$$
\underbrace{r_0 \times r_0}_{\text{Coarse latent}} \;\longrightarrow\; \underbrace{R \times R}_{\text{Fine latent (= teacher input)}}
$$

| Dataset | Coarse $r_0$ | Fine $R$ | Coarse iters | Fine iters |
|---------|:---:|:---:|:---:|:---:|
| CIFAR-10/100 | 16 | 32 | 2,000 | 2,500 |
| ImageNet     | 56 | 224 | 3,000 | 4,000 |

Coarse stage의 latent는 bilinear upsampling으로 항상 teacher 입력 해상도 $R$로 확대된 뒤 모델에 입력된다. 따라서 teacher의 BatchNorm 통계는 stage와 무관하게 일관되게 매칭된다.

---

## Why — 왜 Coarse-to-Fine이 필요한가

### 2.1 기존 방법의 문제: Fine resolution에서의 직접 최적화

기존 ZSQ 방법들(GDFQ, IntraQ, HAST, SynQ 등)은 모두 합성 이미지를 **teacher 입력 해상도($R \times R$, 보통 224×224)에서 직접 pixel-level로 최적화**한다. 이때 optimizer는 teacher의 분류 loss를 가장 빠르게 줄이는 경로를 택하는데, 그것이 **고주파 texture pattern**이다.

CNN은 texture만으로도 분류가 가능하기 때문에 (Geirhos et al., 2019), optimizer 입장에서 texture는 shape보다 훨씬 효율적인 shortcut이 된다:

- **Texture**: 소수의 pixel만 바꿔도 classification score가 크게 변화 → 빠른 수렴
- **Shape**: 전체적인 구조를 형성해야 하므로 수렴이 느림

결과적으로 기존 방법으로 생성된 합성 이미지는 **고주파 성분이 지배적**이다.

### 2.2 실제 자연 이미지와의 간극

자연 이미지의 power spectral density(PSD)는 잘 알려진 $1/f^\alpha$ 법칙을 따른다 ($\alpha \approx 2$). 즉:

- **저주파 성분이 에너지의 대부분을 차지**한다 — 객체의 윤곽, 영역별 색상, 부위 배치 등 의미 있는 구조는 모두 저주파에 인코딩되어 있다.
- 고주파 성분은 보조적 detail (texture, edge sharpness)에 해당하며, 에너지 비중은 낮다.

기존 ZSQ 합성 이미지는 이 분포가 **반전된 형태**다 — 고주파 에너지가 비정상적으로 크고, 저주파 구조는 약하다. 이것이 문제가 되는 이유는:

1. **Quantized model의 robustness 저하**: Quantization은 weight/activation에 noise를 주입하는 효과를 가진다. 이 noise는 fine-scale feature를 더 크게 교란하므로, 고주파 의존 합성 이미지로 학습한 student는 quantization 후 큰 정확도 손실을 겪는다.
2. **Real validation set과의 distribution shift**: Student가 학습 시 본 분포(고주파 dominant)와 평가 시 보는 분포(저주파 dominant) 사이의 간극이 일반화 성능을 제한한다.
3. **인간 인식 가능성 부재**: 시각적으로도 객체 형태가 보이지 않는 패턴이 생성되며, 이는 합성 데이터의 품질 진단을 어렵게 만든다.

### 2.3 핵심 인사이트: 해상도가 곧 frequency bandwidth

$r_0 \times r_0$의 latent를 $R \times R$로 bilinear upsample하면, 생성되는 이미지는 Nyquist 정리에 의해 **공간 주파수 $f_c = r_0 / (2R)$ 이상의 성분을 구조적으로 포함할 수 없다**. 예를 들어 $r_0 = 56$, $R = 224$일 때 $f_c = 1/8$ cycles/pixel 위쪽은 완전히 차단된다.

이는 loss function에 추가하는 어떤 penalty(TV loss 등)와도 본질적으로 다르다:

| | Loss-based regularization (soft) | Coarse latent (hard) |
|--|--|--|
| 제약의 성격 | Penalty (우회 가능) | Parameter space 제약 (우회 불가) |
| 탐색 공간 차원 | $3R^2$ (full) | $3 r_0^2$ (low-dim submanifold) |
| 고주파 성분 | 항상 가능 (penalty와 trade-off) | **구조적으로 불가능** |
| $\lambda \to \infty$ 극한 | Trivial solution (uniform image) | Bandwidth-limited solution |

수학적 증명은 [`proof_coarse2fine_necessity.md`](proof_coarse2fine_necessity.md) 참조. 요약하면, **어떤 미분 가능한 loss를 추가해도 sub-level set은 항상 full-dimensional**이지만, coarse latent의 reachable set은 $3 r_0^2$-차원 manifold에 한정된다. 이 둘은 topology가 다르므로 서로 대체될 수 없다.

### 2.4 왜 "점진적 진행(coarse → fine)"인가

저해상도에서만 최적화를 끝내면 합성 이미지는 흐릿한 blob에 머물고, 고해상도에서만 최적화하면 기존 방법과 동일한 texture shortcut에 빠진다. 두 단계를 순서대로 결합하면:

1. **Stage 0 (coarse)**: 고주파가 차단된 공간에서 강제로 저주파 구조(global shape, 색상 분포, 부위 배치)를 형성해야 분류 loss가 줄어든다 → **저주파 anchor 확보**
2. **Stage 1 (fine)**: 이미 형성된 저주파 anchor 위에서 고주파 detail을 추가한다. 시작점이 이미 의미 있는 구조이므로, optimizer가 다시 texture-only solution으로 회귀하는 경로는 task loss 관점에서 더 멀고 비효율적이다 → **저주파 보존하 detail 보완**

즉, "어떤 순서로 frequency content를 생성하는가"가 합성 이미지의 character를 결정한다. Coarse-to-Fine은 **저주파를 먼저, 고주파는 나중에**라는 순서를 강제하여, 자연 이미지에 가까운 frequency 분포를 가진 합성 이미지를 만든다.

### 2.5 한 문장 요약

> **"기존 방법은 고해상도에서 직접 최적화하기 때문에 고주파 dominant한 비현실적 이미지를 생성한다. Coarse-to-Fine은 저해상도 단계에서 고주파를 구조적으로 차단하여 저주파 anchor를 먼저 형성하고, 그 위에 고해상도 detail을 추가함으로써 자연 이미지의 frequency 분포에 부합하는 합성 이미지를 만든다."**

---

## How — 어떻게 동작하는가

### 3.1 직관적 예시 (Toy example)

본격적인 pipeline에 들어가기 전, 작은 행렬 예시로 "Coarse-to-Fine이 픽셀 레벨에서 어떻게 진행되는지"를 보인다. 실제로는 `latent 56×56 → image 224×224`이지만, 여기서는 이해를 위해 `latent 2×2 → image 4×4`로 축소한다.

#### (a) 기존 방법: Fine resolution에서 직접 최적화

**변수**: $x \in \mathbb{R}^{4 \times 4}$ — **16개 픽셀 모두가 학습 대상**

```
초기 (random noise):
x = [[0.1, 0.2, 0.1, 0.0],
     [0.3, 0.5, 0.4, 0.2],
     [0.2, 0.4, 0.6, 0.3],
     [0.1, 0.2, 0.3, 0.1]]
```

**매 iteration:**
```
1. y    = teacher(x)            # 그대로 4×4 입력
2. loss = L(y, target_class)
3. grad = ∂L/∂x                  # shape (4,4), 16개의 gradient
4. x   ← x - lr · grad           # 16개 픽셀을 직접 업데이트
```

**문제**: 16개 픽셀이 서로 독립적으로 움직일 수 있음 → 인접 픽셀끼리 정반대 부호로 갈라져도 됨 → **고주파 패턴이 자유롭게 생성됨** → texture shortcut.

#### (b) Coarse-to-Fine — Stage 0 (Coarse): 한 iteration의 전체 흐름

학습 변수는 $z \in \mathbb{R}^{2\times 2}$ **단 4개 값**이다. 한 iteration이 어떻게 진행되는지 6개 단계로 풀어 쓴다.

##### Step 0. 초기 latent

```
z = [[0.3, 0.5],
     [0.2, 0.4]]
```

매트릭스 연산을 위해 평탄화하여 4×1 column vector로 본다:

$$
\mathbf{z} = \begin{bmatrix} a \\ b \\ c \\ d \end{bmatrix} = \begin{bmatrix} z_{0,0} \\ z_{0,1} \\ z_{1,0} \\ z_{1,1} \end{bmatrix} = \begin{bmatrix} 0.3 \\ 0.5 \\ 0.2 \\ 0.4 \end{bmatrix}
$$

##### Step 1. Forward — bilinear upsampling을 행렬 $U$ 곱으로 보기

먼저 **1D 확대 규칙**을 본다. 2개 점 $[a, b]$를 4개 점으로 늘릴 때, PyTorch 기본 (`align_corners=False`) 가중치는:

```
출력 위치  | a 가중치 | b 가중치
   0      |   1      |   0       ← 좌측 끝점은 a 그대로
   1      |  3/4     |  1/4
   2      |  1/4     |  3/4
   3      |   0      |   1       ← 우측 끝점은 b 그대로
```

2D는 1D를 행/열에 각각 적용한 것 (tensor product). 각 출력 픽셀 $x_{i,j}$는 4개 latent 값의 가중합:

$$
x_{i,j} = u(i)_0 \cdot u(j)_0 \cdot a + u(i)_0 \cdot u(j)_1 \cdot b + u(i)_1 \cdot u(j)_0 \cdot c + u(i)_1 \cdot u(j)_1 \cdot d
$$

이 모든 $(i,j)$에 대한 가중치를 16×4 행렬 $U$로 모으면 Forward가 한 줄의 행렬 곱이 된다:

$$
\mathbf{x}_{\text{flat}} = U\, \mathbf{z}, \qquad U \in \mathbb{R}^{16 \times 4}
$$

$U$의 모든 entry를 채워 쓰면 (행: 16개 출력 픽셀, 열: 4개 latent 값 $[a,b,c,d]$):

```
              a       b       c       d
x[0,0]  [    1       0       0       0   ]   ← 좌상단 끝: a
x[0,1]  [   3/4     1/4      0       0   ]   ← 윗변 (a, b 사이)
x[0,2]  [   1/4     3/4      0       0   ]
x[0,3]  [    0       1       0       0   ]   ← 우상단 끝: b
x[1,0]  [   3/4      0      1/4      0   ]   ← 좌변 (a, c 사이)
x[1,1]  [  9/16    3/16    3/16    1/16  ]   ← 4 corner 모두 영향
x[1,2]  [  3/16    9/16    1/16    3/16  ]
x[1,3]  [    0     3/4      0      1/4   ]   ← 우변 (b, d 사이)
x[2,0]  [   1/4      0      3/4      0   ]
x[2,1]  [  3/16    1/16    9/16    3/16  ]
x[2,2]  [  1/16    3/16    3/16    9/16  ]
x[2,3]  [    0     1/4      0      3/4   ]
x[3,0]  [    0       0       1       0   ]   ← 좌하단 끝: c
x[3,1]  [    0       0      3/4    1/4   ]   ← 아랫변 (c, d 사이)
x[3,2]  [    0       0      1/4    3/4   ]
x[3,3]  [    0       0       0       1   ]   ← 우하단 끝: d
```

**행렬 곱 $U \mathbf{z}$ 한 행 계산 예시** ($x_{1,1}$):

$$
x_{1,1} = \tfrac{9}{16}(0.3) + \tfrac{3}{16}(0.5) + \tfrac{3}{16}(0.2) + \tfrac{1}{16}(0.4) = \tfrac{2.7 + 1.5 + 0.6 + 0.4}{16} = \tfrac{5.2}{16} = 0.325
$$

16개를 모두 계산해서 4×4로 reshape하면:

```
x = [[0.30,  0.35,  0.45,  0.50 ],
     [0.275, 0.325, 0.40,  0.45 ],   ← 자동으로 매끈하게 보간됨
     [0.225, 0.275, 0.35,  0.40 ],       (인접 픽셀이 부드럽게 연결)
     [0.20,  0.25,  0.35,  0.40 ]]
```

##### Step 2. Teacher forward + loss

이 $x$를 teacher 모델에 입력한다:

```
y    = teacher(x)              # 분류 logits
loss = CrossEntropy(y, target_class) + 보조 loss들
     = (예: 2.34, 스칼라 값)
```

##### Step 3. Backward — image-level gradient $\nabla_\mathbf{x} L$ (4×4)

PyTorch autograd가 teacher 내부를 거꾸로 통과해, image $x$의 각 픽셀이 loss에 미친 영향을 계산한다. 예시 값:

```
∂L/∂x = [[ +0.6,  +0.3,   0,    0  ],
         [ +0.3,   0,     0,    0  ],     ← 좌상단에 gradient 집중
         [  0,     0,     0,    0  ],
         [  0,     0,     0,    0  ]]
```

해석: $\partial L/\partial x_{0,0} = +0.6$ → "$x_{0,0}$을 줄이면 loss가 줄어든다."

이 4×4 gradient를 평탄화하여 16-vector로 둔다:

$$
\nabla_\mathbf{x} L = [\,0.6,\, 0.3,\, 0,\, 0,\;\; 0.3,\, 0,\, 0,\, 0,\;\; 0,\, 0,\, 0,\, 0,\;\; 0,\, 0,\, 0,\, 0\,]^\top
$$

##### Step 4. Backward — gradient 축소 ($\nabla_\mathbf{z} L = U^\top \nabla_\mathbf{x} L$)

Forward가 선형 연산 $\mathbf{x} = U \mathbf{z}$ 였다는 사실로부터, chain rule이 정확히 $U^\top$ 곱으로 떨어진다. 왜 그런지 먼저 짚고 간다.

###### 4-1. 왜 $U^\top$인가 — 단일 변수 직관

먼저 **가장 단순한 경우** 하나를 끝까지 본다. 모든 변수가 스칼라(1개 값)라고 가정:

- $a$ : latent (학습 변수, 우리가 바꿀 수 있는 값)
- $y$ : image (forward 결과, 1개 픽셀이라고 단순화)
- $t$ : target (고정 상수, 예: 우리가 도달하고 싶은 픽셀 값)
- $L$ : **loss** — 우리가 줄이고 싶은 스칼라 값

**$L$의 명시적 정의 (이 toy example):**

가장 단순한 형태인 squared error를 쓴다:

$$
\boxed{\;L = \tfrac{1}{2}(y - t)^2\;}
$$

즉 $L$은 "image $y$가 target $t$로부터 얼마나 떨어져 있는가"를 잰다. $y = t$일 때 $L = 0$ (최소). Optimizer가 하고 싶은 일: $a$를 조정해서 $y$를 $t$에 가깝게 만들기.

> 실제 ShapeQ 코드에서는 $L$이 $\text{CrossEntropy} + \lambda_\text{bn} L_\text{bn} + \cdots$ 같은 복합 loss이지만, chain rule의 동작 방식은 똑같다. 여기서는 미분 가능한 가장 단순한 함수로 $L$을 고정해 놓고 따라간다.

**Forward 관계:**

$$y = u \cdot a \qquad (u \text{는 고정 상수, 예: } u = 3)$$

전체 데이터 흐름을 그림으로:

$$
a \;\xrightarrow{\;\times u\;}\; y \;\xrightarrow{\;\frac{1}{2}(y-t)^2\;}\; L
$$

**구체 수치로 고정:** $u = 3,\ t = 5,\ a = 2$. 그러면 $y = ua = 6$, $L = \tfrac{1}{2}(6-5)^2 = 0.5$.

**우리가 알고 싶은 것:** "$a$를 조금 바꾸면 $L$이 얼마나 변하는가?" $= \dfrac{\partial L}{\partial a}$. 이걸 알아야 optimizer가 "$a$를 어느 방향으로 얼마나 움직일지"를 결정할 수 있다.

**1단계 — Forward 미분: $\dfrac{\partial y}{\partial a}$는 얼마인가?**

$y = u \cdot a$ 이므로, $a$를 $\Delta$만큼 변화시키면 $y$는 $u \cdot \Delta$만큼 변한다:

$$\frac{\partial y}{\partial a} = u = 3$$

(예: $a$를 0.01 키우면 $y$가 0.03 변함.)

**2단계 — Loss 미분: $\dfrac{\partial L}{\partial y}$는 얼마인가?**

$L = \tfrac{1}{2}(y - t)^2$ 을 $y$에 대해 미분하면:

$$\frac{\partial L}{\partial y} = y - t = 6 - 5 = 1.0$$

(실제 ZSQ 코드에서는 PyTorch autograd가 teacher 내부를 거꾸로 돌며 이 값을 계산해 준다. 여기서는 $L$의 정의가 단순해서 직접 미분으로 얻을 수 있다.)

**3단계 — 두 단계를 이어 붙임 (Chain Rule)**

$a$를 0.01 키우는 시나리오를 끝까지 따라가 본다:

1. **(1단계 사용)** $y$가 $u \cdot 0.01 = 3 \cdot 0.01 = 0.03$ 만큼 변한다
2. **(2단계 사용)** $y$가 0.03 변하면 $L$이 $1.0 \cdot 0.03 = 0.03$ 만큼 변한다
3. 따라서 "$a$가 0.01 변화 $\Rightarrow$ $L$이 0.03 변화" → $\dfrac{\partial L}{\partial a} = \dfrac{0.03}{0.01} = 3.0$

일반 식으로 — "긴 경로의 변화율 = 짧은 경로 변화율들의 곱":

$$
\frac{\partial L}{\partial a} \;=\; \underbrace{\frac{\partial L}{\partial y}}_{\text{2단계: } y - t} \;\cdot\; \underbrace{\frac{\partial y}{\partial a}}_{\text{1단계: } u} \;=\; (y - t) \cdot u \;=\; 1.0 \cdot 3 \;=\; 3.0
$$

이것이 바로 **Chain Rule**이다.

**핵심 관찰 — Forward의 가중치가 Backward에 그대로 등장**

| | 식 | 등장하는 가중치 |
|---|---|:---:|
| Forward | $y = \boxed{u} \cdot a$ | $u$ |
| Backward | $\dfrac{\partial L}{\partial a} = \boxed{u} \cdot \dfrac{\partial L}{\partial y}$ | $u$ (같은 값!) |

→ Forward에서 "$a$가 $y$에 미친 영향력"으로 쓰였던 $u$가, backward에서는 "$y$의 gradient ($\partial L / \partial y$)를 $a$로 가져오는 가중치"로 그대로 재사용된다. 이게 본질이다.

이 패턴이 다변수 (4-2)와 행렬 (4-4) 어느 단계로 확장돼도 그대로 유지된다.

###### 4-2. 다변수로 확장 — 1D 2→4 사례에 직접 적용

Forward를 풀어 쓰면:
```
x[0] =  1 ·a +  0 ·b
x[1] = 3/4·a + 1/4·b
x[2] = 1/4·a + 3/4·b
x[3] =  0 ·a +  1 ·b
```

이제 "$L$은 $a$에 어떻게 의존하는가?" 를 묻는다. $a$는 $x[0], x[1], x[2], x[3]$ **네 군데로 동시에** 영향을 주고, 각각이 다시 $L$에 영향을 준다. **다변수 chain rule** — 모든 경로를 더한다:

$$
\frac{\partial L}{\partial a} = \sum_{i=0}^{3} \underbrace{\frac{\partial L}{\partial x_i}}_{\text{teacher가 알려줌}} \cdot \underbrace{\frac{\partial x_i}{\partial a}}_{\text{forward의 } a\text{-계수}}
$$

각 $\partial x_i / \partial a$는 forward 식에서 **$a$ 앞에 붙은 숫자** 그대로:

$$
\frac{\partial x_0}{\partial a} = 1, \quad \frac{\partial x_1}{\partial a} = \tfrac{3}{4}, \quad \frac{\partial x_2}{\partial a} = \tfrac{1}{4}, \quad \frac{\partial x_3}{\partial a} = 0
$$

대입:
$$
\frac{\partial L}{\partial a} = 1 \cdot \frac{\partial L}{\partial x_0} + \tfrac{3}{4} \cdot \frac{\partial L}{\partial x_1} + \tfrac{1}{4} \cdot \frac{\partial L}{\partial x_2} + 0 \cdot \frac{\partial L}{\partial x_3}
$$

$b$에 대해서도 마찬가지로 forward의 $b$-계수가 그대로 backward 가중치로 등장:
$$
\frac{\partial L}{\partial b} = 0 \cdot \frac{\partial L}{\partial x_0} + \tfrac{1}{4} \cdot \frac{\partial L}{\partial x_1} + \tfrac{3}{4} \cdot \frac{\partial L}{\partial x_2} + 1 \cdot \frac{\partial L}{\partial x_3}
$$

두 식을 행렬-벡터 곱으로 모으면:

$$
\begin{bmatrix} \partial L/\partial a \\ \partial L/\partial b \end{bmatrix}
=
\underbrace{\begin{bmatrix} 1 & 3/4 & 1/4 & 0 \\ 0 & 1/4 & 3/4 & 1 \end{bmatrix}}_{= \; U^\top}
\begin{bmatrix} \partial L/\partial x_0 \\ \partial L/\partial x_1 \\ \partial L/\partial x_2 \\ \partial L/\partial x_3 \end{bmatrix}
$$

Forward의 $U$와 비교:
$$
U = \begin{bmatrix} 1 & 0 \\ 3/4 & 1/4 \\ 1/4 & 3/4 \\ 0 & 1 \end{bmatrix}
\;\;\Longrightarrow\;\;
U^\top = \begin{bmatrix} 1 & 3/4 & 1/4 & 0 \\ 0 & 1/4 & 3/4 & 1 \end{bmatrix}
$$

→ **정확히 같은 숫자들이 행과 열만 뒤집혀 다시 등장한다.**

###### 4-3. 왜 transpose 인가 — 본질

$U_{ij}$는 forward에서 "$z_j \to x_i$ 영향력"을 나타낸다.
- $U$의 **열 $j$** = "$z_j$가 모든 $x_i$에 미친 영향력 목록"

Backward는 그 영향력을 거꾸로 거슬러야 한다:
- "$z_j$의 gradient" = "$z_j$가 영향 준 모든 $x_i$의 gradient를, 영향력 비율로 가중합"
- 이 가중치 목록이 정확히 $U$의 **열 $j$**
- 행렬에서 "원래 행렬의 열"은 곧 "transpose의 행"

**즉 같은 숫자들이 다른 축으로 모이면 $U^\top$이 된다.** 이게 chain rule이 선형 연산에 대해 깔끔하게 transpose로 떨어지는 이유다.

###### 4-4. 일반 공식 (참고)

선형 변환 $\mathbf{x} = U \mathbf{z}$의 야코비안은 $\dfrac{\partial \mathbf{x}}{\partial \mathbf{z}} = U$. Backward는 야코비안의 transpose 곱:

$$
\nabla_\mathbf{z} L = \left(\frac{\partial \mathbf{x}}{\partial \mathbf{z}}\right)^\top \nabla_\mathbf{x} L = U^\top \nabla_\mathbf{x} L, \qquad U^\top \in \mathbb{R}^{4 \times 16}
$$

이 공식은 $U$가 무엇이든 (bilinear upsample, fully-connected weight matrix, convolution 등) **forward가 선형이기만 하면** 항상 성립한다.

###### 4-5. 우리 2D 예시 (2×2 → 4×4)에 적용

$U^\top$는 $U$의 행과 열을 뒤집은 것. 행: 4개 latent 값 $[a,b,c,d]$, 열: 16개 image 픽셀:

```
       x[0,0] x[0,1] x[0,2] x[0,3] x[1,0] x[1,1] x[1,2] x[1,3] x[2,0] x[2,1] x[2,2] x[2,3] x[3,0] x[3,1] x[3,2] x[3,3]
 a  [   1    3/4    1/4     0     3/4   9/16   3/16    0     1/4   3/16   1/16    0      0      0      0      0   ]
 b  [   0    1/4    3/4     1      0    3/16   9/16   3/4     0    1/16   3/16   1/4     0      0      0      0   ]
 c  [   0     0      0      0     1/4   3/16   1/16    0     3/4   9/16   3/16    0      1     3/4    1/4     0   ]
 d  [   0     0      0      0      0    1/16   3/16   1/4     0    3/16   9/16   3/4     0     1/4    3/4     1   ]
```

$U^\top \nabla_\mathbf{x} L$은 4개 행에 대해 각각 16-vector 내적이다. 예시 값으로 계산:

**$\partial L/\partial a$** = ($a$-row) · ($\nabla_\mathbf{x} L$):
```
 = 1·0.6 + 3/4·0.3 + 1/4·0 + 0·0
   + 3/4·0.3 + 9/16·0 + 3/16·0 + 0·0
   + 1/4·0 + 3/16·0 + 1/16·0 + 0·0
   + 0 + 0 + 0 + 0
 = 0.6 + 0.225 + 0.225
 = 1.05
```

**$\partial L/\partial b$**:
```
 = 0·0.6 + 1/4·0.3 + 3/4·0 + 1·0
   + 0·0.3 + 3/16·0 + ...
 = 0.075
```

**$\partial L/\partial c$**:
```
 = 0·0.6 + 0·0.3 + 0·0 + 0·0
   + 1/4·0.3 + 3/16·0 + ...
 = 0.075
```

**$\partial L/\partial d$**:
```
 = 0 + 0 + 0 + 0 + 0 + 1/16·0 + ... = 0
```

다시 2×2 모양으로 reshape:

```
∂L/∂z = [[1.05,  0.075],
         [0.075, 0    ]]
```

**검증 — gradient mass 보존**:

$\sum \nabla_\mathbf{x} L = 0.6 + 0.3 + 0.3 = 1.2$
$\sum \nabla_\mathbf{z} L = 1.05 + 0.075 + 0.075 + 0 = 1.2$  ✓

**직관**: image 좌상단(=$a$가 지배하는 영역)에 집중된 gradient 신호가, $a$에 가장 많이 흐르고 (1.05), 인접한 $b$·$c$에 약간씩 (0.075), 영향 없는 $d$에는 0이 흐른다.

##### Step 5. Update — $z$만 갱신 ($x$는 갱신하지 않음)

```
z ← z - lr · ∂L/∂z

lr = 0.01 일 때:
z ← [[0.3, 0.5],   -  0.01 · [[1.05,  0.075],   =  [[0.28950, 0.49925],
     [0.2, 0.4]]              [0.075, 0    ]]      [0.19925, 0.40000]]
```

학습 변수 $z$ (4개 값)만 새 값으로 갱신된다. $x$, $\nabla_\mathbf{x} L$, $\nabla_\mathbf{z} L$은 **모두 폐기**된다.

##### Step 6. 다음 iteration

새로운 $z$로 Step 1부터 반복. $x$는 매 iteration마다 $U \mathbf{z}$로 새로 계산된다 — iteration 사이에 메모리에 살아남는 것은 $z$ 단 하나.

##### 한 iteration 정리

| 텐서 | shape | 어디서 만들어지는가 | iteration 사이에 보존? |
|---|:---:|---|:---:|
| $\mathbf{z}$ (latent) | (2,2) | optimizer가 갱신 | ✅ 유일한 학습 변수 |
| $\mathbf{x} = U\mathbf{z}$ | (4,4) | Step 1에서 매번 재계산 | ❌ |
| $\nabla_\mathbf{x} L$ | (4,4) | Step 3 (autograd 중간 산물) | ❌ |
| $\nabla_\mathbf{z} L = U^\top \nabla_\mathbf{x} L$ | (2,2) | Step 4 (Step 5에서 즉시 사용) | ❌ |

**왜 고주파가 안 만들어지는가:**
$z$가 어떻게 갱신되든 $x = U\mathbf{z}$ 형태에 묶여 있다. 즉 $x$는 항상 16-차원 공간 중 $U$의 column space (4-차원 부분공간)에만 존재한다. $x$의 인접 픽셀이 정반대 부호로 갈라지는 고주파 패턴은 이 부분공간에 들어 있지 않다 → **optimizer가 만들고 싶어도 만들 수 없음**.

#### (c) Coarse-to-Fine — Stage Transition

```
1. z = bilinear_upsample(z, 4×4)
     = [[0.60,  0.625, 0.675, 0.70],
        [0.575, 0.60,  0.65,  0.675],     ← 저주파 anchor 그대로
        [0.525, 0.55,  0.60,  0.625],
        [0.50,  0.525, 0.575, 0.60]]

2. z += 0.02 · randn(4,4)             ← 작은 transition noise
     ≈ [[0.61, 0.63, 0.66, 0.71],
        [0.58, 0.61, 0.66, 0.67],
        [0.52, 0.54, 0.61, 0.63],
        [0.49, 0.53, 0.57, 0.61]]

3. optimizer reset (Adam momentum 폐기)
```

이제 변수 개수는 **4 → 16개로 확장**되지만, 시작점은 이미 매끈한 저주파 anchor.

#### (d) Coarse-to-Fine — Stage 1 (Fine)

**변수**: $z \in \mathbb{R}^{4 \times 4}$ — **16개 픽셀 모두 학습 대상**

**매 iteration:**
```
1. x    = z                       # upsampling 불필요 (이미 4×4)
2. y    = teacher(x)
3. loss = L(y, target_class)
4. grad = ∂L/∂z                   # shape (4,4)
5. z   ← z - lr · grad            # 16개 픽셀 모두 직접 업데이트
```

**핵심:**
- 자유도는 16개 (full) → 고주파 표현 가능
- 하지만 **시작점이 이미 저주파 anchor**이므로, optimizer가 이 anchor를 부수고 random texture로 회귀하는 것은 task loss 관점에서 멀고 비효율적인 경로
- → "anchor 위에 detail을 살짝 얹는" 방향으로 자연스럽게 진행
- → 저주파 dominant + 약한 고주파 detail = 자연 이미지에 가까운 분포

#### (e) 한눈에 보는 차이

| | 기존 방법 | Coarse-to-Fine |
|---|---|---|
| **시작 변수 크기** | 4×4 (16개) | 2×2 (4개) → 4×4 (16개) |
| **첫 iteration의 x** | random pixel pattern | random이지만 매끈한 저주파 패턴 |
| **고주파 표현** | 처음부터 가능 → texture로 직행 | Stage 0에서 불가능 → 저주파 강제 |
| **최종 이미지의 character** | 고주파 dominant (texture) | 저주파 dominant + 보조적 고주파 (shape) |

**비유 — 그림 그리기:**
- **기존**: 처음부터 0.1 mm 펜으로 224×224 캔버스에 점을 찍어 그림 → 멀리서 보면 형체 없는 노이즈
- **Coarse-to-Fine**: 일단 **굵은 붓**으로 56×56 정도의 큰 형태를 잡고 → 캔버스를 224×224로 확대한 뒤 → **얇은 펜**으로 detail 보완

같은 224×224 결과물이지만, "어떤 순서로 그렸는가"에 따라 결과가 완전히 달라진다.

---

### 3.2 전체 Pipeline

```
Input:  Pre-trained Teacher (frozen)
Output: Shape-aware Synthetic Images at R x R

for each batch b = 1, ..., B:
    # === Stage 0: Coarse (고주파 차단 상태에서 저주파 anchor 형성) ===
    z ← random_init(B, 3, r_0, r_0)
    optimizer_0 ← Adam([z], lr = lr_0)
    scheduler_0 ← Cosine(lr_0 → lr_0 * lr_min_ratio, T_0)

    for t = 1, ..., T_0:
        x ← α · tanh(z)                       # soft clamp: image ∈ (-α, α)
        x ← bilinear_upsample(x, R)           # latent r_0 → teacher input R
        x ← random_jitter(x)                  # translation augmentation
        ŷ ← teacher(x)                         # BN hooks 자동 캡처
        L ← compute_total_loss(ŷ, x, z)
        L.backward(); optimizer_0.step(); scheduler_0.step()

    # === Stage Transition: lift latent to fine resolution ===
    z ← bilinear_upsample(z, R)               # 한 번에 R × R 으로 lift
    z ← z + σ · randn_like(z)                 # transition noise (σ = 0.02)
    optimizer_1 ← Adam([z], lr = lr_1)        # optimizer reset
    scheduler_1 ← Cosine(lr_1 → lr_1 * lr_min_ratio, T_1)

    # === Stage 1: Fine (저주파 anchor 위에 고주파 detail 보완) ===
    for t = 1, ..., T_1:
        x ← α · tanh(z)
        x ← random_jitter(x)                  # 이미 R × R
        ŷ ← teacher(x)
        L ← compute_total_loss(ŷ, x, z)
        L.backward(); optimizer_1.step(); scheduler_1.step()
        if BN_loss not improving for `bn_patience` iters: break  # early stop
```

### 3.3 Latent → Image 변환

$$
x = \alpha \cdot \tanh(z), \qquad x_R = \text{BilinearUpsample}(x, R)
$$

- $\alpha = 3.0$ (`tanh_scale`): 출력 범위를 $(-\alpha, +\alpha)$로 soft-clamp. 극단값에서 gradient가 자연스럽게 감소하여 값 폭발 방지. Hard clamp(`torch.clamp`)와 달리 gradient가 0이 되지 않는다.
- Stage 0에서는 bilinear upsampling이 미분 가능한 low-pass filter 역할을 한다 (수학적으로 $\text{sinc}^2$ 응답). Gradient는 teacher → upsample → latent 경로로 정상적으로 흐른다.

### 3.4 Loss Function (모든 stage 공통)

$$
\mathcal{L}_\text{total} = \lambda_\text{oh}\mathcal{L}_\text{oh} + \lambda_\text{bn}\mathcal{L}_\text{bn} + \lambda_\text{tv}\mathcal{L}_\text{tv} + \lambda_\text{cam}\mathcal{L}_\text{cam} + \lambda_\text{edge}\mathcal{L}_\text{edge} + \lambda_{\ell_2}\mathcal{L}_{\ell_2}
$$

| 항 | 정의 | 역할 |
|---|---|---|
| $\mathcal{L}_\text{oh}$ | $\text{CE}(f_T(x_R), y)$ | Teacher가 할당된 class로 분류하도록 유도 |
| $\mathcal{L}_\text{bn}$ | $\frac{1}{L}\sum_l [\text{MSE}(\mu_l, \hat\mu_l) + \text{MSE}(\sigma_l^2, \hat\sigma_l^2)]$ | Synthetic batch의 BN 통계를 teacher의 running statistics와 정렬 (핵심 supervision) |
| $\mathcal{L}_\text{tv}$ | $\frac{1}{N}\sum \|\nabla z\|$ | Latent의 인접 pixel smoothness |
| $\mathcal{L}_\text{cam}$ | $\max(0, H_\text{cam} - H_t)$ | Teacher의 class-specific spatial attention이 적정 영역에 집중되도록 유도 |
| $\mathcal{L}_\text{edge}$ | $\max(0, H_\text{edge} - H_t)$ | Edge가 특정 위치에 집중되도록 유도 |
| $\mathcal{L}_{\ell_2}$ | $\frac{1}{N}\sum z^2$ | Latent magnitude 억제, tanh 포화 방지 |

각 항의 자세한 정의와 의미는 [`coarse2fine_method.md §4`](coarse2fine_method.md), CAM loss의 design rationale은 [`compact_vs_cam.md`](compact_vs_cam.md) 참조.

Stage 간 loss 구성을 동일하게 유지한 것은, 단일 목적 함수에 대한 연속적 최적화 trajectory를 만들어 stage 전환의 단절성을 최소화하기 위함이다. 만약 stage마다 loss가 바뀐다면 (e.g. 기존 Two-Phase 방법) Stage 0의 해가 Stage 1 loss의 시점에서는 더 이상 좋은 anchor가 아닐 수 있다.

### 3.5 Stage Transition: 단 한 번의 "재시작"

Coarse → Fine 전환 시 세 가지 연산이 일어난다:

1. **Bilinear upsampling** ($z \in \mathbb{R}^{3 \times r_0 \times r_0} \to \mathbb{R}^{3 \times R \times R}$):
   저주파 anchor를 fine resolution의 parameter space로 lift한다. 이 과정은 정보를 추가하지 않으며, 단지 더 많은 자유도(고주파 성분을 표현할 수 있는 차원)를 가진 공간으로 옮길 뿐이다.
2. **Transition noise** ($\sigma = 0.02$):
   작은 Gaussian perturbation을 주입한다. Lift만 했을 때의 결정론적 starting point에서 살짝 벗어나, fine stage가 새로 추가된 고주파 자유도를 활용해 detail을 채울 수 있는 방향으로 탐색이 시작되도록 한다.
3. **Optimizer reset**:
   Stage 0에서 누적된 Adam의 1차/2차 모멘트를 폐기한다. 새로 추가된 고주파 차원에 대해서는 momentum이 정의되지 않은 상태이므로, stale momentum이 잘못된 step을 유발하는 것을 방지한다.

### 3.6 Stage별 Learning Rate Decoupling

Stage 0과 Stage 1은 최적화의 성격이 근본적으로 다르다:

| 측면 | Stage 0 (Coarse) | Stage 1 (Fine) |
|------|------------------|----------------|
| 시작점 | random latent | upsampled coarse-shape anchor |
| 탐색 영역 | 광범위 (전체 shape 형성) | 좁은 근방 (anchor 주변 detail refinement) |
| 권장 LR | 큰 값 (e.g. $4 \times 10^{-2}$) | 작은 값 (e.g. $5 \times 10^{-3}$) |

`--lr_per_stage` 플래그로 두 stage에 별도의 learning rate를 지정할 수 있다 (미지정 시 단일 `--lr` 사용). 각 stage 내부에서는 cosine schedule을 적용해 `lr_min_ratio` 비율까지 감쇠시킨다. Fine stage에 큰 LR을 사용하면 어렵게 형성한 coarse anchor를 부수고 다시 texture shortcut으로 회귀할 위험이 있으므로, 작은 LR이 권장된다.

### 3.7 BN Loss Early Stopping

Fine stage에서는 BN loss가 일정 patience(`--bn_patience`, 기본 300 iter) 동안 개선되지 않으면 조기 종료한다. Fine stage의 본 목적이 **BN 통계 정합 하의 detail 보완**이므로, BN loss의 plateau는 더 이상 의미 있는 supervision이 흐르지 않는다는 신호다. 이는 불필요한 over-optimization으로 인한 texture shortcut 회귀를 방지한다.

### 3.8 Stage 0 State Checkpointing

`--save_stage0_state` / `--load_stage0_state` 옵션은 **Stage 0 종료 직후의 latent (transition noise 및 upsampling 적용 후)** 를 저장하고 재사용할 수 있게 한다. 이를 통해:

- Fine stage hyperparameter (loss weight, lr, schedule 등) tuning 시 동일한 coarse anchor에서 출발하여 **fair comparison**이 가능하다.
- Coarse stage 재실행 비용($T_0$ iter, ImageNet 기준 약 3,000 iter)을 절약할 수 있다.

### 3.9 Dataset-aware Defaults

`TWOSTAGE_DEFAULTS` 딕셔너리는 dataset별로 검증된 기본값을 제공한다:

| Parameter | CIFAR-10/100 | ImageNet | 근거 |
|-----------|:---:|:---:|------|
| `coarse_resolution` $r_0$ | 16 | 56 | $r_0/R = 1/2$ (CIFAR) vs $1/4$ (ImageNet). 입력 해상도가 클수록 상대적으로 더 강한 bandwidth 제한 필요 |
| `iters_per_stage` | [2000, 2500] | [3000, 4000] | 이미지 복잡도에 비례 |
| `jitter_padding` | 2 | 16 | 입력 해상도의 약 7% |
| `edge_target_entropy` | 6.0 | 7.5 | 이미지 면적이 클수록 edge가 분포할 위치 수가 많음 |

CLI 인자로 명시되지 않은 값만 dataset 기본값으로 채워지므로, 사용자는 일부 값만 override 할 수 있다.

---

## 4. 기존 방법과의 비교 정리

| 측면 | 기존 ZSQ 방법 (GDFQ/HAST/IntraQ/SynQ) | **Coarse-to-Fine (본 방법)** |
|------|:----------------------------------------:|:-----------------------------:|
| 최적화 변수 | $R \times R$ pixel (e.g. 224×224, $\sim$150K 차원) | $r_0 \times r_0$ → $R \times R$ latent (점진적) |
| 탐색 공간 | 항상 full ($3R^2$ 차원) | $3 r_0^2$ → $3R^2$ (점진적 확장) |
| 고주파 차단 | 없음 (Loss penalty로 약하게 억제) | **Stage 0에서 구조적으로 차단** |
| 생성 이미지의 frequency 분포 | 고주파 dominant (자연 이미지와 반전) | **저주파 dominant** (자연 이미지와 부합) |
| Texture shortcut | 발생 (주된 실패 모드) | **방지** |
| 수학적 보장 | 없음 (heuristic loss 조합) | Nyquist theorem (물리 법칙) |
| Quantization 후 robustness | 낮음 | 높음 (예상) |

---

## 5. 논문 서술 시 강조점

1. **문제 제기**: 기존 방법이 fine resolution에서 직접 최적화하기 때문에 발생하는 frequency 분포의 반전 현상을 명시적으로 지적한다 (PSD 분석 실험으로 뒷받침).
2. **인사이트**: "해상도 = frequency bandwidth"라는 단순하지만 강력한 등가성을 강조하고, 이것이 어떤 loss penalty로도 대체될 수 없는 hard constraint임을 수학적으로 논증한다.
3. **순서의 중요성**: Coarse → Fine 순서가 결과를 결정한다는 점 — 같은 loss라도 시작점이 어디인가에 따라 도달하는 해가 달라진다.
4. **실용성**: Stage 분리 덕분에 fine-stage tuning이 reproducible하고, dataset 특성에 맞춘 자동 default 설정이 가능하다.

---

## Related Documents

- [`coarse2fine_method.md`](coarse2fine_method.md) — Coarse-to-Fine 본 방법 상세 (loss 정의, hyperparameter)
- [`proof_coarse2fine_necessity.md`](proof_coarse2fine_necessity.md) — Coarse-to-Fine의 수학적 필요성 증명
- [`method_comparison.md`](method_comparison.md) — Two-Phase 방법과의 비교
- [`compact_vs_cam.md`](compact_vs_cam.md) — Compact loss vs CAM loss 비교
