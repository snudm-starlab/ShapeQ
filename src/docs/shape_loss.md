# Shape Loss (Patch Shuffling Loss)

## 1. What: 형태 보존 손실 (Shape Preservation Loss)

**Shape Loss**는 합성 이미지(Synthetic Image)가 단순한 텍스처(Texture)의 반복이 아니라, 의미 있는 **지역적 형태(Local Shape)** 정보를 담도록 강제하는 손실 함수이다.
이미지의 Foreground 패치들을 무작위로 섞었을 때(Shuffling) Teacher Model이 이를 제대로 인식하지 못하게 유도함으로써, **"형태가 파괴되면 인식이 불가능해지는"** 구조적 특징을 학습시킨다.

---

## 2. Why: Texture Bias vs Shape Bias 의 균형 찾기

### **Challenge**
**How can we inject the appropriate visual attributes into synthetic images to ensure correct classification by the Teacher Model?**

### **Existing Approach & Limitation: Texture Only is Enough?**
기존 데이터 없는 지식 증류(Data-Free Knowledge Distillation) 연구들은 **"Teacher 훈련 데이터의 통계적 분포(BN Statistics)를 따르면 충분하다"**고 가정했다.
- **Answer**: BN Mean/Var는 주로 이미지의 **텍스처(Texture) 정보**와 관련이 깊다. 따라서 기존 방식은 텍스처 패턴을 완벽하게 재현하는 데 집중했다.
- **Problem**: 그 결과, Generator는 "사과 껍질 질감의 덩어리"만 생성할 뿐, "동그란 사과 형태(Shape)"는 생성하지 못했다. 이를 **Texture Bias** 문제라고 한다.
- **Limitation**: "텍스처만 있어도 분류는 된다"는 CNN의 특성을 악용한 지름길(Shortcut) 학습이며, 이렇게 생성된 데이터는 사람이나 강건한 모델에게는 의미가 없다.

### **Our Idea: Shape Matters! (Shape Loss)**
우리는 **"형태(Shape)가 있어야 진짜 객체다"**라는 가설을 세운다.
- **Key Insight**: 만약 이미지가 형태 정보 없이 텍스처로만 이루어져 있다면, 조각내어 뒤섞어도(Shuffling) 여전히 텍스처가 살아있으므로 Teacher는 정답을 맞출 것이다.
- **Solution**: 반대로, **"섞었을 때 Teacher가 못 맞추게 하자(Maximize Entropy)"**.
    - 섞어서 못 맞춘다는 것은 원본 이미지가 **"Global Shape에 의존하고 있었다"**는 뜻이 된다.
    - 이를 통해 Generator가 텍스처뿐만 아니라 형태 정보까지 생성하도록 유도한다.

---

## 3. How: 패치 셔플링을 통한 분류 실패 유도

**Shape Loss 계산 과정은 크게 3단계로 구성된다.**

1.  **Step 1. Patch Shuffling (패치 뒤섞기)**: Foreground 영역을 Grid로 나누고 무작위로 섞는다.
2.  **Step 2. Teacher Prediction (티처 예측)**: 섞인 이미지를 Teacher Model에 입력하여 예측값을 얻는다.
3.  **Step 3. Loss Calculation (손실 계산)**: Teacher가 섞인 이미지를 잘 분류하지 못하도록(Cross Entropy 최대화) 손실을 정의한다.

### **Detailed Calculation (Example: Dog Image)**

#### **Step 1: Patch Shuffling (패치 뒤섞기)**
합성 이미지의 Foreground(객체) 영역을 $N \times N$ 그리드(예: 3x3)로 나누고, 순서를 무작위로 섞는다.
- **Original**: 강아지의 머리, 몸통, 다리가 올바른 위치에 있음.
- **Shuffled**: 머리가 아래로 가고, 다리가 위로 가는 등 구조가 파괴됨 (Jigsaw Puzzle).

#### **Step 2: Teacher Prediction (티처 예측)**
섞인 이미지를 Teacher Model에 입력한다.
- **Texture-based Image**: 섞여도 "강아지 털 질감"은 그대로이므로, Teacher는 여전히 **"Dog (99%)"**라고 예측한다. (Bad)
- **Shape-based Image**: 구조가 깨졌으므로 "강아지 형태"를 찾을 수 없어, Teacher는 **"Unknown (Low Conf)"** 또는 **오답**을 예측한다. (Good)

#### **Step 3: Loss Calculation (손실 계산)**
우리의 목표는 **Teacher가 섞인 이미지를 맞추지 못하게 하는 것**이다. 따라서 Shuffled Image에 대한 Cross Entropy Loss를 **최대화(Maximize)**한다.

$$ \mathcal{L}_{shape} = - \mathcal{L}_{CE}(Teacher(I_{shuffled}), \text{Label}) $$

- **Case A (Texture Only)**: Teacher가 섞인 이미지를 잘 맞춤 $\rightarrow$ CE Loss 낮음 $\rightarrow$ **Shape Loss 높음 (Penalty)**.
- **Case B (Shape Rich)**: Teacher가 섞인 이미지를 못 맞춤 $\rightarrow$ CE Loss 높음 $\rightarrow$ **Shape Loss 낮음 (Reward)**.

---

## 4. Optimization Goal (최적화 목표)

최종적으로 우리는 **원본 합성 이미지($I$)**를 업데이트하여, 이를 셔플링한 이미지($S(I)$)의 정보량을 최소화하려고 한다.

$$ \min_{I} \mathcal{L}_{shape}(I) = - \text{CrossEntropy}(Teacher(S(I)), y) $$

- **$I$**: **Original Synthetic Image** (Generator가 학습하는 대상).
- **$S(I)$**: **Shuffled Image** (Loss 계산을 위해 변형된 입력).
- **Minimize**: $S(I)$에 대한 Teacher의 예측 정확도 (즉, 불확실성 최대화).
- **Effect**: $I$가 업데이트되면서, 셔플링 없이는 인식이 잘 되지만($I$는 Good), 셔플링하면 인식이 안 되는($S(I)$는 Bad) **구조적인 이미지**로 진화한다.

---

기호 정의
$z$ : 최적화 변수 (latent)
$x = g(z)$ : 이미지 (tanh 등 고정 변환)
$T(\cdot)$ : 얼린 teacher, $T(x)$ = logits
$y$ : 목표 클래스
$\text{CE}(T(x), y) = -\log \text{softmax}(T(x))_y$ : cross-entropy
두 CE 항
$$\mathcal{L}_1(z) = \text{CE}\big(T(x),, y\big), \qquad x = g(z)$$

$$\mathcal{L}_2(z) = \text{CE}\big(T(\tilde{x}),, y\big), \qquad \tilde{x} = \text{Erase}(x, M)$$

여기서 erase 연산과 마스크는:

$$\text{Erase}(x, M) = x \odot (1 - M) + \bar{x}\odot M, \qquad M = \text{sg}\big[\text{TopK}_\rho(\text{CAM}(x, y))\big]$$

$M$ : CAM 상위 $\rho$ 비율 영역 = 1, 그 외 0 인 마스크
$\bar{x}$ : channel-wise 평균 (가린 자리 채움)
$\text{sg}[\cdot]$ : stop-gradient (detach) — $M$을 상수로 취급 → gradient는 안 가린 픽셀로만 흐름
$\odot$ : element-wise 곱
전체 목적함수
$\mathcal{L}_1, \mathcal{L}_2$만 있는 게 아니라 다른 정규화들과 함께 가중합돼:

$$\mathcal{L}{total}(z) = \lambda{oh},\mathcal{L}1 ;+; \lambda{adv},\mathcal{L}2 ;+; \lambda{bn}\mathcal{L}{BN} + \lambda{tv}\mathcal{L}{TV} + \lambda{cam}\mathcal{L}_{CAM} + \cdots$$

최적화:

$$z^{*} = \arg\min_{z}\ \mathcal{L}{total}(z), \qquad z \leftarrow z - \eta,\nabla_z \mathcal{L}{total}$$

그리고 gradient 덧셈은 여기서 자동으로 나와:

$$\nabla_z \mathcal{L}{total} = \lambda{oh}\nabla_z\mathcal{L}1 + \lambda{adv}\nabla_z\mathcal{L}_2 + \cdots$$