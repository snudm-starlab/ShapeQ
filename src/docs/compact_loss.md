# Compact Loss

## 1. What: 위치 집중 손실 (Spatial Concentration Loss)

**Compact Loss**는 Teacher Model의 Feature Activation이 이미지 전체에 흩어지지 않고 **한 곳(객체 위치)으로 뭉치도록 강제하는 손실 함수**이다.
Activation의 공간적 분산(Spatial Variance)을 최소화하여, 명확한 **Foreground(객체)**와 **Background(배경)** 영역을 구분 짓는다.

---

## 2. Why: 흩어진 텍스처 문제 해결

### **Challenge**
Teacher Model의 BN 통계량(Statistics)만 맞추면, Generator는 손쉬운 방법(Cheating)을 택한다.
- **현상**: 객체를 그리는 대신, 국소적인 특징(Feature)들을 이미지 전체에 흩뿌려 통계량만 맞춘다.
- **결과**: 구조가 없는 "Texture Cloud"가 생성되어, 어디가 객체이고 어디가 배경인지 알 수 없게 된다.

### **Solution: Compact Loss**
Activation이 강한 지점들이 서로 멀리 떨어져 있으면 페널티를 부여한다.
- 강제로 Activation들을 한 점으로 끌어당겨(Gravity), 하나의 큰 덩어리(Blob)를 형성하게 만든다.
- 이 덩어리가 곧 **객체의 위치(Global Structure)**가 된다.

---

## 3. How: 무게중심 기반 분산 최소화

**Compact Loss 계산 과정은 크게 3단계로 구성된다.**

1.  **Step 1. Soft Mask Extraction (중요도맵 추출)**: Teacher Model이 어디를 중요하게 보고 있는지 파악하여 가중치 맵($W$)을 만든다.
2.  **Step 2. Center of Mass Calculation (무게중심 계산)**: 가중치 맵을 기반으로 현재 활성 영역의 중심 좌표($\mu$)를 찾는다.
3.  **Step 3. Spatial Variance Calculation (공간 분산 계산)**: 각 활성 지점이 중심에서 얼마나 멀리 떨어져 있는지 계산하여 Loss로 정의한다.

---

### Detailed Calculation (Example: 4x4 Grid)

**"객체가 네 귀퉁이에 흩어져 있는 경우(Bad Case)"**를 예시로 각 단계별 계산을 살펴보자.

#### **Step 1: Soft Mask Extraction (어디가 중요한가?)**
먼저 Teacher의 `Layer2` Feature Map에서 **Raw Activation ($A$)**을 구한다.
객체의 특징이 이미지 네 귀퉁이에서 강하게 나타난다고 가정하자.

**(A) Raw Activation Map ($A$)**:
```
  5.0  0.1  0.1  5.0    (0,0) ... (0,3)
  0.1  0.2  0.2  0.1
  0.1  0.2  0.2  0.1
  5.0  0.1  0.1  5.0    (3,0) ... (3,3)
```

**(B) Thresholding & Sigmoid**:

Raw Activation $A$를 0/1이 아닌 **연속적인 가중치(Soft Weight)**로 변환한다. 이 과정은 두 단계로 이루어진다.

**B-1. Threshold ($\tau$) 결정**

$A$의 모든 값을 크기 순으로 정렬하고, **상위 35% 지점의 값**을 Threshold로 설정한다.

```
정렬: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 5.0, 5.0, 5.0, 5.0]
                                                                         ^--- 상위 35% 경계
```
- 16개 값 중 상위 35% = 상위 5.6개 $\Rightarrow$ 약 6번째로 큰 값의 위치
- $\therefore \tau \approx 2.0$ (5.0과 0.2 사이의 경계를 잡음)

**B-2. Sigmoid 변환**

각 위치 $(y, x)$에서 $A_{yx}$와 $\tau$의 **차이**를 온도 $T$로 나눈 뒤 Sigmoid를 적용한다.

$$ W_{yx} = \sigma\!\left(\frac{A_{yx} - \tau}{T}\right) = \frac{1}{1 + e^{-(A_{yx} - \tau)/T}} $$

- $A_{yx} - \tau$: Activation이 Threshold보다 얼마나 큰지(작은지)를 나타내는 **편차**.
- $T$ (Temperature): Sigmoid의 **기울기**를 결정. $T$가 작을수록 0/1에 가까운 Hard Mask, 클수록 부드러운 Soft Mask.

**B-3. 각 셀별 계산 (T = 0.1 기준)**

| 위치 | $A_{yx}$ | $A_{yx} - \tau$ | $(A_{yx} - \tau) / T$ | $W_{yx} = \sigma(\cdot)$ |
|---|---|---|---|---|
| (0,0) 귀퉁이 | 5.0 | $5.0 - 2.0 = +3.0$ | $+3.0 / 0.1 = +30$ | $\frac{1}{1+e^{-30}} \approx$ **0.99** |
| (1,1) 중앙부 | 0.2 | $0.2 - 2.0 = -1.8$ | $-1.8 / 0.1 = -18$ | $\frac{1}{1+e^{+18}} \approx$ **0.00** |
| (0,1) 가장자리 | 0.1 | $0.1 - 2.0 = -1.9$ | $-1.9 / 0.1 = -19$ | $\frac{1}{1+e^{+19}} \approx$ **0.00** |
| (3,3) 귀퉁이 | 5.0 | $5.0 - 2.0 = +3.0$ | $+3.0 / 0.1 = +30$ | $\frac{1}{1+e^{-30}} \approx$ **0.99** |

- **귀퉁이** ($A > \tau$): 편차가 양수 $\rightarrow$ Sigmoid 입력이 큰 양수 $\rightarrow$ 1에 근접 (약 **0.99**)
- **중앙부** ($A < \tau$): 편차가 음수 $\rightarrow$ Sigmoid 입력이 큰 음수 $\rightarrow$ 0에 근접 (약 **0.00**)
- 아래 결과에서는 반올림하여 0.9 / 0.0으로 표기한다.

**(C) Resulting Soft Weight Map ($W$)**:
```
Weight Map (W):     좌표 (y, x):
  0.9  0.0  0.0  0.9    (0,0) ... (0,3)
  0.0  0.0  0.0  0.0
  0.0  0.0  0.0  0.0
  0.9  0.0  0.0  0.9    (3,0) ... (3,3)
```
- **Total Weight ($S$)**: $0.9 + 0.9 + 0.9 + 0.9 = 3.6$

#### **Step 2: Center of Mass Calculation (중심은 어디인가?)**
Feature Map의 공간 좌표 $(y, x)$를 Weight($W_{yx}$)로 가중 평균하여 무게중심 $(\mu_y, \mu_x)$을 계산한다.
- **$(y, x)$**: Feature Map Grid의 **공간 좌표 (Spatial Coordinates)** (예: 0,0 ~ 3,3).
- **$W_{yx}$**: 해당 좌표에서의 중요도 (Soft Weight).

$$ \mu_y = \frac{\sum (y \cdot W_{yx})}{S}, \quad \mu_x = \frac{\sum (x \cdot W_{yx})}{S} $$

- **y 중심**: $\frac{(0\times0.9 + 0\times0.9) + (3\times0.9 + 3\times0.9)}{3.6} = \frac{0 + 5.4}{3.6} = 1.5$
- **x 중심**: $\frac{(0\times0.9 + 3\times0.9) + (0\times0.9 + 3\times0.9)}{3.6} = \frac{0 + 5.4}{3.6} = 1.5$
  
$\therefore$ **Center = (1.5, 1.5)** (정중앙)

#### **Step 3: Spatial Variance Calculation (얼마나 퍼져있는가?)**
각 활성 지점이 중심($1.5, 1.5$)에서 얼마나 멀리 떨어져 있는지 거리 제곱을 계산하고, Weight로 가중 평균하여 **Loss**를 구한다.

$$ Loss = \frac{\sum W_{yx} \cdot ((y - \mu_y)^2 + (x - \mu_x)^2)}{S} $$

1.  **각 점의 거리 제곱 ($d^2$)**:
    - (0,0)에서 중심까지: $(0-1.5)^2 + (0-1.5)^2 = 4.5$
    - (0,3), (3,0), (3,3) 모두 중심 대칭이므로 동일하게 **4.5**
2.  **Weighted Sum**:
    - $0.9 \times 4.5 + 0.9 \times 4.5 + 0.9 \times 4.5 + 0.9 \times 4.5 = 16.2$
3.  **Final Loss (Average)**:
    - $Loss = \frac{16.2}{3.6} = \mathbf{4.5}$

---

## 5. Optimization Goal (최적화 목표)

최종적으로 우리는 **합성 이미지($I$)**를 업데이트하여 다음의 **공간적 분산($\sigma^2$)**을 최소화하려고 합니다.
(여기서 분모 $\sum W$는 앞서 계산한 전체 가중치 합 $S$와 동일합니다.)

$$ \min_{I} \mathcal{L}_{compact}(I) = \sum_{y,x} \underbrace{\frac{W_{yx}}{\sum W}}_{\text{Normalized Weight (} W/S \text{)}} \underbrace{\left( (y - \mu_y)^2 + (x - \mu_x)^2 \right)}_{\text{Squared Distance from Center}} $$

- **Minimize**: Feature Activation의 공간적 퍼짐(Variance).
- **By Updating**: Input Synthetic Image ($I$).
- **Concept**: 물리적으로는 **"관성 모멘트(Moment of Inertia) 최소화"**와 동일하며, 모든 질량(Activation)을 무게중심(Center of Mass) 한 점으로 응집시키는 역할을 합니다.


