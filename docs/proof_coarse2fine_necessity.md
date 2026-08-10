# Coarse-to-Fine의 필요성 증명

## 1. 증명하려는 명제

> **Claim**: Full-resolution(224x224)에서 어떤 loss function 조합을 사용하더라도, Coarse-to-Fine의 해상도 제약이 제공하는 frequency bandwidth 제한을 정확히 재현할 수 없다.

즉, Coarse-to-Fine은 loss-based regularization으로 **대체 불가능**하다.

---

## 2. 수학적 증명

### 2.1 Notation

- $R = 224$: target 해상도
- $r = 28$: coarse stage 해상도
- $U_r: \mathbb{R}^{3 \times r \times r} \to \mathbb{R}^{3 \times R \times R}$: bilinear upsampling operator
- $z \in \mathbb{R}^{3 \times r \times r}$: latent variable
- $x \in \mathbb{R}^{3 \times R \times R}$: full-resolution image

### 2.2 Bilinear Upsampling의 Frequency 특성

**Lemma 1** (Bilinear interpolation은 low-pass filter이다).

Bilinear interpolation은 linear operator이다. 1D에서 upsampling factor $k = R/r$의 bilinear interpolation의 frequency response는:

$$H(f) = \text{sinc}^2\left(\frac{f}{f_s}\right), \quad f_s = \frac{1}{k}$$

여기서 $f$는 normalized frequency (cycles/pixel), $f_s$는 source sampling frequency이다.

$k = 224/28 = 8$일 때, $f_s = 1/8$이므로:
- $f = 1/8$ (Nyquist)에서 $H = 0$
- $f > 1/8$에서 $H \approx 0$ (sidelobe만 존재)

**즉, 28x28 latent에서 bilinear upsample한 이미지는 spatial frequency $> 1/16$ cycles/pixel 성분을 거의 포함할 수 없다.**

### 2.3 Reachable Set 분석

**Definition** (Reachable Set).

Coarse stage에서 도달 가능한 이미지 집합:
$$\mathcal{S}_r = \left\{ \alpha \cdot \tanh(U_r(z)) \mid z \in \mathbb{R}^{3 \times r \times r} \right\}$$

**Theorem 1** (Reachable Set의 차원 제한).

$\mathcal{S}_r$은 $\mathbb{R}^{3R^2}$ 내의 $3r^2$-차원 manifold이다.

*Proof.*
- $U_r$은 linear map이므로 $\text{Im}(U_r)$은 최대 $3r^2$-차원 linear subspace
- $\tanh$는 element-wise diffeomorphism ($\mathbb{R} \to (-1,1)$)이므로 차원을 보존
- 따라서 $\dim(\mathcal{S}_r) = 3r^2$

$r=28$일 때: $\dim(\mathcal{S}_{28}) = 3 \times 28^2 = 2{,}352$
$R=224$일 때: $\dim(\mathbb{R}^{3R^2}) = 3 \times 224^2 = 150{,}528$

**Coarse stage의 reachable set은 전체 이미지 공간의 $2{,}352 / 150{,}528 = 1.56\%$에 해당하는 차원만 탐색한다.**

### 2.4 Loss-based Regularization의 한계

**Theorem 2** (Loss 함수로는 hard subspace 제약을 재현할 수 없다).

임의의 미분 가능한 loss function $\mathcal{L}_{\text{reg}}: \mathbb{R}^{3R^2} \to \mathbb{R}_{\geq 0}$과 유한한 가중치 $\lambda > 0$에 대해, full-resolution optimizer의 feasible set:

$$\mathcal{F}_\lambda = \left\{ x \in \mathbb{R}^{3R^2} \mid \mathcal{L}_{\text{reg}}(x) \leq c \right\}$$

은 항상 $\dim(\mathcal{F}_\lambda) = 3R^2$ (full-dimensional)이다.

*Proof.*
- $\mathcal{L}_{\text{reg}}$가 미분 가능하면, level set $\{ \mathcal{L}_{\text{reg}} = c \}$는 (정칙 값에서) $3R^2 - 1$ 차원 manifold (Implicit Function Theorem)
- Sub-level set $\{ \mathcal{L}_{\text{reg}} \leq c \}$는 이 manifold의 한 쪽으로, **full-dimensional open set**을 포함
- 따라서 $\dim(\mathcal{F}_\lambda) = 3R^2 = 150{,}528$

**핵심**: TV loss든 CAM loss든, 어떤 미분 가능한 loss를 penalty로 추가해도 optimizer가 탐색하는 공간의 차원은 여전히 150,528이다. 반면 coarse-to-fine은 탐색 공간 자체를 2,352차원으로 줄인다.

### 2.5 Frequency Domain에서의 Hard vs Soft 제약

**Corollary** (Hard bandwidth limit vs Soft penalty).

Full-resolution image $x$의 2D DFT를 $\hat{x}(u,v)$라 하자.

- **Coarse-to-fine (hard)**: $\hat{x}(u,v) \approx 0$ for $\sqrt{u^2+v^2} > f_c$ (bandwidth limited)
  - Nyquist cutoff $f_c = r/(2R)$
  - High-frequency 성분이 **구조적으로 존재 불가**

- **TV loss (soft)**: $\mathcal{L}_{TV} = \sum |\nabla x|$는 high-frequency를 **penalize**하지만 **제거하지 않음**
  - Optimizer는 $\lambda_{TV} \cdot \mathcal{L}_{TV}$와 $\mathcal{L}_{task}$ 사이의 trade-off를 찾음
  - Task loss를 줄이기 위해 소량의 high-frequency texture를 투입하는 것이 가능
  - $\lambda_{TV} \to \infty$로 보내면 trivial solution(uniform image)으로 수렴할 뿐, bandwidth-limited solution으로 수렴하지 않음

---

## 3. 실험적 검증 방법

위 수학적 증명을 뒷받침하기 위해 다음 실험을 수행한다.

### Experiment 1: Frequency Spectrum 비교

**목적**: Full-res 최적화와 Coarse-to-Fine 최적화에서 생성된 이미지의 frequency content가 실제로 다른지 검증.

**방법**:
1. 동일한 loss function 세팅으로 두 가지 방법으로 이미지 생성:
   - (A) **Baseline**: 224x224에서 직접 최적화 (BN + CE + TV + CAM + Edge + L2)
   - (B) **Coarse-to-Fine**: 28→56→112→224 progression
2. 생성된 이미지에 2D FFT 적용
3. Radial average power spectral density (PSD) 계산
4. 비교:
   - (A)는 high-frequency에 유의미한 에너지 존재 (texture)
   - (B)의 초기 stage 결과는 cutoff frequency 이상에서 에너지 $\approx 0$

**측정 지표**:
- **High-Frequency Ratio (HFR)**: $\text{HFR} = \frac{\sum_{f > f_c} |\hat{x}(f)|^2}{\sum_f |\hat{x}(f)|^2}$
- Coarse-to-Fine의 Stage 0 결과에서 HFR $\approx 0$이면 Theorem 1 검증 완료

### Experiment 2: Optimization Trajectory 분석

**목적**: 최적화 과정에서 frequency content가 어떻게 변화하는지 추적하여, full-res가 texture shortcut에 빠지는 과정을 가시화.

**방법**:
1. 두 방법 모두 매 100 iteration마다 현재 이미지의 PSD 기록
2. 시간에 따른 frequency band별 에너지 변화 plot:
   - Low-freq band: $f < 1/16$
   - Mid-freq band: $1/16 < f < 1/4$
   - High-freq band: $f > 1/4$
3. 예상:
   - Full-res: 초반부터 high-freq band 에너지 급증 (texture shortcut)
   - Coarse-to-Fine: Stage 0~1에서는 high-freq $\approx 0$, Stage 3에서만 점진적 증가

### Experiment 3: Teacher Accuracy under Low-Pass Filter

**목적**: 생성 이미지에서 high-frequency를 제거했을 때 teacher accuracy가 유지되는지 확인. Shape-aware 이미지라면 low-frequency만으로도 분류 가능해야 한다.

**방법**:
1. 두 방법으로 생성된 이미지에 Gaussian low-pass filter 적용 (cutoff 다양하게)
2. Filtered 이미지에 대한 teacher top-1 accuracy 측정
3. 예상:
   - Full-res: low-pass filter 적용 시 accuracy **급락** (texture 의존)
   - Coarse-to-Fine: low-pass filter에도 accuracy **유지** (shape 의존)

이 실험은 "shape information이 low-frequency에 encoded되어 있는가"를 직접 측정한다.

### Experiment 4: Quantization 성능 비교 (End-to-End)

**목적**: 최종적으로 중요한 것은 quantized model의 정확도이므로, 두 방법으로 생성한 합성 데이터로 quantization fine-tuning 후 성능 비교.

**방법**:
1. 동일한 teacher (ResNet-18), 동일한 quantization setting (W4A4)
2. (A) Full-res 합성 데이터로 fine-tuning
3. (B) Coarse-to-Fine 합성 데이터로 fine-tuning
4. ImageNet validation set에서 Top-1 accuracy 비교

---

## 4. 증명 요약

| 관점 | Full-res + Loss | Coarse-to-Fine |
|------|----------------|----------------|
| 탐색 공간 차원 | 150,528 (full) | 2,352 → 9,408 → 37,632 → 150,528 (점진적) |
| Frequency 제약 | Soft (penalty, 우회 가능) | Hard (Nyquist limit, 우회 불가) |
| High-freq 존재 | 항상 가능 ($\dim = 3R^2$) | Stage 0에서 구조적 불가 |
| $\lambda \to \infty$ 극한 | Trivial solution (uniform) | Bandwidth-limited solution |
| 수학적 성질 | Level set은 full-dimensional | Image는 low-dimensional submanifold |

**결론**: Coarse-to-Fine의 해상도 제약은 **parameter space의 차원을 줄이는 hard constraint**이며, 이는 **loss function의 soft penalty로 대체 불가능**하다. 이 둘의 차이는 "penalty의 크기"가 아니라 "feasible set의 topology"에 있다.
