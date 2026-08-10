# Coarse-to-Fine Synthetic Image Generation

## 1. 문제 정의

Data-Free Quantization에서 합성 이미지를 생성할 때, 기존 pixel 최적화 방식은
**texture/color 패턴으로 teacher를 속이는 "쉬운 해"** 에 빠져 실제 object의 local shape을 만들지 못함.

### 기존 접근법들의 실패 원인

| 접근법 | 실패 이유 |
|--------|-----------|
| BN + OneHot (기본) | Texture/color만으로 분류 가능 → shape 불필요 |
| InfoNCE (contrastive) | Frozen BN이 gradient 차단, logit collapse, softmax saturation |
| Shape Loss (blur + classify) | Low-freq color 패턴으로 만족 가능 → 100 iter 내 수렴, shape 형성 없음 |
| Shape Loss + Grayscale | Color 제거해도 luminance 패턴으로 만족 → 여전히 빠르게 수렴 |
| 2-Phase FG masking | Phase 1에서 BN loss가 blob 생성 → FG mask가 class-agnostic 원형 → Phase 2가 blob 내 texture만 추가 |

**공통 원인**: 224×224 해상도에서는 항상 texture/color라는 "쉬운 해"가 존재하여
optimizer가 shape 대신 texture를 선택함.

## 2. 핵심 아이디어

> **"쉬운 해"를 물리적으로 제거하면, optimizer가 shape을 만들 수밖에 없다.**

### 방법: 최적화 변수를 저해상도 latent로 제한

```
최적화 대상: latent (28×28)      ← texture 표현 불가
Teacher 입력: image (224×224)    ← bilinear upsample
```

28×28 latent를 bilinear upsampling하면:
- **High-frequency 성분이 물리적으로 생성 불가** (Nyquist 한계)
- Texture, fine pattern, adversarial noise 모두 불가능
- **Coarse spatial structure(shape/silhouette)만 표현 가능**
- Teacher가 올바르게 분류하려면 → shape으로만 가능

이는 loss function 설계가 아닌 **파라미터 공간 제약** 으로 shape을 강제하는 것.

## 3. Resolution Progression (Multi-Stage)

```
Stage 1:  latent 28×28   →  upsample 224×224  →  teacher  →  BN + OneHot
              ↓ bilinear upsample latent to 56×56
Stage 2:  latent 56×56   →  upsample 224×224  →  teacher  →  BN + OneHot
              ↓ bilinear upsample latent to 112×112
Stage 3:  latent 112×112 →  upsample 224×224  →  teacher  →  BN + OneHot
              ↓ bilinear upsample latent to 224×224
Stage 4:  latent 224×224 →  직접 teacher       →  BN + OneHot
```

### 각 Stage의 역할

| Stage | Latent 해상도 | 표현 가능한 것 | 역할 |
|-------|-------------|--------------|------|
| 1 | 28×28 (784 px) | 매우 coarse한 shape, 큰 색상 블록 | **Object 실루엣 형성** |
| 2 | 56×56 (3,136 px) | 중간 크기 구조, 부분 윤곽 | **부위 구분** (머리/몸통/다리) |
| 3 | 112×112 (12,544 px) | 세부 윤곽, 경계 선명화 | **Fine shape** |
| 4 | 224×224 (50,176 px) | 전체 (texture 포함) | **최종 detail 추가** |

### 왜 이전 Stage의 구조가 보존되는가

Stage N에서 Stage N+1로 넘어갈 때:
1. latent를 bilinear upsample → 이전 stage의 coarse 구조가 초기값에 내재
2. Stage N+1의 optimizer가 이 초기값에서 시작 → coarse 구조 위에 detail 추가
3. Coarse 구조를 완전히 파괴하는 것보다 detail을 추가하는 것이 loss가 더 빨리 줄어듦
   → optimizer가 자연스럽게 coarse 구조를 유지

## 4. 기존 2-Phase 접근법과의 비교

| 항목 | 2-Phase (FG masking) | Coarse-to-Fine |
|------|---------------------|----------------|
| Shape 강제 방식 | Loss function (blur + classify) | **파라미터 공간 제약** (물리적) |
| 실패 가능성 | Texture/color로 loss 만족 가능 | Texture 생성 **자체가 불가능** |
| FG mask 필요 | 필요 (품질 문제 있음) | **불필요** |
| BN matching | Phase 1에서 이미지를 smooth하게 만드는 부작용 | 항상 224×224에서 계산 → 부작용 없음 |
| Resolution 호환 | Teacher 입력 해상도 고정 | 동일 (항상 224×224) |
| 구현 복잡도 | FG mask, boundary loss, shape loss 등 복잡 | Stage loop만으로 단순 |

## 5. Gradient 경로

```
loss  →  output  →  teacher(image_224)  →  image_224  →  bilinear_upsample  →  latent_28
                                                              ↑
                                                    gradient가 이 경로로 흐름
                                                    bilinear은 미분 가능한 연산
```

- `F.interpolate(mode='bilinear')`은 미분 가능 → gradient 정상 흐름
- Teacher는 항상 224×224를 보므로 BN statistics 문제 없음
- latent의 각 pixel이 224×224에서 넓은 영역에 영향 → 자연스럽게 coarse 구조 학습

## 6. 예상 장점

1. **Shape 형성 보장**: 저해상도에서 texture 불가 → shape만 가능
2. **구조 단순화**: FG mask, boundary loss, shape loss, compact loss 모두 불필요
3. **BN 부작용 없음**: Teacher 항상 224×224 → BN statistics 정상 계산
4. **Class-specific shape**: 각 class가 올바르게 분류되려면 class-specific한 coarse 구조 필요
5. **Curriculum 효과**: coarse → fine 순서로 자연스러운 난이도 진행

## 7. 예상 리스크 및 대응

| 리스크 | 대응 |
|--------|------|
| 28×28에서 teacher가 분류 못할 수 있음 | Teacher는 224×224를 보므로 분류 가능. 단, coarse image의 정보량이 부족할 수 있음 → lambda_bn 조절 또는 시작 해상도를 56×56로 |
| Coarse structure가 후속 stage에서 파괴될 수 있음 | 이전 stage 구조를 유지하는 것이 optimizer에게 더 유리 (loss 감소 빠름). 필요시 이전 stage 결과를 regularization으로 사용 |
| 최종 224×224에서 결국 texture로 수렴 | Stage 4 iteration 수를 적게 설정. 또는 Stage 4 생략 |
| Color 패턴으로 coarse 분류 가능 | Grayscale 변환을 Stage 1에만 추가 적용 가능 |

## 8. Hyperparameter 설계

```python
# Resolution stages: (latent_size, num_iterations)
stages = [(28, 500), (56, 500), (112, 500), (224, 500)]

# Loss weights (전 stage 동일하거나 stage별 조절)
lambda_onehot = 0.05
lambda_bn = 1.0      # 이전보다 작게 (smooth 부작용 완화)

# Optimizer: 각 stage마다 reset
lr = 0.01            # latent가 작으니 lr 조절 필요할 수 있음

# hard_rescaling: latent에 적용 (variance collapse 방지)
target_var = 1.0
```

## 9. 실험 계획

### Phase A: 기본 동작 확인
1. stages = [(28, 500), (56, 500), (112, 500), (224, 500)]
2. lambda_bn = 1.0, lambda_onehot = 0.05
3. 각 stage 종료 시 이미지 시각화 → coarse shape 형성 여부 확인

### Phase B: Ablation
1. 시작 해상도: 14 vs 28 vs 56
2. Stage별 iteration 수 조절
3. lambda_bn 크기별 비교
4. Stage 4 (224×224) 포함/제외 비교
5. Grayscale 적용 stage 범위

### Phase C: Quantization 성능 평가
1. 생성된 합성 이미지로 Stage 2 (quantized model fine-tuning) 수행
2. 기존 방법 (BN matching only) 대비 accuracy 비교
