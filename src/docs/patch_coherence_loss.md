# Patch Coherence Loss

## 목적

FG(Foreground) 영역 내부의 인접 patch들이 **일관된 edge 방향**을 갖도록 유도한다.

CNN이 객체를 인식할 때 local shape에 의존한다는 연구에 기반하여, 합성 이미지의 FG 안에
단순한 noise 패턴이 아닌 구조적 edge 흐름(윤곽선)을 만들기 위해 설계되었다.

```
noise 이미지:     각 patch의 edge 방향이 제각각 → 구조 없음
구조적 이미지:    인접 patch의 edge가 같은 방향으로 흐름 → 윤곽선 형성
                 (예: 자동차 차체 경계선, 동물의 몸통 윤곽)
```

---

## 동작 방식

### Step 1. Pixel gradient 계산

이미지의 수평/수직 pixel 차이로 local edge 방향 벡터를 구한다.

```
dy[b, c, i, j] = image[b, c, i+1, j] - image[b, c, i, j]   (수직 방향)
dx[b, c, i, j] = image[b, c, i, j+1] - image[b, c, i, j]   (수평 방향)
```

Channel 차원을 평균하여 색상과 무관한 구조적 방향 정보만 추출한다.

```
dy_mean = dy.mean(dim=C)   → [B, 1, H-1, W-1]
dx_mean = dx.mean(dim=C)   → [B, 1, H-1, W-1]
grad_mag = sqrt(dx² + dy² + ε)
```

### Step 2. Patch 분할

`F.unfold`로 이미지를 `patch_size × patch_size` 크기의 patch로 분할한다.
stride = patch_size // 2 (50% overlap)로 경계 patch도 커버한다.

```
patches_dy, patches_dx    → [B, patch_size², L]   (L: patch 수)
patches_mag               → [B, patch_size², L]   (가중치용 magnitude)
patches_mask              → [B, patch_size², L]   (FG 영역 필터)
```

### Step 3. Patch 대표 방향 벡터 계산

각 patch 내의 pixel gradient를 magnitude로 가중합산하여 patch의 **대표 방향 벡터**를 구한다.
edge가 강한 pixel일수록 대표 방향에 더 큰 영향을 준다.

```
weights = grad_mag × fg_mask

patch_vec_y = Σ(dy × weights)   → [B, L]
patch_vec_x = Σ(dx × weights)   → [B, L]
```

이후 unit vector로 정규화한다. NaN을 방지하기 위해 eps를 sqrt 안에 포함한다.

```
patch_norm = sqrt(patch_vec_x² + patch_vec_y² + ε)
patch_vec_y /= patch_norm
patch_vec_x /= patch_norm
```

magnitude가 threshold(1e-4) 이하인 flat patch는 유효하지 않은 것으로 처리한다.

### Step 4. 인접 patch 간 방향 유사도 (Cosine Similarity)

patch 벡터들을 2D grid로 재배치하여 오른쪽/아래 방향 이웃과의 dot product를 계산한다.
유효한 patch pair끼리만 비교한다.

```
sim_h = dot(patch[i,j], patch[i,j+1])   (수평 이웃)
sim_v = dot(patch[i,j], patch[i+1,j])   (수직 이웃)
```

유사도를 최대화(= negative 최소화)하는 방향으로 loss를 구성한다.

```
loss = -mean(sim_h × valid_h) - mean(sim_v × valid_v)
```

---

## NaN 문제 및 수정 이력

### 문제 (이전 버전)

`atan2`를 사용하여 gradient 방향을 각도로 변환한 후 sin/cos로 벡터를 구성했다.

```python
# 문제가 된 코드
grad_ori = torch.atan2(dy.mean() + 1e-8, dx.mean() + 1e-8)
```

TV loss로 smooth해진 이미지에서 `dx.mean() ≈ 0`, `dy.mean() ≈ 0`인 flat patch가 발생하고,
`atan2(y, x)`의 backward 분모가 `x² + y² ≈ 0`이 되어 gradient가 NaN이 되었다.
(forward 값은 정상이나 backward만 발산 → `nan=True, inf=False`로 진단됨)

### 수정 (현재 버전)

`atan2`를 완전히 제거하고 `(dx, dy)` 벡터를 직접 연산한다.

```python
# 수정된 코드
patch_norm = (patch_vec_x.pow(2) + patch_vec_y.pow(2) + 1e-8).sqrt()
patch_vec_y = patch_vec_y / patch_norm
patch_vec_x = patch_vec_x / patch_norm
```

eps를 sqrt 안에 포함하여 분모가 절대 0이 되지 않음을 보장한다.
수학적으로 `sin(atan2(y,x)) = y/r`, `cos(atan2(y,x)) = x/r`이므로 결과는 동일하다.

---

## 파라미터

| Argument | Default | 설명 |
|---|---|---|
| `--lambda_patch_coherence` | `0.1` | loss weight. 0이면 비활성화 |
| `patch_size` | `8` | patch 크기 (함수 내 고정값) |

## 관련 파일

- 구현: `generate_synthetic_images_v2.py` → `TwoPhaseGenerator.compute_patch_coherence_loss()`
- 사용: `phase2_update()` 내 FG mask와 함께 호출
