# Loss 중복 분석 & Pruning 설계

> 배경: 현재 method 하이퍼파라미터가 ~22개. loss weight만 9개(onehot, bn, tv,
> cam, cam_compact, edge, l2, shape, adv_erase) + entropy target 2개.
> adaptive multi-erase를 더하기 전에 **먼저 loss를 다이어트**해야 한다.
>
> 목적: 어떤 loss가 중복/잉여인지 코드 근거로 특정하고, one-at-a-time ablation으로
> 검증할 계획을 세운다.

핵심 결론 먼저:
> **"응집" 방향 loss가 4개(cam, cam_compact, edge, shape), "확산"이 1개(adv_erase).**
> 이 4-vs-1 tug-of-war가 HP 폭발의 근본 원인. 목표는 **"응집 1개 + 확산 1개"** 로 줄여
> 그 균형(λ 하나)만 튜닝하는 구조. loss weight 9 → 4~5개, entropy target 2 → 0~1개.

---

## 1. 각 loss가 실제로 하는 일 (코드 기준)

`shapeq_coarse2fine_advanced4.py` 기준.

| loss | 실제 계산 | 목적 | 위치 |
|---|---|---|---|
| **onehot** | `CE(T(x), y)` | 클래스 증거 | stage_update |
| **bn** | teacher BN running stats ↔ 생성배치 stats L2 매칭 | 분포 정합 (DeepInversion 핵심) | `BNStatisticsMatcher.compute_loss` |
| **tv** | **latent**의 인접 픽셀 abs 차이 | 고주파 억제(smooth) | stage_update |
| **cam** (`compactness`) | CAM prob의 **entropy** margin (`> cam_target_entropy`면 벌점) | 활성 **개수** 제한 | `compute_cam_compactness_loss` |
| **cam_compact** | CAM 무게중심 대비 **가중 분산** | 활성 **공간 응집** | `compute_cam_compact_loss` |
| **edge** | edge magnitude map의 **entropy** margin (`> edge_target_entropy`) | edge **집중** | `compute_edge_concentration_loss` |
| **l2** | `latent²` 평균 | tanh 포화 방지 | stage_update |
| **shape** | patch-shuffle 이미지의 teacher confidence 최소화 | 공간 응집(형태) | stage_update (backward②) |
| **adv_erase** | `CE(T(erase(x)), y)` | 활성 **확산** | stage_update (backward③) |

---

## 2. 겹침 지도 — 방향별로 묶으면 중복이 드러난다

```
[분포/증거 — 필수]      onehot,  bn
[고주파 억제]           tv,  edge(부분)
[CAM/형태 "응집"]       cam,  cam_compact,  edge,  shape   ← 4개가 같은 방향!
[활성 "확산"]           adv_erase                          ← 1개
[안정화]                l2
```

**결정적 관찰:** "응집" 방향 loss가 4개, "확산"이 1개.
erasing을 넣을 때마다 이 4개 전부와 재균형을 맞춰야 함 → HP 폭발의 근본 원인.

---

## 3. 제거 후보 (근거 + 절약 HP)

### ① tv — 가장 강한 제거 후보 (−1 HP)
- TV가 **latent**에 걸려있는데, coarse stage latent은 이미 저해상도라 고주파가 물리적으로
  없다. **coarse-to-fine이 TV 역할을 이미 수행** → 이중 규제.
- 검증: `lambda_tv=0` + coarse-to-fine on → 성능 유지되면 제거.

### ② cam vs cam_compact — 하나로 통합 (−1 weight, −1 target = −2 HP)
- 이름부터 `compactness` vs `compact`로 쌍둥이. cam=entropy(개수), cam_compact=variance(공간).
  둘 다 "CAM을 뭉쳐라".
- entropy(개수)는 공간 배치를 구분 못 함(흩어진 10개 = 뭉친 10개 동일).
  **variance(cam_compact)가 더 직접적** → `cam`(entropy margin) 제거, `cam_compact`만 유지 추천.
- 부수효과: 헷갈리는 `cam_target_entropy` target 소멸.

### ③ edge — cam_compact와 중복 (−1 weight, −1 target = −2 HP)
- edge concentration = "edge map을 한 곳에 모아라", cam_compact = "CAM 활성을 한 곳에 모아라".
  **객체가 국소화되면 edge도 따라 모임** → cam_compact 있으면 edge 잉여 가능성 큼.
- 검증: `lambda_edge=0` → CAM 응집이 대체하는지. 제거 시 `edge_target_entropy`도 소멸.

### ④ shape shuffle — cam_compact와 목적 겹침 (−1 weight, −patch_size)
- patch-shuffle "공간 응집" = cam_compact의 목적과 동일(메커니즘만 다름).
- 판단 애매 → ablation으로 둘 중 잘 되는 것만 남기기.

### 유지
- **onehot, bn**: DeepInversion backbone. 필수.
- **l2**: 싸고 안정화. 유지.
- **adv_erase**: ShapeQ 핵심 기여. 유지(단, "응집" 쪽을 줄여 tug-of-war 완화).

---

## 4. 권장 최소 세트

```
필수:     onehot, bn                    (DeepInversion backbone)
응집:     cam_compact  하나만           (cam/edge/shape 중 승자 1개)
확산:     adv_erase                      (ShapeQ 핵심 기여)
안정화:   l2                             (싸니까 유지)
```

- loss weight: **9 → 4~5개**
- entropy target: **2 → 0~1개** (`cam_target_entropy`, `edge_target_entropy` 소멸 가능)
- 대략 **−5~6 HP**

---

## 5. 검증 순서 (one-at-a-time ablation)

기준(full) 대비 하나씩 꺼서 **CAM 응집도(entropy) + 최종 품질 + student 정확도** 측정.

| # | 설정 | 검증 질문 | 기대 |
|---|------|-----------|------|
| 0 | full (baseline) | 기준선 | — |
| 1 | `tv=0` | coarse-to-fine이 TV를 대체하나 | 유지되면 제거 |
| 2 | `edge=0` | cam_compact가 edge를 대체하나 | 유지되면 제거 |
| 3 | `cam=0` (cam_compact만) | entropy margin 없어도 되나 | 유지되면 제거 |
| 4 | `shape` off | cam_compact만으로 응집 충분한가 | 유지되면 제거 |
| 5 | `cam_compact=0` (shape만) | 반대로 shape만으로 되나 | 4와 비교해 승자 선택 |

측정 지표:
- **CAM entropy** (loss_history의 `cam_entropy` 컬럼) — 응집도 유지 여부
- **최종 이미지 품질 / local shape 명확도** (final grid 육안)
- **주파수 스펙트럼** (`analyze_frequency.py`) — tv 제거 시 고주파 유입 여부
- **student 정확도** (ZSQ 최종 목표; 가능하면)

판정 규칙:
- 어떤 loss를 껐을 때 위 지표가 **유의미하게 안 나빠지면 → 제거 대상.**
- 4 vs 5로 "응집 담당(cam_compact vs shape)" 승자 1개 선택.

---

## 6. 구조적 조언

이상적 구조: **"응집 1개 + 확산(erase) 1개"** 로 줄이고 그 둘의 균형(λ 하나)만 튜닝.
그러면 [[adaptive-multi-erase]]를 얹어도 전체 HP가 감당 가능.
→ **erasing 확장의 전제조건이 이 loss 다이어트.**

실행: `scripts/loss_ablation/` 의 스크립트로 위 표(0~5)를 자동 실행.
(같은 seed·클래스로 돌려 공정 비교 — erasing A/B 실험과 동일한 통제 원칙.)
