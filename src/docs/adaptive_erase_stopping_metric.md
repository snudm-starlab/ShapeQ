# Adaptive Erasing — "몇 번 지울지" 판단 메트릭

> 이 문서는 **confidence-gated cascade erasing**에서 *지우는 횟수 K를 어떻게 결정하는가* 그 판단 로직만 정리한다.
> 구현: [`shapeq_adaptive_erase.py`](../shapeq_adaptive_erase.py) `_adaptive_cascade_erase`, `stage_update`.

---

## 1. 문제 정의 — 왜 "고정 1회"가 아니라 적응인가

기존 단일 erase는 CAM 최강 부위를 **한 번** 지우고 끝낸다. 하지만 이미지마다 상황이 다르다:

- 객체가 **한 부위(눈 하나)**에 몰린 이미지: 한 번 지우면 남은 영역만으로 이미 분류 불가 → 더 지울 필요 없음.
- 객체가 **여러 부위(눈·귀·무늬)**에 분산된 이미지: 한 번 지워도 남은 부위로 여전히 잘 분류됨 → 한 번 더 지워야 다른 부위 생성이 유도됨.

따라서 **"남은 영역만으로 여전히 자신 있게 분류되는가"**를 매 round 측정해서, 자신감이 꺾이는 순간(knee) 멈춘다. 그 결과 **K가 이미지 배치마다 자동으로 달라진다.**

---

## 2. 핵심 측정량 — 남은 객체의 teacher confidence `p_k`

k번째 round까지 CAM 상위 영역을 **누적 마스킹**한 뒤, 남은 픽셀만 남긴 erased 이미지를 teacher에 통과시켜 **정답 클래스 확률**을 잰다:

```
p_k = mean_over_batch(  softmax(teacher(erased_image_k))[label]  )
```

- `p_k`가 **크다** = 상위 부위를 지웠는데도 남은 곳으로 여전히 잘 맞힘 → 아직 지울 여지 있음.
- `p_k`가 **급락/저하** = 남은 영역엔 판별 근거가 별로 없음 → 그만 지움.

코드: [`shapeq_adaptive_erase.py:127-128`](../shapeq_adaptive_erase.py#L127-L128)

```python
conf_k = F.softmax(out_er, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1).mean().item()
```

---

## 3. 2단계 구조 — 언제 시작할지(gate) vs 몇 번 할지(stop)

### 3-1. Timing gate — cascade를 아예 시작할지

매 iteration마다 아래 **세 조건을 모두** 만족해야 cascade에 진입한다
([`shapeq_adaptive_erase.py:201-203`](../shapeq_adaptive_erase.py#L201-L203)):

| 게이트 | 조건 | 이유 |
|---|---|---|
| **stage 게이트** | `stage_idx >= erase_min_stage` | coarse stage(저해상도)에선 객체가 아직 안 잡혀 있어 지우면 오히려 형태를 망침 |
| **주기 게이트** | `iteration % erase_every == 0` | 매 iter 지우면 forward 폭증 → N iter마다만 |
| **confidence 게이트** | `clean_conf >= erase_start_conf` | 객체가 아직 형성 전(자신감 낮음)이면 지울 게 없음 → 조기 erase 방지 |

여기서 `clean_conf`는 **지우기 전** 원본 이미지의 정답 confidence다.

### 3-2. Stop 판정 — round를 언제 멈출지

cascade 루프는 `k = 0 … k_max-1`을 돌며, **매 round 끝에서 아래 중 하나라도 걸리면 즉시 정지**
([`shapeq_adaptive_erase.py:99-133`](../shapeq_adaptive_erase.py#L99-L133)):

| # | 정지 조건 | 수식 | 의미 |
|---|---|---|---|
| ① **knee (상대 급락)** | `p_k < conf_drop · p_{k-1}` | 직전 대비 확 떨어짐 | 남은 부위 판별력 급감 → 핵심 부위 다 지움 |
| ② **절대 하한** | `p_k < conf_abs` | 절대적으로 낮음 | 남은 영역이 이미 배경 수준 |
| ③ **하드캡** | `k == k_max` | round 상한 | forward 폭주 방지 안전장치 |
| ④ **영역 소진** | 남은 마스킹 가능 셀 없음 (`thr`가 非유한) | — | 더 지울 곳이 없음 |

①이 **적응성의 핵심**이다. ②③④는 안전장치(폭주·과다 erase 방지)다.

---

## 4. Round별 loss 가중 (decay)

각 round의 erased 이미지 CE는 `w_k = decay^k`로 가중되어 backward된다
([`shapeq_adaptive_erase.py:116-117`](../shapeq_adaptive_erase.py#L116-L117)):

```python
w_k = decay ** k
(args.lambda_adv_erase * w_k * ce_k).backward()
```

- `decay = 1.0` (기본): 모든 round 동등.
- `decay < 1.0` : 뒤쪽 round(더 많이 지운 상태)의 영향력을 줄임 → 후반 round가 과하게 이미지를 밀어붙이는 것 억제.

> 주의: 이건 **정지 판정과 무관**하다. 정지는 오직 `p_k` (§3-2)로 결정되고, decay는 "몇 번 지울지"엔 영향을 주지 않고 "각 지움의 학습 세기"만 조절한다.

---

## 5. 워크드 예시 (`conf_drop=0.6`, `conf_abs=0.1`, `k_max=3`)

`clean_conf = 0.9`로 gate 통과했다고 가정. round마다 남은 confidence `p_k`:

> **round 1에는 `prev_conf`가 아직 없어 knee①은 검사하지 않는다.** 따라서 첫 round에서 멈추려면
> ②(`p_1 < conf_abs`)만 가능하다. knee①은 round 2부터 유효하다.

| 이미지 유형 | p_1 | p_2 | p_3 | 판정 흐름 | 최종 K |
|---|---|---|---|---|---|
| **단일 부위** (눈 하나) | 0.05 | – | – | p_1=0.05 < conf_abs(0.1) → ② 정지 (round1엔 ② 만 가능) | 1 |
| **집중형** | 0.50 | 0.08 | – | round1: 0.50 통과 → round2: p_2=0.08 < conf_abs(0.1) → ② 정지 | 2 |
| **급락형** | 0.60 | 0.25 | – | round2: p_2=0.25 < conf_drop·p_1(0.6·0.60=0.36) → ① knee 정지 | 2 |
| **분산형** (눈·귀·무늬) | 0.70 | 0.55 | 0.42 | knee 없음(0.55≥0.42, 0.42≥0.33), conf_abs 위 → ③ k_max 도달 | 3 |

> 해석: **분산형일수록 K가 커지고**(여러 부위를 지워 다양한 부위 생성 유도), **집중형일수록 K가 작다**(핵심 부위 하나면 충분). 이게 "적응적으로 횟수가 정해진다"의 실체다.

---

## 6. 하이퍼파라미터 요약

| 인자 | 역할 | 방향 | 기본 |
|---|---|---|---|
| `erase_k_max` | round 상한(하드캡) | ↑ = 더 많이 지울 여지 | 3 |
| `erase_conf_drop` | knee 민감도 (①) | ↓ = 웬만해선 안 멈춤(더 지움) / ↑ = 조금만 떨어져도 멈춤 | 0.6 |
| `erase_conf_abs` | 절대 하한 (②) | ↑ = 일찍 멈춤 | 0.1 |
| `erase_round_decay` | round별 loss 세기 (§4) | <1 = 후반 round 약화 | 1.0 |
| `erase_start_conf` | 시작 gate (confidence) | ↑ = 충분히 형성된 뒤에만 | 0.0 |
| `erase_min_stage` | 시작 gate (stage) | ↑ = coarse 배제 강화 | 0 |
| `erase_every` | 시작 gate (주기) | ↑ = 비용↓, 덜 자주 | 1 |

**튜닝 순서 제안**: `erase_min_stage`/`erase_start_conf`로 *언제*를 먼저 잠그고(형성 전 erase 차단) → `conf_drop`/`conf_abs`로 *몇 번*의 민감도를 맞추고 → `k_max`로 상한을 건다.

---

## 7. 엣지 케이스

- **첫 round에서 이미 `p_1 < conf_abs`** → ②로 K=1에서 정지 (지나친 과다 erase 방지).
- **`p_k`가 계속 높게 유지** → ③ `k_max`가 상한을 강제 (무한 forward 방지).
- **누적 마스크가 이미지를 거의 덮음** → ④ 남은 셀 부족으로 `thr`가 `-inf` → 정지.
- 정지 판정은 **batch 평균 `p_k`** 기반이라, 배치 전체가 한꺼번에 같은 K로 멈춘다(이미지별 개별 K가 아님). 이미지별 독립 K가 필요하면 per-sample 마스킹으로 확장해야 한다 — 현재는 batch 단위.
