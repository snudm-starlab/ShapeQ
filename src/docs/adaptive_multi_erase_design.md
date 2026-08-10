# Adaptive Multi-Erase 설계 노트

> 배경: 현재 adversarial erasing은 매 step **1회 고정**으로 수행한다.
> 교수님 의견 — "왜 1회만? metric으로 1회/여러 회를 선택하게 하자."
> 이 문서는 (1) 여러 번 erase의 의미, (2) "많이 = 좋다"가 깨지는 지점,
> (3) 몇 번 할지 정하는 정지 조건, (4) 언제부터 할지(시점) 를 정리한다.

핵심 결론 먼저:
> **목표는 erase 횟수의 "최대화"가 아니라 "배경을 먹기 직전까지"의 적정점을 찾는 것.**
> 시작 시점과 정지 횟수를 **하나의 confidence 프레임**으로 통합 제어하며,
> "완전 coarse에선 안 지운다"는 이 프레임에서 자동으로 유도된다.

---

## 0. 용어: "여러 번 erase"의 세 가지 의미

| | 의미 | 비고 |
|---|---|---|
| **(A) cascade(누적) erase** | 1등 지우고 → 새 CAM → 2등 지우고 → ... 매 라운드 CE 추가 | **교수님이 말한 "여러 번". WSSS의 고전 AE/ACoL** |
| (B) 더 넓게 | `erase_ratio`를 키움 | 라운드가 아니라 면적 knob |
| (C) 독립 다중 | 서로 다른 영역 여러 개 지워 CE 합산 | 부차적 |

아래는 전부 **(A) cascade** 기준.

---

## 1. "많이 할수록 좋다"가 깨지는 지점

erase의 효과 = "놓친(gradient 0이던) 부위로 gradient를 가져가기"는 맞다.
그러나 **놓친 부위는 유한**하다. 객체의 discriminative 부위를 다 지우면,
"다음으로 강한 영역"은 **배경**이다. 거기서도 y로 분류되라고 CE를 걸면:

1. **배경에 class 증거를 심음 → hallucination / off-object 아티팩트.**
   ("배경으로 번짐" failure mode가 여기서 터진다.) → 과잉 erase는 해롭다.
   **단조 증가가 아니라 optimum이 존재.**
2. **고주파 shortcut 재유입 (coarse-to-fine과 충돌).**
   top-k를 다 지우면 teacher confidence가 바닥나고, 그 낮은 신호를 맞추려고
   최적화가 **고주파 adversarial texture를 다시 긁어온다.** coarse-to-fine으로
   막으려던 문제를 되살릴 수 있다.
3. **compact/entropy loss와 평형 붕괴.**
   erase는 퍼뜨리고 compact/entropy는 모은다. 라운드↑ → "퍼짐" 쪽으로 기울어
   두 봉우리/확산 failure 위험↑. 공짜가 아니라 평형점을 옮기는 행위.
4. **비용.** 라운드마다 teacher forward+backward 1회. K배 비용, diminishing return.

→ 교수님 방향(고정1 → 적응)은 옳고, "무조건 많이"는 틀리다.
   바로 그래서 **metric으로 이미지마다 횟수를 정하는 것**이 정답.

문헌 근거: WSSS의 **AE(Wei 2017), ACoL(2018), SeeNet** 에서 공통적으로
"over-erasing이 배경으로 확산되어 성능을 해친다"고 보고 →
**"adaptive여야지 maximal이면 안 된다"가 field consensus.**

---

## 2. 정지 조건 (몇 번 erase할지)

### 통찰
> 남은(안 지운) 이미지가 아직 그 클래스로 **확신되면 더 지워도 된다**(=중복 증거 존재).
> 확신이 **무너지면 멈춘다**(=핵심 증거를 먹기 시작).

### 조건 ①: Confidence-drop knee (권장)
라운드 k 후 erased 이미지 forward → `p_k = softmax(T(erase_k(x)))_y`
- `p_k` 아직 높음 → 지운 영역이 필수 아니었음 → **한 번 더**
- `p_k` 급락 → 핵심 증거 삭제 → **정지**

"급락"의 구체화 (둘 다 사용 권장):
- **상대적:** `p_k / p_{k-1} < ρ_drop` (한 라운드에 X% 이상 하락 시 정지) — knee의 정의
- **절대적:** `p_k < τ_abs` (남은 confidence 바닥이면 정지) — 안전장치

### 조건 ②: 하드캡 `K_max` (forward 폭주 방지)
- 정지 = **(급락) OR (`p_k < τ_abs`) OR (`k == K_max`)**
- `K_max`가 forward 수 상한을 보장.

### 조건 ③: 빈도 `N` (또 다른 비용 축)
- CAM/confidence는 천천히 변하므로 **매 iteration이 아니라 N iteration마다** cascade.
- 총 forward 비용 ≈ `(K_max) × (1/N)` — 두 축으로 통제. K_max 단독보다 유연.

### 대안 정지 metric
- **CAM mass coverage:** 누적 지운 CAM 질량이 전체의 X% 될 때까지. CAM이 뾰족하면
  적은 라운드, 퍼져 있으면 많은 라운드 → 자동 적응.
- **CAM entropy:** 이미 퍼져 있으면(high H) 적게, 집중돼 있으면 많이.

---

## 3. 시점 (언제부터 erase할지)

### 왜 완전 coarse에선 안 지우나 — 서로 다른 두 이유

**이유 ①: CAM 공간 해상도가 낮아 "부위"를 특정 불가.**
coarse(예: 28×28 latent)에선 마지막 conv feature map이 아주 작아(1×1~2×2)
"가장 discriminative한 영역"을 공간적으로 못 찍는다. 지울 대상이 blob 전체.
→ **confidence와 무관하게 coarse stage 자체를 배제**하는 근거.

**이유 ②: 객체 미형성 → CAM peak이 노이즈.**
형태가 없으면 CAM 최강점이 매 iteration 튀고, 지우면 gradient가 무의미하며
막 잡히려는 **전역 layout을 흔들어 파괴적.**

### 핵심 프레이밍
> **erase는 refinement 연산이다.** 없는 구조를 만드는 게 아니라, 이미 선 구조를
> 완성/확장한다. coarse의 임무 = "layout 세우기", erase의 임무 = "완성하기".
> **erase는 본질적으로 fine-stage 작업.**

### multi-stage의 함정: "stage 번호로 자르기"는 부족
stage 전환마다 **optimizer reset + transition noise + upsample** → 직후 이미지가
다시 흐려지고 confidence 급락. 즉 **전환 직후는 매번 "일시적 coarse 상태".**
- `stage_idx >= k` 같은 하드 게이트 → 전환 직후 불안정 구간에서 또 조기 erase.
- **confidence 게이트는 자동 처리** → 전환 후 회복될 때까지 멈췄다 재개.

### 시작 게이트 (metric)
```
erase 시작 조건 =
    (feature map 해상도 ≥ 최소값)        # 이유① : 완전 coarse 배제
  AND (clean confidence p_clean > τ_start) # 이유② : 형성 + 전환 후 재안정 자동
  AND (전환 후 warmup iter 경과)           # 간단한 안전 여유
```

---

## 4. 아름다운 통합 (하나의 confidence 프레임)

시작 게이트도, 정지 조건도 **둘 다 confidence 임계값**. 대상 이미지만 다름:

| 제어 | 대상 이미지 | 조건 |
|------|------------|------|
| **시작** (언제부터) | clean 이미지 | `p_clean > τ_start` |
| **정지** (몇 번) | 점점 지워진 이미지 | `p_k` knee에서 급락 |

> "객체 증거가 충분히 섰을 때 **시작**하고, 증거를 다 먹기 **직전에 정지**한다."

그리고 "완전 coarse엔 안 지운다"가 이 프레임에서 **자동 유도**된다
(coarse = 낮은 해상도 + 낮고 불안정한 confidence). 하드코딩이 아니라 원리에서 나옴.

### 이진 on/off 대신 ramp (loss spike 방지)
딱 켜고 끄면 그 순간 loss가 튄다. 부드럽게:
- `λ_adv` 또는 `K_max`를 **confidence(진행도)에 비례해 서서히 증가.**
- 객체가 확신될수록 더 공격적 cascade 허용 → 시점·강도·횟수가 하나의 신호로 연결.

---

## 5. 놓치기 쉬운 tradeoff (반박 대비)

1. **너무 늦게 시작하면 퍼뜨릴 시간 부족.**
   확산 효과는 여러 iteration 누적. 마지막 500 iter만 켜지면 효과 X.
   → "최소 erase 예산(iter 수)" 보장 또는 `τ_start`를 과하게 높이지 않기.
2. **fine stage의 높은 confidence가 고주파 shortcut 때문일 수 있음.**
   그럼 shortcut 기반 CAM을 지우게 되는데 — 오히려 "shortcut을 지워 진짜 구조를
   강제"하는 **순기능**일 수 있다. 실험으로 확인할 가치. (coarse는 고주파 억제라 무관.)

---

## 6. coarse-to-fine × erase: coarse에서 지우는 게 맞나 (심화)

section 3은 "형성/해상도" 관점의 배제였다. 여기서는 **coarse-to-fine 고유의**
관점 — 주파수 제어, 스케일, 시퀀싱 — 에서 이 질문을 다시 판다.

### 6.1 근본 긴장: 두 아이디어의 목적이 반대 방향일 수 있다
- **coarse-to-fine의 목적** = 생성 시점에 고주파를 **억제** (저해상도 latent로 물리적 band-limit)
- **erase의 부작용** = "나머지로 분류하라"가 고주파 texture를 **유입**시킬 수 있음 (section 1·2)

→ 같은 파이프라인에 "고주파를 막는 장치"와 "고주파를 부를 수 있는 장치"가 공존.
   특히 이 둘을 **같은 stage에서** 동시에 돌리면 서로 싸울 소지가 있다.

### 6.2 역설: coarse에서는 오히려 고주파 유입이 "불가능"하다
coarse stage는 저해상도라 고주파를 애초에 표현하지 못한다. 그래서 coarse에서
erased-CE를 걸면 최적화는 고주파로 도망갈 수 없고 **저주파 구조를 움직여서**
만족해야 한다.

→ 이 관점에선 **"coarse erase가 오히려 안전하다"** 는 반론이 성립.
   고주파 shortcut이 원천 봉쇄된 상태의 erase = 순수하게 "저주파 구조를 퍼뜨려라".
→ 즉 section 1·2의 "고주파 재유입" 위험은 사실 **fine stage에서 더 크고 coarse에선 작다.**
   (직관과 반대되는 반전 — 논문에서 짚을 만한 포인트)

### 6.3 그럼에도 coarse erase의 진짜 문제는 "퍼뜨릴 대상이 없다"
고주파 위험과 **별개로**, section 3의 이유 ①②(CAM 해상도 부족 + 객체 미형성)는
여전히 유효하다. erase는 "이미 있는 구조를 퍼뜨리는" 연산인데 coarse 초기엔
퍼뜨릴 구조 자체가 없다.

→ 즉 coarse erase의 문제는 "고주파"가 아니라 **"대상 부재(nothing to spread)"** 다.
   (6.2와 합치면: coarse erase는 위험해서가 아니라 **무의미해서** 하면 안 된다.)

### 6.4 스케일-매칭 관점: erase의 역할이 stage마다 다를 수 있다
- **coarse erase(만약 한다면):** 전역 layout을 퍼뜨림 —
  "객체를 한 구석에 몰지 말고 화면에 분포시켜라" (coarse-scale completeness)
- **fine erase:** local part / shape detail을 완성 (fine-scale completeness)

현재 erase는 scale-aware가 아니다. **같은 `erase_ratio`가 stage마다 전혀 다른 의미**다:
- coarse(CAM 1~2칸): ratio 0.3 → 객체의 절반을 지움
- fine(CAM 7×7≈49칸): ratio 0.3 → 국소 ~15칸을 지움

→ coarse에서 erase를 한다면 ratio·granularity를 **stage 해상도에 맞춰 재설계**해야 하며,
   지금의 고정 ratio를 그대로 쓰면 coarse에선 파괴적이다.

### 6.5 시퀀싱 관점 (coarse-to-fine 철학과 직결)
coarse-to-fine의 철학 = **"전역 구조 먼저, 디테일 나중."**
erase의 확산은 구조가 선 뒤라야 의미가 있다.

→ 자연스러운 순서: **coarse가 skeleton을 세우고 → fine에서 erase가 살을 붙이며 퍼뜨린다.**
→ coarse에서 erase = 뼈대가 서기도 전에 살을 퍼뜨리려는 것 = **순서 위반.**

### 6.6 잠정 결론 + 열린 질문
- **잠정:** coarse는 구조 형성에 집중(erase off), **fine에서 erase** 하는 것이
  두 아이디어의 목적에 부합한다 (6.3·6.5 근거).
- **열린 질문:** "coarse에선 고주파가 막혀 있으니 *저주파 확산용* erase는 안전/유용할
  수 있다"(6.2)는 반론은 선험적으로 기각 못 한다. **실험으로 검증할 가치가 있다.**

### 6.7 검증용 ablation (제안)
erase 적용 stage를 바꿔가며 비교:

| 설정 | 설명 |
|------|------|
| none | erase 없음 (baseline) |
| **fine-only** | 현 권장안 (마지막 stage에서만) |
| coarse+fine | 전 stage |
| coarse-only | coarse에서만 (6.2 반론 검증용) |

측정 지표:
- **CAM 확산도**(entropy) — 퍼졌는가
- **주파수 스펙트럼**(`analyze_frequency.py`) — 고주파 유입 여부 (6.1·6.2 검증)
- 최종 이미지 품질 / local shape 명확도
- **student 정확도** (ZSQ 최종 목표)

가설:
- fine-only가 최선,
- coarse-only는 무의미/불안정(6.3),
- coarse+fine은 coarse 단계 erase가 방해되는지(순서 위반, 6.5) 확인.
- 반전 가능성: coarse-only의 스펙트럼이 의외로 깨끗하면(6.2) "coarse erase는 위험이
  아니라 무의미"라는 6.3 주장을 스펙트럼으로 뒷받침.

---

## 7. 정리 & 다음 단계

설계 요약:
- **coarse stage: erase off** (잠정) — CAM 해상도 부족(이유①) + 퍼뜨릴 대상 없음(6.3).
  위험해서가 아니라 **무의미해서**. "저주파 확산용 coarse erase"는 열린 질문(6.2) → ablation(6.7)
- **fine stage: confidence 게이트로 시작** (전환 후 불안정 자동 처리 — 이유②)
- **정지: confidence knee + `K_max` + 빈도 `N`** 으로 횟수/비용 제어
- **강도/횟수: confidence에 비례해 ramp** (spike 방지)
- 시작·정지가 **같은 confidence 프레임**으로 통합

정해야 할 하이퍼파라미터:
`τ_start`, `τ_abs`, `ρ_drop`, `K_max`, `N`(빈도),
최소 feature-map 해상도, warmup iter, ramp 함수 형태, 최소 erase 예산.

다음 후보:
- [ ] 위 하이퍼파라미터를 구체 값/스케줄로 정한 알고리즘 스펙 작성
- [ ] confidence-gated cascade erase 프로토타입 구현 (stage_update 확장)
- [ ] **erase 적용 stage ablation (6.7): none / fine-only / coarse+fine / coarse-only**
      — CAM 확산도 + 주파수 스펙트럼 + student 정확도로 "coarse erase가 맞나" 판정
- [ ] "erase가 고주파 shortcut을 지우면 순기능인가" 실험 설계
