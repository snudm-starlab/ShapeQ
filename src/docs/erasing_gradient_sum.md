# "gradient 두 개를 더한다"는 게 무슨 의미인가

> 결론 먼저: gradient를 더하는 것은 **특별한 트릭이 아니라**,
> "두 loss의 **합**을 목적함수로 두고 최적화한다"와 **정확히 같은 말**이다.
> 왜냐하면 gradient는 선형 연산이기 때문:  ∇(A + B) = ∇A + ∇B.

---

## 1. 최적화 대상과 기호

- 최적화 변수: **latent `z`** (이미지가 아니라 z를 업데이트한다)
- 이미지: `x = g(z)`  (`_latent_to_image`; tanh 등)
- teacher: `T(·)`,  정답 라벨: `y`

## 2. 두 개의 loss

### (a) main loss  — 원본(clean) 이미지에 대해
```
L_main(z) = λ_onehot·CE(T(x), y) + λ_bn·BN + λ_tv·TV + λ_cam·CAM + ...
            x = g(z)                       ← 눈을 가리지 않은 정상 이미지
```

### (b) adversarial erasing loss — 가린(erased) 이미지에 대해
```
L_adv(z) = CE( T( erase(x, M) ), y )
           M = mask(CAM(x))               ← CAM 상위 영역 = 1, 그 외 0 (detach = 상수)
           erase(x, M) = x·(1−M) + mean·M ← 강한 영역을 평균으로 덮음
```
`M`은 `.detach()`되어 **상수**로 취급된다. 그래서 `L_adv`의 gradient는
가려지지 않은(=약한) 픽셀로만 흐른다.

## 3. 진짜 목적함수는 "하나"다: 두 loss의 합

with-erase일 때 우리가 최소화하려는 **단일 스칼라 목적함수**는:

```
L_total(z) = L_main(z) + λ_adv · L_adv(z)
```

이게 전부다. "gradient를 더한다"는 건 이 `L_total`을 z로 미분한 것에 불과하다:

```
∇_z L_total = ∇_z L_main  +  λ_adv · ∇_z L_adv
              └─ grad ① ─┘      └──── grad ③ ────┘
```

∇(A+B) = ∇A + ∇B 이므로, **"두 gradient를 더한 것" = "두 loss의 합의 gradient"**.
즉 gradient 덧셈은 곧 "두 목적을 동시에 만족시키는 방향으로 z를 옮겨라"는 뜻이다.

## 4. 그런데 코드는 왜 `.backward()`를 두 번 부르나?

수학적으로는 `(L_main + λ_adv·L_adv).backward()` 한 번이면 된다.
코드가 두 번 나눠 부르는 건 **구현상의 이유**일 뿐, 결과는 동일하다.

```python
# shapeq_coarse2fine_advanced4.py, stage_update()
main_loss.backward()                          # (635) z.grad ← ∇L_main         ... ①
...
(args.lambda_adv_erase * adv_erase_loss).backward()   # (682) z.grad += λ·∇L_adv ... ③
...
optimizer.step()                              # (699) z.grad(=①+③)로 z 갱신
```

- PyTorch는 `.backward()`를 부를 때마다 gradient를 `z.grad`에 **누적(+=)** 한다.
  → 두 번 부르면 자동으로 `z.grad = ∇L_main + λ·∇L_adv`가 된다.
- 왜 하나의 graph에 안 합치나?  한 graph에 teacher forward를 2번 넣으면
  mask 경계(0/1 급변)에서 gradient가 깊은 망을 타고 폭발 → NaN이 났었기 때문.
  그래서 graph를 분리해 **backward만 두 번** 부르고 grad를 합친다.
  (`total_loss`(684)는 로깅용 스칼라일 뿐, 최적화에 쓰이지 않는다.)

## 5. 최적화 과정: 더할 때 vs 안 더할 때

경사하강(개념적으로; 실제는 Adam) 업데이트:

```
[no-erase]   z ← z − η · ∇L_main
[with-erase] z ← z − η · ( ∇L_main + λ_adv · ∇L_adv )
```

차이는 딱 하나 — with-erase는 `∇L_adv`라는 **추가 당김(pull)** 이 붙는다.
"두 힘(벡터)을 더해 합력 방향으로 한 걸음 간다"고 보면 된다.

- 두 gradient가 **같은 방향**인 픽셀 → 서로 강화
- **반대 방향**인 픽셀 → 부분 상쇄
- `∇L_main`이 **거의 0**인 픽셀(=main loss가 이미 만족된 영역) → `∇L_adv`가 지배

마지막 항목이 핵심이다. 다음 예제로 보자.

---

## 6. 2변수 장난감 예제 (눈 vs 몸통)

latent을 딱 두 값 `z = (z₁, z₂)`로 축소하자.
- `z₁` = "눈" 영역 (discriminative)
- `z₂` = "몸통" 영역 (아직 안 그려짐)

loss를 이렇게 두자 (본질만 남긴 형태):

```
L_main(z) = (z₁ − 1)²      # main은 z₁(눈)만 본다. z₂엔 관심 없음.
L_adv(z)  = (z₂ − 1)²      # 눈을 가리면 z₂(몸통)로 맞춰야 한다.
```

gradient:
```
∇L_main = ( 2(z₁−1),   0     )   ← z₂ 성분이 0 !  (몸통엔 신호 없음)
∇L_adv  = ( 0,         2(z₂−1) ) ← z₂ 성분이 살아있음
```

초기값 `z = (0, 0)`, 학습률 `η = 0.1`, `λ_adv = 1`.

### (A) no-erase:  z ← z − η·∇L_main

| iter | z₁ | z₂ |
|-----:|----|----|
| 0 | 0.00 | **0.00** |
| 1 | 0.20 | **0.00** |
| 2 | 0.36 | **0.00** |
| 3 | 0.49 | **0.00** |
| … | →1.0 | **0.00 (영원히)** |

`z₂`(몸통)의 gradient가 0이라 **한 번도 안 움직인다.** 눈만 완성되고 몸통은 방치.
→ 이게 "한 부분만 본다"는 문제.

### (B) with-erase:  z ← z − η·(∇L_main + ∇L_adv)

| iter | z₁ | z₂ |
|-----:|----|----|
| 0 | 0.00 | 0.00 |
| 1 | 0.20 | **0.20** |
| 2 | 0.36 | **0.36** |
| 3 | 0.49 | **0.49** |
| … | →1.0 | **→1.0** |

`∇L_adv`가 `z₂`에 `2(z₂−1)`이라는 **없던 gradient**를 만들어줘서, 몸통도 같이 자란다.
`z₁`(눈)의 궤적은 (A)와 동일하다 — `∇L_adv`의 z₁ 성분은 0이라 눈을 건드리지 않으니까.

> **요점:** gradient 덧셈이 한 일은 "L_main이 0으로 방치한 z₂ 방향에
> L_adv의 gradient를 채워 넣은 것"뿐이다. 눈은 그대로, 몸통만 추가로 발달.

---

## 7. 힘(벡터) 비유로 한 줄 정리

- `∇L_main` = "눈을 진하게" 미는 힘
- `∇L_adv`  = "눈 말고 나머지도 그리게" 미는 힘
- **두 힘을 더한 합력 방향으로 z가 한 걸음 이동** = with-erase 최적화
- no-erase는 `∇L_main` 하나만으로 이동 → 나머지 방향엔 힘이 없어 정체

수식으로:  `minimize L_main + λ·L_adv`  ⟺  `update by ∇L_main + λ·∇L_adv`.
"gradient를 더한다"와 "loss를 더해서 같이 최소화한다"는 **완전히 동일한 문장**이다.

---

## 8. 코드 위치

| 개념 | 위치 |
|------|------|
| `L_main` 구성 | `stage_update` [L627-633](../shapeq_coarse2fine_advanced4.py#L627-L633) |
| `∇L_main` 누적 (grad ①) | [L635](../shapeq_coarse2fine_advanced4.py#L635) |
| `erase(x, M)` (mask는 detach) | `cam_guided_erasing` |
| `L_adv` 계산 | [L681](../shapeq_coarse2fine_advanced4.py#L681) |
| `λ·∇L_adv` 누적 (grad ③) | [L682](../shapeq_coarse2fine_advanced4.py#L682) |
| 합쳐진 grad로 z 갱신 | `optimizer.step()` [L699](../shapeq_coarse2fine_advanced4.py#L699) |
