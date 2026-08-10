# Adversarial Erasing, 4×4 행렬로 끝까지 따라가기

> 목적: "gradient 전체 계산 흐름"과 "그 안에서 erasing이 정확히 어떤 숫자를 바꾸는지"를
> 작은 행렬 예시로 한 번에 보기.
>
> 아래 gradient 숫자들은 실제 네트워크에서 뽑은 값이 아니라 **방향을 보여주려고
> 손으로 고른 예시**다. 부호와 "어디가 0이고 어디가 0이 아닌가"가 핵심이다.

---

## 0. 가장 먼저: 우리가 바꾸는 건 이미지가 아니라 `latent` 하나다

`optimizer.step()`이 매 iteration 바꾸는 텐서는 **`latent` 단 하나**다.
"이미지"는 그 latent에서 **매번 새로 계산되는 파생물**이고, 어디에도 저장되지 않는다.

```
latent  ──(_latent_to_image)──>  image  ──(teacher)──>  loss
  ↑                                                        │
  └──────────────  latent.grad  ←── backward ─────────────┘
```

이 문서에선 설명을 위해 `image = latent` (identity)라고 가정한다.
(실제 코드는 `tanh` 등을 거치지만, gradient 누적 구조는 똑같다.)

---

## 1. 등장 행렬들 (4×4)

### 현재 이미지 (= latent), 클래스 = "고양이"

좌상단 2×2가 잘 발달한 **"눈"**(강한 부분), 나머지는 아직 흐릿한 몸통/다리.

```
image (t)
0.9  0.9  0.3  0.2
0.8  0.9  0.3  0.2
0.3  0.3  0.4  0.3
0.2  0.2  0.3  0.2
```

### CAM heatmap (teacher가 "이 셀이 고양이 판단에 얼마나 기여하나")

```
CAM
9  8  2  1
7  6  2  1
2  2  3  2
1  1  2  1
```

눈(좌상단)이 압도적으로 강하다. → teacher는 사실상 **눈만 보고** 고양이라고 답한다.

---

## 2. erasing 마스크 만들기  (`cam_guided_erasing`)

- `erase_ratio = 0.3`, 셀 16개 → `k = int(16 * 0.3) = 4` → **상위 4개 셀을 가린다.**
- CAM 상위 4개 = {9, 8, 7, 6} = 좌상단 2×2 = **눈**.

```
mask (1=유지, 0=가림)
0  0  1  1
0  0  1  1
1  1  1  1
1  1  1  1
```

가린 자리는 0이 아니라 **channel 평균(여기선 0.4)** 으로 채운다.
(0으로 채우면 conv 경계에서 gradient 폭발 → NaN)

```
erased = image*mask + 0.4*(1-mask)      ← 이건 "버려질 임시 복사본"
0.4  0.4  0.3  0.2
0.4  0.4  0.3  0.2
0.3  0.3  0.4  0.3
0.2  0.2  0.3  0.2
```

**중요:** 이 `erased` 행렬은 잠깐 만들어서 gradient 하나 뽑고 **버린다.**
`latent` / `image`에는 절대 안 들어간다. 눈은 여전히 0.9로 멀쩡히 살아있다.

---

## 3. 한 iteration = backward 3번을 latent.grad 한 곳에 누적

```
optimizer.zero_grad()          # latent.grad = 0 으로 시작

[Pass 1] image  = latent_to_image(latent)
         loss_main = teacher(image)            # 눈 포함 → 잘 맞춤 → loss 작음
         loss_main.backward()                  # grad1 을 latent.grad 에 더함

[Pass 2] (shape-shuffle loss, 여기선 생략)      # grad2 더함

[Pass 3] image2 = latent_to_image(latent)      # 같은 latent로 또 만든 임시본
         erased = image2*mask + mean*(1-mask)  # 눈만 가린 복사본
         loss_adv = teacher(erased)            # 눈이 없음 → 잘 못 맞춤 → loss 큼
         loss_adv.backward()                   # grad3 을 latent.grad 에 더함

optimizer.step()               # latent.grad(=grad1+grad2+grad3) 로 latent 한 번 갱신
```

### Pass 1의 gradient (main loss)

teacher가 눈으로 이미 잘 맞추니, gradient는 **눈을 더 강화**하는 쪽에 몰린다.
(음수 = "이 셀을 키우면 loss가 준다" → optimizer가 그 셀을 키움)

```
grad1
-0.5 -0.5  -0.1  0.0
-0.4 -0.5  -0.1  0.0
-0.1 -0.1  -0.1  0.0
 0.0  0.0   0.0  0.0
```

→ 몸통/다리(우측·하단) gradient는 **거의 0**. 눈이 이미 일을 다 해서
   몸통을 키울 이유가 없다. **이게 "한 부분만 본다"는 문제의 근원이다.**

### Pass 3의 gradient (adversarial erasing loss)  ← erasing의 정체

teacher가 **눈 없는** erased 이미지를 보고 헤맨다 → `loss_adv` 큼.
이 loss를 줄이려면 "눈 말고 다른 데라도 고양이답게 만들어라"는 압력이 생긴다.

- 가려진 눈 셀(좌상단 2×2)은 detach된 상수로 덮였으니 → **gradient 정확히 0**
- 안 가려진 몸통/다리 셀로만 → **음수 gradient(키워라)** 가 흐른다

```
grad3
 0.0  0.0  -0.3 -0.2
 0.0  0.0  -0.3 -0.2
-0.3 -0.3  -0.2 -0.2
-0.2 -0.2  -0.2 -0.2
```

→ Pass 1이 0으로 방치했던 몸통/다리에 **드디어 0이 아닌 gradient가 생겼다.**
   이게 erasing이 하는 **단 하나의 일**이다.

### 누적: total grad = grad1 + grad3

```
total_grad
-0.5 -0.5  -0.4 -0.2
-0.4 -0.5  -0.4 -0.2
-0.4 -0.4  -0.3 -0.2
-0.2 -0.2  -0.2 -0.2
```

눈 셀: grad1만 기여(눈 유지). 몸통 셀: grad3가 기여(몸통 성장).

---

## 4. latent 갱신:  `latent ← latent − lr · total_grad`   (lr = 0.1)

```
image (t+1)
0.95  0.95  0.34  0.22
0.84  0.95  0.34  0.22
0.34  0.34  0.43  0.32
0.22  0.22  0.32  0.22
```

- 눈: 0.9 → 0.95  (그대로 유지·강화 — **지워지지 않았다**)
- 몸통/다리: 0.3 → 0.34, 0.2 → 0.22  (**자라기 시작**)

---

## 5. 핵심 비교: erasing 없을 때 vs 있을 때

같은 iteration을 erasing 없이(grad1만으로) 갱신하면:

```
image (t+1), erasing 없음
0.95  0.95  0.31  0.20      <- 몸통 거의 안 자람 (0.30→0.31)
0.84  0.95  0.31  0.20
0.31  0.31  0.41  0.30      <- 다리 정체 (0.20→0.20)
0.20  0.20  0.30  0.20
```

| 영역 | erasing 없음 | erasing 있음 |
|------|-------------|-------------|
| 눈 (좌상단) | 0.95 (강화) | 0.95 (강화) — **동일** |
| 몸통 (우측) | 0.31 (거의 정체) | 0.34 (성장) |
| 다리 (하단) | 0.20 (정체) | 0.22 (성장) |

한 step 차이는 0.0x로 작지만, 이게 **수천 iteration 누적**되면:
- erasing 없음 → 눈만 점점 진해지고 몸통/다리는 흐릿한 채로 남음 (texture shortcut)
- erasing 있음 → 눈은 유지되면서 몸통/다리도 같이 발달 → **객체 전체 형태**

---

## 6. 네 질문에 정확히 답하면

**Q. erasing이 평균값으로 대체하면, 다음 iteration에서 그 부분을 다시 합성하나?**

아니. **진짜 이미지(latent)에선 눈을 지운 적이 없다.**
평균값으로 덮은 `erased`는 gradient 하나 뽑으려고 만든 임시 복사본이고 바로 버려진다.
다음 iteration의 `image(t+1)`을 보면 눈은 0.95로 그대로 있다 → "다시 합성"할 대상이 없다.

**Q. 그럼 erasing은 결국 뭘 하는 거냐?**

매 step, "눈을 가렸다고 **가정**했을 때의 gradient(grad3)"를 추가로 계산해서
`latent.grad`에 더하는 것. 그 gradient는 **눈이 아니라 몸통/다리 셀에만** 흐른다.
결과적으로 "눈은 그대로 두고 + 나머지 부위도 키워라"가 된다.

**Q. "강한 부분 gradient만 막기"는 왜 약하다고 했나?**

그건 grad1에서 눈 셀을 0으로 만드는 것뿐이다. 그런데 grad1의 몸통 셀은 **원래도 0**이었다
(눈이 이미 분류를 끝내서). 눈을 얼려도 몸통엔 여전히 흐를 gradient가 없다 → 아무 변화 없음.
erasing은 grad3라는 **새로운 0이 아닌 gradient를 몸통에 만들어낸다** — 이게 결정적 차이.

---

## 7. 코드 위치 매핑

| 단계 | 함수 / 라인 |
|------|------------|
| CAM heatmap 계산 | `_get_cam_heatmap` ([L451-463](../generate_synthetic_images_coarse2fine.py#L451-L463)) |
| 마스크 + 평균 채우기 | `cam_guided_erasing` ([L465-507](../generate_synthetic_images_coarse2fine.py#L465-L507)) |
| Pass 1 (main loss) | [L608-617](../generate_synthetic_images_coarse2fine.py#L608-L617) |
| Pass 3 (erasing) | [L635-656](../generate_synthetic_images_coarse2fine.py#L635-L656) |
| grad clip + step | [L662-673](../generate_synthetic_images_coarse2fine.py#L662-L673) |
