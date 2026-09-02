# Soft CAM mask: 역할과 동작

이 문서는 ShapeQ adaptive generator의 `SoftCamMixin`이 만드는 **Soft CAM
mask**를 설명한다. 구현은 다음 파일에 나뉘어 있다.

- mask 생성과 temporal union: [`shapeq_adaptive/soft_cam.py`](../shapeq_adaptive/soft_cam.py)
- mask를 사용하는 contour loss: [`shapeq_adaptive/edge.py`](../shapeq_adaptive/edge.py)
- iteration 내 호출 순서: [`shapeq_adaptive/optimization.py`](../shapeq_adaptive/optimization.py)
- erase-round CAM 누적: [`shapeq_adaptive/erasing.py`](../shapeq_adaptive/erasing.py)

## 1. 한 문장 요약

Soft CAM은 독립적인 loss가 아니라, **현재 및 최근 CAM이 가리킨 영역 안에서
edge/contour loss를 집중적으로 계산하기 위한 detached spatial weight mask**다.

즉 다음을 직접 요구하지 않는다.

- CAM 면적을 넓혀라.
- CAM을 한 덩어리로 만들어라.
- target class confidence를 높여라.

Soft CAM이 하는 일은 다음과 같다.

> "teacher가 현재 객체 후보라고 본 영역과 최근 iteration에서 객체 후보였던
> 영역을 기억하고, 그 주변의 edge 구조를 우선적으로 정리하라."

## 2. CAM-area soft mask와의 차이

코드에는 이름이 비슷한 soft mask가 두 개 있다. 둘은 목적과 gradient 경로가
다르므로 구분해야 한다.

| 구분 | Soft CAM edge mask | CAM-area mask |
|---|---|---|
| 구현 | `soft_cam.py` | `cam_control.py` |
| 목적 | edge loss의 공간 가중치 | CAM 활성 면적을 target band로 제어 |
| 기본 threshold/temperature | `0.35 / 0.12` | `0.50 / 0.10` |
| dilation | 사용, 기본 kernel 15 | 사용하지 않음 |
| temporal EMA | 사용 | 사용하지 않음 |
| erase CAM union | 사용 가능 | 사용하지 않음 |
| CAM으로 gradient | 차단(`detach`) | 허용 |
| 독립 loss | 아님 | `lambda_cam_area`가 곱해지는 loss |

따라서 로그의 `soft_cam_area`와 `cam_area_ratio`는 같은 면적을 의미하지
않는다. 서로 다른 threshold, dilation, temporal state를 사용하는 별도
측정값이다.

## 3. 단일 CAM을 soft image mask로 변환

입력 CAM은 일반적으로 ResNet50 마지막 convolution의 낮은 해상도 heatmap이다.
각 샘플의 CAM을 다음 순서로 mask로 변환한다.

### 3.1 양의 class evidence만 보존

```text
C = ReLU(CAM)
```

target class에 음의 기여를 하는 값은 제거한다. 이어서 모든 계산에서 CAM을
`detach`한다. 따라서 이후 edge loss의 gradient가 CAM 값을 직접 바꾸거나
mask만 넓혀 loss를 우회할 수 없다.

### 3.2 샘플별 peak 정규화

```text
C_norm = C / (max(C) + eps)
```

각 샘플에서 가장 강한 위치가 1이 된다. 이 때문에 threshold는 절대 CAM
세기가 아니라 **각 샘플 peak에 대한 상대 세기**를 의미한다. CAM peak가
사실상 0이면 전체 mask를 0으로 만든다.

### 3.3 sigmoid soft threshold

```text
M_low = sigmoid((C_norm - threshold) / temperature)
```

- `threshold`가 낮을수록 더 넓은 영역이 foreground weight를 얻는다.
- `temperature`가 작을수록 hard threshold에 가까워진다.
- `temperature`가 클수록 경계가 완만해지고 낮은 CAM 위치에도 weight가 남는다.

기본값은 다음과 같다.

```text
threshold   = 0.35
temperature = 0.12
```

이 mask는 0/1 binary mask가 아니다. 각 위치가 `[0, 1]` 범위의 연속적인
공간 가중치를 가진다.

### 3.4 이미지 해상도로 확대하고 dilation

낮은 해상도의 `M_low`를 bilinear interpolation으로 현재 이미지 해상도까지
확대한다. 그 뒤 `soft_cam_dilation > 1`이면 stride 1 max pooling으로
주변부를 확장한다.

```text
M = MaxPool(BilinearUpsample(M_low))
```

짝수 dilation 값은 코드에서 다음 홀수로 올린다. 기본 kernel 15는 CAM이
가리킨 중심뿐 아니라 객체 경계가 있을 것으로 예상되는 주변부까지 edge
loss가 보도록 하기 위한 여유 영역이다.

## 4. 왜 main-path CAM을 그대로 사용하지 않는가

main teacher forward는 random jitter가 적용된 이미지에서 수행된다. 이때
얻은 CAM 좌표는 jitter가 적용되지 않은 원본 이미지 edge 좌표와 정확히
일치하지 않는다.

Soft CAM은 iteration마다 jitter 없는 clean image를 teacher에 한 번 더
통과시켜 좌표가 정렬된 CAM을 얻는다. 이 clean forward 동안 BN matcher는
비활성화하므로, 보조 forward의 feature statistics가 BN matching loss에
포함되지는 않는다.

## 5. clean CAM, erase CAM, 이전 iteration을 합치는 방법

Soft CAM은 한 시점의 clean CAM만 사용하지 않는다. 세 종류의 정보를
합친다.

### 5.1 iteration 시작: clean mask

현재 clean CAM mask를 이번 iteration의 union으로 초기화한다.

```text
U_current = M_clean
```

### 5.2 edge loss에 사용하는 mask

이전 iteration까지 저장된 EMA가 있다면 현재 clean mask와 element-wise
maximum을 취한다.

```text
M_edge = max(M_clean, EMA_previous)
```

따라서 현재 CAM에서 사라졌지만 직전 iteration까지 지속해서 활성화됐던
영역도 바로 버리지 않는다. `soft_cam_area` 로그는 이 `M_edge`의 pixel 평균이다.

### 5.3 adaptive erase round CAM 누적

같은 iteration 뒤쪽에서 adaptive erase가 실행되면, 각 유효 round의 CAM
mask를 현재 union에 element-wise maximum으로 추가한다.

```text
U_current = max(U_current, M_erase_round_1, M_erase_round_2, ...)
```

erase CAM은 이미 edge backward가 끝난 뒤 발견된다. 따라서 같은 iteration의
edge loss에 즉시 되먹이지 않고, iteration 마지막에 EMA에 저장되어 다음
iteration부터 사용된다.

### 5.4 iteration 마지막: EMA 갱신

```text
EMA_new = decay * EMA_previous + (1 - decay) * U_current
```

기본 `decay=0.8`이면 이전 상태 80%, 현재 union 20%를 반영한다. EMA는 새
batch를 시작할 때 초기화되므로 서로 다른 생성 샘플 사이에서 mask가 섞이지
않는다.

전체 흐름은 다음과 같다.

```text
clean image
   |
   v
clean CAM -> soft threshold -> dilation ----+
                                             +-> max with previous EMA -> edge mask
previous EMA -------------------------------+
                                                     |
                                                     v
                                              contour/edge loss

adaptive erase round CAMs -> current union -> EMA update -> next iteration
```

## 6. edge loss에서의 사용 방식

Soft CAM이 활성화되면 contour loss는 mask 내부를 더 중요하게 본다.

### 6.1 direction consistency

인접 edge의 방향이 서로 이어지지 않을 때 penalty를 준다. 두 edge 위치의
가중치는 Soft CAM mask를 이용해 조정된다.

### 6.2 isolation penalty

주변 8-neighbor에 비슷한 edge가 없는 고립된 점 형태의 edge를 억제한다.
이 항 역시 mask 내부 edge를 중심으로 계산한다.

### 6.3 multi-scale consistency

1x, 2x, 4x scale에서 edge map을 비교한다. 고해상도에서만 나타나고
downsampling하면 사라지는 texture성 edge를 줄이는 역할을 한다. Soft CAM이
있으면 mask 내부 차이에 가중한다.

### 6.4 background edge ratio

전체 edge magnitude 중 Soft CAM 바깥에 존재하는 비율을 측정한다.

```text
background_ratio = edge_outside_mask / total_edge
background_loss  = max(background_ratio - allowed_max, 0)
```

단, 기본 `EDGE_BG_WEIGHT=0`이면 이 값은 metric으로만 기록되고 gradient에는
영향을 주지 않는다.

중요하게도 mask가 `detach`되어 있으므로 edge loss의 gradient는 RGB image의
edge로 흐르지만 Soft CAM을 만든 CAM으로는 흐르지 않는다.

## 7. 활성화 조건과 현재 preset 6 상태

Soft CAM flag만 켠다고 항상 동작하는 것은 아니다. 현재 optimization에서는
`lambda_edge > 0`일 때만 `_start_soft_cam_union`을 호출한다.

실질적인 조건은 다음과 같다.

```text
lambda_edge > 0
AND use_soft_cam_edge = true
AND edge_loss_mode = contour  # mask를 loss에 실제 반영하려면 필요
```

`edge_loss_mode=entropy`에서는 mask를 만들어 전달해도 legacy edge entropy
구현이 spatial mask를 사용하지 않는다.

현재 `STRUCTURAL_PRESET=6`은 다음과 같이 설정한다.

```text
L_EDGE       = 0
SOFT_CAM_EDGE = 0
```

따라서 현재 seed-grow-refine 생성에서 Soft CAM은 **완전히 비활성화**되어
있으며, CAM-area 또는 CAM-compact loss에도 관여하지 않는다.

## 8. 하이퍼파라미터

| runner 변수 | CLI 인자 | 기본값 | 의미 |
|---|---|---:|---|
| `SOFT_CAM_EDGE` | `--use_soft_cam_edge` | `1` | Soft CAM edge mask 기능 토글. preset 6은 0으로 덮어씀 |
| `SOFT_CAM_THRESHOLD` | `--soft_cam_threshold` | `0.35` | peak-normalized CAM의 상대 threshold |
| `SOFT_CAM_TEMPERATURE` | `--soft_cam_temperature` | `0.12` | sigmoid 경계의 부드러움 |
| `SOFT_CAM_DILATION` | `--soft_cam_dilation` | `15` | 이미지 공간 mask 확장 kernel |
| `SOFT_CAM_EMA` | `--soft_cam_ema_decay` | `0.8` | 이전 union 기억 비율 |
| `EDGE_BG_WEIGHT` | `--edge_background_weight` | `0.0` | CAM 외부 edge penalty 가중치 |
| `EDGE_BG_MAX_RATIO` | `--edge_background_max_ratio` | `0.65` | 허용하는 CAM 외부 edge 비율 상한 |

관련 로그와 시각화는 다음과 같다.

- `soft_cam_area`: 현재 clean mask와 이전 EMA의 maximum 평균
- `edge_background_ratio`: 전체 edge 중 mask 밖 edge의 비율
- `edge_background_loss`: 허용 비율 초과분
- `cam/softcam_union_iterXXXXX.png`: iteration 종료 후 EMA mask 시각화

`softcam_union` 이미지는 저장 시점의 EMA이고, 같은 iteration 로그의
`soft_cam_area`는 edge loss 직전 mask이므로 두 값이 완전히 같지 않을 수 있다.

## 9. 기대 효과와 한계

### 기대 효과

- CAM과 무관한 배경 texture를 edge objective가 과도하게 정리하는 것을 줄인다.
- 현재 CAM뿐 아니라 최근 CAM과 erase 과정에서 발견된 영역까지 객체 후보로
  유지한다.
- hard binary mask보다 경계에서 급격한 공간 가중치 변화를 줄인다.
- dilation을 통해 낮은 해상도 CAM이 놓치기 쉬운 객체 외곽까지 포함한다.

### 한계

1. **객체 mask가 아니다.** Teacher CAM 기반의 상대적 관심 영역일 뿐이다.
2. **낮은 공간 해상도에 제한된다.** ResNet50 CAM이 coarse하면 확대된 mask도
   세밀한 객체 경계를 표현할 수 없다.
3. **peak 정규화가 CAM 신뢰도를 보존하지 않는다.** 전체적으로 약한 CAM도
   peak가 0보다 크면 내부 최대값은 1로 정규화된다.
4. **dilation이 너무 크면 배경까지 포함한다.** 이 경우 edge loss가 다시
   background texture를 허용할 수 있다.
5. **EMA가 이동을 따라 늦게 반응할 수 있다.** 최적화 중 객체 위치가 움직이면
   과거와 현재 mask가 넓게 겹쳐 일시적으로 번질 수 있다.
6. **연결성을 직접 만들지 않는다.** mask는 edge loss의 적용 위치를 정할 뿐,
   CAM component 수나 local shape continuity를 직접 최적화하지 않는다.
7. **추가 teacher forward가 필요하다.** edge loss가 활성인 매 iteration마다
   좌표 정렬용 clean forward가 추가된다.

## 10. 해석 원칙

Soft CAM 사용 후 `soft_cam_area`가 커졌다는 사실만으로 객체가 커졌다고
해석하면 안 된다. 값이 커지는 원인은 다음이 모두 가능하다.

- 실제 CAM 영역 확장
- threshold 감소
- temperature 증가
- dilation 증가
- 과거 CAM의 EMA 잔존
- adaptive erase round CAM의 union 추가

따라서 Soft CAM은 객체 크기 지표가 아니라 **edge objective가 참고한 공간적
support의 크기**로 해석해야 한다. 실제 CAM 면적은 `cam_area_ratio`, 연결성은
`cam_component_count`와 `cam_lcc_ratio`, RGB 결과는 저장 이미지를 별도로
확인해야 한다.
