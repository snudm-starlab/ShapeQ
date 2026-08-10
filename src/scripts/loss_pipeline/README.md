# Loss Ablation 풀 파이프라인 (생성 → QAT 정확도)

각 loss ablation 설정을 **독립 GPU에서 끝까지** 돌려 **최종 QAT 정확도**로 판정한다.
proxy(CAM entropy)가 아니라 진짜 목표 지표로 "그 loss가 필요한가"를 검증.

한 설정 = 한 GPU에서:
```
[1] Stage1 생성 (resnet18 teacher, 랜덤 1000클래스, GEN_TOTAL장, loss 하나만 변경)
      ↓
[2] PNG → SynQ pickle 샤딩 (make_synq_pickle.py)
      ↓
[3] 설정별 hocon 생성 (generateDataPath / dataPath 치환)
      ↓
[4] Stage2 QAT (main_direct.py, W{QW}A{QA}) → Best Top1 Accuracy
```

## 핵심 통제

- **생성 teacher = QAT 모델 = resnet18** (반드시 일치. 지금까지 시각화용 resnet50과 다름).
- **QAT 하이퍼파라미터는 전 설정 동일** — 오직 '생성 데이터'만 다르게.
- 설정 간 유일한 차이 = 생성 시 끈 loss 하나.
- 생성은 `target_class=-1`(랜덤 클래스)로 1000클래스에 걸쳐 생성 (QAT 학습용).

## 필수: ImageNet 경로

Stage2 평가에 실제 ImageNet이 필요하다 (`val/` 포함 루트):

```bash
export DATA_PATH=/your/imagenet        # val/ 포함
```

## 실행

```bash
cd ShapeQ/src

# 6설정을 GPU 0~5에 각각 띄움 (background)
DATA_PATH=/your/imagenet bash scripts/loss_pipeline/launch_all.sh

# 5개만, GPU 0~4에
DATA_PATH=/your/imagenet \
  SETTINGS="full no_tv no_edge no_cam no_shape" GPUS="0 1 2 3 4" \
  bash scripts/loss_pipeline/launch_all.sh

# 단일 설정을 특정 GPU에서 (수동)
DATA_PATH=/your/imagenet bash scripts/loss_pipeline/run_setting.sh no_tv 2
```

진행 확인 / 결과 집계:
```bash
tail -f outputs/loss_pipeline/<...>/_launch_logs/no_tv.log
DATA_PATH=/your/imagenet bash scripts/loss_pipeline/collect_results.sh
```

## 설정 (docs/loss_redundancy_analysis.md)

| setting | 생성 시 변경 |
|---|---|
| `full` | 모든 loss on (baseline) |
| `no_tv` | `lambda_tv=0` |
| `no_edge` | `lambda_edge=0` |
| `no_cam` | `lambda_cam=0` |
| `no_shape` | shape shuffle off |
| `no_camcompact` | `lambda_cam_compact=0` |

## 주요 파라미터 (env override, 전 설정 공통 적용)

| 변수 | 기본 | 설명 |
|---|---|---|
| `DATA_PATH` | (필수) | 평가용 ImageNet 루트 |
| `MODEL` | resnet18 | 생성·QAT 공통 모델 |
| `GEN_TOTAL` | 5120 | 생성 이미지 수 (↓ 하면 빠름) |
| `GEN_BATCH` | 64 | 생성 배치 |
| `COARSE_ITERS`/`FINE_ITERS` | 2000/2500 | stage별 iter |
| `QW`/`QA` | 4/4 | 양자화 bit |
| `QAT_EPOCHS` | 100 | QAT 에폭 |
| `SEED` | 0 | 재현성 |
| `PIPE_ROOT` | outputs/loss_pipeline/... | 출력 루트 |

## 시간/비용 주의

- 생성이 무겁다: `GEN_TOTAL/GEN_BATCH` 배치 × (coarse+fine) iter.
  예) 5120/64 = 80배치 × 4500 = 360k iter/설정. **설정당 수 시간** 가능.
- 빠른 1차 비교: `GEN_TOTAL=1280 COARSE_ITERS=1000 FINE_ITERS=1500`.
  상대 순위 확인용으론 충분, 최종 수치는 full 설정으로 재확인.
- QAT도 `QAT_EPOCHS`만큼 학습 → 별도 시간. 필요시 축소.

## 산출물

```
outputs/loss_pipeline/<model>_<dataset>_W{QW}A{QA}_seed{S}/
├── _launch_logs/<setting>.log        # 파이프라인 전체 로그 (정확도 포함)
├── full/
│   ├── gen/final/*.png               # 생성 이미지
│   ├── pickle/synth_{data,label}_shard{1..4}.pickle
│   └── config.hocon                  # 이 설정의 QAT config
├── no_tv/ ...
└── ...
# QAT 상세 로그/모델: log/<model>_<dataset>/W{QW}A{QA}_<timestamp>/train_test.log
```

`collect_results.sh` 가 각 설정의 Best Top1 Accuracy와 full 대비 Δ를 표로 출력.
Δ가 거의 0(≈ −0.3%p 이내)이면 그 loss는 **제거 후보**.
