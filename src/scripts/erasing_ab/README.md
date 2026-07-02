# Adversarial Erasing A/B 실험

CAM-guided adversarial erasing이 **discriminative 영역을 객체 전체로 퍼뜨리는가**를
CAM heatmap으로 검증하는 실험. erasing 하나만 켜고/끈 두 run을 동일 조건으로 돌려 비교한다.

## 무엇을 통제하는가

- **단일 변수:** 두 run의 유일한 차이는 `--use_cam_erasing` 플래그뿐.
  나머지 하이퍼/loss/클래스/seed는 [`_common.sh`](./_common.sh)에서 한 번만 정의해 공유.
- **동일 초기 조건:** `--seed` 고정 → 초기 latent와 jitter 시퀀스가 두 run에서 동일.
  엔진은 seed 지정 시 `cudnn.deterministic=True`까지 켠다.
- **RNG 분리:** erasing run의 erased-path jitter는 **별도 generator**에서 뽑으므로,
  main-path의 전역 RNG가 erasing on/off와 무관하게 동일하게 유지된다
  (erasing이 단지 난수 흐름을 흔들어 생긴 차이가 아님을 보장).
- **클래스 고정:** `--target_class`로 한 클래스만 생성 (기본 281 = tabby cat, 눈이 뚜렷).

## 실행

### 권장: paired (한 프로세스에서 동시 비교)

별도 프로세스로 두 번 돌리면 seed가 같아도 **객체가 생기는 위치가 달라져**
CAM 비교가 안 된다 (아래 "왜 paired인가" 참고). paired 모드는 동일한 초기 latent에서
출발해 erasing 때문에만 갈라지므로 위치가 일치한다.

```bash
# (1) 한 번의 실행으로 no_erase / with_erase 동시 생성
bash scripts/erasing_ab/run_paired.sh

# (2) 좌우 비교 이미지 + CAM entropy 곡선 생성
python scripts/erasing_ab/compare.py \
    --exp_root ./outputs/erasing_ab/resnet50_cls281_seed0
```

GPU 선택은 `CUDA_VISIBLE_DEVICES=0 bash ...` 로.

### multistage(N-stage)로 비교하고 싶으면

기본 paired는 twostage(coarse 1 + fine 1) 구성이다. multistage(예: 4-stage)로
바꾸려면 전용 스크립트를 쓰거나 `STAGE_MODE=multistage`를 주면 된다.

```bash
# 전용 스크립트 (기본 RESOLUTIONS=28,56,112,224 / ITERS=1500,2000,2500,3000)
bash scripts/erasing_ab/run_paired_multistage.sh

# 또는 run_paired.sh에 모드만 바꿔서
STAGE_MODE=multistage bash scripts/erasing_ab/run_paired.sh

# stage 구성 override (CSV)
RESOLUTIONS=28,56,112,224 ITERS_PER_STAGE=800,1000,1200,1500 \
    bash scripts/erasing_ab/run_paired_multistage.sh

# 비교 빌드 (출력 폴더 끝에 _multistage 가 붙음)
python scripts/erasing_ab/compare.py \
    --exp_root ./outputs/erasing_ab/resnet50_cls281_seed0_multistage
```

직접 호출도 가능하다 (`--stage_mode`로 파서 선택):

```bash
python shapeq_paired_erasing.py --stage_mode multistage \
    --dataset imagenet --model_name resnet50 \
    --resolutions 28,56,112,224 --iters_per_stage 1500,2000,2500,3000 \
    --target_class 281 --batch_size 8 --total_images 8 \
    --seed 0 --save_cam_vis \
    --output_dir ./outputs/erasing_ab/resnet50_cls281_seed0_multistage
```

> twostage는 `--coarse_resolution/--coarse_iters/--fine_iters`, multistage는
> `--resolutions/--iters_per_stage`(CSV)로 stage를 지정한다. 그 외 모든 인자
> (seed, loss, erasing, save_cam_vis 등)는 동일하며, `optimize_paired`는 stage
> 수와 무관하게 동작한다.

### (참고) 분리 실행 — 위치가 달라 비교가 어려움

```bash
bash scripts/erasing_ab/run_no_erase.sh
bash scripts/erasing_ab/run_with_erase.sh   # 같은 seed라도 객체 위치가 다르게 나옴
```

## 왜 paired인가 (분리 실행의 한계)

`run_no_erase.sh`와 `run_with_erase.sh`를 따로 돌리면 같은 `--seed`라도:
- CUDA/cuDNN 연산의 cross-process 비결정성,
- 두 trajectory가 **처음부터 독립적으로** 진행됨

때문에 객체(local shape)가 생기는 위치 자체가 달라지고, 그 결과 CAM heatmap 위치도
어긋나 "erasing이 CAM을 어떻게 바꿨나"를 직접 비교할 수 없다.

paired 모드(`optimize_paired`)는 이를 해결한다:
- 동일한 초기 latent `latent0`을 복제해 A(no-erase), B(with-erase)로 출발
- 매 iteration **같은 RNG 상태**를 두 update에 적용 (jitter 등 동일)
- A에는 erasing gradient 미적용, B에만 적용
- stage 전환 noise/upsample도 두 latent에 동일하게 적용

→ 두 결과의 **유일한 차이가 erasing gradient**가 되어, 같은 위치에서 출발해
erasing 때문에만 갈라진다. early stopping은 정렬 유지를 위해 비활성화된다.

### 파라미터 override (env)

모든 값은 환경변수로 바꿀 수 있다. 두 run에 **똑같이** 적용해야 비교가 성립한다.

```bash
# 다른 클래스 / seed / 더 빠르게
TARGET_CLASS=207 SEED=1 COARSE_ITERS=1000 FINE_ITERS=1500 \
    bash scripts/erasing_ab/run_no_erase.sh
TARGET_CLASS=207 SEED=1 COARSE_ITERS=1000 FINE_ITERS=1500 \
    bash scripts/erasing_ab/run_with_erase.sh

# CIFAR-100로 빠르게 (resnet20)
MODEL=resnet20_cifar100 DATASET=cifar100 TARGET_CLASS=3 \
    COARSE_RES=16 BATCH=16 TOTAL=16 \
    bash scripts/erasing_ab/run_with_erase.sh
```

주요 env: `MODEL DATASET TARGET_CLASS BATCH TOTAL SEED COARSE_RES COARSE_ITERS
FINE_ITERS LR L_ERASE R_ERASE VIS_INTERVAL CAM_VIS_ALPHA USE_SHAPE_SHUFFLE EXP_ROOT`.

> **shape shuffle:** 기본 OFF. erasing의 *순수* 효과를 보려고 다른 completeness 유도
> loss를 끈 상태다. 정식 레시피처럼 둘 다 켜고 비교하려면 `USE_SHAPE_SHUFFLE=1`
> (두 run 모두 동일 적용됨).

## 산출물

```
outputs/erasing_ab/<model>_cls<C>_seed<S>/
├── no_erase/
│   ├── stageX_.../cam/
│   │   ├── camoverlay_iterNNNNN.png   # 현재 이미지 위 CAM heatmap overlay
│   │   ├── camheat_iterNNNNN.png      # CAM heatmap 단독
│   │   (erased/mask 없음 — erasing OFF)
│   ├── final/final_grid_batch0000.png # 최종 생성 이미지
│   └── loss_history_batch0000.txt     # cam_entropy 컬럼 포함
├── with_erase/
│   ├── stageX_.../cam/
│   │   ├── camoverlay_iterNNNNN.png
│   │   ├── camheat_iterNNNNN.png
│   │   ├── erased_iterNNNNN.png       # 그 step에 가린(평균 채움) 이미지
│   │   └── mask_iterNNNNN.png         # 흰색=유지, 검정=가린 영역
│   ├── final/final_grid_batch0000.png
│   └── loss_history_batch0000.txt
└── compare/                            # compare.py 출력
    ├── cam_stageX_iterNNNNN.png        # 좌(no-erase) | 우(with-erase) CAM
    ├── final_compare.png
    └── cam_entropy_curve.png
```

## 읽는 법 (무엇을 확인하나)

1. **CAM overlay 시계열** (`compare/cam_*`): no-erase는 CAM이 한 점(눈)에 계속
   집중되는지, with-erase는 객체 전체로 퍼지는지.
2. **mask 시계열** (`with_erase/.../mask_*`): 매 step 가린 위치가 옮겨다니는지
   → CAM이 퍼지는 것과 마스킹 위치 이동이 연동되는지(인과) 확인.
3. **CAM entropy 곡선** (`compare/cam_entropy_curve.png`): with-erase 쪽 entropy가
   더 높게/빠르게 올라가면 "활성이 더 넓게 퍼졌다"는 정량 증거.
4. **final_compare.png**: 실제 생성물에서 객체가 더 온전해졌는지.

## 한계 / 주의

- erasing run은 backward가 1회 더 많아 **연산량/시간이 더 크다** (구조상 불가피).
- `--save_cam_vis`는 매 `vis_interval`마다 teacher forward를 1회 더 돌리므로 약간 느려진다.
- "퍼짐"이 항상 좋은 건 아니다 — `cam_target_entropy`/`lambda_cam_compact`가 과하게
  퍼지는 걸 누른다. 객체 밖(배경)까지 번지면 `L_ERASE`를 낮추거나 compact를 높일 것.
