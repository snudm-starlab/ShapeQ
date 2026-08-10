# Loss Pruning Ablation

`docs/loss_redundancy_analysis.md` 의 검증 계획을 실행한다.
어떤 loss가 중복/잉여인지 **하나씩 꺼서(one-at-a-time)** 확인.

## 통제 원칙

- 모든 run이 같은 seed·클래스·stage 설정 공유 ([`_common.sh`](./_common.sh))
- 각 run은 loss weight **하나만** 다르게 (또는 shape on/off)
- **erasing은 전 run OFF** — 응집/smooth loss의 순수 중복성만 보기 위함
  ("확산" force가 CAM entropy 판독을 흐리지 않게)

## 설정 (docs 표 0~5)

| setting | 변경 | 검증 질문 |
|---|---|---|
| `full` | 모든 loss on | baseline |
| `no_tv` | `lambda_tv=0` | coarse-to-fine이 TV를 대체하나 |
| `no_edge` | `lambda_edge=0` | cam_compact가 edge를 대체하나 |
| `no_cam` | `lambda_cam=0` | cam_compact만으로 되나 (entropy margin 불필요?) |
| `no_shape` | shape off | cam_compact만으로 응집 충분한가 |
| `no_camcompact` | `lambda_cam_compact=0` | 반대로 shape만으로 되나 (응집 승자 비교) |

## 실행

```bash
cd ShapeQ/src

# 전체 (6개 순차)
bash scripts/loss_ablation/run_all.sh

# 일부만
SETTINGS="full no_tv no_edge" bash scripts/loss_ablation/run_all.sh

# 단일
bash scripts/loss_ablation/run_ablation.sh no_tv

# 요약 (표 + CAM entropy 곡선)
python scripts/loss_ablation/summarize.py \
    --exp_root ./outputs/loss_ablation/resnet50_cls281_seed0
```

파라미터 override(모든 run 동일 적용): `MODEL DATASET TARGET_CLASS BATCH TOTAL
SEED COARSE_ITERS FINE_ITERS L_* E_* VIS_INTERVAL EXP_ROOT`.

```bash
# 더 빠르게
COARSE_ITERS=1000 FINE_ITERS=1500 bash scripts/loss_ablation/run_all.sh
```

## 판정

`summarize.py` 출력:
- 각 설정의 **최종 CAM entropy**(↓=응집), onehot, bn, total (마지막 50 iter 평균)
- **full 대비 Δ** + 휴리스틱 힌트("제거 후보 (영향 작음)" / "영향 있음")

판정 규칙:
- loss를 껐을 때 **CAM entropy가 거의 안 오르고 onehot도 안 나빠지면 → 제거 후보**
- `no_shape` vs `no_camcompact` 비교로 "응집 담당(shape vs cam_compact) 승자" 1개 선택

> 휴리스틱은 힌트일 뿐. 최종 결정은 **final 이미지 품질 + 주파수 스펙트럼
> (`analyze_frequency.py`) + student 정확도**까지 함께 보고 내릴 것.
> 특히 `no_tv`는 스펙트럼으로 고주파 유입 여부를 꼭 확인.

## 산출물

```
outputs/loss_ablation/<model>_cls<C>_seed<S>/
├── full/            (stageX_.../cam/, final/, loss_history_batch0000.txt)
├── no_tv/
├── no_edge/
├── no_cam/
├── no_shape/
├── no_camcompact/
└── compare/ablation_cam_entropy.png   (summarize.py)
```
