"""
Two-Stage Synthetic Image Generator (Data-Free)

Coarse-to-Fine의 간소화 버전: 2단계만으로 고주파 texture shortcut을 방지.

핵심 아이디어:
    Stage 0 (coarse): 저해상도 latent로 고주파 성분 물리적 차단 -> 전체 형태/색상 형성
    Stage 1 (fine):   원래 해상도에서 디테일 보완

    고주파 억제라는 목적에 비해 3~4 stage는 과도한 제어.
    중간 단계는 coarse->fine 전환을 부드럽게 할 뿐 고유 역할이 없으므로,
    coarse 1회 + fine 1회로 충분한 절충안을 제공한다.

    Stage 수 감소의 이점:
      - Stage 전환 시 optimizer reset/noise로 인한 loss spike 최소화 (1회만 발생)
      - 튜닝할 하이퍼파라미터 감소 (stage별 iter, transition noise 등)
      - 총 연산 시간 절약

Dataset별 기본 해상도:
    CIFAR-10/100 (32x32):   16 -> 32   (coarse = 1/4 픽셀)
    ImageNet     (224x224):  56 -> 224  (coarse = 1/16 픽셀)
"""

import argparse
import math
import sys
import os

# 같은 디렉토리의 기존 모듈에서 Generator 클래스 import
from shapeq_coarse2fine_advanced4 import CoarseToFineGenerator


# ==============================================================================
# Dataset별 2-Stage 기본 설정
# ==============================================================================

TWOSTAGE_DEFAULTS = {
    'cifar10': {
        'resolutions': [16, 32],
        'iters_per_stage': [2000, 2500],
        'img_size': 32,
        'num_classes': 10,
        'jitter_padding': 2,
        'patch_size': 8,
        'edge_target_entropy': 6.0,
    },
    'cifar100': {
        'resolutions': [16, 32],
        'iters_per_stage': [2000, 2500],
        'img_size': 32,
        'num_classes': 100,
        'jitter_padding': 2,
        'patch_size': 8,
        'edge_target_entropy': 6.0,
    },
    'imagenet': {
        'resolutions': [56, 224],
        'iters_per_stage': [3000, 4000],
        'img_size': 224,
        'num_classes': 1000,
        'jitter_padding': 16,
        'patch_size': 4,
        'edge_target_entropy': 7.5,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-Stage Synthetic Image Generator "
                    "(Simplified Coarse-to-Fine)",
    )

    # 기본 설정
    parser.add_argument('--model_name', type=str, default='resnet50',
                        help='Teacher model 이름 (기본값: resnet50)')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--output_dir', type=str, default='./synthetic_twostage_output',
                        help='출력 디렉토리')

    # 이미지 설정 (dataset에 따라 자동 설정, 명시하면 override)
    parser.add_argument('--num_classes', type=int, default=None)
    parser.add_argument('--img_size', type=int, default=None,
                        help='Teacher model 입력 해상도 (미지정 시 dataset에서 추론)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--total_images', type=int, default=64,
                        help='생성할 총 이미지 수 (기본값: 64)')
    parser.add_argument('--target_class', type=int, default=-1,
                        help='지정하면 배치 전체를 해당 클래스로 생성. '
                             '-1이면 랜덤 (기본값: -1)')

    # 2-Stage 설정 (dataset에 따라 자동 설정, 명시하면 override)
    parser.add_argument('--coarse_resolution', type=int, default=None,
                        help='Coarse stage 해상도 (미지정 시 dataset에서 추론). '
                             'CIFAR: 16, ImageNet: 56')
    parser.add_argument('--coarse_iters', type=int, default=None,
                        help='Coarse stage iteration 수 (미지정 시 dataset에서 추론)')
    parser.add_argument('--fine_iters', type=int, default=None,
                        help='Fine stage iteration 수 (미지정 시 dataset에서 추론)')
    parser.add_argument('--stage_transition_noise', type=float, default=0.02,
                        help='Stage 전환 시 latent에 추가할 noise sigma (기본값: 0.02)')

    # 최적화 설정
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Latent 최적화 learning rate (기본값: 0.01). '
                             '--lr_per_stage가 지정되면 무시됨')
    parser.add_argument('--lr_per_stage', type=float, nargs='+', default=None,
                        help='Stage별 learning rate (예: --lr_per_stage 0.04 0.005). '
                             '미지정 시 모든 stage에 --lr 값 사용. '
                             'Stage 1은 near-optimum refinement이므로 Stage 0보다 '
                             '훨씬 작은 값(예: 1/10)을 권장')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['constant', 'cosine'],
                        help='LR schedule per stage (기본값: cosine)')
    parser.add_argument('--lr_min_ratio', type=float, default=0.01,
                        help='Cosine schedule 최소 LR 비율 (기본값: 0.01)')
    parser.add_argument('--bn_patience', type=int, default=300,
                        help='BN loss early stopping patience (기본값: 300). '
                             '0이면 비활성화')

    # Stage 0 체크포인트 (Stage 1 디버깅용)
    parser.add_argument('--save_stage0_state', type=str, default=None,
                        help='Stage 0 종료 후(+transition noise/upsample 적용 후) '
                             'latent·labels를 이 경로에 저장. '
                             '여러 batch인 경우 {stem}_batch{idx}.pt로 저장됨')
    parser.add_argument('--load_stage0_state', type=str, default=None,
                        help='Stage 0을 skip하고 이 경로에서 latent·labels를 '
                             '로드하여 Stage 1부터 시작. Stage 1 하이퍼파라미터 '
                             '튜닝 시 Stage 0 재실행 시간을 절약')

    # Loss weights
    parser.add_argument('--lambda_onehot', type=float, default=0.1)
    parser.add_argument('--lambda_bn', type=float, default=1.0)
    parser.add_argument('--lambda_tv', type=float, default=0.1)
    parser.add_argument('--lambda_cam', type=float, default=0.5)
    parser.add_argument('--lambda_l2', type=float, default=0.01)
    parser.add_argument('--lambda_cam_compact', type=float, default=0.5)
    parser.add_argument('--cam_target_entropy', type=float, default=1.5)
    parser.add_argument('--lambda_edge', type=float, default=0.1)
    parser.add_argument('--edge_target_entropy', type=float, default=None,
                        help='미지정 시 dataset에서 추론')

    # Shape Shuffle Loss
    parser.add_argument('--use_shape_shuffle', action='store_true')
    parser.add_argument('--lambda_shape', type=float, default=1.0)
    parser.add_argument('--patch_size', type=int, default=None,
                        help='미지정 시 dataset에서 추론')

    # CAM-guided Adversarial Erasing
    parser.add_argument('--use_cam_erasing', action='store_true')
    parser.add_argument('--lambda_adv_erase', type=float, default=0.1)
    parser.add_argument('--cam_erase_ratio', type=float, default=0.3)

    # Regularization
    parser.add_argument('--tanh_scale', type=float, default=3.0)
    parser.add_argument('--no_input_normalize', action='store_true')
    parser.add_argument('--jitter_padding', type=int, default=None,
                        help='미지정 시 dataset에서 추론')

    # 로깅 설정
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--vis_interval', type=int, default=100)

    # 실험/재현성 설정 (erasing A/B 비교용)
    parser.add_argument('--seed', type=int, default=None,
                        help='RNG seed 고정 (기본값: None). 지정 시 초기 latent·jitter가 '
                             '결정적이 되어 erasing on/off A/B 비교가 공정해진다.')
    parser.add_argument('--save_cam_vis', action='store_true',
                        help='vis_interval마다 CAM heatmap overlay 저장. '
                             'erasing run에서는 erased 이미지/mask도 함께 저장')
    parser.add_argument('--cam_vis_alpha', type=float, default=0.5,
                        help='CAM overlay blend 비율 (기본값: 0.5)')
    parser.add_argument('--save_erased_cam', action='store_true',
                        help='erase 전/후 이미지의 CAM overlay를 둘 다 저장 '
                             '(--save_cam_vis + erasing 활성 시)')

    args = parser.parse_args()

    # ----------------------------------------------------------
    # Dataset별 기본값 적용 (명시하지 않은 인자만)
    # ----------------------------------------------------------
    defaults = TWOSTAGE_DEFAULTS[args.dataset]

    if args.num_classes is None:
        args.num_classes = defaults['num_classes']
    if args.img_size is None:
        args.img_size = defaults['img_size']
    if args.jitter_padding is None:
        args.jitter_padding = defaults['jitter_padding']
    if args.patch_size is None:
        args.patch_size = defaults['patch_size']
    if args.edge_target_entropy is None:
        args.edge_target_entropy = defaults['edge_target_entropy']

    # 2-Stage 해상도/iter 설정
    coarse_res = args.coarse_resolution or defaults['resolutions'][0]
    fine_res = args.img_size  # fine stage = 원래 해상도
    coarse_iters = args.coarse_iters or defaults['iters_per_stage'][0]
    fine_iters = args.fine_iters or defaults['iters_per_stage'][1]

    # CoarseToFineGenerator가 기대하는 형태로 변환
    args.resolutions = [coarse_res, fine_res]
    args.iters_per_stage = [coarse_iters, fine_iters]

    # lr_per_stage 검증
    if args.lr_per_stage is not None:
        if len(args.lr_per_stage) != len(args.resolutions):
            parser.error(
                f"--lr_per_stage must have {len(args.resolutions)} values "
                f"(one per stage), got {len(args.lr_per_stage)}"
            )

    return args


def main():
    args = parse_args()

    num_batches = math.ceil(args.total_images / args.batch_size)

    print(f"\n  [Two-Stage Mode]")
    print(f"  Coarse: {args.resolutions[0]}x{args.resolutions[0]} "
          f"({args.iters_per_stage[0]} iters)")
    print(f"  Fine:   {args.resolutions[1]}x{args.resolutions[1]} "
          f"({args.iters_per_stage[1]} iters)")
    if args.lr_per_stage is not None:
        print(f"  LR per stage: {args.lr_per_stage}")
    else:
        print(f"  LR (all stages): {args.lr}")
    if args.save_stage0_state:
        print(f"  Stage 0 state will be SAVED to: {args.save_stage0_state}")
    if args.load_stage0_state:
        print(f"  Stage 0 state will be LOADED from: {args.load_stage0_state} "
              f"(Stage 0 will be skipped)")
    print(f"  총 {args.total_images}장 생성 예정 "
          f"({num_batches} batches x {args.batch_size})")

    generator = CoarseToFineGenerator(args)

    for batch_idx in range(num_batches):
        print(f"\n{'#' * 70}")
        print(f"  Batch {batch_idx + 1} / {num_batches}")
        print(f"{'#' * 70}")

        generator.optimize(batch_idx=batch_idx)

    print(f"\n  완료! 총 {num_batches * args.batch_size}장 생성. "
          f"결과는 {args.output_dir} 에 저장되었습니다.")


if __name__ == '__main__':
    main()
