"""
Multi-Stage Synthetic Image Generator (Data-Free, N stages)

Generalization of generate_synthetic_images_twostage.py to N stages.

Coarse-to-Fine resolution progression:
    Stage 0:        lowest-resolution latent  -> coarsest shape
    Stage 1..N-2:   intermediate              -> progressive refinement
    Stage N-1:      target resolution         -> final detail

Each stage transition optionally adds Gaussian noise (--stage_transition_noise)
and bilinear-upsamples the latent to the next stage's resolution.

CIFAR 32x32 candidate configs:
    M3-balanced (factor ~1.5):  resolutions=[12,20,32]   iters=[1500,1500,2500]
    M3 (factor 2):              resolutions=[8,16,32]    iters=[1500,1500,2500]
    M4 (factor ~1.5):           resolutions=[8,12,20,32] iters=[1000,1200,1500,2500]

ImageNet 224 default:
    [28,56,112,224]  iters=[1500,2000,2500,3000]
"""

import argparse
import math
import sys
import os

from shapeq_generator_core import CoarseToFineGenerator


# ==============================================================================
# Dataset별 multi-stage 기본 설정
# ==============================================================================

MULTISTAGE_DEFAULTS = {
    'cifar10': {
        'resolutions': [12, 20, 32],          # M3-balanced
        'iters_per_stage': [1500, 1500, 2500],
        'img_size': 32,
        'num_classes': 10,
        'jitter_padding': 2,
        'patch_size': 8,
        'edge_target_entropy': 6.0,
    },
    'cifar100': {
        'resolutions': [12, 20, 32],          # M3-balanced
        'iters_per_stage': [1500, 1500, 2500],
        'img_size': 32,
        'num_classes': 100,
        'jitter_padding': 2,
        'patch_size': 8,
        'edge_target_entropy': 6.0,
    },
    'imagenet': {
        'resolutions': [28, 56, 112, 224],    # native 4-stage
        'iters_per_stage': [1500, 2000, 2500, 3000],
        'img_size': 224,
        'num_classes': 1000,
        'jitter_padding': 16,
        'patch_size': 4,
        'edge_target_entropy': 7.5,
    },
}


def parse_csv_int(s):
    return [int(x.strip()) for x in s.split(',') if x.strip()]


def parse_csv_float(s):
    return [float(x.strip()) for x in s.split(',') if x.strip()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Stage Synthetic Image Generator (Coarse-to-Fine, N stages)",
    )

    # 기본
    parser.add_argument('--model_name', type=str, default='resnet50')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--output_dir', type=str, default='./synthetic_multistage_output')

    # 이미지
    parser.add_argument('--num_classes', type=int, default=None)
    parser.add_argument('--img_size', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--total_images', type=int, default=64)
    parser.add_argument('--target_class', type=int, default=-1)

    # N-stage 설정
    parser.add_argument('--resolutions', type=str, default=None,
                        help='Comma-separated stage resolutions, e.g. "12,20,32". '
                             '미지정 시 dataset default 사용.')
    parser.add_argument('--iters_per_stage', type=str, default=None,
                        help='Comma-separated iters per stage, e.g. "1500,1500,2500". '
                             '미지정 시 dataset default 사용.')
    parser.add_argument('--stage_transition_noise', type=float, default=0.02)
    parser.add_argument(
        '--allow_final_latent_upsample', action='store_true',
        help='Allow the final latent resolution to stay below img_size. '
             'The generator still bilinearly renders it at img_size; this is '
             'intended for low-resolution bottleneck diagnostics.')

    # 최적화
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lr_per_stage', type=str, default=None,
                        help='Comma-separated LR per stage. 미지정 시 --lr 사용.')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['constant', 'cosine'])
    parser.add_argument('--lr_min_ratio', type=float, default=0.01)
    parser.add_argument('--bn_patience', type=int, default=300)

    # Stage 0 체크포인트
    parser.add_argument('--save_stage0_state', type=str, default=None)
    parser.add_argument('--load_stage0_state', type=str, default=None)

    # Loss weights
    parser.add_argument('--lambda_onehot', type=float, default=0.1)
    parser.add_argument('--lambda_bn', type=float, default=1.0)
    parser.add_argument('--lambda_tv', type=float, default=0.1)
    parser.add_argument('--lambda_cam', type=float, default=0.5)
    parser.add_argument('--lambda_l2', type=float, default=0.01)
    parser.add_argument('--lambda_cam_compact', type=float, default=0.5)
    parser.add_argument('--cam_target_entropy', type=float, default=1.5)
    parser.add_argument('--lambda_edge', type=float, default=0.1)
    parser.add_argument('--edge_target_entropy', type=float, default=None)

    # Shape Shuffle Loss
    parser.add_argument('--use_shape_shuffle', action='store_true')
    parser.add_argument('--lambda_shape', type=float, default=1.0)
    parser.add_argument('--patch_size', type=int, default=None)

    # CAM-guided Adversarial Erasing
    parser.add_argument('--use_cam_erasing', action='store_true')
    parser.add_argument('--lambda_adv_erase', type=float, default=0.1)
    parser.add_argument('--cam_erase_ratio', type=float, default=0.3)

    # Regularization
    parser.add_argument('--tanh_scale', type=float, default=3.0)
    parser.add_argument('--no_input_normalize', action='store_true')
    parser.add_argument('--jitter_padding', type=int, default=None)

    # Logging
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

    # Dataset 기본값 적용
    defaults = MULTISTAGE_DEFAULTS[args.dataset]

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

    # N-stage 파싱
    if args.resolutions is None:
        args.resolutions = list(defaults['resolutions'])
    else:
        args.resolutions = parse_csv_int(args.resolutions)

    if args.iters_per_stage is None:
        args.iters_per_stage = list(defaults['iters_per_stage'])
    else:
        args.iters_per_stage = parse_csv_int(args.iters_per_stage)

    # 검증
    if len(args.resolutions) != len(args.iters_per_stage):
        parser.error(
            f"--resolutions ({len(args.resolutions)} stages) and "
            f"--iters_per_stage ({len(args.iters_per_stage)} stages) length mismatch"
        )
    if len(args.resolutions) < 2:
        parser.error(
            f"--resolutions must have at least 2 stages, got {len(args.resolutions)}"
        )
    if (args.resolutions[-1] != args.img_size
            and not args.allow_final_latent_upsample):
        parser.error(
            f"Last stage resolution {args.resolutions[-1]} must equal "
            f"--img_size {args.img_size}; use --allow_final_latent_upsample "
            "only for an intentional low-resolution bottleneck"
        )
    if args.resolutions[-1] > args.img_size:
        parser.error(
            f"Final latent resolution {args.resolutions[-1]} must not exceed "
            f"--img_size {args.img_size}"
        )
    for i in range(1, len(args.resolutions)):
        if args.resolutions[i] <= args.resolutions[i - 1]:
            print(f"  [Warning] Resolution at stage {i} ({args.resolutions[i]}) is not "
                  f"strictly greater than stage {i - 1} ({args.resolutions[i - 1]})")
            break

    # lr_per_stage 파싱 + 검증
    if args.lr_per_stage is not None:
        args.lr_per_stage = parse_csv_float(args.lr_per_stage)
        if len(args.lr_per_stage) != len(args.resolutions):
            parser.error(
                f"--lr_per_stage must have {len(args.resolutions)} values "
                f"(one per stage), got {len(args.lr_per_stage)}"
            )

    return args


def main():
    args = parse_args()

    num_batches = math.ceil(args.total_images / args.batch_size)

    print()
    print(f"  [Multi-Stage Mode] {len(args.resolutions)} stages")
    for i, (res, it) in enumerate(zip(args.resolutions, args.iters_per_stage)):
        print(f"  Stage {i}: {res}x{res}  ({it} iters)")
    if args.lr_per_stage is not None:
        print(f"  LR per stage: {args.lr_per_stage}")
    else:
        print(f"  LR (all stages): {args.lr}")
    if args.save_stage0_state:
        print(f"  Stage 0 state will be SAVED to: {args.save_stage0_state}")
    if args.load_stage0_state:
        print(f"  Stage 0 state will be LOADED from: {args.load_stage0_state}")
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
