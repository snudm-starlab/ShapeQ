"""Command-line configuration and runner for adaptive generation."""

import argparse
import math


# ==============================================================================
# Argument Parser: multistage wrapper 재사용 + adaptive 전용 인자
# ==============================================================================

def parse_args():
    """Parse ShapeQ options before applying the shared generator defaults."""
    # Base parser로 넘길 옵션(예: --lambda_cam)이 adaptive 전용 옵션
    # (--lambda_cam_area)의 축약형으로 잘못 소비되지 않도록 abbreviation을 끈다.
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument('--balanced_labels', action='store_true',
                    help='target_class=-1일 때 전체 생성량을 클래스별로 균등 배분')
    ap.add_argument('--batch_start', type=int, default=0,
                    help='global batch 시작 index (inclusive; 분산 생성용)')
    ap.add_argument('--batch_end', type=int, default=None,
                    help='global batch 끝 index (exclusive; 분산 생성용)')
    ap.add_argument('--use_cam_erasing', action='store_true',
                    help='enable the masked-view cross-entropy objective')
    ap.add_argument('--lambda_adv_erase', type=float, default=0.1,
                    help='weight of the masked-view objective')
    ap.add_argument('--cam_erase_ratio', type=float, default=0.3,
                    help='fraction of the highest-CAM pixels to mask')
    ap.add_argument('--erase_k_max', type=int, default=1,
                    help='maximum erasing rounds on each eligible step')
    ap.add_argument('--erase_conf_abs', type=float, default=0.1,
                    help='minimum erased-view target confidence to continue')
    ap.add_argument('--erase_conf_drop', type=float, default=0.6,
                    help='minimum retained fraction of the previous target confidence')
    ap.add_argument('--erase_round_decay', type=float, default=1.0,
                    help='multiplier applied to the loss weight in each later round')
    ap.add_argument('--erase_loss_mode', choices=('ce', 'target_margin'),
                    default='ce', help='objective for the masked teacher view')
    ap.add_argument('--erase_margin', type=float, default=1.0,
                    help='required target logit margin in target_margin mode')
    ap.add_argument('--erase_min_stage', type=int, default=0,
                    help='first stage eligible for CAM erasing (zero-based)')
    ap.add_argument('--erase_every', type=int, default=1,
                    help='apply CAM erasing every N iterations of eligible stages')
    ap.add_argument('--erase_start_conf', type=float, default=0.0,
                    help='minimum target confidence before a sample is erased')
    ap.add_argument('--save_erased_cam', action='store_true',
                    help='save a CAM overlay and heatmap on the erased view')
    ap.add_argument('--shape_min_stage', type=int, default=0,
                    help='shape-shuffle를 적용하기 시작할 최소 stage index')
    ap.add_argument('--shape_warmup_iters', type=int, default=0,
                    help='각 적용 stage 시작 후 shape-shuffle를 끄는 iteration 수')
    ap.add_argument('--shape_ramp_iters', type=int, default=0,
                    help='warm-up 후 lambda_shape가 목표값까지 선형 증가하는 iteration 수')
    ap.add_argument('--shape_ramp_once', action='store_true',
                    help='shape ramp를 최초 적용 stage에서만 수행하고 이후 stage는 full weight')
    ap.add_argument('--shape_loss_mode',
                    choices=['legacy', 'target_margin', 'cam_relative_margin',
                             'lowpass_margin', 'multiscale_lowpass_margin',
                             'controlled_local_shape',
                             'composition_margin'],
                    default='legacy',
                    help='legacy=shuffled max-confidence 최소화, '
                         'target_margin=전체 shuffle 후 target이 경쟁 class에 지도록 bounded hinge, '
                         'cam_relative_margin=CAM foreground macro-patch만 섞은 뒤 '
                         'clean 대비 target margin 감소를 요구, '
                         'lowpass_margin=고정 저해상도 view에서 positive target margin을 요구, '
                         'multiscale_lowpass_margin=여러 저해상도를 순환, '
                         'controlled_local_shape=bilateral positive와 grid-6 '
                         'shuffle/rotation negative를 함께 사용, '
                         'composition_margin=whole이 strongest CAM part와 '
                         'broken view보다 강하도록 상대 gap을 요구')
    ap.add_argument('--shape_margin', type=float, default=0.5,
                    help='target_margin의 non-target 우위 또는 '
                         'cam_relative_margin의 clean 대비 logit-margin 감소량')
    ap.add_argument('--shape_start_conf', type=float, default=0.3,
                    help='clean target confidence가 이 값 이상인 샘플만 shape loss 적용')
    ap.add_argument('--shape_cam_mass_fraction', type=float, default=0.7,
                    help='cam_relative_margin에서 선택할 CAM 누적 질량 비율')
    ap.add_argument('--shape_cam_min_patches', type=int, default=3,
                    help='CAM foreground shuffle에 필요한 최소 macro-patch 수')
    ap.add_argument('--shape_cam_max_patches', type=int, default=8,
                    help='CAM foreground로 선택할 최대 macro-patch 수')
    ap.add_argument('--shape_lowpass_size', type=int, default=None,
                    help='low-pass size (default: 56 for ImageNet, 16 for CIFAR)')
    ap.add_argument('--shape_lowpass_sizes', type=str, default=None,
                    help='comma-separated low-pass sizes (default: dataset profile)')
    ap.add_argument('--shape_negative_margin', type=float, default=0.0,
                    help='controlled_local_shape negative view의 target-margin 상한')
    ap.add_argument('--shape_grid_size', type=int, default=6,
                    help='controlled/composition local-shape grid')
    ap.add_argument('--shape_part_gap', type=float, default=1.0,
                    help='composition_margin: whole-part logit-margin 최소 차이')
    ap.add_argument('--shape_broken_gap', type=float, default=1.0,
                    help='composition_margin: whole-broken logit-margin 최소 차이')
    ap.add_argument('--shape_bilateral_kernel_size', type=int, default=5,
                    help='differentiable bilateral positive view의 홀수 kernel 크기')
    ap.add_argument('--shape_bilateral_sigma_color', type=float,
                    default=170.0 / 255.0,
                    help='[0,1] pixel 공간에서 bilateral color sigma')
    ap.add_argument('--shape_bilateral_sigma_space', type=float, default=75.0,
                    help='bilateral spatial sigma (pixel 단위)')
    ap.add_argument('--lambda_crop_consistency', type=float, default=0.0,
                    help='ResNet-18 전용 full/crop teacher-distribution KL weight; '
                         '0이면 기존 경로를 정확히 유지')
    ap.add_argument('--crop_consistency_min_stage', type=int, default=0,
                    help='crop consistency를 적용할 최소 stage index')
    ap.add_argument('--crop_consistency_warmup_iters', type=int, default=0,
                    help='최초 적용 stage의 crop consistency warm-up')
    ap.add_argument('--crop_consistency_ramp_iters', type=int, default=0,
                    help='warm-up 후 crop consistency weight 선형 ramp')
    ap.add_argument('--crop_consistency_every', type=int, default=1,
                    help='N iteration마다 crop consistency forward 수행')
    ap.add_argument('--crop_consistency_scale_min', type=float, default=0.5,
                    help='random resized crop의 최소 area ratio')
    ap.add_argument('--crop_consistency_scale_max', type=float, default=1.0,
                    help='random resized crop의 최대 area ratio')
    ap.add_argument('--crop_consistency_temperature', type=float, default=1.0,
                    help='full/crop distribution KL temperature')
    ap.add_argument('--crop_consistency_start_conf', type=float, default=0.3,
                    help='full-view target confidence가 이 값 이상인 '
                         '샘플에만 crop consistency 적용')
    ap.add_argument('--edge_loss_mode', choices=['entropy', 'contour'],
                    default='contour',
                    help='entropy=기존 edge concentration, '
                         'contour=multi-scale contour continuity')
    ap.add_argument('--edge_direction_weight', type=float, default=1.0,
                    help='contour mode: 인접 edge 방향 일관성 가중치')
    ap.add_argument('--edge_isolation_weight', type=float, default=0.5,
                    help='contour mode: 고립된 점 edge 억제 가중치')
    ap.add_argument('--edge_multiscale_weight', type=float, default=0.5,
                    help='contour mode: 1x/2x/4x edge 일치 가중치')
    ap.add_argument('--use_soft_cam_edge', action='store_true',
                    help='clean CAM soft mask 내부에서 contour를 계산')
    ap.add_argument('--soft_cam_threshold', type=float, default=0.35,
                    help='peak-normalized CAM의 soft foreground threshold')
    ap.add_argument('--soft_cam_temperature', type=float, default=0.12,
                    help='soft foreground sigmoid temperature')
    ap.add_argument('--soft_cam_dilation', type=int, default=15,
                    help='soft CAM 주변부 확장 kernel (0/1이면 비활성)')
    ap.add_argument('--soft_cam_ema_decay', type=float, default=0.8,
                    help='이전 iteration CAM mask EMA decay')
    ap.add_argument('--edge_background_weight', type=float, default=0.0,
                    help='soft CAM 외부 edge-ratio margin loss 가중치; '
                         '0이면 metric만 기록')
    ap.add_argument('--edge_background_max_ratio', type=float, default=0.65,
                    help='허용할 soft CAM 외부 edge 비율 상한')
    ap.add_argument('--cam_min_entropy', type=float, default=0.0,
                    help='CAM entropy lower bound (0이면 부모의 upper-bound 동작과 동일)')
    ap.add_argument('--cam_entropy_min_stage', type=int, default=0,
                    help='CAM entropy lower bound를 적용하기 시작할 최소 stage index')
    ap.add_argument('--cam_entropy_warmup_iters', type=int, default=0,
                    help='각 적용 stage에서 CAM entropy lower bound의 warm-up iteration 수')
    ap.add_argument('--cam_entropy_ramp_iters', type=int, default=0,
                    help='CAM entropy lower-bound loss weight의 선형 ramp iteration 수')
    ap.add_argument('--lambda_cam_area', type=float, default=0.0,
                    help='soft CAM area band loss weight')
    ap.add_argument('--cam_area_min', type=float, default=0.3,
                    help='soft CAM area ratio lower bound')
    ap.add_argument('--cam_area_max', type=float, default=0.4,
                    help='soft CAM area ratio upper bound')
    ap.add_argument('--cam_area_threshold', type=float, default=0.5,
                    help='peak-normalized CAM의 soft-mask threshold')
    ap.add_argument('--cam_area_temperature', type=float, default=0.1,
                    help='soft-mask sigmoid temperature')
    ap.add_argument('--cam_area_min_stage', type=int, default=0,
                    help='CAM area band를 적용하기 시작할 최소 stage index')
    ap.add_argument('--cam_area_warmup_iters', type=int, default=0,
                    help='최초 적용 stage에서 CAM area loss의 warm-up iteration 수')
    ap.add_argument('--cam_area_ramp_iters', type=int, default=0,
                    help='최초 적용 stage의 warm-up 후 loss weight 선형 ramp '
                         'iteration 수; '
                         '이후 stage는 full weight 유지')
    ap.add_argument('--cam_area_start_min', type=float, default=None,
                    help='target-band ramp 시작 lower bound; 미지정 시 cam_area_min')
    ap.add_argument('--cam_area_start_max', type=float, default=None,
                    help='target-band ramp 시작 upper bound; 미지정 시 cam_area_max')
    ap.add_argument('--cam_area_target_ramp_iters', type=int, default=0,
                    help='시작 area band에서 최종 band까지 선형 이동할 iteration 수')
    ap.add_argument('--cam_phase_auto_stop', action='store_true',
                    help='CAM area가 안정되면 CAM-area와 compactness를 함께 끄고 '
                         'refinement phase로 전환')
    ap.add_argument('--cam_phase_stop_min_stage', type=int, default=-1,
                    help='조건 판정을 허용할 최소 stage; -1이면 마지막 stage만 사용')
    ap.add_argument('--cam_phase_stability_window', type=int, default=300,
                    help='refinement 전환 판정에 사용할 최근 iteration window')
    ap.add_argument('--cam_phase_area_loss_threshold', type=float,
                    default=5e-4,
                    help='window 평균 CAM-area violation 상한')
    ap.add_argument('--cam_phase_in_band_ratio', type=float, default=0.9,
                    help='window 평균 샘플별 area-band 만족 비율 하한')
    ap.add_argument('--cam_phase_onehot_threshold', type=float, default=0.01,
                    help='window 평균 one-hot CE 상한')
    ap.add_argument('--cam_phase_lcc_ratio', type=float, default=0.0,
                    help='window 평균 largest connected-component 비율 하한; '
                         '0이면 전환 조건에서 비활성')
    ap.add_argument('--use_stage3_peak_metrics', action='store_true',
                    help='clean image의 target-logit stage3 Grad-CAM에서 '
                         'secondary spatial peak을 metric-only로 측정')
    ap.add_argument('--stage3_peak_metric_every', type=int, default=10,
                    help='stage3 Grad-CAM peak metric 측정 iteration 간격')
    ap.add_argument('--stage3_peak_threshold', type=float, default=0.5,
                    help='peak count에 포함할 main-peak 대비 상대 강도')
    ap.add_argument('--stage3_peak_min_distance', type=float, default=0.25,
                    help='별개 peak로 인정할 정규화 최소 Euclidean 거리')
    ap.add_argument('--use_stage3_residual_metrics', action='store_true',
                    help='measure target evidence after masking the main CAM region')
    ap.add_argument('--stage3_residual_cam_threshold', type=float, default=0.5,
                    help='relative CAM threshold for the component around its maximum')
    ap.add_argument('--stage3_residual_dilation', type=int, default=0,
                    help='expand the selected region by this many image pixels')
    ap.add_argument('--stage3_residual_mask_feather', type=int, default=7,
                    help='average-pooling kernel for the mask boundary (1 for hard edges)')
    ap.add_argument('--use_cam_anchor_grid', action='store_true',
                    help='clean CAM 무게중심을 nearest 3x3 safe anchor에 한 번 고정하고, '
                         'CAM-area ramp로 anchor compactness를 적용')
    adaptive_ns, remaining = ap.parse_known_args()

    from shapeq_generator_config import parse_args as base_parse_args

    # Combine the parsers for help while keeping their parsing rules separate.
    help_parent = ap if '-h' in remaining or '--help' in remaining else None
    args = base_parse_args(remaining, help_parent=help_parent)
    for key, val in vars(adaptive_ns).items():
        setattr(args, key, val)
    if args.shape_lowpass_size is None:
        args.shape_lowpass_size = 56 if args.dataset == 'imagenet' else 16
    if args.shape_lowpass_sizes is None:
        args.shape_lowpass_sizes = ('28,40,56' if args.dataset == 'imagenet' else '8,12,16')
    try:
        args.shape_lowpass_sizes = [
            int(value.strip())
            for value in args.shape_lowpass_sizes.split(',')
            if value.strip()
        ]
    except ValueError as exc:
        raise ValueError(
            '--shape_lowpass_sizes must be comma-separated integers') from exc
    if min(args.edge_direction_weight,
           args.edge_isolation_weight,
           args.edge_multiscale_weight,
           args.edge_background_weight) < 0:
        raise ValueError('edge contour weights must be non-negative')
    if args.batch_start < 0:
        raise ValueError('--batch_start must be non-negative')
    if args.batch_end is not None and args.batch_end <= args.batch_start:
        raise ValueError('--batch_end must be greater than --batch_start')
    if not math.isfinite(args.lambda_adv_erase) or args.lambda_adv_erase < 0:
        raise ValueError('--lambda_adv_erase must be finite and non-negative')
    if not 0 < args.cam_erase_ratio < 1:
        raise ValueError('--cam_erase_ratio must be in (0, 1)')
    if args.erase_k_max < 1:
        raise ValueError('--erase_k_max must be positive')
    if not 0 <= args.erase_conf_abs <= 1:
        raise ValueError('--erase_conf_abs must be in [0, 1]')
    if not 0 <= args.erase_conf_drop <= 1:
        raise ValueError('--erase_conf_drop must be in [0, 1]')
    if not 0 <= args.erase_round_decay <= 1:
        raise ValueError('--erase_round_decay must be in [0, 1]')
    if not math.isfinite(args.erase_margin) or args.erase_margin < 0:
        raise ValueError('--erase_margin must be finite and non-negative')
    if not 0 <= args.erase_min_stage < len(args.resolutions):
        raise ValueError('--erase_min_stage must select an existing stage')
    if args.erase_every < 1:
        raise ValueError('--erase_every must be positive')
    if not 0 <= args.erase_start_conf <= 1:
        raise ValueError('--erase_start_conf must be in [0, 1]')
    if args.save_erased_cam and not (
            args.save_cam_vis and args.use_cam_erasing and args.lambda_adv_erase > 0):
        raise ValueError('--save_erased_cam requires --save_cam_vis, '
                         '--use_cam_erasing, and a positive --lambda_adv_erase')
    if min(args.shape_margin, args.shape_part_gap,
           args.shape_broken_gap) < 0:
        raise ValueError('shape margins and gaps must be non-negative')
    if args.lambda_crop_consistency < 0:
        raise ValueError('--lambda_crop_consistency must be non-negative')
    if args.lambda_crop_consistency > 0:
        if not (args.dataset == 'imagenet'
                and args.model_name == 'resnet18'):
            raise ValueError(
                '--lambda_crop_consistency is restricted to '
                '--dataset imagenet --model_name resnet18 so the '
                'ResNet-50 recipe cannot change accidentally')
    if args.crop_consistency_min_stage < 0:
        raise ValueError('--crop_consistency_min_stage must be non-negative')
    if (args.crop_consistency_warmup_iters < 0
            or args.crop_consistency_ramp_iters < 0):
        raise ValueError(
            'crop consistency warm-up/ramp iterations must be non-negative')
    if args.crop_consistency_every <= 0:
        raise ValueError('--crop_consistency_every must be positive')
    if not (0 < args.crop_consistency_scale_min
            <= args.crop_consistency_scale_max <= 1):
        raise ValueError(
            'crop consistency scale must satisfy 0 < min <= max <= 1')
    if args.crop_consistency_temperature <= 0:
        raise ValueError('--crop_consistency_temperature must be positive')
    if not 0 <= args.crop_consistency_start_conf <= 1:
        raise ValueError('--crop_consistency_start_conf must be in [0, 1]')
    if not 0 <= args.shape_start_conf <= 1:
        raise ValueError('--shape_start_conf must be in [0, 1]')
    if not 0 < args.shape_cam_mass_fraction <= 1:
        raise ValueError('--shape_cam_mass_fraction must be in (0, 1]')
    if args.shape_cam_min_patches < 2:
        raise ValueError('--shape_cam_min_patches must be at least 2')
    if args.shape_cam_max_patches < args.shape_cam_min_patches:
        raise ValueError(
            '--shape_cam_max_patches must be >= --shape_cam_min_patches')
    if not 1 <= args.shape_lowpass_size <= args.img_size:
        raise ValueError(
            '--shape_lowpass_size must be between 1 and img_size')
    if (not args.shape_lowpass_sizes
            or any(size < 1 or size > args.img_size
                   for size in args.shape_lowpass_sizes)):
        raise ValueError(
            'every --shape_lowpass_sizes value must be between 1 and img_size')
    if args.shape_grid_size < 2:
        raise ValueError('--shape_grid_size must be at least 2')
    if (args.shape_bilateral_kernel_size < 1
            or args.shape_bilateral_kernel_size % 2 == 0):
        raise ValueError(
            '--shape_bilateral_kernel_size must be a positive odd integer')
    if (args.shape_bilateral_sigma_color <= 0
            or args.shape_bilateral_sigma_space <= 0):
        raise ValueError('bilateral sigma values must be positive')
    if (args.shape_loss_mode == 'controlled_local_shape'
            and args.no_input_normalize):
        raise ValueError(
            'controlled_local_shape requires dataset input normalization')
    if (args.shape_loss_mode == 'cam_relative_margin'
            and args.img_size % args.patch_size != 0):
        raise ValueError(
            'cam_relative_margin requires img_size divisible by patch_size')
    if (args.shape_loss_mode == 'cam_relative_margin'
            and args.shape_cam_min_patches
            > (args.img_size // args.patch_size) ** 2):
        raise ValueError(
            'shape_cam_min_patches exceeds the number of macro patches')
    if not 0 <= args.soft_cam_threshold <= 1:
        raise ValueError('--soft_cam_threshold must be in [0, 1]')
    if args.soft_cam_temperature <= 0:
        raise ValueError('--soft_cam_temperature must be positive')
    if args.soft_cam_dilation < 0:
        raise ValueError('--soft_cam_dilation must be non-negative')
    if not 0 <= args.soft_cam_ema_decay < 1:
        raise ValueError('--soft_cam_ema_decay must be in [0, 1)')
    if not 0 <= args.edge_background_max_ratio <= 1:
        raise ValueError('--edge_background_max_ratio must be in [0, 1]')
    if args.cam_min_entropy < 0:
        raise ValueError('--cam_min_entropy must be non-negative')
    if args.cam_min_entropy > args.cam_target_entropy:
        raise ValueError('--cam_min_entropy must be <= --cam_target_entropy')
    if args.cam_entropy_min_stage < 0:
        raise ValueError('--cam_entropy_min_stage must be non-negative')
    if args.cam_entropy_warmup_iters < 0 or args.cam_entropy_ramp_iters < 0:
        raise ValueError('CAM entropy warm-up/ramp iterations must be non-negative')
    if args.lambda_cam_area < 0:
        raise ValueError('--lambda_cam_area must be non-negative')
    if not 0 <= args.cam_area_min <= args.cam_area_max <= 1:
        raise ValueError('CAM area bounds must satisfy 0 <= min <= max <= 1')
    if not 0 <= args.cam_area_threshold <= 1:
        raise ValueError('--cam_area_threshold must be in [0, 1]')
    if args.cam_area_temperature <= 0:
        raise ValueError('--cam_area_temperature must be positive')
    if args.cam_area_min_stage < 0:
        raise ValueError('--cam_area_min_stage must be non-negative')
    if args.cam_area_warmup_iters < 0 or args.cam_area_ramp_iters < 0:
        raise ValueError('CAM area warm-up/ramp iterations must be non-negative')
    if args.cam_area_target_ramp_iters < 0:
        raise ValueError('--cam_area_target_ramp_iters must be non-negative')
    if ((args.cam_area_start_min is None)
            != (args.cam_area_start_max is None)):
        raise ValueError(
            '--cam_area_start_min and --cam_area_start_max must be set together')
    if args.cam_area_start_min is not None:
        if not 0 <= args.cam_area_start_min <= args.cam_area_start_max <= 1:
            raise ValueError(
                'CAM start-area bounds must satisfy 0 <= min <= max <= 1')
    if args.cam_phase_stop_min_stage < -1:
        raise ValueError('--cam_phase_stop_min_stage must be -1 or non-negative')
    if args.cam_phase_stability_window <= 0:
        raise ValueError('--cam_phase_stability_window must be positive')
    if args.cam_phase_area_loss_threshold < 0:
        raise ValueError('--cam_phase_area_loss_threshold must be non-negative')
    if not 0 <= args.cam_phase_in_band_ratio <= 1:
        raise ValueError('--cam_phase_in_band_ratio must be in [0, 1]')
    if args.cam_phase_onehot_threshold < 0:
        raise ValueError('--cam_phase_onehot_threshold must be non-negative')
    if not 0 <= args.cam_phase_lcc_ratio <= 1:
        raise ValueError('--cam_phase_lcc_ratio must be in [0, 1]')
    if args.stage3_peak_metric_every <= 0:
        raise ValueError('--stage3_peak_metric_every must be positive')
    if not 0 < args.stage3_peak_threshold <= 1:
        raise ValueError('--stage3_peak_threshold must be in (0, 1]')
    if not 0 < args.stage3_peak_min_distance <= math.sqrt(2):
        raise ValueError(
            '--stage3_peak_min_distance must be in (0, sqrt(2)]')
    if args.use_stage3_residual_metrics and not args.use_stage3_peak_metrics:
        raise ValueError('--use_stage3_residual_metrics requires --use_stage3_peak_metrics')
    if not 0 < args.stage3_residual_cam_threshold <= 1:
        raise ValueError('--stage3_residual_cam_threshold must be in (0, 1]')
    if args.stage3_residual_dilation < 0:
        raise ValueError('--stage3_residual_dilation must be non-negative')
    if args.stage3_residual_mask_feather < 1:
        raise ValueError('--stage3_residual_mask_feather must be positive')
    if args.cam_phase_auto_stop:
        if args.lambda_cam_area <= 0:
            raise ValueError(
                '--cam_phase_auto_stop requires --lambda_cam_area > 0')
        if args.lambda_cam_compact <= 0:
            raise ValueError(
                '--cam_phase_auto_stop requires --lambda_cam_compact > 0')
        if args.cam_area_min_stage < 1:
            raise ValueError(
                '--cam_phase_auto_stop seed phase requires '
                '--cam_area_min_stage >= 1')
    return args


def run(generator_cls):
    args = parse_args()
    num_batches = math.ceil(args.total_images / args.batch_size)
    batch_start = int(args.batch_start)
    batch_end = (num_batches if args.batch_end is None
                 else int(args.batch_end))
    if batch_start >= num_batches:
        raise ValueError(
            f'batch_start={batch_start} must be smaller than num_batches={num_batches}')
    if batch_end > num_batches:
        raise ValueError(
            f'batch_end={batch_end} exceeds num_batches={num_batches}')

    print(f"\n  [ShapeQ Mode]")
    print(f"  shape_min_stage={args.shape_min_stage}  "
          f"shape_warmup_iters={args.shape_warmup_iters}  "
          f"shape_ramp_iters={args.shape_ramp_iters}")
    print(f"  crop_consistency=lambda{args.lambda_crop_consistency}  "
          f"stage>={args.crop_consistency_min_stage}  "
          f"warmup/ramp={args.crop_consistency_warmup_iters}/"
          f"{args.crop_consistency_ramp_iters}  "
          f"every={args.crop_consistency_every}  "
          f"scale=[{args.crop_consistency_scale_min}, "
          f"{args.crop_consistency_scale_max}]  "
          f"temperature={args.crop_consistency_temperature}  "
          f"start_conf={args.crop_consistency_start_conf}")
    if args.shape_loss_mode == 'composition_margin':
        print(f"  shape_loss={args.shape_loss_mode}  "
              f"part_gap={args.shape_part_gap}  "
              f"broken_gap={args.shape_broken_gap}  "
              f"start_conf={args.shape_start_conf}  "
              f"ramp_once={args.shape_ramp_once}")
    else:
        print(f"  shape_loss={args.shape_loss_mode}  margin={args.shape_margin}  "
              f"start_conf={args.shape_start_conf}  "
              f"ramp_once={args.shape_ramp_once}")
    if args.shape_loss_mode == 'cam_relative_margin':
        print(f"  shape_cam_foreground=mass{args.shape_cam_mass_fraction}  "
              f"patches=[{args.shape_cam_min_patches}, "
              f"{args.shape_cam_max_patches}]  patch_size={args.patch_size}")
    elif args.shape_loss_mode == 'lowpass_margin':
        print(f"  shape_lowpass_size={args.shape_lowpass_size}  "
              f"required_target_margin={args.shape_margin}")
    elif args.shape_loss_mode == 'multiscale_lowpass_margin':
        print(f"  shape_lowpass_sizes={args.shape_lowpass_sizes}  "
              f"schedule=iteration-cycle  "
              f"required_target_margin={args.shape_margin}")
    elif args.shape_loss_mode == 'controlled_local_shape':
        print(f"  shape_controlled=bilateral-positive + "
              f"grid{args.shape_grid_size}-shuffle/rotation-negative")
        print(f"  shape_margins=positive>={args.shape_margin}  "
              f"negative<={args.shape_negative_margin}")
        print(f"  bilateral=kernel{args.shape_bilateral_kernel_size}  "
              f"sigma_color={args.shape_bilateral_sigma_color}  "
              f"sigma_space={args.shape_bilateral_sigma_space}")
    elif args.shape_loss_mode == 'composition_margin':
        print(f"  shape_composition=whole vs strongest-CAM-part + "
              f"grid{args.shape_grid_size}-shuffle/rotation-broken")
        print(f"  shape_gaps=whole-part>={args.shape_part_gap}  "
              f"whole-broken>={args.shape_broken_gap}")
    print(f"  cam_entropy_band=[{args.cam_min_entropy}, "
          f"{args.cam_target_entropy}]")
    print(f"  cam_entropy_min_stage={args.cam_entropy_min_stage}  "
          f"warmup={args.cam_entropy_warmup_iters}  "
          f"ramp={args.cam_entropy_ramp_iters}")
    print(f"  cam_area=lambda{args.lambda_cam_area}  "
          f"band=[{args.cam_area_min}, {args.cam_area_max}]  "
          f"threshold={args.cam_area_threshold}  "
          f"temperature={args.cam_area_temperature}")
    print(f"  cam_area_min_stage={args.cam_area_min_stage}  "
          f"warmup={args.cam_area_warmup_iters}  "
          f"ramp={args.cam_area_ramp_iters}  ramp_once=True")
    start_area_min = (args.cam_area_min if args.cam_area_start_min is None
                      else args.cam_area_start_min)
    start_area_max = (args.cam_area_max if args.cam_area_start_max is None
                      else args.cam_area_start_max)
    print(f"  cam_area_target=[{start_area_min}, {start_area_max}] -> "
          f"[{args.cam_area_min}, {args.cam_area_max}]  "
          f"ramp={args.cam_area_target_ramp_iters}")
    if args.cam_phase_auto_stop:
        stop_stage = ("final" if args.cam_phase_stop_min_stage < 0
                      else str(args.cam_phase_stop_min_stage))
        print(
            f"  cam_phase=seed-grow-refine  stop_min_stage={stop_stage}  "
            f"window={args.cam_phase_stability_window}  "
            f"area_loss<={args.cam_phase_area_loss_threshold}  "
            f"in_band>={args.cam_phase_in_band_ratio}  "
            f"onehot<={args.cam_phase_onehot_threshold}  "
            f"lcc>={args.cam_phase_lcc_ratio}"
        )
    print(f"  stage3_peak_metrics={args.use_stage3_peak_metrics}  "
          f"every={args.stage3_peak_metric_every}  "
          f"count_threshold={args.stage3_peak_threshold}  "
          f"min_distance={args.stage3_peak_min_distance}")
    if args.use_stage3_residual_metrics:
        print(f"  stage3_residual_metrics=True  "
              f"cam_threshold={args.stage3_residual_cam_threshold}  "
              f"dilation={args.stage3_residual_dilation}  "
              f"feather={args.stage3_residual_mask_feather}")
    print(f"  cam_anchor_grid={args.use_cam_anchor_grid}  "
          f"anchors=nearest [1/3, 1/2, 2/3]^2  "
          f"selection=clean@stage{args.cam_area_min_stage}/"
          f"iter{args.cam_area_warmup_iters}")
    print(f"  총 {args.total_images}장 생성 예정 "
          f"({num_batches} global batches x {args.batch_size}); "
          f"이 process는 batch [{batch_start}, {batch_end}) 처리")

    generator = generator_cls(args)

    for batch_idx in range(batch_start, batch_end):
        print(f"\n{'#' * 70}")
        print(f"  [ADAPTIVE] Global batch {batch_idx + 1} / {num_batches} "
              f"(local {batch_idx - batch_start + 1} / {batch_end - batch_start})")
        print(f"{'#' * 70}")
        generator.optimize(batch_idx=batch_idx)

    print(f"\n  완료! 결과: {args.output_dir}")

