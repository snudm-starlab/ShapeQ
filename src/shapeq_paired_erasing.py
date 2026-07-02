"""
Paired Erasing 비교 생성기 (한 프로세스에서 erasing on/off 동시 비교)

별도 프로세스로 no_erase / with_erase를 각각 돌리면, --seed가 같아도
cross-process 비결정성 + 독립 trajectory 때문에 객체가 생기는 위치 자체가
달라져 CAM heatmap 비교가 무의미해진다.

이 스크립트는 CoarseToFineGenerator.optimize_paired()를 호출하여,
동일한 초기 latent에서 출발한 두 latent를 lockstep으로 최적화한다:
    - 매 iteration 동일 RNG(jitter 등)를 두 update에 적용
    - A에는 erasing gradient 미적용, B에만 적용
    => 두 결과의 유일한 차이가 erasing이 되어, 같은 위치에서 갈라진다.

인자 파서는 --stage_mode로 선택한다 (기본 twostage):
    --stage_mode twostage   -> 2-stage wrapper의 parse_args 재사용
                               (--coarse_resolution/--coarse_iters/--fine_iters)
    --stage_mode multistage -> N-stage wrapper의 parse_args 재사용
                               (--resolutions/--iters_per_stage, CSV)

optimize_paired는 self.stages를 N개로 일반 처리하므로 stage 수와 무관하게 동작한다.
결과는 --output_dir 아래 no_erase/ 와 with_erase/ 로 저장되어,
scripts/erasing_ab/compare.py 로 바로 비교 가능하다.

사용 예:
    # 2-stage
    python shapeq_paired_erasing.py --stage_mode twostage \
        --dataset imagenet --model_name resnet50 \
        --target_class 281 --batch_size 8 --total_images 8 \
        --seed 0 --save_cam_vis \
        --output_dir ./outputs/erasing_ab/resnet50_cls281_seed0

    # multistage (4-stage)
    python shapeq_paired_erasing.py --stage_mode multistage \
        --dataset imagenet --model_name resnet50 \
        --resolutions 28,56,112,224 --iters_per_stage 1500,2000,2500,3000 \
        --target_class 281 --batch_size 8 --total_images 8 \
        --seed 0 --save_cam_vis \
        --output_dir ./outputs/erasing_ab/resnet50_cls281_seed0_multi
"""
import math
import sys

from shapeq_coarse2fine_advanced4 import CoarseToFineGenerator


def _select_parse_args():
    """--stage_mode를 sys.argv에서 떼어내고 해당 wrapper의 parse_args를 반환.

    --stage_mode는 wrapper의 parser가 모르는 인자이므로, 그쪽 parse_args를
    부르기 전에 argv에서 제거해야 한다.
    """
    mode = 'twostage'
    if '--stage_mode' in sys.argv:
        i = sys.argv.index('--stage_mode')
        mode = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    elif any(a.startswith('--stage_mode=') for a in sys.argv):
        for j, a in enumerate(sys.argv):
            if a.startswith('--stage_mode='):
                mode = a.split('=', 1)[1]
                del sys.argv[j]
                break

    if mode == 'multistage':
        from shapeq_coarse2fine_multistage import parse_args
    elif mode == 'twostage':
        from shapeq_coarse2fine_twostage import parse_args
    else:
        raise SystemExit(f"--stage_mode는 twostage 또는 multistage여야 합니다 (받음: {mode})")
    print(f"  [stage_mode] {mode} wrapper의 parse_args 사용")
    return parse_args


def main():
    parse_args = _select_parse_args()
    args = parse_args()

    if getattr(args, 'seed', None) is None:
        print("\n  [강력 권장] paired 비교에는 --seed 를 지정하세요. "
              "초기 latent를 고정해야 A/B가 같은 지점에서 출발합니다.\n")
    if not getattr(args, 'save_cam_vis', False):
        print("  [안내] --save_cam_vis 를 켜야 CAM heatmap/erased/mask가 저장됩니다.")

    num_batches = math.ceil(args.total_images / args.batch_size)

    print(f"\n  [Paired Erasing Mode]")
    print(f"  no_erase(A) / with_erase(B)를 한 프로세스에서 lockstep 비교")
    print(f"  출력: {args.output_dir}/{{no_erase,with_erase}}/")
    print(f"  총 {args.total_images}장 x 2 branch "
          f"({num_batches} batches x {args.batch_size})")

    generator = CoarseToFineGenerator(args)

    for batch_idx in range(num_batches):
        print(f"\n{'#' * 70}")
        print(f"  [PAIRED] Batch {batch_idx + 1} / {num_batches}")
        print(f"{'#' * 70}")
        generator.optimize_paired(batch_idx=batch_idx)

    print(f"\n  완료! 결과: {args.output_dir}/no_erase , {args.output_dir}/with_erase")
    print(f"  비교 빌드: python scripts/erasing_ab/compare.py "
          f"--exp_root {args.output_dir}")


if __name__ == '__main__':
    main()
