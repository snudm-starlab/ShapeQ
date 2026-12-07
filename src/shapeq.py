"""Generate a class-balanced synthetic image set with ShapeQ."""

import argparse
from pathlib import Path

from shapeq_generator_config import PROFILES


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def stage_values(value):
    try:
        return tuple(positive_int(item) for item in value.split(','))
    except (ValueError, argparse.ArgumentTypeError) as error:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers') from error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=PROFILES, default='imagenet')
    parser.add_argument('--model_name', help='teacher architecture for the selected dataset')
    parser.add_argument('--teacher_checkpoint', type=Path, help='path to local teacher weights')
    parser.add_argument('--images_per_class', type=positive_int, required=True,
                        help='number of images to generate for every class')
    parser.add_argument('--batch_size', type=positive_int, default=20,
                        help='maximum images optimized together (default: 20)')
    parser.add_argument('--resolutions', type=stage_values, help='latent resolutions for each stage')
    parser.add_argument('--iters_per_stage', type=stage_values, help='optimization steps for each stage')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    parser.add_argument('--output_dir', type=Path, default=Path('outputs/shapeq'),
                        help='run directory for final PNGs (default: outputs/shapeq)')
    args = parser.parse_args(argv)

    profile = PROFILES[args.dataset]
    args.model_name = args.model_name or profile.models[0]
    if args.model_name not in profile.models:
        parser.error(f'{args.dataset} supports these teachers: {", ".join(profile.models)}')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    args.resolutions = args.resolutions or profile.resolutions
    args.iters_per_stage = args.iters_per_stage or profile.iterations
    if len(args.resolutions) < 2 or len(args.resolutions) != len(args.iters_per_stage):
        parser.error('provide at least two stages with one iteration count per resolution')
    if args.resolutions[0] < 2 or any(
            left >= right for left, right in zip(args.resolutions, args.resolutions[1:])):
        parser.error('--resolutions must be strictly increasing and start at 2 or greater')
    if args.resolutions[-1] != profile.resolutions[-1]:
        parser.error(f'the final latent resolution must be {profile.resolutions[-1]} for {args.dataset}')
    return args


def main():
    args = parse_args()
    from shapeq_generator_core import ShapeQGenerator

    generator = ShapeQGenerator(args)
    total = generator.profile.num_classes * args.images_per_class
    batches = (total + args.batch_size - 1) // args.batch_size
    final_dir = args.output_dir / 'final'
    try:
        final_dir.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f'Output directory already exists: {final_dir}. Choose a new --output_dir.')

    print(f'Generating {total} images across {generator.profile.num_classes} classes '
          f'with {args.model_name} on {generator.device}')
    for batch_idx in range(batches):
        print(f'Batch {batch_idx + 1}/{batches}', flush=True)
        generator.generate_batch(batch_idx, final_dir)
    print(f'Saved {total} images to {final_dir}')


if __name__ == '__main__':
    main()
