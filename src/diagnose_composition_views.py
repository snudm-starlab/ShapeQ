"""Calibrate Whole-Part Composition views without regenerating images.

The diagnostic forwards existing synthetic images through the same frozen
teacher used for generation. It compares:

* masked part: a CAM-centred block remains at its original scale;
* crop part: the same block is cropped and resized to the teacher input size;
* broken view: only a CAM-centred block is shuffled/rotated, while the rest of
  the image is unchanged.

The useful setting is not the one with the largest gap. A composition loss can
only train when a meaningful fraction of samples has a gap smaller than the
required value. The summary therefore reports ``active_ratio``: the fraction
that would receive a non-zero hinge loss.
"""
import argparse
import csv
import math
import os
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorchcv.model_provider import get_model as ptcv_get_model
from torchvision.transforms import functional as TF
from torchvision.utils import save_image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SYNTHETIC_NAME = re.compile(
    r'^synthetic_class(?P<label>\d+)_img(?P<index>\d+)\.png$')


def _parse_int_list(value, name, minimum, maximum):
    try:
        values = sorted({
            int(item.strip()) for item in value.split(',') if item.strip()
        })
    except ValueError as exc:
        raise ValueError(f'{name} must be comma-separated integers') from exc
    if not values or any(item < minimum or item > maximum for item in values):
        raise ValueError(
            f'{name} values must be between {minimum} and {maximum}')
    return values


def _split_saved_grid(path, count, nrow, padding, image_size):
    """Split torchvision ``save_image(..., nrow, padding)`` output."""
    grid = Image.open(path).convert('RGB')
    # Torchvision omits grid padding for a batch with one image.
    if count == 1 and grid.size == (image_size, image_size):
        return [grid]

    expected_columns = min(nrow, count)
    expected_rows = math.ceil(count / nrow)
    expected_width = expected_columns * image_size + padding * (
        expected_columns + 1)
    expected_height = expected_rows * image_size + padding * (
        expected_rows + 1)
    if grid.size != (expected_width, expected_height):
        raise ValueError(
            f'grid size is {grid.size}, expected '
            f'{(expected_width, expected_height)} for count={count}, '
            f'nrow={nrow}, padding={padding}, image_size={image_size}')

    images = []
    for index in range(count):
        row, column = divmod(index, nrow)
        left = padding + column * (image_size + padding)
        top = padding + row * (image_size + padding)
        images.append(grid.crop((
            left, top, left + image_size, top + image_size)))
    return images


def _load_inputs(args):
    if args.input_dir is not None:
        input_dir = Path(args.input_dir)
        paths = []
        for path in sorted(input_dir.glob('synthetic_class*_img*.png')):
            match = SYNTHETIC_NAME.match(path.name)
            if match is not None:
                paths.append((int(match.group('index')), path,
                              int(match.group('label'))))
        paths.sort(key=lambda item: item[0])
        paths = paths[:args.max_images]
        if not paths:
            raise ValueError(
                f'no synthetic_class*_img*.png files found in {input_dir}')
        images = [Image.open(path).convert('RGB') for _, path, _ in paths]
        names = [path.name for _, path, _ in paths]
        inferred_labels = [label for _, _, label in paths]
    else:
        if args.target_class < 0:
            raise ValueError('--grid_image requires --target_class')
        images = _split_saved_grid(
            args.grid_image, args.grid_count, args.grid_nrow,
            args.grid_padding, args.image_size)
        images = images[:args.max_images]
        names = [f'grid_sample_{index:04d}' for index in range(len(images))]
        inferred_labels = [args.target_class] * len(images)

    if args.target_class >= 0:
        labels = [args.target_class] * len(images)
    else:
        labels = inferred_labels

    tensors = []
    for image in images:
        if image.size != (args.image_size, args.image_size):
            image = image.resize(
                (args.image_size, args.image_size), Image.BILINEAR)
        tensors.append(TF.to_tensor(image))
    pixels = torch.stack(tensors)
    return pixels, torch.tensor(labels, dtype=torch.long), names


def _normalize(pixels, mean, std):
    return (pixels - mean) / std


def _denormalize(images, mean, std):
    return (images * std + mean).clamp(0.0, 1.0)


def _target_margin(logits, labels):
    target = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    target_mask = F.one_hot(
        labels, num_classes=logits.shape[1]).to(dtype=torch.bool)
    strongest_other = logits.masked_fill(
        target_mask, float('-inf')).max(dim=1).values
    return target - strongest_other


def _cam_peak_cells(cam, grid_size):
    cell_scores = F.adaptive_avg_pool2d(
        cam.detach().clamp_min(0.0).unsqueeze(1),
        (grid_size, grid_size),
    ).flatten(1)
    return cell_scores.argmax(dim=1)


def _block_origins(peak_cells, grid_size, block_size):
    rows = torch.div(peak_cells, grid_size, rounding_mode='floor')
    columns = peak_cells.remainder(grid_size)
    offset = block_size // 2
    rows = (rows - offset).clamp(0, grid_size - block_size)
    columns = (columns - offset).clamp(0, grid_size - block_size)
    return rows, columns


def _block_mask(images, peak_cells, grid_size, block_size):
    batch, _, height, width = images.shape
    rows, columns = _block_origins(peak_cells, grid_size, block_size)
    coarse = images.new_zeros(batch, 1, grid_size, grid_size)
    for sample in range(batch):
        row = int(rows[sample].item())
        column = int(columns[sample].item())
        coarse[sample, :, row:row + block_size,
               column:column + block_size] = 1.0
    mask = F.interpolate(
        coarse, size=(height, width), mode='nearest')
    feather = max(3, min(height, width) // (grid_size * 4))
    if feather % 2 == 0:
        feather += 1
    return F.avg_pool2d(
        mask, kernel_size=feather, stride=1,
        padding=feather // 2).clamp(0.0, 1.0)


def _masked_part_view(images, peak_cells, grid_size, block_size):
    mask = _block_mask(images, peak_cells, grid_size, block_size)
    # Normalized zero is the dataset-mean neutral background.
    return images * mask


def _crop_part_view(images, peak_cells, grid_size, block_size):
    batch, _, height, width = images.shape
    rows, columns = _block_origins(peak_cells, grid_size, block_size)
    crops = []
    for sample in range(batch):
        row = int(rows[sample].item())
        column = int(columns[sample].item())
        top = round(row * height / grid_size)
        bottom = round((row + block_size) * height / grid_size)
        left = round(column * width / grid_size)
        right = round((column + block_size) * width / grid_size)
        crop = images[sample:sample + 1, :, top:bottom, left:right]
        crops.append(F.interpolate(
            crop, size=(height, width), mode='bilinear',
            align_corners=False))
    return torch.cat(crops, dim=0)


def _partial_broken_view(images, peak_cells, grid_size, block_size,
                         transform, generator):
    """Break only a CAM-centred block; preserve the rest of the image."""
    batch, channels, height, width = images.shape
    square_size = int(math.ceil(max(height, width) / grid_size) * grid_size)
    if (height, width) == (square_size, square_size):
        work = images
    else:
        work = F.interpolate(
            images, size=(square_size, square_size), mode='bilinear',
            align_corners=False)

    patch_size = square_size // grid_size
    patches = work.view(
        batch, channels, grid_size, patch_size, grid_size, patch_size)
    patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
    patches = patches.view(
        batch, channels, grid_size * grid_size, patch_size, patch_size)
    result = patches.clone()
    rows, columns = _block_origins(peak_cells, grid_size, block_size)

    for sample in range(batch):
        row = int(rows[sample].item())
        column = int(columns[sample].item())
        selected = torch.tensor([
            (row + dy) * grid_size + column + dx
            for dy in range(block_size)
            for dx in range(block_size)
        ], device=images.device, dtype=torch.long)

        if transform == 'shuffle':
            random_order = selected[torch.randperm(
                selected.numel(), device=images.device,
                generator=generator)]
            source = random_order.roll(1)
            result[sample, :, random_order] = patches[sample, :, source]
        elif transform == 'rotation':
            rotations = torch.randint(
                0, 4, (selected.numel(),), device=images.device,
                generator=generator)
            for selected_offset, patch_index in enumerate(selected):
                turns = int(rotations[selected_offset].item())
                result[sample, :, patch_index] = torch.rot90(
                    patches[sample, :, patch_index],
                    k=turns, dims=(-2, -1))
        else:
            raise ValueError(f'unknown broken transform: {transform}')

    result = result.view(
        batch, channels, grid_size, grid_size, patch_size, patch_size)
    result = result.permute(0, 1, 2, 4, 3, 5).contiguous()
    result = result.view(batch, channels, square_size, square_size)
    if result.shape[-2:] != (height, width):
        result = F.interpolate(
            result, size=(height, width), mode='bilinear',
            align_corners=False)
    return result


def _describe(view_type, mode, block_size, area_fraction,
              view_margins, gaps, required_gap):
    view_margins = view_margins.detach().float().cpu()
    gaps = gaps.detach().float().cpu()
    return {
        'view_type': view_type,
        'mode': mode,
        'block_cells': block_size,
        'area_fraction': area_fraction,
        'count': gaps.numel(),
        'mean_view_margin': view_margins.mean().item(),
        'mean_gap': gaps.mean().item(),
        'median_gap': gaps.median().item(),
        'min_gap': gaps.min().item(),
        'max_gap': gaps.max().item(),
        'active_ratio': (gaps < required_gap).float().mean().item(),
    }


def _write_tsv(path, rows, fieldnames):
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(rows, required_gap):
    print('\nComposition view calibration')
    print(f'  active means gap < required_gap({required_gap:.3f})')
    print(
        '  type    mode      block   area    view_margin   gap_mean   '
        'gap_median   active')
    for row in rows:
        print(
            f"  {row['view_type']:<7} {row['mode']:<9} "
            f"{row['block_cells']:>2}x{row['block_cells']:<2}  "
            f"{row['area_fraction']:>6.1%}  "
            f"{row['mean_view_margin']:>11.3f}  "
            f"{row['mean_gap']:>9.3f}  "
            f"{row['median_gap']:>10.3f}  "
            f"{row['active_ratio']:>6.1%}")


def _recommend(summary_rows, required_gap):
    part_rows = [row for row in summary_rows
                 if row['view_type'] == 'part']
    broken_rows = [row for row in summary_rows
                   if row['view_type'] == 'broken'
                   and row['mode'] == 'mixed']

    def choose(rows):
        viable = [row for row in rows
                  if 0.3 <= row['active_ratio'] <= 0.7]
        pool = viable if viable else rows
        return min(pool, key=lambda row: abs(row['active_ratio'] - 0.5))

    print('\nCalibration decision')
    for name, rows in (('part', part_rows), ('broken', broken_rows)):
        selected = choose(rows)
        status = ('usable' if 0.3 <= selected['active_ratio'] <= 0.7
                  else 'no 30-70% active candidate')
        print(
            f"  {name}: mode={selected['mode']} "
            f"block={selected['block_cells']}x{selected['block_cells']} "
            f"active={selected['active_ratio']:.1%} -> {status}")
    print(
        '  This selects view difficulty only; it does not prove that the '
        'composition objective improves generated shape.')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Forward-only calibration for composition views')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        '--input_dir', type=str,
        help='generator final/ directory containing individual PNGs')
    inputs.add_argument(
        '--grid_image', type=str,
        help='final_grid_batchXXXX.png; requires target_class')
    parser.add_argument('--model_name', type=str, default='resnet18')
    parser.add_argument(
        '--target_class', type=int, default=-1,
        help='-1 infers labels from individual filenames')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--max_images', type=int, default=16)
    parser.add_argument('--grid_count', type=int, default=16)
    parser.add_argument('--grid_nrow', type=int, default=8)
    parser.add_argument('--grid_padding', type=int, default=2)
    parser.add_argument('--composition_grid', type=int, default=6)
    parser.add_argument('--part_blocks', type=str, default='1,2,3,4')
    parser.add_argument('--broken_blocks', type=str, default='2,3,4,6')
    parser.add_argument('--broken_trials', type=int, default=4)
    parser.add_argument('--required_gap', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()

    if args.composition_grid < 2:
        raise ValueError('--composition_grid must be at least 2')
    args.part_blocks = _parse_int_list(
        args.part_blocks, '--part_blocks', 1, args.composition_grid)
    args.broken_blocks = _parse_int_list(
        args.broken_blocks, '--broken_blocks', 2, args.composition_grid)
    if args.max_images < 1:
        raise ValueError('max_images must be positive')
    if args.broken_trials < 1:
        raise ValueError('--broken_trials must be positive')
    if args.required_gap < 0:
        raise ValueError('--required_gap must be non-negative')
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device is not None
        else ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.output_dir, exist_ok=True)

    pixels, labels_cpu, names = _load_inputs(args)
    mean = torch.tensor(
        IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(
        IMAGENET_STD, device=device).view(1, 3, 1, 1)
    images = _normalize(pixels.to(device), mean, std)
    labels = labels_cpu.to(device)

    print(f'Loading teacher: {args.model_name} on {device}')
    model = ptcv_get_model(args.model_name, pretrained=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    modules = dict(model.named_modules())
    cam_layer_name = 'features.stage4'
    if cam_layer_name not in modules:
        raise ValueError(f'CAM layer not found: {cam_layer_name}')
    classifier = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            classifier = module
    if classifier is None:
        raise ValueError('linear classifier not found')
    captured = {'features': None}

    def hook(_module, _inputs, output):
        captured['features'] = output

    handle = modules[cam_layer_name].register_forward_hook(hook)
    part_rows = []
    broken_rows = []
    summary_rows = []
    broken_values = {block: {'margin': [], 'gap': []}
                     for block in args.broken_blocks}

    try:
        with torch.no_grad():
            whole_logits = model(images)
            features = captured['features']
            weights = classifier.weight.index_select(0, labels)
            cam = F.relu((
                features * weights.unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=1))
            peak_cells = _cam_peak_cells(cam, args.composition_grid)
            whole_margins = _target_margin(whole_logits, labels)

            for mode, view_fn in (
                    ('masked', _masked_part_view),
                    ('crop', _crop_part_view)):
                for block_size in args.part_blocks:
                    part_view = view_fn(
                        images, peak_cells, args.composition_grid,
                        block_size)
                    part_margins = _target_margin(
                        model(part_view), labels)
                    gaps = whole_margins - part_margins
                    area_fraction = (
                        block_size / args.composition_grid) ** 2
                    summary_rows.append(_describe(
                        'part', mode, block_size, area_fraction,
                        part_margins, gaps, args.required_gap))
                    for index, name in enumerate(names):
                        part_rows.append({
                            'sample': name,
                            'label': int(labels[index].item()),
                            'mode': mode,
                            'block_cells': block_size,
                            'area_fraction': area_fraction,
                            'whole_margin': whole_margins[index].item(),
                            'part_margin': part_margins[index].item(),
                            'part_gap': gaps[index].item(),
                            'loss_active': int(
                                gaps[index].item() < args.required_gap),
                        })
                    save_image(
                        _denormalize(part_view, mean, std).cpu(),
                        os.path.join(
                            args.output_dir,
                            f'part_{mode}_block{block_size}.png'),
                        nrow=8, padding=2)

            for transform_index, transform in enumerate(
                    ('shuffle', 'rotation')):
                for block_size in args.broken_blocks:
                    trial_margins = []
                    trial_gaps = []
                    for trial in range(args.broken_trials):
                        generator = torch.Generator(device=device)
                        generator.manual_seed(
                            args.seed + transform_index * 100003
                            + block_size * 1009 + trial)
                        broken_view = _partial_broken_view(
                            images, peak_cells, args.composition_grid,
                            block_size, transform, generator)
                        broken_margins = _target_margin(
                            model(broken_view), labels)
                        gaps = whole_margins - broken_margins
                        trial_margins.append(broken_margins)
                        trial_gaps.append(gaps)
                        for index, name in enumerate(names):
                            broken_rows.append({
                                'sample': name,
                                'label': int(labels[index].item()),
                                'mode': transform,
                                'block_cells': block_size,
                                'area_fraction': (
                                    block_size
                                    / args.composition_grid) ** 2,
                                'trial': trial,
                                'whole_margin': whole_margins[index].item(),
                                'broken_margin': broken_margins[index].item(),
                                'broken_gap': gaps[index].item(),
                                'loss_active': int(
                                    gaps[index].item()
                                    < args.required_gap),
                            })
                        if trial == 0:
                            save_image(
                                _denormalize(
                                    broken_view, mean, std).cpu(),
                                os.path.join(
                                    args.output_dir,
                                    f'broken_{transform}_block'
                                    f'{block_size}.png'),
                                nrow=8, padding=2)

                    margins_all = torch.cat(trial_margins)
                    gaps_all = torch.cat(trial_gaps)
                    area_fraction = (
                        block_size / args.composition_grid) ** 2
                    summary_rows.append(_describe(
                        'broken', transform, block_size, area_fraction,
                        margins_all, gaps_all, args.required_gap))
                    broken_values[block_size]['margin'].append(margins_all)
                    broken_values[block_size]['gap'].append(gaps_all)

            for block_size in args.broken_blocks:
                summary_rows.append(_describe(
                    'broken', 'mixed', block_size,
                    (block_size / args.composition_grid) ** 2,
                    torch.cat(broken_values[block_size]['margin']),
                    torch.cat(broken_values[block_size]['gap']),
                    args.required_gap))
    finally:
        handle.remove()

    _write_tsv(
        os.path.join(args.output_dir, 'part_metrics.tsv'),
        part_rows,
        ['sample', 'label', 'mode', 'block_cells', 'area_fraction',
         'whole_margin', 'part_margin', 'part_gap', 'loss_active'])
    _write_tsv(
        os.path.join(args.output_dir, 'broken_metrics.tsv'),
        broken_rows,
        ['sample', 'label', 'mode', 'block_cells', 'area_fraction',
         'trial', 'whole_margin', 'broken_margin', 'broken_gap',
         'loss_active'])
    _write_tsv(
        os.path.join(args.output_dir, 'summary.tsv'),
        summary_rows,
        ['view_type', 'mode', 'block_cells', 'area_fraction', 'count',
         'mean_view_margin', 'mean_gap', 'median_gap', 'min_gap',
         'max_gap', 'active_ratio'])
    _print_summary(summary_rows, args.required_gap)
    _recommend(summary_rows, args.required_gap)
    print(f'\nSaved diagnostics: {args.output_dir}')


if __name__ == '__main__':
    main()
