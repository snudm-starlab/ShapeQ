#!/usr/bin/env python3
"""Post-hoc shape diagnostics for generated individual images.

The script does not optimize images or assign semantic A/B/C/D grades.  It
compares human grades with stage3 Grad-CAM, the true classifier-input CAM, the
legacy generator last-conv CAM, and patch-occlusion sensitivity.

Run from ``ShapeQ``; see ``--help`` for all options.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorchcv.model_provider import get_model as ptcv_get_model


NORMALIZATION = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "cifar10": ([0.49139968, 0.48215827, 0.44653124],
                 [0.24703233, 0.24348505, 0.26158768]),
    "cifar100": ([0.50705882, 0.48666667, 0.44078431],
                  [0.26745098, 0.25568627, 0.27607843]),
}

CSV_FIELDS = [
    "source", "image", "target_class", "predicted_class", "target_logit",
    "target_probability", "cam_height", "cam_width", "cam_centroid_x",
    "cam_centroid_y", "cam_border_mass", "cam_bbox_x0", "cam_bbox_y0",
    "cam_bbox_x1", "cam_bbox_y1", "cam_bbox_touches_border",
    "surrogate_cam_border_mass", "surrogate_cam_bbox_touches_border",
    "true_surrogate_cam_cosine",
    "occlusion_positive_cells", "occlusion_effective_cells",
    "occlusion_top1_share", "occlusion_spatial_variance",
    "occlusion_max_logit_drop", "occlusion_mean_positive_drop",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-scale CAM and occlusion diagnostics (no optimization)."
    )
    parser.add_argument("--image_dirs", nargs="+", required=True,
                        help="Generator final/ directories with individual PNGs.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="resnet50")
    parser.add_argument("--dataset", choices=sorted(NORMALIZATION),
                        default="imagenet")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--target_class", type=int, default=None,
                        help="If omitted, infer classNNNN from each filename.")
    parser.add_argument("--gradcam_layer", default="features.stage3")
    parser.add_argument("--classifier_feature_layer", default="features.stage4",
                        help="Feature map fed to GAP/Linear for standard CAM.")
    parser.add_argument("--pattern", default="synthetic_class*_img*.png")
    parser.add_argument("--max_images", type=int, default=0,
                        help="Per-directory limit; 0 means all.")
    parser.add_argument("--occlusion_patch", type=int, default=32)
    parser.add_argument("--occlusion_stride", type=int, default=32)
    parser.add_argument("--occlusion_batch_size", type=int, default=16)
    parser.add_argument("--cam_threshold", type=float, default=0.5,
                        help="Relative threshold used only for CAM bbox.")
    parser.add_argument("--border_width", type=int, default=1,
                        help="Native CAM cells used for border mass.")
    parser.add_argument("--overlay_alpha", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"),
                        default="auto")
    args = parser.parse_args()
    if args.img_size <= 0 or args.max_images < 0:
        parser.error("img_size must be positive and max_images non-negative")
    if min(args.occlusion_patch, args.occlusion_stride,
           args.occlusion_batch_size, args.border_width) <= 0:
        parser.error("occlusion and border parameters must be positive")
    if not 0 <= args.cam_threshold <= 1 or not 0 <= args.overlay_alpha <= 1:
        parser.error("cam_threshold and overlay_alpha must be in [0, 1]")
    return args


def select_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def find_last(model, module_type):
    found = [(name, module) for name, module in model.named_modules()
             if isinstance(module, module_type)]
    if not found:
        raise ValueError(f"No {module_type.__name__} in model")
    return found[-1]


class FeatureCapture:
    def __init__(self, model, gradcam_layer, classifier_feature_layer):
        modules = dict(model.named_modules())
        for requested, suffix in ((gradcam_layer, "stage3"),
                                  (classifier_feature_layer, "stage4")):
            if requested not in modules:
                candidates = [name for name in modules if name.endswith(suffix)]
                raise ValueError(f"Missing layer {requested!r}; candidates={candidates}")
        self.last_conv_name, last_conv = find_last(model, nn.Conv2d)
        self.last_linear_name, self.classifier = find_last(model, nn.Linear)
        self.gradcam_activation = None
        self.classifier_activation = None
        self.last_conv_activation = None
        self.handles = [
            modules[gradcam_layer].register_forward_hook(self._capture_stage),
            modules[classifier_feature_layer].register_forward_hook(
                self._capture_classifier_feature),
            last_conv.register_forward_hook(self._capture_last),
        ]

    def _capture_stage(self, _module, _inputs, output):
        self.gradcam_activation = output

    def _capture_last(self, _module, _inputs, output):
        self.last_conv_activation = output

    def _capture_classifier_feature(self, _module, _inputs, output):
        self.classifier_activation = output

    def clear(self):
        self.gradcam_activation = None
        self.classifier_activation = None
        self.last_conv_activation = None

    def close(self):
        for handle in self.handles:
            handle.remove()


def discover_images(directory, pattern, limit):
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = sorted(p for p in root.glob(pattern)
                   if p.is_file() and "grid" not in p.name.lower())
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No images matching {pattern!r} in {root}")
    return root, paths


def infer_class(path, explicit):
    if explicit is not None:
        return explicit
    match = re.search(r"class(\d+)", path.name)
    if not match:
        raise ValueError(f"Cannot infer class from {path.name}; use --target_class")
    return int(match.group(1))


def unique_source_label(root, used):
    base = root.parent.name if root.name == "final" else root.name
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("_") or "images"
    label, suffix = base, 2
    while label in used:
        label, suffix = f"{base}_{suffix}", suffix + 1
    used.add(label)
    return label


def load_image(path, size, mean, std, device):
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    pil = Image.open(path).convert("RGB").resize((size, size), resampling)
    rgb = np.asarray(pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
    return pil, rgb, (tensor - mean) / std


def normalize_map(value):
    value = torch.nan_to_num(value.detach())
    flat = value.flatten(1)
    low = flat.min(1).values[:, None, None]
    high = flat.max(1).values[:, None, None]
    return (value - low) / (high - low + 1e-8)


def compute_cams(model, capture, image, target):
    capture.clear()
    model.zero_grad(set_to_none=True)
    grad_input = image.detach().requires_grad_(True)
    logits = model(grad_input)
    if not 0 <= target < logits.shape[1]:
        raise ValueError(f"target {target} outside [0, {logits.shape[1] - 1}]")
    if (capture.gradcam_activation is None
            or capture.classifier_activation is None
            or capture.last_conv_activation is None):
        raise RuntimeError("Feature hook did not run")
    gradient = torch.autograd.grad(
        logits[:, target].sum(), capture.gradcam_activation
    )[0]
    weights = gradient.mean((2, 3), keepdim=True)
    gradcam = F.relu((weights * capture.gradcam_activation).sum(1))
    class_weights = capture.classifier.weight[target].view(1, -1, 1, 1)
    if (class_weights.shape[1] != capture.classifier_activation.shape[1]
            or class_weights.shape[1] != capture.last_conv_activation.shape[1]):
        raise ValueError(
            "CAM channels do not match classifier input features: "
            f"stage4={capture.classifier_activation.shape[1]}, "
            f"last_conv={capture.last_conv_activation.shape[1]}, "
            f"classifier={class_weights.shape[1]}"
        )
    true_cam = F.relu((capture.classifier_activation * class_weights).sum(1))
    surrogate_cam = F.relu((capture.last_conv_activation * class_weights).sum(1))
    return (
        logits.detach(), normalize_map(gradcam),
        normalize_map(true_cam), true_cam.detach(),
        normalize_map(surrogate_cam), surrogate_cam.detach(),
    )


def positions(length, patch, stride):
    patch = min(patch, length)
    result = list(range(0, length - patch + 1, stride))
    if not result or result[-1] != length - patch:
        result.append(length - patch)
    return result, patch


@torch.no_grad()
def compute_occlusion(model, image, target, patch, stride, batch_size):
    _, _, height, width = image.shape
    ys, patch_h = positions(height, patch, stride)
    xs, patch_w = positions(width, patch, stride)
    baseline = model(image)[0, target]
    variants = []
    for y in ys:
        for x in xs:
            variant = image[0].clone()
            variant[:, y:y + patch_h, x:x + patch_w] = 0.0
            variants.append(variant)
    scores = []
    for start in range(0, len(variants), batch_size):
        scores.append(model(torch.stack(variants[start:start + batch_size]))[:, target])
    drops = (baseline - torch.cat(scores)).view(len(ys), len(xs))
    positive = F.relu(drops)
    total = positive.sum()
    if total.item() > 0:
        prob = positive / total
        effective = torch.exp(-(prob * torch.log(prob + 1e-8)).sum()).item()
        top1 = prob.max().item()
        yc = torch.tensor([(y + patch_h / 2) / height for y in ys],
                          device=image.device)[:, None]
        xc = torch.tensor([(x + patch_w / 2) / width for x in xs],
                          device=image.device)[None, :]
        mean_y, mean_x = (prob * yc).sum(), (prob * xc).sum()
        variance = (prob * ((yc - mean_y) ** 2 + (xc - mean_x) ** 2)).sum().item()
        mean_positive = positive[positive > 0].mean().item()
    else:
        effective = top1 = variance = mean_positive = 0.0
    heat = normalize_map(positive[None])[0]
    heat = F.interpolate(heat[None, None], (height, width), mode="bilinear",
                         align_corners=False)[0, 0]
    metrics = {
        "occlusion_positive_cells": int((positive > 0).sum().item()),
        "occlusion_effective_cells": effective,
        "occlusion_top1_share": top1,
        "occlusion_spatial_variance": variance,
        "occlusion_max_logit_drop": positive.max().item(),
        "occlusion_mean_positive_drop": mean_positive,
    }
    return drops.detach(), heat.detach(), metrics, ys, xs


def cam_geometry(cam, threshold, border_width):
    height, width = cam.shape
    total = cam.sum()
    prob = cam / total if total.item() > 0 else torch.zeros_like(cam)
    ys = torch.linspace(0, 1, height, device=cam.device)[:, None]
    xs = torch.linspace(0, 1, width, device=cam.device)[None, :]
    centroid_y = (prob * ys).sum().item() if total.item() > 0 else 0.5
    centroid_x = (prob * xs).sum().item() if total.item() > 0 else 0.5
    bw = min(border_width, max(1, min(height, width) // 2))
    border = torch.zeros_like(cam, dtype=torch.bool)
    border[:bw] = border[-bw:] = True
    border[:, :bw] = border[:, -bw:] = True
    active = (cam >= threshold * cam.max()).nonzero()
    if active.numel() and cam.max().item() > 0:
        y0 = int(active[:, 0].min().item())
        y1 = int(active[:, 0].max().item())
        x0 = int(active[:, 1].min().item())
        x1 = int(active[:, 1].max().item())
        touches = x0 == 0 or y0 == 0 or x1 == width - 1 or y1 == height - 1
    else:
        x0 = y0 = x1 = y1 = -1
        touches = False
    return {
        "cam_height": height, "cam_width": width,
        "cam_centroid_x": centroid_x, "cam_centroid_y": centroid_y,
        "cam_border_mass": prob[border].sum().item(),
        "cam_bbox_x0": x0, "cam_bbox_y0": y0,
        "cam_bbox_x1": x1, "cam_bbox_y1": y1,
        "cam_bbox_touches_border": int(touches),
    }


def cam_cosine(first, second):
    first = first.flatten().float()
    second = second.flatten().float()
    if first.norm().item() == 0 or second.norm().item() == 0:
        return 0.0
    return F.cosine_similarity(first[None], second[None]).item()


def colorize(array):
    x = np.clip(array.astype(np.float32), 0, 1)
    red = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack((red, green, blue), -1)


def overlay(rgb, heat, alpha):
    result = (1 - alpha) * rgb + alpha * colorize(heat)
    return Image.fromarray(np.uint8(np.clip(result, 0, 1) * 255))


def labeled(image, text):
    canvas = Image.new("RGB", (image.width, image.height + 22), "black")
    canvas.paste(image, (0, 22))
    ImageDraw.Draw(canvas).text((4, 5), text, fill="white")
    return canvas


def diagnostic_row(pil, rgb, gradcam, true_cam, surrogate_cam, occlusion,
                   title, alpha):
    height, width = rgb.shape[:2]
    def resize(array):
        tensor = torch.from_numpy(array)[None, None]
        return F.interpolate(tensor, (height, width), mode="bilinear",
                             align_corners=False)[0, 0].numpy()
    panels = [
        labeled(pil, title),
        labeled(overlay(rgb, resize(gradcam), alpha), "Grad-CAM stage3"),
        labeled(overlay(rgb, resize(true_cam), alpha), "CAM stage4 (true)"),
        labeled(overlay(rgb, resize(surrogate_cam), alpha),
                "CAM last conv (legacy)"),
        labeled(overlay(rgb, occlusion, alpha), "Occlusion logit drop"),
    ]
    gap = 2
    row = Image.new("RGB", (sum(p.width for p in panels)
                            + gap * (len(panels) - 1),
                            panels[0].height), (32, 32, 32))
    x = 0
    for panel in panels:
        row.paste(panel, (x, 0))
        x += panel.width + gap
    return row


def stack_rows(rows):
    gap = 2
    canvas = Image.new("RGB", (max(r.width for r in rows),
                               sum(r.height for r in rows) + gap * (len(rows) - 1)),
                       (32, 32, 32))
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height + gap
    return canvas


def analyze_one(model, capture, path, source, args, mean, std, device):
    target = infer_class(path, args.target_class)
    pil, rgb, image = load_image(path, args.img_size, mean, std, device)
    (logits, gradcam, true_cam, true_cam_raw,
     surrogate_cam, surrogate_cam_raw) = compute_cams(
        model, capture, image, target)
    probability = torch.softmax(logits, 1)[0, target].item()
    predicted = int(logits.argmax(1).item())
    drops, occ_heat, occ_metrics, ys, xs = compute_occlusion(
        model, image, target, args.occlusion_patch, args.occlusion_stride,
        args.occlusion_batch_size)
    true_geometry = cam_geometry(
        true_cam_raw[0], args.cam_threshold, args.border_width)
    surrogate_geometry = cam_geometry(
        surrogate_cam_raw[0], args.cam_threshold, args.border_width)
    row = {
        "source": source, "image": path.name, "target_class": target,
        "predicted_class": predicted, "target_logit": logits[0, target].item(),
        "target_probability": probability,
        **true_geometry,
        "surrogate_cam_border_mass": surrogate_geometry["cam_border_mass"],
        "surrogate_cam_bbox_touches_border":
            surrogate_geometry["cam_bbox_touches_border"],
        "true_surrogate_cam_cosine": cam_cosine(
            true_cam_raw[0], surrogate_cam_raw[0]),
        **occ_metrics,
    }
    visual = diagnostic_row(
        pil, rgb, gradcam[0].cpu().numpy(), true_cam[0].cpu().numpy(),
        surrogate_cam[0].cpu().numpy(), occ_heat.cpu().numpy(),
        f"{path.name} p={probability:.3f} pred={predicted}",
        args.overlay_alpha)
    raw = {
        "gradcam_stage3": gradcam[0].cpu().numpy(),
        "cam_stage4": true_cam[0].cpu().numpy(),
        "cam_stage4_raw": true_cam_raw[0].cpu().numpy(),
        "cam_last_conv_legacy": surrogate_cam[0].cpu().numpy(),
        "cam_last_conv_legacy_raw": surrogate_cam_raw[0].cpu().numpy(),
        "occlusion_logit_drop": drops.cpu().numpy(),
        "occlusion_heat": occ_heat.cpu().numpy(),
        "occlusion_y": np.asarray(ys), "occlusion_x": np.asarray(xs),
    }
    return row, visual, raw


def main():
    args = parse_args()
    device = select_device(args.device)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nLoading teacher: {args.model_name}")
    model = ptcv_get_model(args.model_name, pretrained=True).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    capture = FeatureCapture(
        model, args.gradcam_layer, args.classifier_feature_layer)
    print(
        f"Grad-CAM={args.gradcam_layer}; "
        f"true CAM={args.classifier_feature_layer}; "
        f"legacy CAM={capture.last_conv_name}"
    )
    mean_values, std_values = NORMALIZATION[args.dataset]
    mean = torch.tensor(mean_values, device=device)[None, :, None, None]
    std = torch.tensor(std_values, device=device)[None, :, None, None]
    rows, used = [], set()
    try:
        for directory in args.image_dirs:
            root, paths = discover_images(directory, args.pattern, args.max_images)
            source = unique_source_label(root, used)
            source_dir, maps_dir = output / source, output / source / "maps"
            source_dir.mkdir(parents=True, exist_ok=True)
            maps_dir.mkdir(parents=True, exist_ok=True)
            visuals = []
            print(f"\n[{source}] {len(paths)} images")
            for index, path in enumerate(paths):
                row, visual, raw = analyze_one(
                    model, capture, path, source, args, mean, std, device)
                rows.append(row)
                visuals.append(visual)
                stem = f"{index:03d}_{path.stem}"
                visual.save(source_dir / f"{stem}_diagnostic.png")
                np.savez_compressed(maps_dir / f"{stem}_maps.npz", **raw)
                print(f"  {index + 1:>2}/{len(paths)} {path.name}: "
                      f"p={row['target_probability']:.3f} "
                      f"border={row['cam_border_mass']:.3f} "
                      f"occ_eff={row['occlusion_effective_cells']:.2f}")
            stack_rows(visuals).save(source_dir / "diagnostic_overview.png")
    finally:
        capture.close()
    with (output / "diagnostics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    config = vars(args).copy()
    config.update({
        "device_used": str(device), "last_conv_layer": capture.last_conv_name,
        "classifier_layer": capture.last_linear_name,
    })
    with (output / "diagnostic_config.json").open("w", encoding="utf-8") as fp:
        json.dump(config, fp, indent=2, ensure_ascii=False)
    print(f"\nDone: {len(rows)} images\nCSV: {output / 'diagnostics.csv'}")


if __name__ == "__main__":
    main()
