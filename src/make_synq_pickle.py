#!/usr/bin/env python3
"""Export labeled ShapeQ images as normalized SynQ pickle shards.

SynQ expects paired image and label pickles. Each pickle contains a list of
arrays, either RGB float32 data in NCHW order or int64 class labels. Images
are scaled to [0, 1] and normalized with the selected dataset's mean and
standard deviation. Labels come from ShapeQ filenames or numeric class
directories.
"""

import argparse
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASET_STATS = {
    "cifar10":  ([0.49139968, 0.48215827, 0.44653124],
                 [0.24703233, 0.24348505, 0.26158768]),
    "cifar100": ([0.50705882, 0.48666667, 0.44078431],
                 [0.26745098, 0.25568627, 0.27607843]),
    "imagenet": ([0.485, 0.456, 0.406],
                 [0.229, 0.224, 0.225]),
}
DATASET_CLASSES = {"cifar10": 10, "cifar100": 100, "imagenet": 1000}

# ShapeQ flat naming: synthetic_class{label:04d}_img{idx:06d}.png
_FLAT_PATTERN = re.compile(r"class[_]?(\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build SynQ-style normalized float32 pickles from ShapeQ PNGs",
    )
    p.add_argument("--image_root", type=Path, action="append", required=True,
                   help="Image directory (flat ShapeQ output or class subdirs). "
                        "Repeat to export from multiple directories.")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="Path to a new directory for the pickle shards")
    p.add_argument("--prefix", type=str, required=True,
                   help="Filename prefix matching your hocon. "
                        "Files become <prefix>_data_shard{i}.pickle / "
                        "<prefix>_label_shard{i}.pickle. "
                        "e.g. 'shapeq_cifar100' -> shapeq_cifar100_data_shard1.pickle")
    p.add_argument("--dataset", type=str, required=True,
                   choices=list(DATASET_STATS.keys()),
                   help="Selects mean/std for SynQ-normalization")
    p.add_argument("--shards", type=int, default=4,
                   help="Number of output shards. SynQ DirectDataset hard-codes "
                        "range(1, 5), so keep 4 unless you also patch SynQ.")
    p.add_argument("--size", type=int, default=0,
                   help="Resize to size x size. 0 = keep source resolution. "
                        "CIFAR teachers expect 32, ImageNet teachers expect 224.")
    p.add_argument("--interp", type=str, default="bilinear",
                   choices=["nearest", "bilinear", "bicubic", "lanczos"],
                   help="PIL interpolation when --size triggers resize")
    p.add_argument("--mean", type=float, nargs=3, default=None,
                   help="Override per-channel mean (3 values, [0,1] scale)")
    p.add_argument("--std", type=float, nargs=3, default=None,
                   help="Override per-channel std (3 values, [0,1] scale)")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed for deterministic shuffling before sharding")
    p.add_argument("--no_shuffle", action="store_true",
                   help="Skip shuffling (preserve filename order)")
    args = p.parse_args()
    if args.shards < 1:
        p.error("--shards must be positive")
    if args.size < 0 or args.seed < 0:
        p.error("--size and --seed must be non-negative")
    if (not args.prefix or Path(args.prefix).name != args.prefix
            or "\\" in args.prefix or args.prefix in {".", ".."}):
        p.error("--prefix must be a filename stem")
    return args


def get_interp(name: str) -> int:
    # Older Pillow versions expose the interpolation constants on Image.
    resampling = getattr(Image, "Resampling", Image)
    return {
        "nearest":  resampling.NEAREST,
        "bilinear": resampling.BILINEAR,
        "bicubic":  resampling.BICUBIC,
        "lanczos":  resampling.LANCZOS,
    }[name]


def collect_samples(root: Path) -> List[Tuple[Path, int]]:
    """Return [(path, label), ...]. Auto-detects flat vs ImageFolder layout."""
    subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]

    if subdirs:
        # Read the numeric class ID from each subdirectory name.
        samples: List[Tuple[Path, int]] = []
        for d in subdirs:
            m = re.search(r"\d+", d.name)
            if m is None:
                raise RuntimeError(
                    f"Subdir '{d.name}' has no numeric class id. "
                    f"Use a name like 'class_0042' or '42'."
                )
            label = int(m.group(0))
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    samples.append((p, label))
        if not samples:
            raise RuntimeError(f"No images found under subdirs of: {root}")
        return samples

    # Flat layout: parse label from filename
    samples = []
    skipped = 0
    for p in sorted(root.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in VALID_EXTS):
            continue
        m = _FLAT_PATTERN.search(p.name)
        if m is None:
            # Skip previews and grids without a class ID.
            skipped += 1
            continue
        samples.append((p, int(m.group(1))))

    if skipped:
        print(f"[Info] skipped {skipped} images without a class ID")
    if not samples:
        raise RuntimeError(
            f"No 'class<digits>' images found in: {root}. "
            "Use filenames such as synthetic_class0042_img000123.png."
        )
    return samples


def load_and_normalize(path: Path, size: int, interp: int,
                       mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """PNG -> float32 (C, H, W) in dataset-normalized space."""
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
        if size > 0 and image.size != (size, size):
            image = image.resize((size, size), resample=interp)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            normalized = (pixels - mean) / std
    except (OSError, ValueError, FloatingPointError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot convert image {path}: {exc}") from exc
    return normalized.transpose(2, 0, 1)


def chunk_indices(n: int, k: int) -> List[Tuple[int, int]]:
    """Split n items into k contiguous balanced chunks."""
    if not 1 <= k <= n:
        raise ValueError(f"Cannot split {n} images into {k} nonempty shards.")
    bounds = []
    start = 0
    for i in range(k):
        end = start + (n - start + (k - i) - 1) // (k - i)
        bounds.append((start, end))
        start = end
    return bounds


def reduce_array(array: np.ndarray) -> tuple:
    contiguous = np.ascontiguousarray(array)
    return np.ndarray, (contiguous.shape, contiguous.dtype, pickle.PickleBuffer(contiguous))


def write_array(path: Path, array: np.ndarray) -> None:
    with path.open("wb") as handle:
        # Use NumPy's public constructor so older SynQ environments can load the array.
        pickler = pickle.Pickler(handle, protocol=5)
        pickler.dispatch_table = {np.ndarray: reduce_array}
        pickler.dump([array])


def export(args: argparse.Namespace) -> None:
    out_dir = args.output_dir.expanduser().absolute()
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    roots = [root.expanduser().resolve() for root in args.image_root]
    if len(set(roots)) != len(roots):
        raise ValueError("Each --image_root must be a different directory.")

    default_mean, default_std = DATASET_STATS[args.dataset]
    mean = np.array(args.mean if args.mean is not None else default_mean,
                    dtype=np.float32).reshape(1, 1, 3)
    std = np.array(args.std if args.std is not None else default_std,
                   dtype=np.float32).reshape(1, 1, 3)
    if not np.all((0 <= mean) & (mean <= 1)):
        raise ValueError("--mean values must be between 0 and 1.")
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("--std values must be finite and positive.")

    print(f"[Info] dataset={args.dataset}  mean={mean.flatten().tolist()}  "
          f"std={std.flatten().tolist()}")

    samples = []
    seen_files: set[tuple[int, int]] = set()
    num_classes = DATASET_CLASSES[args.dataset]
    for root in roots:
        root_samples = collect_samples(root)
        for path, label in root_samples:
            if not 0 <= label < num_classes:
                raise ValueError(
                    f"Class ID {label} in {path} is outside 0..{num_classes - 1} "
                    f"for {args.dataset}."
                )
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in seen_files:
                raise ValueError(f"The same source image was supplied twice: {path}")
            seen_files.add(identity)
        samples.extend(root_samples)
        print(f"[Info] found {len(root_samples)} images under {root}")

    if not args.no_shuffle:
        rng = np.random.default_rng(args.seed)
        order = np.arange(len(samples))
        rng.shuffle(order)
        samples = [samples[i] for i in order]

    shard_ranges = chunk_indices(len(samples), args.shards)

    if args.shards != 4:
        print(f"[Warn] shards={args.shards} (SynQ DirectDataset expects exactly 4 "
              f"unless you patch main_direct.py: `for i in range(1, 5)`).")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}.tmp.", dir=out_dir.parent) as temp_dir:
        staging_dir = Path(temp_dir) / "shards"
        staging_dir.mkdir()
        write_shards(args, samples, shard_ranges, mean, std, staging_dir)
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        staging_dir.rename(out_dir)
    print(f"[Done] exported {len(samples)} images to {out_dir}")


def write_shards(args: argparse.Namespace, samples: List[Tuple[Path, int]],
                 shard_ranges: List[Tuple[int, int]], mean: np.ndarray,
                 std: np.ndarray, out_dir: Path) -> None:
    interp = get_interp(args.interp)
    overall_min, overall_max = float("inf"), float("-inf")
    overall_sum, overall_sqsum, overall_count = 0.0, 0.0, 0
    expected_shape = None

    for shard_id, (s, e) in enumerate(shard_ranges, start=1):
        shard_samples = samples[s:e]
        data_list, label_list = [], []

        for img_path, label in shard_samples:
            x = load_and_normalize(img_path, args.size, interp, mean, std)
            if expected_shape is None:
                expected_shape = x.shape
            if x.shape != expected_shape:
                raise ValueError(
                    f"Image {img_path} has size {x.shape[2]}x{x.shape[1]}; "
                    f"expected {expected_shape[2]}x{expected_shape[1]}. "
                    "Set --size to resize all images."
                )
            data_list.append(x)
            label_list.append(label)

        data_np = np.stack(data_list, axis=0).astype(np.float32)  # (N, C, H, W)
        label_np = np.asarray(label_list, dtype=np.int64)         # (N,)

        overall_min = min(overall_min, float(data_np.min()))
        overall_max = max(overall_max, float(data_np.max()))
        overall_sum += float(data_np.sum())
        overall_sqsum += float((data_np.astype(np.float64) ** 2).sum())
        overall_count += data_np.size

        data_path = out_dir / f"{args.prefix}_data_shard{shard_id}.pickle"
        label_path = out_dir / f"{args.prefix}_label_shard{shard_id}.pickle"

        write_array(data_path, data_np)
        write_array(label_path, label_np)

        print(f"[OK] shard {shard_id}: {len(label_np)} samples  "
              f"shape={data_np.shape}  dtype={data_np.dtype}  "
              f"min={data_np.min():.3f}  max={data_np.max():.3f}  "
              f"mean={data_np.mean():.3f}  std={data_np.std():.3f}")
        print(f"      -> {data_path.name}, {label_path.name}")

    if overall_count > 0:
        global_mean = overall_sum / overall_count
        global_var = overall_sqsum / overall_count - global_mean ** 2
        global_std = global_var ** 0.5 if global_var > 0 else 0.0
        print(f"\n[Summary] global  min={overall_min:.3f}  max={overall_max:.3f}  "
              f"mean={global_mean:.3f}  std={global_std:.3f}")
        print("[Summary] expected: mean ~ 0,  std ~ 1  "
              "(SynQ-normalized space)")


def main() -> int:
    args = parse_args()
    try:
        export(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
