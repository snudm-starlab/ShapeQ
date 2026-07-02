#!/usr/bin/env python3
"""
Convert class-organized image folders into IntraQ-compatible pickle shards.

Input layout:
  root/
    class0/
      a.jpg
      b.png
    class1/
      ...

Output files (example):
  /out/data_shard1.pickle
  /out/label_shard1.pickle
  /out/data_shard2.pickle
  /out/label_shard2.pickle

Each data pickle stores: [np.ndarray(N, C, H, W)]
Each label pickle stores: [np.ndarray(N,)]
This matches IntraQ/main_direct.py which does np.concatenate(...) on loaded lists.
"""

import argparse
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build IntraQ-style pickles from ImageFolder data")
    p.add_argument("--image_root", type=str, required=True, help="Root dir containing class subdirectories")
    p.add_argument("--output_dir", type=str, required=True, help="Where to write pickle shards")
    p.add_argument("--shards", type=int, default=4, help="Number of output shards (default: 4)")
    p.add_argument("--size", type=int, default=32, help="Resize to square size (default: 32)")
    p.add_argument(
        "--interp",
        type=str,
        default="bilinear",
        choices=["nearest", "bilinear", "bicubic", "lanczos"],
        help="PIL interpolation method",
    )
    p.add_argument(
        "--keep_rgb",
        action="store_true",
        help="Keep RGB. If false, images are still converted to RGB (reserved for future options).",
    )
    p.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    p.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional filename prefix, e.g., 'resnet20_cifar10_'",
    )
    return p.parse_args()


def get_interp(name: str) -> int:
    if name == "nearest":
        return Image.NEAREST
    if name == "bilinear":
        return Image.BILINEAR
    if name == "bicubic":
        return Image.BICUBIC
    return Image.LANCZOS


def collect_samples(image_root: Path) -> Tuple[List[Tuple[Path, int]], List[str]]:
    class_dirs = [d for d in sorted(image_root.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise RuntimeError(f"No class directories found in: {image_root}")

    class_names = [d.name for d in class_dirs]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    samples: List[Tuple[Path, int]] = []
    for cls in class_names:
        cls_dir = image_root / cls
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                samples.append((p, class_to_idx[cls]))

    if not samples:
        raise RuntimeError(f"No images found under: {image_root}")
    return samples, class_names


def load_and_preprocess(path: Path, size: int, interp: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size > 0:
        img = img.resize((size, size), resample=interp)
    arr = np.asarray(img, dtype=np.uint8)  # H, W, C
    arr = np.transpose(arr, (2, 0, 1))  # C, H, W
    return arr


def chunk_indices(n: int, k: int) -> List[Tuple[int, int]]:
    k = max(1, min(k, n))
    bounds: List[Tuple[int, int]] = []
    start = 0
    for i in range(k):
        end = start + (n - start + (k - i) - 1) // (k - i)
        bounds.append((start, end))
        start = end
    return bounds


def main() -> None:
    args = parse_args()
    image_root = Path(args.image_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, class_names = collect_samples(image_root)

    rng = np.random.default_rng(args.seed)
    order = np.arange(len(samples))
    rng.shuffle(order)
    samples = [samples[i] for i in order]

    interp = get_interp(args.interp)
    shard_ranges = chunk_indices(len(samples), args.shards)

    prefix = args.prefix
    if prefix and not prefix.endswith("_"):
        prefix = prefix + "_"

    for shard_id, (s, e) in enumerate(shard_ranges, start=1):
        shard_samples = samples[s:e]
        data_list = []
        label_list = []

        for img_path, label in shard_samples:
            try:
                x = load_and_preprocess(img_path, args.size, interp)
            except Exception as ex:
                print(f"[WARN] skip corrupted image: {img_path} ({ex})")
                continue
            data_list.append(x)
            label_list.append(label)

        if not data_list:
            print(f"[WARN] shard {shard_id} has no valid images. skipping")
            continue

        data_np = np.stack(data_list, axis=0)  # N, C, H, W
        label_np = np.asarray(label_list, dtype=np.int64)  # N,

        data_pickle_path = out_dir / f"{prefix}data_shard{shard_id}.pickle"
        label_pickle_path = out_dir / f"{prefix}label_shard{shard_id}.pickle"

        # Keep list wrapper for compatibility with np.concatenate(loaded_obj, axis=0)
        with open(data_pickle_path, "wb") as f:
            pickle.dump([data_np], f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(label_pickle_path, "wb") as f:
            pickle.dump([label_np], f, protocol=pickle.HIGHEST_PROTOCOL)

        print(
            f"[OK] shard {shard_id}: {len(label_np)} samples -> "
            f"{data_pickle_path.name}, {label_pickle_path.name}"
        )

    meta = {
        "image_root": str(image_root),
        "num_classes": len(class_names),
        "class_names": class_names,
        "num_samples": len(samples),
        "size": args.size,
        "shards": args.shards,
        "seed": args.seed,
    }
    meta_path = out_dir / f"{prefix}meta.json"
    import json

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] meta saved: {meta_path}")


if __name__ == "__main__":
    main()
