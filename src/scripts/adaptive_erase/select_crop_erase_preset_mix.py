#!/usr/bin/env python3
"""Build a class- and preset-balanced 75:25 crop/erase image mix.

The expected input is ten ShapeQ generation directories: crop and erase
variants for presets 1, 2, 4, 5, and 6. Every directory must contain 1,024
individual ImageNet images and all 1,000 classes.

For every preset, the selector first takes exactly one image for every class:
750 classes come from crop and 250 from erase. The erase class assignment is
rotated across presets, so every class receives one or two erase images over
the five presets. It then adds 18 crop and 6 erase images per preset, using
120 distinct extra classes globally.

The resulting 5,120-image dataset has these invariants:

* 1,024 images per preset;
* 768 crop + 256 erase images per preset;
* 3,840 crop + 1,280 erase images in total;
* every class appears in every preset;
* 880 classes have five images and 120 classes have six images.

The output is a flat image directory compatible with make_synq_pickle.py, plus
a CSV manifest and a JSON summary retaining source/preset provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple


PRESETS: Tuple[int, ...] = (1, 2, 4, 5, 6)
SOURCES: Tuple[str, ...] = ("crop", "erase")
NUM_CLASSES = 1000
EXPECTED_IMAGES_PER_DIR = 1024
CROP_PER_PRESET = 768
ERASE_PER_PRESET = 256
CROP_BASE_PER_PRESET = 750
ERASE_BASE_PER_PRESET = 250
CROP_EXTRA_PER_PRESET = 18
ERASE_EXTRA_PER_PRESET = 6
CLASS_PATTERN = re.compile(
    r"synthetic_class_?(\d+)_img\d+", re.IGNORECASE)
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class SelectedSample:
    source: str
    preset: int
    class_id: int
    source_path: str
    selection: str
    output_name: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a 5,120-image crop/erase mix while preserving preset and "
            "ImageNet class balance."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    for source in SOURCES:
        for preset in PRESETS:
            parser.add_argument(
                f"--{source}-preset{preset}-dir",
                type=Path,
                required=True,
                help=(
                    f"{source} preset {preset} generation directory; pass either "
                    "the run directory or its final/ directory"
                ),
            )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Path to a new output directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Selection seed; does not need to match generation seeds",
    )
    parser.add_argument(
        "--materialize",
        choices=("copy", "symlink", "hardlink"),
        default="copy",
        help="How selected images are placed under output-dir/images",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and selection but do not create output files",
    )
    return parser.parse_args()


def input_directories(args: argparse.Namespace) -> Dict[Tuple[str, int], Path]:
    result: Dict[Tuple[str, int], Path] = {}
    for source in SOURCES:
        for preset in PRESETS:
            value = getattr(args, f"{source}_preset{preset}_dir")
            path = value.expanduser().resolve()
            final_dir = path / "final"
            result[(source, preset)] = final_dir.resolve() if final_dir.is_dir() else path
    return result


def parse_class_id(path: Path) -> int | None:
    if path.suffix.lower() not in VALID_EXTENSIONS:
        return None
    match = CLASS_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def scan_directory(path: Path) -> Dict[int, List[Path]]:
    if not path.is_dir():
        raise ValueError(f"Input directory does not exist: {path}")

    by_class: MutableMapping[int, List[Path]] = defaultdict(list)
    for candidate in sorted(path.rglob("*")):
        if not candidate.is_file():
            continue
        class_id = parse_class_id(candidate)
        if class_id is not None:
            by_class[class_id].append(candidate)
    return dict(by_class)


def validate_inputs(
    directories: Mapping[Tuple[str, int], Path],
    pools: Mapping[Tuple[str, int], Mapping[int, Sequence[Path]]],
) -> None:
    resolved_dirs = list(directories.values())
    if len(set(resolved_dirs)) != len(resolved_dirs):
        duplicates = [
            str(path) for path, count in Counter(resolved_dirs).items()
            if count > 1
        ]
        raise ValueError(
            "The same directory was supplied more than once: "
            + ", ".join(duplicates)
        )

    expected_classes = set(range(NUM_CLASSES))
    all_files: List[Path] = []
    errors: List[str] = []

    for key in [(source, preset) for source in SOURCES for preset in PRESETS]:
        source, preset = key
        by_class = pools[key]
        total = sum(len(paths) for paths in by_class.values())
        classes = set(by_class)
        missing = sorted(expected_classes - classes)
        invalid = sorted(classes - expected_classes)
        counts = [len(by_class.get(class_id, ())) for class_id in range(NUM_CLASSES)]

        print(
            f"[Input] {source:5s} preset{preset}: total={total}, "
            f"classes={len(classes)}, per_class={min(counts)}-{max(counts)}"
        )
        if total != EXPECTED_IMAGES_PER_DIR:
            errors.append(
                f"{source} preset{preset}: expected {EXPECTED_IMAGES_PER_DIR} "
                f"images, found {total}"
            )
        if missing:
            errors.append(
                f"{source} preset{preset}: missing {len(missing)} classes "
                f"(first: {missing[:10]})"
            )
        if invalid:
            errors.append(
                f"{source} preset{preset}: class ids outside 0..999: "
                f"{invalid[:10]}"
            )
        all_files.extend(path for paths in by_class.values() for path in paths)

    seen_files: set[tuple[int, int]] = set()
    duplicate_files: List[str] = []
    for path in all_files:
        info = path.stat()
        identity = (info.st_dev, info.st_ino)
        if identity in seen_files:
            duplicate_files.append(str(path))
        seen_files.add(identity)
    if duplicate_files:
        errors.append(
            "The same image file was supplied more than once (first: "
            + ", ".join(duplicate_files[:5])
            + ")"
        )
    if errors:
        raise ValueError("Input validation failed:\n  - " + "\n  - ".join(errors))


def take_path(
    paths: Sequence[Path], selected_paths: set[Path], rng: random.Random
) -> Path:
    available = [path for path in paths if path not in selected_paths]
    if not available:
        raise RuntimeError("No unselected image remains for a required cell/class")
    path = available[rng.randrange(len(available))]
    selected_paths.add(path)
    return path


def rotated_erase_classes(seed: int) -> Dict[int, set[int]]:
    """Assign 250 base erase classes per preset with 1-2 uses per class."""
    shuffled_classes = list(range(NUM_CLASSES))
    random.Random(seed + 1009).shuffle(shuffled_classes)
    stride = NUM_CLASSES // len(PRESETS)  # 200

    assignments: Dict[int, set[int]] = {}
    for preset_index, preset in enumerate(PRESETS):
        start = preset_index * stride
        positions = [
            (start + offset) % NUM_CLASSES
            for offset in range(ERASE_BASE_PER_PRESET)
        ]
        assignments[preset] = {shuffled_classes[pos] for pos in positions}

    counts = Counter(
        class_id
        for classes in assignments.values()
        for class_id in classes
    )
    if set(counts.values()) != {1, 2} or len(counts) != NUM_CLASSES:
        raise AssertionError("Internal error: invalid rotated erase assignment")
    return assignments


def select_samples(
    pools: Mapping[Tuple[str, int], Mapping[int, Sequence[Path]]], seed: int
) -> List[SelectedSample]:
    rng = random.Random(seed)
    selected_paths: set[Path] = set()
    selected: List[SelectedSample] = []
    erase_classes = rotated_erase_classes(seed)

    # Base: exactly one image for every (preset, class) pair.
    for preset in PRESETS:
        for class_id in range(NUM_CLASSES):
            source = "erase" if class_id in erase_classes[preset] else "crop"
            path = take_path(
                pools[(source, preset)][class_id], selected_paths, rng
            )
            selected.append(
                SelectedSample(
                    source=source,
                    preset=preset,
                    class_id=class_id,
                    source_path=str(path),
                    selection="base",
                )
            )

    # Extras: use a distinct class for each of the 120 extra samples, so the
    # final class histogram is exactly 5 or 6 rather than 5..7+.
    extra_classes: set[int] = set()
    cell_plan = [
        (preset, "crop", CROP_EXTRA_PER_PRESET) for preset in PRESETS
    ] + [
        (preset, "erase", ERASE_EXTRA_PER_PRESET) for preset in PRESETS
    ]
    rng.shuffle(cell_plan)

    for preset, source, needed in cell_plan:
        candidates = []
        for class_id in range(NUM_CLASSES):
            if class_id in extra_classes:
                continue
            paths = pools[(source, preset)][class_id]
            if any(path not in selected_paths for path in paths):
                candidates.append(class_id)
        rng.shuffle(candidates)
        chosen_classes = candidates[:needed]
        if len(chosen_classes) != needed:
            raise RuntimeError(
                f"Cannot allocate {needed} unique extras for {source} "
                f"preset{preset}; only {len(chosen_classes)} candidates remain"
            )
        for class_id in chosen_classes:
            path = take_path(
                pools[(source, preset)][class_id], selected_paths, rng
            )
            extra_classes.add(class_id)
            selected.append(
                SelectedSample(
                    source=source,
                    preset=preset,
                    class_id=class_id,
                    source_path=str(path),
                    selection="extra",
                )
            )

    return selected


def count_by(
    samples: Iterable[SelectedSample], key_names: Sequence[str]
) -> Counter[Tuple[object, ...]]:
    return Counter(
        tuple(getattr(sample, key_name) for key_name in key_names)
        for sample in samples
    )


def validate_selection(samples: Sequence[SelectedSample]) -> dict:
    expected_total = EXPECTED_IMAGES_PER_DIR * len(PRESETS)
    errors: List[str] = []
    if len(samples) != expected_total:
        errors.append(f"expected {expected_total} selected images, got {len(samples)}")

    path_counts = Counter(sample.source_path for sample in samples)
    repeated_paths = [path for path, count in path_counts.items() if count > 1]
    if repeated_paths:
        errors.append(f"selected source paths are duplicated: {repeated_paths[:5]}")

    source_counts = count_by(samples, ("source",))
    expected_source_counts = {
        ("crop",): CROP_PER_PRESET * len(PRESETS),
        ("erase",): ERASE_PER_PRESET * len(PRESETS),
    }
    if dict(source_counts) != expected_source_counts:
        errors.append(
            f"source counts {dict(source_counts)} != {expected_source_counts}"
        )

    source_preset_counts = count_by(samples, ("source", "preset"))
    for preset in PRESETS:
        for source, expected in (
            ("crop", CROP_PER_PRESET), ("erase", ERASE_PER_PRESET)
        ):
            actual = source_preset_counts[(source, preset)]
            if actual != expected:
                errors.append(
                    f"{source} preset{preset}: expected {expected}, got {actual}"
                )

    base_samples = [sample for sample in samples if sample.selection == "base"]
    base_class_counts = count_by(base_samples, ("preset", "class_id"))
    base_erase = [sample for sample in base_samples if sample.source == "erase"]
    base_erase_by_preset = Counter(sample.preset for sample in base_erase)
    for preset in PRESETS:
        invalid_base_classes = [
            class_id for class_id in range(NUM_CLASSES)
            if base_class_counts[(preset, class_id)] != 1
        ]
        if invalid_base_classes:
            errors.append(
                f"preset{preset}: expected one base image per class "
                f"(first invalid classes: {invalid_base_classes[:10]})"
            )
        if base_erase_by_preset[preset] != ERASE_BASE_PER_PRESET:
            errors.append(
                f"preset{preset}: expected {ERASE_BASE_PER_PRESET} base erase images, "
                f"got {base_erase_by_preset[preset]}"
            )

    erase_class_counts = Counter(sample.class_id for sample in base_erase)
    erase_histogram = Counter(erase_class_counts.values())
    if erase_histogram != Counter({1: 750, 2: 250}):
        errors.append(f"invalid base erase class-count histogram: {dict(erase_histogram)}")

    class_counts = Counter(sample.class_id for sample in samples)
    histogram = Counter(class_counts.values())
    expected_histogram = Counter({5: 880, 6: 120})
    if histogram != expected_histogram:
        errors.append(
            f"class-count histogram {dict(histogram)} != "
            f"{dict(expected_histogram)}"
        )

    extra_counts = Counter(
        sample.class_id for sample in samples if sample.selection == "extra"
    )
    if len(extra_counts) != 120 or set(extra_counts.values()) != {1}:
        errors.append("extra samples do not use 120 distinct classes")

    if errors:
        raise AssertionError(
            "Selection validation failed:\n  - " + "\n  - ".join(errors)
        )

    return {
        "total": len(samples),
        "source_counts": {
            source: source_counts[(source,)] for source in SOURCES
        },
        "preset_counts": {
            str(preset): sum(
                source_preset_counts[(source, preset)] for source in SOURCES
            )
            for preset in PRESETS
        },
        "source_preset_counts": {
            source: {
                str(preset): source_preset_counts[(source, preset)]
                for preset in PRESETS
            }
            for source in SOURCES
        },
        "class_count_min": min(class_counts.values()),
        "class_count_max": max(class_counts.values()),
        "class_count_histogram": {
            str(count): classes for count, classes in sorted(histogram.items())
        },
        "base_erase_class_histogram": {
            str(count): classes for count, classes in sorted(erase_histogram.items())
        },
        "extra_class_count": len(extra_counts),
        "missing_classes": sum(
            class_counts[class_id] == 0 for class_id in range(NUM_CLASSES)
        ),
    }


def assign_output_names(samples: Sequence[SelectedSample]) -> List[SelectedSample]:
    ordered = sorted(
        samples,
        key=lambda sample: (
            PRESETS.index(sample.preset),
            sample.class_id,
            sample.selection,
            sample.source,
            sample.source_path,
        ),
    )
    named: List[SelectedSample] = []
    for index, sample in enumerate(ordered):
        original_name = Path(sample.source_path).name
        output_name = (
            f"mix{index:06d}_{sample.source}_preset{sample.preset}_"
            f"{original_name}"
        )
        named.append(
            SelectedSample(
                source=sample.source,
                preset=sample.preset,
                class_id=sample.class_id,
                source_path=sample.source_path,
                selection=sample.selection,
                output_name=output_name,
            )
        )
    if len({sample.output_name for sample in named}) != len(named):
        raise AssertionError("Internal error: output filenames are not unique")
    return named


def materialize_file(source: Path, destination: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    elif mode == "hardlink":
        os.link(source.resolve(), destination)
    else:
        raise AssertionError(f"Unknown materialization mode: {mode}")


def write_output(
    output_dir: Path,
    samples: Sequence[SelectedSample],
    summary: dict,
    directories: Mapping[Tuple[str, int], Path],
    seed: int,
    mode: str,
) -> None:
    output_dir = output_dir.expanduser().absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.tmp.", dir=output_dir.parent
    ) as temp_dir:
        staging_dir = Path(temp_dir) / "selection"
        images_dir = staging_dir / "images"
        images_dir.mkdir(parents=True)

        for sample in samples:
            materialize_file(
                Path(sample.source_path), images_dir / sample.output_name, mode
            )

        manifest_path = staging_dir / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "source",
                    "preset",
                    "class_id",
                    "selection",
                    "source_path",
                    "output_name",
                ),
            )
            writer.writeheader()
            for sample in samples:
                writer.writerow(asdict(sample))

        full_summary = dict(summary)
        full_summary.update(
            {
                "seed": seed,
                "materialize": mode,
                "input_directories": {
                    f"{source}_preset{preset}": str(path)
                    for (source, preset), path in directories.items()
                },
            }
        )
        with (staging_dir / "summary.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(full_summary, handle, indent=2, sort_keys=True)
            handle.write("\n")

        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        staging_dir.rename(output_dir)


def print_summary(summary: Mapping[str, object]) -> None:
    print("\n[Selection summary]")
    print(f"  total: {summary['total']}")
    print(f"  source counts: {summary['source_counts']}")
    print(f"  preset counts: {summary['preset_counts']}")
    print(f"  source x preset: {summary['source_preset_counts']}")
    print(
        "  class counts: "
        f"min={summary['class_count_min']}, "
        f"max={summary['class_count_max']}, "
        f"histogram={summary['class_count_histogram']}, "
        f"missing={summary['missing_classes']}"
    )
    print(f"  base erase class-count histogram: {summary['base_erase_class_histogram']}")
    print(f"  classes receiving one extra image: {summary['extra_class_count']}")


def main() -> int:
    args = parse_args()

    try:
        directories = input_directories(args)
        pools = {key: scan_directory(path) for key, path in directories.items()}
        validate_inputs(directories, pools)
        samples = select_samples(pools, args.seed)
        summary = validate_selection(samples)
        samples = assign_output_names(samples)
        print_summary(summary)

        if args.dry_run:
            print("\n[Dry run] Validation passed; no files were written.")
            return 0

        write_output(
            args.output_dir,
            samples,
            summary,
            directories,
            args.seed,
            args.materialize,
        )
        output_dir = args.output_dir.expanduser().resolve()
        print(f"\n[Done] images: {output_dir / 'images'}")
        print(f"[Done] manifest: {output_dir / 'manifest.csv'}")
        print(f"[Done] summary: {output_dir / 'summary.json'}")
        return 0
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
