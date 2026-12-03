"""Regression checks for the SynQ export contract and file handling."""

from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / 'src/make_synq_pickle.py'


class SynQExportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.flat = self.root / 'final'
        self.flat.mkdir()

    def run_export(self, output, *options):
        return subprocess.run([
            sys.executable, '-B', str(SCRIPT), '--image_root', str(self.flat),
            '--dataset', 'cifar10', '--output_dir', str(output), '--prefix', 'samples',
            *options,
        ], capture_output=True, text=True)

    def test_shard_pairs_preserve_labels_and_normalize_pixels(self):
        nested = self.root / 'class_dirs' / 'class_0002'
        nested.mkdir(parents=True)
        entries = (
            (self.flat / 'mix000001_crop_preset2_synthetic_class0007_img000000.png', (11, 22, 33), 7),
            (self.flat / 'synthetic_class0001_img000001.png', (40, 50, 60), 1),
            (self.flat / 'synthetic_class0008_img000002.png', (71, 82, 93), 8),
            (nested / 'a.png', (104, 115, 126), 2),
            (nested / 'b.png', (141, 152, 163), 2),
        )
        for path, color, _ in entries:
            Image.new('RGB', (2, 3), color).save(path)
        Image.new('RGB', (3, 3)).save(self.flat / 'final_grid_batch0000.png')

        output = self.root / 'export'
        result = self.run_export(output, '--image_root', str(nested.parent),
                                 '--size', '4', '--no_shuffle')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = []
        labels = []
        for shard, count in enumerate((2, 1, 1, 1), start=1):
            with (output / f'samples_data_shard{shard}.pickle').open('rb') as handle:
                payload = handle.read()
            self.assertNotIn(b'numpy._core', payload)
            images, = pickle.loads(payload)
            with (output / f'samples_label_shard{shard}.pickle').open('rb') as handle:
                targets = np.concatenate(pickle.load(handle), axis=0)
            self.assertEqual(images.shape, (count, 3, 4, 4))
            self.assertEqual(images.dtype, np.float32)
            self.assertEqual(targets.shape, (count,))
            self.assertEqual(targets.dtype, np.int64)
            data.extend(images)
            labels.extend(targets)

        self.assertEqual(labels, [label for _, _, label in entries])
        mean = np.array([0.49139968, 0.48215827, 0.44653124], dtype=np.float32)
        std = np.array([0.24703233, 0.24348505, 0.26158768], dtype=np.float32)
        for image, (_, rgb, _) in zip(data, entries):
            expected = (np.array(rgb, dtype=np.float32) / 255 - mean) / std
            np.testing.assert_allclose(image, np.broadcast_to(expected[:, None, None], image.shape))

    def test_damaged_input_does_not_publish_a_partial_export(self):
        for label in range(3):
            Image.new('RGB', (2, 2)).save(self.flat / f'synthetic_class{label:04d}_img000000.png')
        damaged = self.flat / 'synthetic_class0003_img000000.png'
        damaged.write_bytes(b'damaged PNG fixture')
        output = self.root / 'export'

        result = self.run_export(output, '--no_shuffle')
        self.assertEqual(result.returncode, 2)
        self.assertIn(damaged.name, result.stderr)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.export.tmp.*')), [])

        Image.new('RGB', (2, 2)).save(damaged)
        retry = self.run_export(output, '--no_shuffle')
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertEqual(len(list(output.glob('*.pickle'))), 8)
        existing = self.run_export(output)
        self.assertEqual(existing.returncode, 2)
        self.assertIn('already exists', existing.stderr)

    def test_rejects_missing_shards_and_invalid_class_ids(self):
        sample = self.flat / 'synthetic_class0009_img000000.png'
        Image.new('RGB', (2, 2)).save(sample)
        output = self.root / 'export'
        missing = self.run_export(output)
        self.assertEqual(missing.returncode, 2)
        self.assertIn('4 nonempty shards', missing.stderr)

        sample.rename(self.flat / 'synthetic_class0010_img000000.png')
        invalid = self.run_export(output, '--shards', '1')
        self.assertEqual(invalid.returncode, 2)
        self.assertIn('outside 0..9', invalid.stderr)
        self.assertFalse(output.exists())
