"""Verify the all-class generation settings and label schedule."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

SRC = Path(__file__).resolve().parents[1] / 'src'
with patch.object(sys, 'path', [str(SRC), *sys.path]):
    from shapeq import parse_args
    from shapeq_generator_config import PROFILES
    from shapeq_generator_core import ShapeQGenerator


class SynthesisTest(unittest.TestCase):
    def test_schedule_covers_every_class_with_exact_counts(self):
        args = parse_args(['--dataset', 'imagenet', '--images_per_class', '2', '--batch_size', '31'])
        generator = SimpleNamespace(args=args, profile=PROFILES[args.dataset])

        labels = ShapeQGenerator._create_labels(generator)

        self.assertEqual(labels.shape, (2000,))
        self.assertEqual(torch.bincount(labels).tolist(), [2] * 1000)
        self.assertTrue(torch.equal(labels, ShapeQGenerator._create_labels(generator)))

    def test_dataset_selects_the_teacher_and_stage_defaults(self):
        args = parse_args(['--dataset', 'cifar10', '--images_per_class', '1'])
        self.assertEqual(args.model_name, 'resnet20_cifar10')
        self.assertEqual(args.resolutions, (12, 20, 32))
        self.assertEqual(args.iters_per_stage, (1500, 1500, 2500))
