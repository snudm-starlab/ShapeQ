"""Verify that Stage 3 diagnostics stay separate from optimization."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('PyTorch is required for Stage 3 diagnostic tests') from None

from src.shapeq_adaptive.common import AdaptiveCommonMixin
from src.shapeq_adaptive.diagnostics import Stage3DiagnosticsMixin


class DiagnosticProbe(Stage3DiagnosticsMixin, AdaptiveCommonMixin):
    def __init__(self, **settings):
        self.args = SimpleNamespace(**settings)
        self.bn_matcher = SimpleNamespace(enabled=True)
        self._cam_stage3_features = None

    def teacher_model(self, image):
        if self.bn_matcher.enabled:
            raise AssertionError('Diagnostic forwards must leave BN statistics alone')
        self._cam_stage3_features = image * 2
        target = self._cam_stage3_features.mean((1, 2, 3))
        return torch.stack((target, -target), dim=1)

    def _get_cam_heatmap(self, labels):
        return torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]).expand(len(labels), -1, -1)


class Stage3DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.image = (torch.arange(16, dtype=torch.float32) / 16).view(1, 1, 4, 4)
        self.image.requires_grad_()
        self.labels = torch.zeros(1, dtype=torch.long)

    def test_clean_diagnostic_does_not_backpropagate_to_input(self):
        probe = DiagnosticProbe()

        gradcam, _, rank_map, residual = probe._clean_stage3_peak_diagnostic(self.image, self.labels)

        self.assertEqual(gradcam.shape, (1, 4, 4))
        self.assertEqual(rank_map.flatten()[-1].item(), 1)
        self.assertFalse(gradcam.requires_grad)
        self.assertIsNone(self.image.grad)
        self.assertIsNone(residual)
        self.assertTrue(probe.bn_matcher.enabled)

    def test_residual_measurement_uses_main_component_without_input_gradient(self):
        probe = DiagnosticProbe(use_stage3_residual_metrics=True,
                                stage3_residual_mask_feather=1)

        _, _, _, residual = probe._clean_stage3_peak_diagnostic(self.image, self.labels)

        self.assertEqual(residual['metrics']['stage3_main_mask_area'], 0.25)
        self.assertEqual(residual['metrics']['stage3_residual_valid_ratio'], 1.0)
        self.assertLess(residual['metrics']['stage3_margin_drop'], 0)
        self.assertGreater(residual['metrics']['stage3_residual_margin_ratio'], 1)
        self.assertEqual(residual['metrics']['stage3_target_retained_ratio'], 1)
        self.assertIsNone(self.image.grad)
        self.assertTrue(probe.bn_matcher.enabled)

    def test_dilation_expands_only_the_component_connected_to_the_cam_peak(self):
        probe = DiagnosticProbe(stage3_residual_dilation=1,
                                stage3_residual_mask_feather=1)
        cam = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.0]],
                            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.8]]])

        mask, valid = probe._main_component_image_mask(cam, (6, 6))

        self.assertEqual(valid.tolist(), [True, True])
        self.assertEqual(mask[0, 0, 3, 3].item(), 1)
        self.assertEqual(mask[1].sum().item(), 9)
        self.assertEqual(mask[1, 0, 5, 5].item(), 0)

    def test_feathering_blends_the_mask_boundary_and_preserves_shape(self):
        probe = DiagnosticProbe(stage3_residual_mask_feather=2)
        cam = probe._get_cam_heatmap(self.labels)

        mask, _ = probe._main_component_image_mask(cam, (6, 6))

        self.assertEqual(mask.shape, (1, 1, 6, 6))
        self.assertAlmostEqual(mask[0, 0, 2, 2].item(), 4 / 9)
        self.assertAlmostEqual(mask[0, 0, 3, 3].item(), 1 / 9)

    def test_margin_ratio_is_missing_when_clean_target_margin_is_negative(self):
        probe = DiagnosticProbe(use_stage3_residual_metrics=True)

        _, _, _, residual = probe._clean_stage3_peak_diagnostic(
            self.image, torch.ones_like(self.labels),
        )

        self.assertLess(residual['metrics']['stage3_clean_margin'], 0)
        self.assertTrue(math.isnan(residual['metrics']['stage3_residual_margin_ratio']))
        self.assertEqual(residual['metrics']['stage3_target_retained_ratio'], 0)

    def test_spatial_metrics_measure_peak_offset_and_exclude_empty_maps(self):
        clean = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]).expand(2, -1, -1)
        erased = torch.tensor([[[0.5, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]])

        metrics, valid = DiagnosticProbe._stage3_residual_spatial_measurements(
            clean, erased, clean.unsqueeze(1), torch.ones(2, dtype=torch.bool),
        )

        self.assertEqual(valid.tolist(), [True, False])
        self.assertAlmostEqual(metrics['stage3_residual_peak_shift'][0].item(), math.sqrt(2))
        self.assertAlmostEqual(metrics['stage3_residual_cam_outside_mass'][0].item(), 2 / 3)
        self.assertEqual(metrics['stage3_residual_peak_outside_ratio'][0].item(), 1)

    def test_sample_records_keep_metadata_and_missing_values(self):
        probe = DiagnosticProbe(use_stage3_residual_metrics=True)
        probe._stage3_residual_records = []

        with patch.object(probe, '_get_cam_heatmap', return_value=torch.zeros(1, 2, 2)):
            probe._record_clean_stage3_peak_diagnostic(self.image, self.labels, 2, 4, 5)

        record, = probe._stage3_residual_records
        self.assertEqual(record[:7], (2, 4, 5, 0, 0, 0, 0))
        self.assertTrue(all(math.isnan(value) for value in record[7:]))

    def test_clean_diagnostic_restores_bn_matcher_on_forward_failure(self):
        probe = DiagnosticProbe()

        with patch.object(probe, 'teacher_model', side_effect=RuntimeError('probe failed')):
            with self.assertRaisesRegex(RuntimeError, 'probe failed'):
                probe._clean_stage3_peak_diagnostic(self.image, self.labels)

        self.assertTrue(probe.bn_matcher.enabled)
