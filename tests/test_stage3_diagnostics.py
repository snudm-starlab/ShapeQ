"""Verify that Stage 3 diagnostics stay separate from optimization."""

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
        probe = DiagnosticProbe(use_stage3_residual_metrics=True)

        _, _, _, residual = probe._clean_stage3_peak_diagnostic(self.image, self.labels)

        self.assertEqual(residual['metrics']['stage3_main_mask_area'], 0.25)
        self.assertEqual(residual['metrics']['stage3_residual_valid_ratio'], 1.0)
        self.assertLess(residual['metrics']['stage3_margin_drop'], 0)
        self.assertIsNone(self.image.grad)
        self.assertTrue(probe.bn_matcher.enabled)

    def test_clean_diagnostic_restores_bn_matcher_on_forward_failure(self):
        probe = DiagnosticProbe()

        with patch.object(probe, 'teacher_model', side_effect=RuntimeError('probe failed')):
            with self.assertRaisesRegex(RuntimeError, 'probe failed'):
                probe._clean_stage3_peak_diagnostic(self.image, self.labels)

        self.assertTrue(probe.bn_matcher.enabled)
