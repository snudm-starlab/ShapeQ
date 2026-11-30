"""CPU regression checks for CAM-guided erasing."""

from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('PyTorch is required for erasing tests') from None

from src.shapeq_adaptive.erasing import AdaptiveErasingMixin


class ErasingProbe(AdaptiveErasingMixin):
    def __init__(self, **overrides):
        settings = dict(cam_erase_ratio=0.25, erase_start_conf=0.0,
                        jitter_padding=0, save_cam_vis=True, lambda_adv_erase=1.0)
        self.args = SimpleNamespace(**(settings | overrides))
        self.bn_matcher = SimpleNamespace(enabled=True)
        self._erase_jitter_gen = None
        self._last_erased_image = None
        self._last_erase_mask = None
        self.teacher_inputs = []

    def _latent_to_image(self, latent):
        return latent

    def _get_cam_heatmap(self, labels):
        return torch.ones(len(labels), 2, 2)

    def _random_jitter(self, image, padding, generator):
        return image

    def teacher_model(self, image):
        if self.bn_matcher.enabled:
            raise AssertionError('Auxiliary forwards must leave BN statistics alone')
        self.teacher_inputs.append(image.detach())
        value = image.mean(dim=(1, 2, 3))
        return torch.stack((value, -value), dim=1)


class ErasingTest(unittest.TestCase):
    def test_single_round_masks_exactly_one_quarter_with_tied_cam_scores(self):
        probe = ErasingProbe()
        latent = torch.full((2, 3, 4, 4), 0.25, requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long)

        loss, count, margins = probe._run_cam_erasing(latent, labels, None)

        self.assertEqual(count, 2)
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(margins)
        self.assertTrue(probe.bn_matcher.enabled)
        self.assertEqual(len(probe.teacher_inputs), 2)
        self.assertEqual((~probe._last_erase_mask.flatten(1)).sum(1).tolist(), [4, 4])
        self.assertEqual((latent.grad == 0).all(1).sum((1, 2)).tolist(), [4, 4])

    def test_initial_gate_skips_teacher_when_no_sample_qualifies(self):
        probe = ErasingProbe(erase_start_conf=0.6)
        latent = torch.ones((2, 3, 4, 4), requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long)
        logits = torch.zeros(2, 2)

        result = probe._run_cam_erasing(latent, labels, logits)

        self.assertEqual(result, (None, 0, None))
        self.assertEqual(probe.teacher_inputs, [])
        self.assertIsNone(latent.grad)

    def test_rounds_do_not_mask_the_same_pixel_twice(self):
        probe = ErasingProbe(erase_k_max=3)
        latent = torch.arange(48, dtype=torch.float32).view(1, 3, 4, 4) / 48
        latent.requires_grad_()
        labels = torch.zeros(1, dtype=torch.long)

        probe._run_cam_erasing(latent, labels, None)

        self.assertEqual(len(probe.teacher_inputs), 6)
        self.assertTrue(torch.equal(probe.teacher_inputs[1], probe.teacher_inputs[2]))
        self.assertTrue(torch.equal(probe.teacher_inputs[3], probe.teacher_inputs[4]))
        self.assertEqual((~probe._last_erase_mask).sum().item(), 12)
