"""CPU regression checks for CAM-guided erasing."""

from types import SimpleNamespace
import unittest

import torch

from src.shapeq_adaptive.erasing import CamErasingMixin


class ErasingProbe(CamErasingMixin):
    erase_ratio = 0.25
    erase_start_confidence = 0.0

    def __init__(self):
        self.bn_matcher = SimpleNamespace(enabled=True)
        self._erase_jitter_gen = None
        self.teacher_inputs = []
        self.round_probabilities = None

    def _latent_to_image(self, latent):
        return latent

    def _get_cam_heatmap(self, labels):
        return torch.ones(len(labels), 2, 2)

    def _random_jitter(self, image, generator):
        return image

    def teacher_model(self, image):
        if self.bn_matcher.enabled:
            raise AssertionError('Erasing forwards must leave BN statistics alone')
        self.teacher_inputs.append(image.detach())
        value = image.mean(dim=(1, 2, 3))
        if self.round_probabilities is not None and torch.is_grad_enabled():
            probabilities = torch.tensor(next(self.round_probabilities))
            return torch.stack((probabilities.logit() + value * 0.001,
                                torch.zeros_like(value)), dim=1)
        return torch.stack((value, -value), dim=1)


class ErasingTest(unittest.TestCase):
    def test_single_round_masks_exactly_one_quarter_with_tied_cam_scores(self):
        probe = ErasingProbe()
        probe.erase_rounds = 1
        latent = torch.full((2, 3, 4, 4), 0.25, requires_grad=True)

        probe._run_cam_erasing(latent, torch.zeros(2, dtype=torch.long), torch.zeros(2, 2))

        self.assertTrue(probe.bn_matcher.enabled)
        self.assertEqual(len(probe.teacher_inputs), 2)
        self.assertEqual((latent.grad == 0).all(1).sum((1, 2)).tolist(), [4, 4])

    def test_initial_gate_skips_teacher_when_no_sample_qualifies(self):
        probe = ErasingProbe()
        probe.erase_start_confidence = 0.6
        latent = torch.ones((2, 3, 4, 4), requires_grad=True)

        probe._run_cam_erasing(latent, torch.zeros(2, dtype=torch.long), torch.zeros(2, 2))

        self.assertEqual(probe.teacher_inputs, [])
        self.assertIsNone(latent.grad)

    def test_rounds_do_not_mask_the_same_pixel_twice(self):
        probe = ErasingProbe()
        latent = (torch.arange(48, dtype=torch.float32).view(1, 3, 4, 4) / 48).requires_grad_()

        probe._run_cam_erasing(latent, torch.zeros(1, dtype=torch.long), torch.zeros(1, 2))

        self.assertEqual(len(probe.teacher_inputs), 6)
        self.assertTrue(torch.equal(probe.teacher_inputs[1], probe.teacher_inputs[2]))
        self.assertTrue(torch.equal(probe.teacher_inputs[3], probe.teacher_inputs[4]))
        changed = (probe.teacher_inputs[-1] != latent.detach()).any(dim=1)
        self.assertEqual(changed.sum().item(), 12)

    def test_absolute_and_relative_stops_apply_per_sample(self):
        probe = ErasingProbe()
        probe.round_probabilities = iter(([0.50, 0.08, 0.40], [0.36], [0.33]))
        latent = torch.full((3, 3, 4, 4), 0.25, requires_grad=True)
        clean = torch.tensor([0.90, 0.10, 0.50]).logit()

        probe._run_cam_erasing(latent, torch.zeros(3, dtype=torch.long),
                               torch.stack((clean, torch.zeros_like(clean)), dim=1))

        self.assertEqual([len(image) for image in probe.teacher_inputs], [3, 3, 1, 1, 1, 1])
