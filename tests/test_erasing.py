"""CPU regression checks for CAM-guided erasing."""

from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('PyTorch is required for erasing tests') from None

from src.shapeq_adaptive.erasing import AdaptiveErasingMixin
from src.shapeq_adaptive.soft_cam import SoftCamMixin


class ErasingProbe(AdaptiveErasingMixin, SoftCamMixin):
    def __init__(self, **overrides):
        settings = dict(cam_erase_ratio=0.25, erase_start_conf=0.0,
                        jitter_padding=0, save_cam_vis=True, lambda_adv_erase=1.0,
                        erase_conf_abs=0.1, erase_conf_drop=0.6)
        self.args = SimpleNamespace(**(settings | overrides))
        self.bn_matcher = SimpleNamespace(enabled=True)
        self._erase_jitter_gen = None
        self._last_erased_image = None
        self._last_erase_mask = None
        self._reset_soft_cam_state()
        self.teacher_inputs = []
        self.round_probabilities = None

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
        if self.round_probabilities is not None and torch.is_grad_enabled():
            probabilities = torch.tensor(next(self.round_probabilities))
            return torch.stack((probabilities.logit() + value * 0.001,
                                torch.zeros_like(value)), dim=1)
        return torch.stack((value, -value), dim=1)


class ErasingTest(unittest.TestCase):
    def test_single_round_masks_exactly_one_quarter_with_tied_cam_scores(self):
        probe = ErasingProbe()
        latent = torch.full((2, 3, 4, 4), 0.25, requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long)

        loss, count, margins, rounds = probe._run_cam_erasing(latent, labels, None)

        self.assertEqual(count, 2)
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(margins)
        self.assertIsNone(rounds)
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

        self.assertEqual(result, (None, 0, None, None))
        self.assertEqual(probe.teacher_inputs, [])
        self.assertIsNone(latent.grad)

    def test_rounds_do_not_mask_the_same_pixel_twice(self):
        probe = ErasingProbe(erase_k_max=3)
        latent = torch.arange(48, dtype=torch.float32).view(1, 3, 4, 4) / 48
        latent.requires_grad_()
        labels = torch.zeros(1, dtype=torch.long)

        probe._run_cam_erasing(latent, labels, torch.zeros(1, 2))

        self.assertEqual(len(probe.teacher_inputs), 6)
        self.assertTrue(torch.equal(probe.teacher_inputs[1], probe.teacher_inputs[2]))
        self.assertTrue(torch.equal(probe.teacher_inputs[3], probe.teacher_inputs[4]))
        self.assertEqual((~probe._last_erase_mask).sum().item(), 12)

    def test_absolute_and_relative_stops_keep_each_samples_last_mask(self):
        probe = ErasingProbe(erase_k_max=3)
        probe.round_probabilities = iter(([0.50, 0.08, 0.40], [0.36], [0.33]))
        latent = torch.full((3, 3, 4, 4), 0.25, requires_grad=True)
        labels = torch.zeros(3, dtype=torch.long)
        clean = torch.tensor([0.90, 0.10, 0.50]).logit()
        logits = torch.stack((clean, torch.zeros_like(clean)), dim=1)

        _, _, _, rounds = probe._run_cam_erasing(latent, labels, logits)

        self.assertEqual([len(image) for image in probe.teacher_inputs], [3, 3, 1, 1, 1, 1])
        self.assertEqual(rounds.tolist(), [1, 1, 3])
        self.assertEqual((~probe._last_erase_mask.flatten(1)).sum(1).tolist(), [4, 4, 12])

    def test_round_decay_weights_both_loss_and_gradient(self):
        results = []
        for rounds, decay in ((1, 1.0), (2, 1.0), (2, 0.5)):
            probe = ErasingProbe(erase_k_max=rounds, erase_round_decay=decay)
            latent = torch.full((1, 3, 4, 4), 0.25, requires_grad=True)
            loss, _, _, _ = probe._run_cam_erasing(
                latent, torch.zeros(1, dtype=torch.long), torch.zeros(1, 2),
            )
            results.append((loss, latent.grad))

        single, full, decayed = results
        self.assertTrue(torch.allclose(decayed[0], (single[0] + full[0]) / 2))
        self.assertTrue(torch.allclose(decayed[1], (single[1] + full[1]) / 2))

    def test_later_cam_updates_only_the_surviving_sample(self):
        probe = ErasingProbe(erase_k_max=2)
        probe._soft_cam_current_union = torch.zeros(2, 1, 4, 4)
        probe.round_probabilities = iter(([0.50, 0.45], [0.40]))
        latent = torch.full((2, 3, 4, 4), 0.25, requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long)
        clean = torch.tensor([0.95, 0.50]).logit()

        probe._run_cam_erasing(latent, labels, torch.stack((clean, torch.zeros_like(clean)), 1))

        self.assertEqual(probe._soft_cam_current_union[0].count_nonzero().item(), 0)
        self.assertEqual(probe._soft_cam_current_union[1].count_nonzero().item(), 16)
        self.assertIsNone(probe._soft_cam_ema)
        probe._finalize_soft_cam_union()
        self.assertTrue(torch.equal(probe._soft_cam_ema, probe._soft_cam_current_union))
