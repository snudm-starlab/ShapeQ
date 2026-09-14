"""ResNet-18-only crop consistency objective for synthetic images."""

import math

import torch
import torch.nn.functional as F


class CropConsistencyMixin:
    """Keep teacher predictions stable under QAT-like random resized crops."""

    _CROP_RATIO_MIN = 3.0 / 4.0
    _CROP_RATIO_MAX = 4.0 / 3.0

    def _crop_consistency_weight(self, stage_idx, iteration):
        """Return the scheduled weight without touching any RNG state."""
        args = self.args
        target_weight = float(getattr(
            args, 'lambda_crop_consistency', 0.0))
        if getattr(args, 'model_name', None) != 'resnet18':
            return 0.0
        min_stage = int(getattr(args, 'crop_consistency_min_stage', 0))
        every = max(1, int(getattr(args, 'crop_consistency_every', 1)))
        if (target_weight <= 0 or stage_idx < min_stage
                or iteration % every != 0):
            return 0.0

        # Warm-up/ramp is applied once at the first enabled stage. Later
        # stages start at full weight so the objective does not repeatedly
        # disappear at a resolution transition.
        if stage_idx > min_stage:
            return target_weight
        warmup = int(getattr(args, 'crop_consistency_warmup_iters', 0))
        ramp = int(getattr(args, 'crop_consistency_ramp_iters', 0))
        if iteration < warmup:
            return 0.0
        if ramp <= 0:
            return target_weight
        progress = min(1.0, max(0.0, (iteration - warmup) / ramp))
        return target_weight * progress

    def _random_resized_crop_batch(self, images):
        """Apply differentiable per-sample RandomResizedCrop-like views."""
        _, _, height, width = images.shape
        scale_min = float(self.args.crop_consistency_scale_min)
        scale_max = float(self.args.crop_consistency_scale_max)
        log_ratio_min = math.log(self._CROP_RATIO_MIN)
        log_ratio_max = math.log(self._CROP_RATIO_MAX)
        area = height * width
        crops = []

        for sample in images.split(1, dim=0):
            crop_height = height
            crop_width = width
            top = 0
            left = 0
            found = False
            for _ in range(10):
                target_area = area * float(torch.empty(
                    (), device=images.device).uniform_(
                        scale_min, scale_max,
                        generator=self._crop_consistency_gen).item())
                aspect_ratio = math.exp(float(torch.empty(
                    (), device=images.device).uniform_(
                        log_ratio_min, log_ratio_max,
                        generator=self._crop_consistency_gen).item()))
                candidate_width = int(round(math.sqrt(
                    target_area * aspect_ratio)))
                candidate_height = int(round(math.sqrt(
                    target_area / aspect_ratio)))
                if (0 < candidate_width <= width
                        and 0 < candidate_height <= height):
                    crop_width = candidate_width
                    crop_height = candidate_height
                    top = int(torch.randint(
                        0, height - crop_height + 1, (),
                        device=images.device,
                        generator=self._crop_consistency_gen).item())
                    left = int(torch.randint(
                        0, width - crop_width + 1, (),
                        device=images.device,
                        generator=self._crop_consistency_gen).item())
                    found = True
                    break

            if not found:
                input_ratio = width / height
                if input_ratio < self._CROP_RATIO_MIN:
                    crop_width = width
                    crop_height = int(round(
                        crop_width / self._CROP_RATIO_MIN))
                elif input_ratio > self._CROP_RATIO_MAX:
                    crop_height = height
                    crop_width = int(round(
                        crop_height * self._CROP_RATIO_MAX))
                top = (height - crop_height) // 2
                left = (width - crop_width) // 2

            crop = sample[:, :,
                          top:top + crop_height,
                          left:left + crop_width]
            crops.append(F.interpolate(
                crop, size=(height, width), mode='bilinear',
                align_corners=False))
        return torch.cat(crops, dim=0)

    def compute_crop_consistency_loss(self, images, full_logits, labels):
        """Distill the detached full-view distribution into cropped views."""
        self._last_crop_consistency_active = 0
        self._last_crop_consistency_agreement = 0.0
        self._last_crop_consistency_target_acc = 0.0

        confidence = F.softmax(full_logits.detach(), dim=1).gather(
            1, labels.unsqueeze(1)).squeeze(1)
        active = confidence >= float(
            self.args.crop_consistency_start_conf)
        active_idx = active.nonzero(as_tuple=True)[0]
        self._last_crop_consistency_active = int(active_idx.numel())
        if active_idx.numel() == 0:
            return images.new_zeros(())

        active_images = images.index_select(0, active_idx)
        active_labels = labels.index_select(0, active_idx)
        crop_images = self._random_resized_crop_batch(active_images)

        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            crop_logits = self.teacher_model(crop_images)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        temperature = float(self.args.crop_consistency_temperature)
        full_distribution = F.softmax(
            full_logits.detach().index_select(0, active_idx) / temperature,
            dim=1)
        crop_log_distribution = F.log_softmax(
            crop_logits / temperature, dim=1)
        per_sample_kl = F.kl_div(
            crop_log_distribution, full_distribution,
            reduction='none').sum(dim=1) * (temperature ** 2)

        # Divide by the original batch size: the strength does not jump when
        # a different number of samples crosses the confidence gate.
        loss = per_sample_kl.sum() / labels.shape[0]
        with torch.no_grad():
            crop_prediction = crop_logits.argmax(dim=1)
            full_prediction = full_logits.detach().index_select(
                0, active_idx).argmax(dim=1)
            self._last_crop_consistency_agreement = (
                crop_prediction == full_prediction).float().mean().item()
            self._last_crop_consistency_target_acc = (
                crop_prediction == active_labels).float().mean().item()
        return loss
