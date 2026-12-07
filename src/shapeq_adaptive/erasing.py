"""Confidence-gated CAM erasing for ShapeQ synthesis."""

import torch
import torch.nn.functional as F


class CamErasingMixin:
    erase_ratio = 0.2
    erase_weight = 0.1
    erase_rounds = 3
    erase_start_confidence = 0.3
    erase_min_confidence = 0.1
    erase_confidence_ratio = 0.6

    @staticmethod
    def _target_confidence(logits, labels):
        return logits.detach().softmax(dim=1).gather(1, labels[:, None]).squeeze(1)

    def _run_cam_erasing(self, latent, labels, clean_logits):
        """Backpropagate through the retained pixels of each eligible view."""
        confidence = self._target_confidence(clean_logits, labels)
        active = (confidence >= self.erase_start_confidence).nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            return

        previous_confidence = confidence[active]
        previous_mask = None
        erased_pixels = 0
        batch_size = labels.numel()
        original_bn_state = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            for round_idx in range(self.erase_rounds):
                round_labels = labels[active]
                round_latent = latent if active.numel() == batch_size else latent[active]
                image = self._latent_to_image(round_latent)
                pixels = image.shape[-2] * image.shape[-1]
                count = min(max(int(pixels * self.erase_ratio), 1), pixels - erased_pixels - 1)
                mask, erased = self._erase_cam_view(image, round_labels, previous_mask, count)
                erased_pixels += count

                jittered = self._random_jitter(erased, generator=self._erase_jitter_gen)
                logits = self.teacher_model(jittered)
                loss = F.cross_entropy(logits, round_labels, reduction='sum')
                (self.erase_weight * loss / batch_size).backward()
                if erased_pixels >= pixels - 1 or round_idx + 1 == self.erase_rounds:
                    break

                confidence = self._target_confidence(logits, round_labels)
                keep = ((confidence >= self.erase_min_confidence)
                        & (confidence >= self.erase_confidence_ratio * previous_confidence))
                if not keep.any():
                    break
                active = active[keep]
                previous_confidence = confidence[keep]
                previous_mask = mask[keep]
        finally:
            self.bn_matcher.enabled = original_bn_state

    def _erase_cam_view(self, image, labels, previous_mask, count):
        with torch.no_grad():
            fill = image.mean(dim=(2, 3), keepdim=True)
            probe = image if previous_mask is None else torch.where(previous_mask, fill, image)
            self.teacher_model(probe)
            cam = self._get_cam_heatmap(labels)
            scores = F.interpolate(
                cam[:, None], size=image.shape[-2:], mode='bilinear', align_corners=False,
            ).flatten(1)
            if previous_mask is None:
                mask = torch.zeros_like(scores, dtype=torch.bool)
            else:
                mask = previous_mask.flatten(1).clone()
                scores = scores.masked_fill(mask, float('-inf'))
            mask.scatter_(1, scores.topk(count, dim=1).indices, True)
            mask = mask.reshape(-1, 1, *image.shape[-2:])
        return mask, torch.where(mask, fill, image)
