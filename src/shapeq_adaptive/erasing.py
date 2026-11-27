"""CAM-guided erasing objective for synthetic image generation."""

import torch
import torch.nn.functional as F


class AdaptiveErasingMixin:
    def _set_seed(self, seed):
        super()._set_seed(seed)
        if (getattr(self.args, 'use_cam_erasing', False)
                and self.args.lambda_adv_erase > 0):
            self._erase_jitter_gen = torch.Generator(device=self.device)
            self._erase_jitter_gen.manual_seed(seed + 10007)

    def _compute_cam_erasing_loss(self, latent, labels):
        """Train the latent to preserve the target after masking high-CAM pixels."""
        args = self.args
        image = self._latent_to_image(latent)
        height, width = image.shape[-2:]
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            with torch.no_grad():
                # Use an unjittered probe so the CAM aligns with the mask coordinates.
                self.teacher_model(image.detach())
                cam = self._get_cam_heatmap(labels)
                scores = F.interpolate(
                    cam.unsqueeze(1), size=(height, width),
                    mode='bilinear', align_corners=False,
                ).flatten(1)
                pixels = height * width
                count = min(max(int(pixels * args.cam_erase_ratio), 1), pixels - 1)
                indices = scores.topk(count, dim=1).indices
                mask = torch.zeros_like(scores, dtype=torch.bool)
                mask.scatter_(1, indices, True)
                mask = mask.view(-1, 1, height, width)
                fill = image.detach().mean(dim=(2, 3), keepdim=True)

            erased = torch.where(mask, fill, image)
            erased_aug = self._random_jitter(
                erased, padding=args.jitter_padding,
                generator=self._erase_jitter_gen,
            )
            logits = self.teacher_model(erased_aug)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled
        return self.criterion(logits, labels)
