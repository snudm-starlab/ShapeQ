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

    def _compute_cam_erasing_loss(self, latent, labels, clean_logits):
        """Train the latent to preserve the target after masking high-CAM pixels."""
        args = self.args
        batch_size = labels.shape[0]
        save_cam_vis = getattr(args, 'save_cam_vis', False)
        active_indices = None
        if args.erase_start_conf > 0:
            confidence = clean_logits.detach().softmax(dim=1).gather(
                1, labels.unsqueeze(1),
            ).squeeze(1)
            active_indices = (confidence >= args.erase_start_conf).nonzero(
                as_tuple=True,
            )[0]
            if active_indices.numel() == 0:
                return None, 0, None
            labels = labels.index_select(0, active_indices)

        if active_indices is None:
            image = self._latent_to_image(latent)
        elif save_cam_vis:
            full_image = self._latent_to_image(latent)
            image = full_image.index_select(0, active_indices)
        else:
            image = self._latent_to_image(latent.index_select(0, active_indices))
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

        if save_cam_vis:
            keep_mask = ~mask
            if active_indices is None:
                self._last_erased_image = erased.detach()
                self._last_erase_mask = keep_mask
            else:
                # Preserve the original batch order for side-by-side previews.
                self._last_erased_image = full_image.detach().clone()
                self._last_erased_image.index_copy_(0, active_indices, erased.detach())
                self._last_erase_mask = keep_mask.new_ones((batch_size, 1, height, width))
                self._last_erase_mask.index_copy_(0, active_indices, keep_mask)
        # Keep each eligible sample's weight independent of the active count.
        margins = None
        if getattr(args, 'erase_loss_mode', 'ce') == 'target_margin':
            margins = self._target_logit_margin(logits, labels)
            loss = F.relu(args.erase_margin - margins).sum()
            margins = margins.detach()
        else:
            loss = F.cross_entropy(logits, labels, reduction='sum')
        return loss / batch_size, labels.shape[0], margins
