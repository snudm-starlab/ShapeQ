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

    def _run_cam_erasing(self, latent, labels, clean_logits):
        """Backpropagate each erased view, reusing only detached masks between rounds."""
        args = self.args
        batch_size = labels.shape[0]
        save_cam_vis = getattr(args, 'save_cam_vis', False)
        max_rounds = getattr(args, 'erase_k_max', 1)
        round_decay = getattr(args, 'erase_round_decay', 1.0)
        round_counts = (torch.zeros_like(labels) if max_rounds > 1 else None)
        active_indices = torch.arange(batch_size, device=labels.device)
        previous_conf = None
        if args.erase_start_conf > 0 or max_rounds > 1:
            previous_conf = clean_logits.detach().softmax(dim=1).gather(
                1, labels.unsqueeze(1),
            ).squeeze(1)
        if args.erase_start_conf > 0:
            active_indices = (previous_conf >= args.erase_start_conf).nonzero(
                as_tuple=True,
            )[0]
            if active_indices.numel() == 0:
                return None, 0, None, round_counts
            previous_conf = previous_conf.index_select(0, active_indices)
        active_start = active_indices.numel()
        mask = None
        erased_pixels = 0
        total_loss = None
        round_margins = []
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            for round_idx in range(max_rounds):
                full_batch = active_indices.numel() == batch_size
                round_latent = (latent if full_batch
                                else latent.index_select(0, active_indices))
                round_labels = (labels if full_batch
                                else labels.index_select(0, active_indices))
                image = self._latent_to_image(round_latent)
                height, width = image.shape[-2:]
                pixels = height * width
                count = min(max(int(pixels * args.cam_erase_ratio), 1),
                            pixels - erased_pixels - 1)
                mask, erased = self._erase_cam_view(
                    image, round_labels, mask, count, active_indices,
                )
                erased_pixels += count
                if round_counts is not None:
                    round_counts[active_indices] += 1

                erased_aug = self._random_jitter(
                    erased, padding=args.jitter_padding,
                    generator=self._erase_jitter_gen,
                )
                logits = self.teacher_model(erased_aug)
                if getattr(args, 'erase_loss_mode', 'ce') == 'target_margin':
                    margins = self._target_logit_margin(logits, round_labels)
                    loss = F.relu(args.erase_margin - margins).sum()
                    round_margins.append(margins.detach())
                else:
                    loss = F.cross_entropy(logits, round_labels, reduction='sum')
                # Keep each sample's weight independent of the active count.
                round_loss = (loss / batch_size) * round_decay ** round_idx
                (args.lambda_adv_erase * round_loss).backward()
                measured_loss = round_loss.detach()
                total_loss = (measured_loss if total_loss is None
                              else total_loss + measured_loss)

                if save_cam_vis:
                    if self._last_erased_image is None:
                        with torch.no_grad():
                            self._last_erased_image = (
                                image.detach().clone() if full_batch
                                else self._latent_to_image(latent.detach()))
                        self._last_erase_mask = mask.new_ones(
                            (batch_size, 1, height, width))
                    self._last_erased_image.index_copy_(0, active_indices, erased.detach())
                    self._last_erase_mask.index_copy_(0, active_indices, ~mask)
                if erased_pixels >= pixels - 1 or round_idx + 1 == max_rounds:
                    break

                confidence = logits.detach().softmax(dim=1).gather(
                    1, round_labels.unsqueeze(1),
                ).squeeze(1)
                keep = ((confidence >= args.erase_conf_abs)
                        & (confidence >= args.erase_conf_drop * previous_conf))
                surviving = keep.nonzero(as_tuple=True)[0]
                if surviving.numel() == 0:
                    break
                active_indices = active_indices.index_select(0, surviving)
                previous_conf = confidence.index_select(0, surviving)
                mask = mask.index_select(0, surviving)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        margins = torch.cat(round_margins) if round_margins else None
        return total_loss, active_start, margins, round_counts

    def _erase_cam_view(self, image, labels, previous_mask, count, active_indices):
        height, width = image.shape[-2:]
        with torch.no_grad():
            fill = image.detach().mean(dim=(2, 3), keepdim=True)
            # Recompute CAM on the unjittered view from the preceding round.
            probe = image.detach() if previous_mask is None else torch.where(
                previous_mask, fill, image.detach())
            self.teacher_model(probe)
            cam = self._get_cam_heatmap(labels)
            if previous_mask is not None:
                self._accumulate_soft_cam_round(cam, active_indices, (height, width))
            scores = F.interpolate(
                cam.unsqueeze(1), size=(height, width),
                mode='bilinear', align_corners=False,
            ).flatten(1)
            if previous_mask is None:
                mask = torch.zeros_like(scores, dtype=torch.bool)
            else:
                mask = previous_mask.flatten(1).clone()
                scores = scores.masked_fill(mask, float('-inf'))
            mask.scatter_(1, scores.topk(count, dim=1).indices, True)
            mask = mask.view(-1, 1, height, width)
        return mask, torch.where(mask, fill, image)
