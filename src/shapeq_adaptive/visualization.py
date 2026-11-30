"""Visualization output for adaptive ShapeQ experiments."""

import os

import torch
import torch.nn.functional as F
from torchvision.utils import save_image


class AdaptiveVisualizationMixin:
    def _save_cam_visualization(self, latent, labels, stage_idx, resolution,
                                iteration):
        """Save CAM maps and previews of the auxiliary views."""
        super()._save_cam_visualization(
            latent, labels, stage_idx, resolution, iteration)
        cam_dir = os.path.join(
            self.args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}',
            'cam',
        )
        os.makedirs(cam_dir, exist_ok=True)
        if self._last_erased_image is not None:
            erased = self._last_erased_image
            # The legacy save path normalizes CPU tensors in-place.
            preview = erased.clone() if self.args.no_input_normalize else erased
            keep_mask = self._last_erase_mask.detach().cpu().float()
            save_image(
                self._normalize_for_save(preview),
                os.path.join(cam_dir, f'erased_iter{iteration:05d}.png'),
                nrow=8, padding=2,
            )
            save_image(
                keep_mask.expand(-1, 3, -1, -1),
                os.path.join(cam_dir, f'mask_iter{iteration:05d}.png'),
                nrow=8, padding=2,
            )
            if getattr(self.args, 'save_erased_cam', False):
                cam_input = erased.clone() if self.args.no_input_normalize else erased
                overlay, heat, _ = self._compute_cam_overlay(
                    cam_input, labels, self.args.cam_vis_alpha,
                )
                save_image(
                    overlay,
                    os.path.join(cam_dir, f'erased_camoverlay_iter{iteration:05d}.png'),
                    nrow=8, padding=2,
                )
                save_image(
                    heat,
                    os.path.join(cam_dir, f'erased_camheat_iter{iteration:05d}.png'),
                    nrow=8, padding=2,
                )
        if self._last_shape_shuffled_image is not None:
            shuffled_vis = self._normalize_for_save(
                self._last_shape_shuffled_image)
            if self.args.shape_loss_mode == 'controlled_local_shape':
                suppressed_name = 'shape_suppressed'
            elif self.args.shape_loss_mode == 'composition_margin':
                suppressed_name = 'shape_broken'
            else:
                suppressed_name = 'shape_shuffle'
            save_image(
                shuffled_vis,
                os.path.join(
                    cam_dir, f'{suppressed_name}_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if self._last_shape_foreground_mask is not None:
            foreground_vis = self._last_shape_foreground_mask.detach().cpu()
            foreground_vis = foreground_vis.expand(-1, 3, -1, -1).clamp(0, 1)
            save_image(
                foreground_vis,
                os.path.join(
                    cam_dir, f'shape_foreground_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if self._last_shape_lowpass_image is not None:
            lowpass_vis = self._normalize_for_save(
                self._last_shape_lowpass_image)
            positive_name = (
                'shape_bilateral' if self.args.shape_loss_mode
                == 'controlled_local_shape' else 'shape_lowpass')
            save_image(
                lowpass_vis,
                os.path.join(
                    cam_dir, f'{positive_name}_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if self._last_shape_part_image is not None:
            part_vis = self._normalize_for_save(
                self._last_shape_part_image)
            save_image(
                part_vis,
                os.path.join(
                    cam_dir, f'shape_part_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if self._soft_cam_ema is not None:
            soft_mask_vis = self._soft_cam_ema.detach().cpu().expand(
                -1, 3, -1, -1).clamp(0, 1)
            save_image(
                soft_mask_vis,
                os.path.join(
                    cam_dir, f'softcam_union_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if getattr(self.args, 'use_stage3_peak_metrics', False):
            with torch.no_grad():
                image = self._latent_to_image(latent)
            gradcam, peak_metrics, rank_map, residual = (
                self._clean_stage3_peak_diagnostic(image, labels))
            gradcam_up = F.interpolate(
                gradcam.unsqueeze(1), size=image.shape[-2:],
                mode='bilinear', align_corners=False,
            ).squeeze(1)
            heat = self._colorize_cam(gradcam_up).cpu()
            image_vis = self._normalize_for_save(image)
            overlay = (0.5 * image_vis + 0.5 * heat).clamp(0, 1)

            primary = F.interpolate(
                (rank_map == 1).float().unsqueeze(1),
                size=image.shape[-2:], mode='nearest',
            ).cpu()
            secondary = F.interpolate(
                (rank_map == 2).float().unsqueeze(1),
                size=image.shape[-2:], mode='nearest',
            ).cpu()
            marker = torch.zeros_like(overlay)
            marker[:, 1:2] = primary       # dominant peak: green
            marker[:, 0:1] = secondary     # secondary peaks: red
            marker_mask = torch.maximum(primary, secondary)
            peak_overlay = (
                overlay * (1.0 - 0.7 * marker_mask)
                + marker * (0.7 * marker_mask)
            ).clamp(0, 1)

            save_image(
                heat,
                os.path.join(
                    cam_dir, f'stage3_gradcamheat_iter{iteration:05d}.png'),
                nrow=8, padding=2,
            )
            save_image(
                peak_overlay,
                os.path.join(
                    cam_dir, f'stage3_peakoverlay_iter{iteration:05d}.png'),
                nrow=8, padding=2,
            )
            print(
                "  -> Stage3 peak 진단 저장: "
                f"peaks={peak_metrics['peak_count']:.2f}, "
                f"second/main={peak_metrics['second_peak_ratio']:.3f}, "
                f"distance={peak_metrics['secondary_distance']:.3f}, "
                f"multi={peak_metrics['multi_peak_ratio']:.2f}"
            )
            if residual is not None:
                self._save_stage3_residual_visualization(cam_dir, iteration, residual)

    def _save_stage3_residual_visualization(self, cam_dir, iteration, residual):
        mask = residual['mask'].cpu()
        erased = self._normalize_for_save(residual['erased_image'])
        gradcam = residual['gradcam']
        gradcam_up = F.interpolate(
            gradcam.unsqueeze(1), size=mask.shape[-2:], mode='bilinear',
            align_corners=False,
        ).squeeze(1)
        overlay = (0.5 * erased + 0.5 * self._colorize_cam(gradcam_up).cpu()).clamp(0, 1)

        peak_map = torch.zeros_like(gradcam).flatten(1)
        peak_indices = gradcam.flatten(1).argmax(1, keepdim=True)
        peak_map.scatter_(1, peak_indices, 1)
        peak_map *= residual['spatial_valid'].unsqueeze(1)
        marker = F.interpolate(
            peak_map.view_as(gradcam).unsqueeze(1), size=mask.shape[-2:],
            mode='nearest',
        ).cpu()
        green = torch.zeros_like(overlay)
        green[:, 1:2] = marker
        overlay = overlay * (1 - 0.7 * marker) + 0.7 * green

        for name, preview in (
                ('stage3_mainregion_mask', mask.expand(-1, 3, -1, -1)),
                ('stage3_mainregion_erased', erased),
                ('stage3_residual_camoverlay', overlay)):
            save_image(preview, os.path.join(cam_dir, f'{name}_iter{iteration:05d}.png'),
                       nrow=8, padding=2)

