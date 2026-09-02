"""Visualization output for adaptive ShapeQ experiments."""

import os

import torch
import torch.nn.functional as F
from torchvision.utils import save_image


class AdaptiveVisualizationMixin:
    def _save_cam_visualization(self, latent, labels, stage_idx, resolution,
                                iteration):
        """기존 CAM과 foreground-shuffle/soft-union 진단 이미지를 저장."""
        super()._save_cam_visualization(
            latent, labels, stage_idx, resolution, iteration)
        cam_dir = os.path.join(
            self.args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}',
            'cam',
        )
        os.makedirs(cam_dir, exist_ok=True)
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
            if residual is not None:
                erase_mask = residual['erase_mask'].cpu()
                erased_vis = self._normalize_for_save(
                    residual['erased_image'])
                residual_gradcam = residual['gradcam']
                residual_up = F.interpolate(
                    residual_gradcam.unsqueeze(1),
                    size=image.shape[-2:], mode='bilinear',
                    align_corners=False,
                ).squeeze(1)
                residual_heat = self._colorize_cam(residual_up).cpu()
                residual_overlay = (
                    0.5 * erased_vis + 0.5 * residual_heat).clamp(0, 1)

                residual_peak_map = torch.zeros_like(residual_gradcam)
                residual_peak_map.flatten(1).scatter_(
                    1, residual['peak_indices'].unsqueeze(1), 1.0)
                residual_peak_marker = F.interpolate(
                    residual_peak_map.unsqueeze(1),
                    size=image.shape[-2:], mode='nearest').cpu()
                marker_rgb = torch.zeros_like(residual_overlay)
                marker_rgb[:, 1:2] = residual_peak_marker
                residual_peak_overlay = (
                    residual_overlay * (1.0 - 0.7 * residual_peak_marker)
                    + marker_rgb * (0.7 * residual_peak_marker)
                ).clamp(0, 1)

                save_image(
                    erase_mask.expand(-1, 3, -1, -1),
                    os.path.join(
                        cam_dir,
                        f'stage3_mainregion_mask_iter{iteration:05d}.png'),
                    nrow=8, padding=2,
                )
                save_image(
                    erased_vis,
                    os.path.join(
                        cam_dir,
                        f'stage3_mainregion_erased_iter{iteration:05d}.png'),
                    nrow=8, padding=2,
                )
                save_image(
                    residual_peak_overlay,
                    os.path.join(
                        cam_dir,
                        f'stage3_residual_camoverlay_iter{iteration:05d}.png'),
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
                residual_metrics = residual['metrics']
                print(
                    "  -> Stage3 residual 진단 저장: "
                    f"mask={residual_metrics['main_mask_area']:.3f}, "
                    f"margin_ratio="
                    f"{residual_metrics['residual_margin_ratio']:.3f}, "
                    f"target_keep="
                    f"{residual_metrics['target_retained_ratio']:.2f}, "
                    f"peak_outside="
                    f"{residual_metrics['residual_peak_outside_ratio']:.2f}, "
                    f"outside_mass="
                    f"{residual_metrics['residual_cam_outside_mass']:.3f}"
                )

