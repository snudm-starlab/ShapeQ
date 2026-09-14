"""Structured logging and history records for one optimization step."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class StepArtifacts:
    output: Any
    total_loss: Any
    onehot_loss: Any
    bn_loss: Any
    tv_loss: Any
    cam_loss: Any
    cam_area_loss: Any
    cam_compact_loss: Any
    edge_loss: Any
    crop_consistency_loss: Any
    crop_consistency_weight: float
    shape_loss: Any
    shape_weight: float
    adv_erase_loss: Any
    l2_loss: Any
    grad_norm: float
    erase_rounds_mean: float
    erase_rounds_min: int
    erase_rounds_max: int
    erase_active_start: int
    erase_round_hist: list


class StepOutputMixin:
    def _log_iteration(self, step, args, labels, stage_idx, iteration):
        output = step.output
        total_loss = step.total_loss
        onehot_loss = step.onehot_loss
        bn_loss = step.bn_loss
        tv_loss = step.tv_loss
        cam_loss = step.cam_loss
        cam_area_loss = step.cam_area_loss
        cam_compact_loss = step.cam_compact_loss
        edge_loss = step.edge_loss
        crop_consistency_loss = step.crop_consistency_loss
        crop_consistency_weight = step.crop_consistency_weight
        shape_loss = step.shape_loss
        shape_weight = step.shape_weight
        adv_erase_loss = step.adv_erase_loss
        l2_loss = step.l2_loss
        grad_norm = step.grad_norm
        erase_rounds_mean = step.erase_rounds_mean
        erase_rounds_min = step.erase_rounds_min
        erase_rounds_max = step.erase_rounds_max
        erase_active_start = step.erase_active_start
        erase_round_hist = step.erase_round_hist
        # 로깅
        if iteration % args.log_interval == 0:
            gt = labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            if getattr(args, 'edge_loss_mode', 'entropy') == 'contour':
                edge_str = (
                    f"Contour: {edge_loss.item():.4f}"
                    f"(dir={getattr(self, '_last_edge_direction', 0):.3f},"
                    f"iso={getattr(self, '_last_edge_isolation', 0):.3f},"
                    f"ms={getattr(self, '_last_edge_multiscale', 0):.3f},"
                    f"softA={getattr(self, '_last_soft_cam_area', 0):.3f},"
                    f"bgR={getattr(self, '_last_edge_background_ratio', 0):.3f},"
                    f"bgL={getattr(self, '_last_edge_background_loss', 0):.3f}) | "
                )
            else:
                edge_str = (
                    f"Edge: {edge_loss.item():.4f}"
                    f"(H={getattr(self, '_last_edge_entropy', 0):.2f}) | "
                )
            adv_erase_str = ""
            if args.use_cam_erasing and args.lambda_adv_erase > 0:
                hist_str = ','.join(
                    f'{round_idx}:{count}'
                    for round_idx, count in enumerate(erase_round_hist)
                )
                adv_erase_str = (
                    f"AdvErase(mean={erase_rounds_mean:.2f},"
                    f"range={erase_rounds_min}-{erase_rounds_max},"
                    f"hist={hist_str}): {adv_erase_loss.item():.4f} | "
                )
                if getattr(args, 'erase_loss_mode', 'ce') == 'target_margin':
                    adv_erase_str += (
                        f"EraseMargin(mean={self._last_erase_margin:.3f},"
                        f"sat={self._last_erase_satisfied_ratio:.2f}) | "
                    )
            shape_str = ""
            if args.use_shape_shuffle and args.lambda_shape > 0:
                shape_str = (
                    f"Shape(w={shape_weight:.4f},"
                    f"active={self._last_shape_active}): "
                    f"{shape_loss.item():.4f}"
                )
                shape_mode = getattr(args, 'shape_loss_mode', 'legacy')
                if shape_mode == 'target_margin':
                    shape_str += (
                        f"(margin={self._last_shape_margin:.3f},"
                        f"sat={self._last_shape_satisfied_ratio:.2f})"
                    )
                elif shape_mode == 'cam_relative_margin':
                    shape_str += (
                        f"(drop={self._last_shape_margin:.3f},"
                        f"sat={self._last_shape_satisfied_ratio:.2f},"
                        f"patches={self._last_shape_selected_patches:.1f}"
                        f"[{self._last_shape_selected_patches_min}-"
                        f"{self._last_shape_selected_patches_max}])"
                    )
                elif shape_mode in ('lowpass_margin',
                                     'multiscale_lowpass_margin'):
                    shape_str += (
                        f"(lowpass_margin={self._last_shape_margin:.3f},"
                        f"sat={self._last_shape_satisfied_ratio:.2f},"
                        f"size={self._last_shape_lowpass_size})"
                    )
                elif shape_mode == 'controlled_local_shape':
                    shape_str += (
                        f"(pos={self._last_shape_positive_margin:.3f},"
                        f"pos_sat={self._last_shape_positive_satisfied_ratio:.2f},"
                        f"neg={self._last_shape_negative_margin:.3f},"
                        f"neg_sat={self._last_shape_negative_satisfied_ratio:.2f},"
                        f"joint_sat={self._last_shape_satisfied_ratio:.2f},"
                        f"transform={self._last_shape_transform})"
                    )
                elif shape_mode == 'composition_margin':
                    shape_str += (
                        f"(whole={self._last_shape_whole_margin:.3f},"
                        f"part={self._last_shape_part_margin:.3f},"
                        f"broken={self._last_shape_broken_margin:.3f},"
                        f"part_gap={self._last_shape_part_gap:.3f},"
                        f"part_sat={self._last_shape_part_satisfied_ratio:.2f},"
                        f"broken_gap={self._last_shape_broken_gap:.3f},"
                        f"broken_sat={self._last_shape_broken_satisfied_ratio:.2f},"
                        f"joint_sat={self._last_shape_satisfied_ratio:.2f},"
                        f"transform={self._last_shape_transform})"
                    )
                shape_str += " | "
            crop_consistency_str = ""
            if getattr(args, 'lambda_crop_consistency', 0.0) > 0:
                crop_consistency_str = (
                    f"CropKL(w={crop_consistency_weight:.4f},"
                    f"active={self._last_crop_consistency_active},"
                    f"agree={self._last_crop_consistency_agreement:.2f},"
                    f"target_acc={self._last_crop_consistency_target_acc:.2f}): "
                    f"{crop_consistency_loss.item():.4f} | "
                )
            cam_phase_str = ""
            if getattr(args, 'cam_phase_auto_stop', False):
                cam_phase_str = (
                    f"CAMPhase: {self._last_cam_phase}"
                    f"(on={self._last_cam_constraints_active},"
                    f"n={self._last_cam_phase_window_count}/"
                    f"{args.cam_phase_stability_window},"
                    f"ma={self._last_cam_phase_window_area_loss:.6f},"
                    f"band={self._last_cam_phase_window_in_band:.2f},"
                    f"ce={self._last_cam_phase_window_onehot:.6f},"
                    f"lcc={self._last_cam_phase_window_lcc:.2f}) | "
                )
            stage3_peak_str = ""
            if getattr(args, 'use_stage3_peak_metrics', False):
                if self._last_stage3_peak_measured:
                    stage3_peak_str = (
                        f"S3Peak: n={self._last_stage3_peak_count:.2f},"
                        f"second/main="
                        f"{self._last_stage3_second_peak_ratio:.3f},"
                        f"dist={self._last_stage3_secondary_distance:.3f},"
                        f"multi={self._last_stage3_multi_peak_ratio:.2f},"
                        f"grid={self._last_stage3_gradcam_height}x"
                        f"{self._last_stage3_gradcam_width} | "
                    )
                else:
                    stage3_peak_str = "S3Peak: not-measured | "
            stage3_residual_str = ""
            if getattr(args, 'use_stage3_residual_metrics', False):
                if self._last_stage3_residual_measured:
                    stage3_residual_str = (
                        f"S3Residual: valid="
                        f"{self._last_stage3_residual_valid_ratio:.2f},"
                        f"spatial="
                        f"{self._last_stage3_residual_spatial_valid_ratio:.2f},"
                        f"mask={self._last_stage3_main_mask_area:.3f},"
                        f"margin={self._last_stage3_erased_margin:.3f},"
                        f"ratio="
                        f"{self._last_stage3_residual_margin_ratio:.3f},"
                        f"keep={self._last_stage3_target_retained_ratio:.2f},"
                        f"shift={self._last_stage3_residual_peak_shift:.3f},"
                        f"outside="
                        f"{self._last_stage3_residual_peak_outside_ratio:.2f},"
                        f"mass="
                        f"{self._last_stage3_residual_cam_outside_mass:.3f} | "
                    )
                else:
                    stage3_residual_str = "S3Residual: not-measured | "
            print(f"[Stage{stage_idx} "
                  f"Iter {iteration:05d}] "
                  f"Loss: {total_loss.item():.4f} | "
                  f"OneHot: {onehot_loss.item():.4f} | "
                  f"BN: {bn_loss.item():.4f} | "
                  f"TV: {tv_loss.item():.4f} | "
                  f"CAM: {cam_loss.item():.4f}"
                  f"(H={getattr(self, '_last_cam_entropy', 0):.2f},"
                  f"low_w={getattr(self, '_last_cam_lower_weight', 0):.2f}) | "
                  f"CAMArea: {cam_area_loss.item():.4f}"
                  f"(A={getattr(self, '_last_cam_area', 0):.2f},"
                  f"[{getattr(self, '_last_cam_area_min', 0):.2f},"
                  f"{getattr(self, '_last_cam_area_max', 0):.2f}],"
                  f"target=[{getattr(self, '_last_cam_area_target_min', 0):.2f},"
                  f"{getattr(self, '_last_cam_area_target_max', 0):.2f}],"
                  f"tp={getattr(self, '_last_cam_area_target_progress', 0):.2f},"
                  f"w={getattr(self, '_last_cam_area_applied_weight', 0):.2f},"
                  f"in={getattr(self, '_last_cam_area_in_band_ratio', 0):.2f},"
                  f"cc={getattr(self, '_last_cam_component_count', 0):.2f},"
                  f"lcc={getattr(self, '_last_cam_lcc_ratio', 0):.2f},"
                  f"one={getattr(self, '_last_cam_single_component_ratio', 0):.2f}) | "
                  f"CCompact: {cam_compact_loss.item():.4f} | "
                  f"{cam_phase_str}"
                  f"{stage3_peak_str}"
                  f"{stage3_residual_str}"
                  f"Anchor(w={getattr(self, '_last_cam_anchor_weight', 0):.2f},"
                  f"d={getattr(self, '_last_cam_anchor_distance', 0):.3f},"
                  f"max={getattr(self, '_last_cam_anchor_distance_max', 0):.3f}) | "
                  f"{edge_str}"
                  f"{crop_consistency_str}"
                  f"{shape_str}"
                  f"{adv_erase_str}"
                  f"L2: {l2_loss.item():.4f} | "
                  f"Grad: {grad_norm:.6f} | "
                  f"Acc: {100*d_acc:.1f}%")


    def _build_history_record(self, step):
        output = step.output
        total_loss = step.total_loss
        onehot_loss = step.onehot_loss
        bn_loss = step.bn_loss
        tv_loss = step.tv_loss
        cam_loss = step.cam_loss
        cam_area_loss = step.cam_area_loss
        cam_compact_loss = step.cam_compact_loss
        edge_loss = step.edge_loss
        crop_consistency_loss = step.crop_consistency_loss
        crop_consistency_weight = step.crop_consistency_weight
        shape_loss = step.shape_loss
        shape_weight = step.shape_weight
        adv_erase_loss = step.adv_erase_loss
        l2_loss = step.l2_loss
        grad_norm = step.grad_norm
        erase_rounds_mean = step.erase_rounds_mean
        erase_rounds_min = step.erase_rounds_min
        erase_rounds_max = step.erase_rounds_max
        erase_active_start = step.erase_active_start
        erase_round_hist = step.erase_round_hist
        return {
            'total': total_loss.item(),
            'onehot': onehot_loss.item(),
            'bn': bn_loss.item(),
            'tv': tv_loss.item(),
            'cam': cam_loss.item(),
            'cam_area': cam_area_loss.item(),
            'cam_compact': cam_compact_loss.item(),
            'cam_anchor_weight': getattr(self, '_last_cam_anchor_weight', 0.0),
            'cam_anchor_distance': getattr(self, '_last_cam_anchor_distance', 0.0),
            'cam_anchor_distance_max': getattr(
                self, '_last_cam_anchor_distance_max', 0.0),
            'edge': edge_loss.item(),
            'crop_consistency': crop_consistency_loss.item(),
            'crop_consistency_weight': crop_consistency_weight,
            'crop_consistency_active': self._last_crop_consistency_active,
            'crop_consistency_agreement': (
                self._last_crop_consistency_agreement),
            'crop_consistency_target_acc': (
                self._last_crop_consistency_target_acc),
            'edge_direction': getattr(self, '_last_edge_direction', 0.0),
            'edge_isolation': getattr(self, '_last_edge_isolation', 0.0),
            'edge_multiscale': getattr(self, '_last_edge_multiscale', 0.0),
            'soft_cam_area': getattr(self, '_last_soft_cam_area', 0.0),
            'edge_background_ratio': getattr(
                self, '_last_edge_background_ratio', 0.0),
            'edge_background_loss': getattr(
                self, '_last_edge_background_loss', 0.0),
            'shape': shape_loss.item(),
            'shape_weight': shape_weight,
            'shape_active': self._last_shape_active,
            'shape_margin': self._last_shape_margin,
            'shape_satisfied_ratio': self._last_shape_satisfied_ratio,
            'shape_selected_patches': self._last_shape_selected_patches,
            'shape_selected_patches_min': self._last_shape_selected_patches_min,
            'shape_selected_patches_max': self._last_shape_selected_patches_max,
            'shape_lowpass_size': self._last_shape_lowpass_size,
            'shape_positive_margin': self._last_shape_positive_margin,
            'shape_negative_margin': self._last_shape_negative_margin,
            'shape_positive_satisfied_ratio': (
                self._last_shape_positive_satisfied_ratio),
            'shape_negative_satisfied_ratio': (
                self._last_shape_negative_satisfied_ratio),
            'shape_transform': self._last_shape_transform,
            'shape_whole_margin': self._last_shape_whole_margin,
            'shape_part_margin': self._last_shape_part_margin,
            'shape_broken_margin': self._last_shape_broken_margin,
            'shape_part_gap': self._last_shape_part_gap,
            'shape_broken_gap': self._last_shape_broken_gap,
            'shape_part_satisfied_ratio': (
                self._last_shape_part_satisfied_ratio),
            'shape_broken_satisfied_ratio': (
                self._last_shape_broken_satisfied_ratio),
            'adv_erase': adv_erase_loss.item(),
            'erase_margin': self._last_erase_margin,
            'erase_satisfied_ratio': self._last_erase_satisfied_ratio,
            'l2': l2_loss.item(),
            'grad': grad_norm,
            'cam_entropy': getattr(self, '_last_cam_entropy', 0.0),
            'cam_lower_weight': getattr(self, '_last_cam_lower_weight', 0.0),
            'cam_area_ratio': getattr(self, '_last_cam_area', 0.0),
            'cam_area_min': getattr(self, '_last_cam_area_min', 0.0),
            'cam_area_max': getattr(self, '_last_cam_area_max', 0.0),
            'cam_area_weight': getattr(
                self, '_last_cam_area_applied_weight', 0.0),
            'cam_area_schedule_weight': getattr(
                self, '_last_cam_area_weight', 0.0),
            'cam_area_violation': getattr(
                self, '_last_cam_area_violation', 0.0),
            'cam_area_in_band_ratio': getattr(
                self, '_last_cam_area_in_band_ratio', 0.0),
            'cam_component_count': getattr(
                self, '_last_cam_component_count', 0.0),
            'cam_lcc_ratio': getattr(
                self, '_last_cam_lcc_ratio', 0.0),
            'cam_single_component_ratio': getattr(
                self, '_last_cam_single_component_ratio', 0.0),
            'cam_area_target_min': getattr(
                self, '_last_cam_area_target_min', 0.0),
            'cam_area_target_max': getattr(
                self, '_last_cam_area_target_max', 0.0),
            'cam_area_target_progress': getattr(
                self, '_last_cam_area_target_progress', 0.0),
            'cam_phase': getattr(self, '_last_cam_phase', 'legacy'),
            'cam_constraints_active': getattr(
                self, '_last_cam_constraints_active', 1),
            'cam_phase_window_count': getattr(
                self, '_last_cam_phase_window_count', 0),
            'cam_phase_window_area_loss': getattr(
                self, '_last_cam_phase_window_area_loss', 0.0),
            'cam_phase_window_in_band': getattr(
                self, '_last_cam_phase_window_in_band', 0.0),
            'cam_phase_window_onehot': getattr(
                self, '_last_cam_phase_window_onehot', 0.0),
            'cam_phase_window_lcc': getattr(
                self, '_last_cam_phase_window_lcc', 0.0),
            'stage3_peak_measured': getattr(
                self, '_last_stage3_peak_measured', 0),
            'stage3_peak_count': getattr(
                self, '_last_stage3_peak_count', float('nan')),
            'stage3_second_peak_ratio': getattr(
                self, '_last_stage3_second_peak_ratio', float('nan')),
            'stage3_secondary_distance': getattr(
                self, '_last_stage3_secondary_distance', float('nan')),
            'stage3_multi_peak_ratio': getattr(
                self, '_last_stage3_multi_peak_ratio', float('nan')),
            'stage3_gradcam_height': getattr(
                self, '_last_stage3_gradcam_height', 0),
            'stage3_gradcam_width': getattr(
                self, '_last_stage3_gradcam_width', 0),
            'stage3_residual_measured': getattr(
                self, '_last_stage3_residual_measured', 0),
            'stage3_residual_valid_ratio': getattr(
                self, '_last_stage3_residual_valid_ratio', float('nan')),
            'stage3_residual_spatial_valid_ratio': getattr(
                self, '_last_stage3_residual_spatial_valid_ratio',
                float('nan')),
            'stage3_main_mask_area': getattr(
                self, '_last_stage3_main_mask_area', float('nan')),
            'stage3_clean_target_logit': getattr(
                self, '_last_stage3_clean_target_logit', float('nan')),
            'stage3_erased_target_logit': getattr(
                self, '_last_stage3_erased_target_logit', float('nan')),
            'stage3_clean_margin': getattr(
                self, '_last_stage3_clean_margin', float('nan')),
            'stage3_erased_margin': getattr(
                self, '_last_stage3_erased_margin', float('nan')),
            'stage3_margin_drop': getattr(
                self, '_last_stage3_margin_drop', float('nan')),
            'stage3_residual_margin_ratio': getattr(
                self, '_last_stage3_residual_margin_ratio', float('nan')),
            'stage3_residual_confidence_ratio': getattr(
                self, '_last_stage3_residual_confidence_ratio', float('nan')),
            'stage3_target_retained_ratio': getattr(
                self, '_last_stage3_target_retained_ratio', float('nan')),
            'stage3_residual_peak_shift': getattr(
                self, '_last_stage3_residual_peak_shift', float('nan')),
            'stage3_residual_peak_outside_ratio': getattr(
                self, '_last_stage3_residual_peak_outside_ratio',
                float('nan')),
            'stage3_residual_cam_outside_mass': getattr(
                self, '_last_stage3_residual_cam_outside_mass', float('nan')),
            # erase_rounds는 기존 consumer와의 호환을 위해 평균값으로 유지하고,
            # 분포를 복원할 수 있도록 추가 필드를 제공한다.
            'erase_rounds': erase_rounds_mean,
            'erase_rounds_mean': erase_rounds_mean,
            'erase_rounds_min': erase_rounds_min,
            'erase_rounds_max': erase_rounds_max,
            'erase_active_start': erase_active_start,
            'erase_round_hist': ','.join(map(str, erase_round_hist)),
        }
