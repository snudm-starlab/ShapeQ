"""TSV history writers for adaptive generation diagnostics."""

import csv
import os

from .diagnostics import STAGE3_RESIDUAL_METRICS, STAGE3_RESIDUAL_SAMPLE_FIELDS


class AdaptiveHistoryMixin:
    def _save_loss_history(self, loss_history, batch_idx=0):
        """Write the optimization history as TSV."""
        loss_path = os.path.join(
            self.args.output_dir,
            f'loss_history_batch{batch_idx:04d}.txt',
        )
        record_erasing = (getattr(self.args, 'use_cam_erasing', False)
                          and self.args.lambda_adv_erase > 0)
        erase_columns = '\tadv_erase\terase_active_start' if record_erasing else ''
        record_margin = (record_erasing
                         and getattr(self.args, 'erase_loss_mode', 'ce') == 'target_margin')
        if record_margin:
            erase_columns += '\terase_margin\terase_satisfied_ratio'
        record_rounds = record_erasing and getattr(self.args, 'erase_k_max', 1) > 1
        if record_rounds:
            erase_columns += '\terase_rounds_mean\terase_rounds_min\terase_rounds_max\terase_round_hist'
        record_residual = getattr(self.args, 'use_stage3_residual_metrics', False)
        residual_columns = ''
        if record_residual:
            residual_columns = '\tstage3_residual_measured' + ''.join(
                f'\t{name}' for name in STAGE3_RESIDUAL_METRICS)
        with open(loss_path, 'w') as f:
            f.write(
                "stage\tresolution\titeration\ttotal\tonehot\tbn\ttv\tcam\t"
                "shape\tshape_weight\tshape_active\tshape_margin\t"
                "shape_satisfied_ratio\tshape_selected_patches\t"
                "shape_selected_patches_min\tshape_selected_patches_max\t"
                "shape_lowpass_size\tshape_positive_margin\t"
                "shape_negative_margin\tshape_positive_satisfied_ratio\t"
                "shape_negative_satisfied_ratio\tshape_transform\t"
                "shape_whole_margin\tshape_part_margin\t"
                "shape_broken_margin\tshape_part_gap\tshape_broken_gap\t"
                "shape_part_satisfied_ratio\t"
                "shape_broken_satisfied_ratio\t"
                "crop_consistency\tcrop_consistency_weight\t"
                "crop_consistency_active\tcrop_consistency_agreement\t"
                "crop_consistency_target_acc\t"
                "edge\tgrad\tcam_entropy\t"
                "edge_direction\tedge_isolation\tedge_multiscale\t"
                "soft_cam_area\tedge_background_ratio\t"
                "edge_background_loss\tcam_area\tcam_compact\t"
                "cam_area_ratio\tcam_area_min\tcam_area_max\t"
                "cam_area_weight\tcam_area_schedule_weight\t"
                "cam_area_violation\tcam_area_in_band_ratio\t"
                "cam_phase\tcam_constraints_active\t"
                "cam_phase_window_count\t"
                "cam_phase_window_area_loss\t"
                "cam_phase_window_in_band\t"
                "cam_phase_window_onehot\t"
                "cam_component_count\tcam_lcc_ratio\t"
                "cam_single_component_ratio\t"
                "cam_area_target_min\tcam_area_target_max\t"
                "cam_area_target_progress\tcam_phase_window_lcc\t"
                "stage3_peak_measured\tstage3_peak_count\t"
                "stage3_second_peak_ratio\t"
                "stage3_secondary_distance\t"
                "stage3_multi_peak_ratio\t"
                f"stage3_gradcam_height\tstage3_gradcam_width{erase_columns}{residual_columns}\n"
            )
            for m in loss_history:
                erase_values = ''
                if record_erasing:
                    erase_values = (f"\t{m.get('adv_erase', 0.0):.6f}"
                                    f"\t{m.get('erase_active_start', 0)}")
                if record_margin:
                    erase_values += (f"\t{m.get('erase_margin', float('nan')):.6f}"
                                     f"\t{m.get('erase_satisfied_ratio', float('nan')):.6f}")
                if record_rounds:
                    erase_values += (f"\t{m.get('erase_rounds_mean', 0.0):.6f}"
                                     f"\t{m.get('erase_rounds_min', 0)}"
                                     f"\t{m.get('erase_rounds_max', 0)}"
                                     f"\t{m.get('erase_round_hist', '')}")
                residual_values = ''
                if record_residual:
                    residual_values = f"\t{m.get('stage3_residual_measured', 0)}" + ''.join(
                        f"\t{m.get(name, float('nan')):.6f}" for name in STAGE3_RESIDUAL_METRICS)
                f.write(
                    f"{m['stage']}\t{m['resolution']}\t{m['iteration']}\t"
                    f"{m['total']:.6f}\t{m['onehot']:.6f}\t"
                    f"{m['bn']:.6f}\t{m.get('tv', 0.0):.6f}\t"
                    f"{m.get('cam', 0.0):.6f}\t{m.get('shape', 0.0):.6f}\t"
                    f"{m.get('shape_weight', 0.0):.6f}\t"
                    f"{m.get('shape_active', 0)}\t"
                    f"{m.get('shape_margin', 0.0):.6f}\t"
                    f"{m.get('shape_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('shape_selected_patches', 0.0):.6f}\t"
                    f"{m.get('shape_selected_patches_min', 0)}\t"
                    f"{m.get('shape_selected_patches_max', 0)}\t"
                    f"{m.get('shape_lowpass_size', 0)}\t"
                    f"{m.get('shape_positive_margin', 0.0):.6f}\t"
                    f"{m.get('shape_negative_margin', 0.0):.6f}\t"
                    f"{m.get('shape_positive_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('shape_negative_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('shape_transform', 'none')}\t"
                    f"{m.get('shape_whole_margin', 0.0):.6f}\t"
                    f"{m.get('shape_part_margin', 0.0):.6f}\t"
                    f"{m.get('shape_broken_margin', 0.0):.6f}\t"
                    f"{m.get('shape_part_gap', 0.0):.6f}\t"
                    f"{m.get('shape_broken_gap', 0.0):.6f}\t"
                    f"{m.get('shape_part_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('shape_broken_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('crop_consistency', 0.0):.6f}\t"
                    f"{m.get('crop_consistency_weight', 0.0):.6f}\t"
                    f"{m.get('crop_consistency_active', 0)}\t"
                    f"{m.get('crop_consistency_agreement', 0.0):.6f}\t"
                    f"{m.get('crop_consistency_target_acc', 0.0):.6f}\t"
                    f"{m.get('edge', 0.0):.6f}\t{m['grad']:.6f}\t"
                    f"{m.get('cam_entropy', 0.0):.6f}\t"
                    f"{m.get('edge_direction', 0.0):.6f}\t"
                    f"{m.get('edge_isolation', 0.0):.6f}\t"
                    f"{m.get('edge_multiscale', 0.0):.6f}\t"
                    f"{m.get('soft_cam_area', 0.0):.6f}\t"
                    f"{m.get('edge_background_ratio', 0.0):.6f}\t"
                    f"{m.get('edge_background_loss', 0.0):.6f}\t"
                    f"{m.get('cam_area', 0.0):.6f}\t"
                    f"{m.get('cam_compact', 0.0):.6f}\t"
                    f"{m.get('cam_area_ratio', 0.0):.6f}\t"
                    f"{m.get('cam_area_min', 0.0):.6f}\t"
                    f"{m.get('cam_area_max', 0.0):.6f}\t"
                    f"{m.get('cam_area_weight', 0.0):.6f}\t"
                    f"{m.get('cam_area_schedule_weight', 0.0):.6f}\t"
                    f"{m.get('cam_area_violation', 0.0):.6f}\t"
                    f"{m.get('cam_area_in_band_ratio', 0.0):.6f}\t"
                    f"{m.get('cam_phase', 'legacy')}\t"
                    f"{m.get('cam_constraints_active', 1)}\t"
                    f"{m.get('cam_phase_window_count', 0)}\t"
                    f"{m.get('cam_phase_window_area_loss', 0.0):.6f}\t"
                    f"{m.get('cam_phase_window_in_band', 0.0):.6f}\t"
                    f"{m.get('cam_phase_window_onehot', 0.0):.6f}\t"
                    f"{m.get('cam_component_count', 0.0):.6f}\t"
                    f"{m.get('cam_lcc_ratio', 0.0):.6f}\t"
                    f"{m.get('cam_single_component_ratio', 0.0):.6f}\t"
                    f"{m.get('cam_area_target_min', 0.0):.6f}\t"
                    f"{m.get('cam_area_target_max', 0.0):.6f}\t"
                    f"{m.get('cam_area_target_progress', 0.0):.6f}\t"
                    f"{m.get('cam_phase_window_lcc', 0.0):.6f}\t"
                    f"{m.get('stage3_peak_measured', 0)}\t"
                    f"{m.get('stage3_peak_count', float('nan')):.6f}\t"
                    f"{m.get('stage3_second_peak_ratio', float('nan')):.6f}\t"
                    f"{m.get('stage3_secondary_distance', float('nan')):.6f}\t"
                    f"{m.get('stage3_multi_peak_ratio', float('nan')):.6f}\t"
                    f"{m.get('stage3_gradcam_height', 0)}\t"
                    f"{m.get('stage3_gradcam_width', 0)}{erase_values}{residual_values}\n"
                )
        print(f"  -> Loss history 저장: {loss_path}")
        residual_records = getattr(self, '_stage3_residual_records', ())
        if residual_records:
            path = os.path.join(
                self.args.output_dir, f'stage3_residual_history_batch{batch_idx:04d}.tsv',
            )
            with open(path, 'w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file, delimiter='\t', lineterminator='\n')
                writer.writerow(('stage', 'resolution', 'iteration', 'sample', 'label',
                                 *STAGE3_RESIDUAL_SAMPLE_FIELDS))
                writer.writerows(residual_records)
            print(f'  -> Stage 3 residual history saved to {path}')
