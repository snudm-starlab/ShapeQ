"""ShapeQ ImageNet synthetic-data generator.

CoarseToFineGenerator에 adaptive erase, CAM 제약, controlled local-shape
objective를 추가한다. 공통 생성 인자는 shapeq_generator_config에서 가져온다.

사용 예:
    python shapeq_adaptive_erase.py \
        --model_name resnet18 --dataset imagenet --target_class 281 \
        --resolutions 84,140,224 --iters_per_stage 1500,1500,2000 \
        --batch_size 8 --total_images 8 --seed 0 \
        --use_shape_shuffle \
        --use_cam_erasing --lambda_adv_erase 0.05 --cam_erase_ratio 0.2 \
        --erase_k_max 3 --erase_conf_drop 0.6 --erase_conf_abs 0.1 \
        --erase_start_conf 0.3 --erase_min_stage 1 --erase_every 1 \
        --save_cam_vis --save_erased_cam \
        --output_dir ./outputs/adaptive_erase/resnet18_cls281_seed0
"""
import torch

from shapeq_generator_core import CoarseToFineGenerator
from shapeq_adaptive.cam_control import CamControlMixin
from shapeq_adaptive.cli import run
from shapeq_adaptive.common import AdaptiveCommonMixin
from shapeq_adaptive.crop_consistency import CropConsistencyMixin
from shapeq_adaptive.diagnostics import Stage3DiagnosticsMixin
from shapeq_adaptive.edge import EdgeObjectiveMixin
from shapeq_adaptive.erasing import AdaptiveErasingMixin
from shapeq_adaptive.history import AdaptiveHistoryMixin
from shapeq_adaptive.optimization import OptimizationLoopMixin
from shapeq_adaptive.shape_views import ShapeViewMixin
from shapeq_adaptive.soft_cam import SoftCamMixin
from shapeq_adaptive.step_output import StepOutputMixin
from shapeq_adaptive.visualization import AdaptiveVisualizationMixin


class AdaptiveEraseGenerator(
        AdaptiveCommonMixin,
        CamControlMixin,
        ShapeViewMixin,
        SoftCamMixin,
        Stage3DiagnosticsMixin,
        EdgeObjectiveMixin,
        AdaptiveErasingMixin,
        CropConsistencyMixin,
        OptimizationLoopMixin,
        StepOutputMixin,
        AdaptiveVisualizationMixin,
        AdaptiveHistoryMixin,
        CoarseToFineGenerator):
    """Adaptive erase, shape scheduling, CAM band loss를 적용한 생성기."""


    def __init__(self, args):
        super().__init__(args)
        if getattr(args, 'cam_phase_auto_stop', False):
            if int(args.cam_area_min_stage) >= len(self.stages):
                raise ValueError(
                    '--cam_area_min_stage must select an existing grow stage')
            stop_min_stage = int(args.cam_phase_stop_min_stage)
            if stop_min_stage >= len(self.stages):
                raise ValueError(
                    '--cam_phase_stop_min_stage must select an existing stage')
        self._balanced_label_schedule = None
        self._last_shape_active = 0
        self._last_shape_margin = 0.0
        self._last_shape_satisfied_ratio = 0.0
        self._last_shape_selected_patches = 0.0
        self._last_shape_selected_patches_min = 0
        self._last_shape_selected_patches_max = 0
        self._last_shape_shuffled_image = None
        self._last_shape_foreground_mask = None
        self._last_shape_lowpass_image = None
        self._last_shape_lowpass_size = 0
        self._last_shape_positive_margin = 0.0
        self._last_shape_negative_margin = 0.0
        self._last_shape_positive_satisfied_ratio = 0.0
        self._last_shape_negative_satisfied_ratio = 0.0
        self._last_shape_transform = 'none'
        self._last_shape_part_image = None
        self._last_shape_whole_margin = 0.0
        self._last_shape_part_margin = 0.0
        self._last_shape_broken_margin = 0.0
        self._last_shape_part_gap = 0.0
        self._last_shape_broken_gap = 0.0
        self._last_shape_part_satisfied_ratio = 0.0
        self._last_shape_broken_satisfied_ratio = 0.0
        self._last_erase_margin = 0.0
        self._last_erase_satisfied_ratio = 0.0
        self._last_crop_consistency_active = 0
        self._last_crop_consistency_agreement = 0.0
        self._last_crop_consistency_target_acc = 0.0
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_cam_phase_state()
        self._reset_stage3_peak_state()


    def _reset_stage3_peak_state(self):
        """Metric-only stage3 peak 진단을 미측정 상태로 초기화한다."""
        self._last_stage3_peak_measured = 0
        self._last_stage3_peak_count = float('nan')
        self._last_stage3_second_peak_ratio = float('nan')
        self._last_stage3_secondary_distance = float('nan')
        self._last_stage3_multi_peak_ratio = float('nan')
        self._last_stage3_gradcam_height = 0
        self._last_stage3_gradcam_width = 0
        self._last_stage3_residual_measured = 0
        self._last_stage3_residual_valid_ratio = float('nan')
        self._last_stage3_residual_spatial_valid_ratio = float('nan')
        self._last_stage3_main_mask_area = float('nan')
        self._last_stage3_clean_target_logit = float('nan')
        self._last_stage3_erased_target_logit = float('nan')
        self._last_stage3_clean_margin = float('nan')
        self._last_stage3_erased_margin = float('nan')
        self._last_stage3_margin_drop = float('nan')
        self._last_stage3_residual_margin_ratio = float('nan')
        self._last_stage3_residual_confidence_ratio = float('nan')
        self._last_stage3_target_retained_ratio = float('nan')
        self._last_stage3_residual_peak_shift = float('nan')
        self._last_stage3_residual_peak_outside_ratio = float('nan')
        self._last_stage3_residual_cam_outside_mass = float('nan')


    def optimize(self, batch_idx=0):
        # 같은 generator 인스턴스로 여러 batch를 생성하므로 이전 batch의
        # anchor가 다음 batch에 재사용되지 않도록 명시적으로 초기화한다.
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_cam_phase_state()
        self._reset_stage3_peak_state()
        self._stage3_residual_records = []
        history = super().optimize(batch_idx=batch_idx)
        if getattr(self.args, 'cam_phase_auto_stop', False):
            if self._cam_refinement_active:
                print("  [CAM Phase] refinement 전환 완료")
            elif self._cam_refinement_pending is not None:
                print(
                    "  [CAM Phase] 안정 조건은 마지막 iteration에 충족됐지만 "
                    "refinement iteration이 남지 않았습니다."
                )
            else:
                print(
                    "  [CAM Phase] 안정 조건 미충족: CAM constraints를 "
                    "끝까지 유지했습니다. "
                    f"last_window={self._last_cam_phase_window_count}/"
                    f"{self.args.cam_phase_stability_window}, "
                    f"area_loss={self._last_cam_phase_window_area_loss:.6f}, "
                    f"in_band={self._last_cam_phase_window_in_band:.3f}, "
                    f"onehot={self._last_cam_phase_window_onehot:.6f}, "
                    f"lcc={self._last_cam_phase_window_lcc:.3f}"
                )
        return history

    def _create_labels(self, batch_idx):
        """Return a deterministic, globally balanced label batch when enabled."""
        args = self.args
        if args.target_class >= 0 or not getattr(args, 'balanced_labels', False):
            return super()._create_labels(batch_idx)

        if args.total_images % args.batch_size != 0:
            raise ValueError(
                '--balanced_labels currently requires total_images to be '
                'divisible by batch_size so no padded images are saved: '
                f'{args.total_images} % {args.batch_size} != 0')

        if self._balanced_label_schedule is None:
            total = int(args.total_images)
            classes = int(args.num_classes)
            seed = int(args.seed) if args.seed is not None else 0

            # Every class receives floor(total/classes) images and only
            # total%classes classes receive one extra image. Rotate which
            # classes receive the extra image, then shuffle sample order so
            # each optimization batch contains a broad class mixture.
            class_offset = seed % classes
            schedule = (torch.arange(total, dtype=torch.long)
                        + class_offset) % classes
            schedule_generator = torch.Generator(device='cpu')
            schedule_generator.manual_seed(seed + 20011)
            permutation = torch.randperm(total, generator=schedule_generator)
            self._balanced_label_schedule = schedule[permutation]

            counts = torch.bincount(
                self._balanced_label_schedule, minlength=classes)
            print(
                f"  [Balanced Labels] total={total}, classes={classes}, "
                f"per_class={int(counts.min())}-{int(counts.max())}, "
                f"missing={int((counts == 0).sum())}, seed={seed}")

        start = batch_idx * args.batch_size
        end = start + args.batch_size
        if end > self._balanced_label_schedule.numel():
            raise IndexError(
                f'balanced label slice [{start}:{end}] exceeds schedule size '
                f'{self._balanced_label_schedule.numel()}')
        return self._balanced_label_schedule[start:end].to(self.device)


def main():
    """Preserve the historical script entry point."""
    run(AdaptiveEraseGenerator)


if __name__ == '__main__':
    main()
