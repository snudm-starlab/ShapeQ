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
import argparse
from collections import deque
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from shapeq_generator_core import CoarseToFineGenerator, patch_shuffle


class AdaptiveEraseGenerator(CoarseToFineGenerator):
    """Adaptive erase, shape scheduling, CAM band loss를 적용한 생성기."""

    def _setup_cam(self):
        """Classifier가 실제 사용하는 stage4 feature에 CAM hook을 건다.

        부모 구현은 모델에서 마지막 ``Conv2d``를 찾아 hook한다. pytorchcv
        ResNet50에서 그 위치는 마지막 residual branch의 BN/add/ReLU *이전*
        tensor이므로, GAP/FC가 실제로 받는 feature와 다르다. Adaptive 실험은
        ``features.stage4`` 출력(BN + residual add + ReLU 이후 7x7 feature)을
        사용하여 표준 CAM 정의와 맞춘다.
        """
        modules = dict(self.teacher_model.named_modules())
        cam_layer_name = 'features.stage4'
        if cam_layer_name not in modules:
            candidates = [name for name in modules if name.endswith('stage4')]
            raise ValueError(
                f"CAM layer {cam_layer_name!r} not found; candidates={candidates}"
            )

        fc_layer = None
        fc_layer_name = None
        for name, module in self.teacher_model.named_modules():
            if isinstance(module, nn.Linear):
                fc_layer = module
                fc_layer_name = name
        if fc_layer is None:
            raise ValueError('CAM setup requires a Linear classifier')

        self._cam_features = None

        def cam_hook(_module, _inputs, output):
            if output.ndim != 4:
                raise ValueError(
                    f"CAM layer output must be BCHW, got shape={tuple(output.shape)}"
                )
            if output.shape[1] != fc_layer.in_features:
                raise ValueError(
                    'CAM channels must match classifier input features: '
                    f'{output.shape[1]} vs {fc_layer.in_features}'
                )
            self._cam_features = output

        self._cam_hook_handle = modules[cam_layer_name].register_forward_hook(
            cam_hook)
        self._fc_weights = fc_layer.weight

        print(f"  CAM hook: classifier feature = {cam_layer_name}")
        print(f"  CAM classifier: {fc_layer_name}")
        print(f"  FC weights shape: {self._fc_weights.shape}")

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
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_cam_phase_state()

    def _reset_cam_anchor_state(self):
        """배치마다 nearest-anchor 선택 상태를 초기화한다."""
        self._cam_anchor_targets = None
        self._cam_anchor_indices = None
        self._cam_anchor_source_centroids = None
        self._cam_anchor_selection_stage = None
        self._last_cam_anchor_weight = 0.0
        self._last_cam_anchor_distance = 0.0
        self._last_cam_anchor_distance_max = 0.0

    def _reset_cam_phase_state(self):
        """배치별 seed-grow-refine CAM phase 상태를 초기화한다."""
        window_size = max(
            1, int(getattr(self.args, 'cam_phase_stability_window', 300)))
        self._cam_refinement_active = False
        self._cam_refinement_pending = None
        self._cam_stability_stage = None
        self._cam_stability_window = deque(maxlen=window_size)
        self._last_cam_phase = 'legacy'
        self._last_cam_constraints_active = 1
        self._last_cam_area_applied_weight = 0.0
        self._last_cam_area_violation = 0.0
        self._last_cam_area_in_band_ratio = 0.0
        self._last_cam_component_count = 0.0
        self._last_cam_lcc_ratio = 0.0
        self._last_cam_single_component_ratio = 0.0
        self._last_cam_area_target_min = 0.0
        self._last_cam_area_target_max = 0.0
        self._last_cam_area_target_progress = 0.0
        self._last_cam_phase_window_count = 0
        self._last_cam_phase_window_area_loss = 0.0
        self._last_cam_phase_window_in_band = 0.0
        self._last_cam_phase_window_onehot = 0.0
        self._last_cam_phase_window_lcc = 0.0

    def _cam_phase_stop_min_stage(self):
        """-1은 coarse 결과를 full-resolution 안정성으로 오인하지 않게 한다."""
        configured = int(getattr(
            self.args, 'cam_phase_stop_min_stage', -1))
        if configured >= 0:
            return configured
        return len(self.stages) - 1

    def _activate_pending_cam_refinement(self, stage_idx, iteration):
        """직전 iteration에서 충족된 조건을 현재 iteration부터 적용한다."""
        pending = self._cam_refinement_pending
        if pending is None:
            return
        self._cam_refinement_pending = None
        self._cam_refinement_active = True
        print(
            "\n  [CAM Phase] grow -> refine: CAM-area와 compactness를 OFF "
            f"(Stage{stage_idx} Iter {iteration:05d}; "
            f"window={pending['count']}, "
            f"area_loss={pending['area_loss']:.6f}, "
            f"in_band={pending['in_band']:.3f}, "
            f"onehot={pending['onehot']:.6f}, "
            f"lcc={pending['lcc']:.3f})"
        )

    def _update_cam_phase_stability(self, onehot_loss, stage_idx, iteration):
        """최근 window가 안정 조건을 만족하면 다음 iteration의 refine을 예약한다.

        CAM-area ramp가 끝나지 않은 구간과 coarse stage는 판정에서 제외한다.
        stage 전환 시 CAM spatial resolution이 바뀔 수 있으므로 window를
        초기화해 서로 다른 해상도의 통계를 섞지 않는다.
        """
        args = self.args
        if (not getattr(args, 'cam_phase_auto_stop', False)
                or self._cam_refinement_active
                or self._cam_refinement_pending is not None):
            return

        if self._cam_stability_stage != stage_idx:
            self._cam_stability_stage = stage_idx
            self._cam_stability_window.clear()

        eligible = (
            stage_idx >= self._cam_phase_stop_min_stage()
            and self._last_cam_area_applied_weight >= 1.0 - 1e-8
            and self._last_cam_area_target_progress >= 1.0 - 1e-8
        )
        if not eligible:
            self._cam_stability_window.clear()
            self._last_cam_phase_window_count = 0
            return

        self._cam_stability_window.append((
            float(self._last_cam_area_violation),
            float(self._last_cam_area_in_band_ratio),
            float(onehot_loss.detach().item()),
            float(self._last_cam_lcc_ratio),
        ))
        count = len(self._cam_stability_window)
        mean_area_loss = sum(value[0] for value in self._cam_stability_window) / count
        mean_in_band = sum(value[1] for value in self._cam_stability_window) / count
        mean_onehot = sum(value[2] for value in self._cam_stability_window) / count
        mean_lcc = sum(value[3] for value in self._cam_stability_window) / count
        self._last_cam_phase_window_count = count
        self._last_cam_phase_window_area_loss = mean_area_loss
        self._last_cam_phase_window_in_band = mean_in_band
        self._last_cam_phase_window_onehot = mean_onehot
        self._last_cam_phase_window_lcc = mean_lcc

        required = int(getattr(args, 'cam_phase_stability_window', 300))
        stable = (
            count >= required
            and mean_area_loss <= float(getattr(
                args, 'cam_phase_area_loss_threshold', 5e-4))
            and mean_in_band >= float(getattr(
                args, 'cam_phase_in_band_ratio', 0.9))
            and mean_onehot <= float(getattr(
                args, 'cam_phase_onehot_threshold', 0.01))
            and mean_lcc >= float(getattr(
                args, 'cam_phase_lcc_ratio', 0.0))
        )
        if stable:
            # 현재 iteration은 grow objective로 완결하고, 다음 iteration부터
            # 두 CAM constraint를 함께 꺼 loss/metric 의미가 섞이지 않게 한다.
            self._cam_refinement_pending = {
                'stage': stage_idx,
                'iteration': iteration,
                'count': count,
                'area_loss': mean_area_loss,
                'in_band': mean_in_band,
                'onehot': mean_onehot,
                'lcc': mean_lcc,
            }

    def optimize(self, batch_idx=0):
        # 같은 generator 인스턴스로 여러 batch를 생성하므로 이전 batch의
        # anchor가 다음 batch에 재사용되지 않도록 명시적으로 초기화한다.
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_cam_phase_state()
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

    def _reset_soft_cam_state(self):
        """배치 사이에서 soft-CAM union/EMA가 섞이지 않도록 초기화한다."""
        self._soft_cam_ema = None
        self._soft_cam_current_union = None
        self._last_soft_cam_area = 0.0
        self._last_edge_background_ratio = 0.0
        self._last_edge_background_loss = 0.0

    @staticmethod
    def _target_logit_margin(logits, labels):
        """Target logit - strongest non-target logit, per sample."""
        target = logits.gather(1, labels.view(-1, 1)).squeeze(1)
        target_mask = F.one_hot(
            labels, num_classes=logits.shape[1]).to(dtype=torch.bool)
        strongest_other = logits.masked_fill(
            target_mask, float('-inf')).max(dim=1).values
        return target - strongest_other

    def _cam_foreground_patch_shuffle(self, images, cam):
        """CAM foreground와 겹치는 macro patch만 샘플별로 재배치한다.

        CAM의 누적 질량으로 foreground patch를 선택하되, 선택 결과는
        ``detach``된 CAM에만 의존한다. 따라서 latent가 CAM mask 자체를
        움직여 shape loss를 우회할 수 없다. 선택되지 않은 patch는 identity
        mapping으로 남아 background가 보존된다.

        Returns:
            shuffled: foreground macro patch만 섞은 이미지
            valid: 최소 patch 수를 만족하고 CAM 질량이 있는 샘플 mask
            selected_counts: 샘플별 선택 patch 수
            foreground_mask: shape gradient가 허용되는 macro-patch mask
        """
        patch_size = int(self.args.patch_size)
        batch, channels, height, width = images.shape
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f'image size ({height}x{width}) must be divisible by '
                f'patch_size ({patch_size})')

        grid_h = height // patch_size
        grid_w = width // patch_size
        num_patches = grid_h * grid_w
        min_patches = int(getattr(
            self.args, 'shape_cam_min_patches', 3))
        max_patches = int(getattr(
            self.args, 'shape_cam_max_patches', num_patches))
        max_patches = min(max_patches, num_patches)
        mass_fraction = float(getattr(
            self.args, 'shape_cam_mass_fraction', 0.7))

        # CAM은 mask 선택에만 사용한다. 전체 patch 단위 평균을 사용하므로
        # 불규칙한 pixel mask 경계가 새로운 shortcut으로 생기지 않는다.
        with torch.no_grad():
            cam_up = F.interpolate(
                cam.detach().clamp_min(0).unsqueeze(1),
                size=(height, width), mode='bilinear', align_corners=False)
            patch_mass = F.avg_pool2d(
                cam_up, kernel_size=patch_size, stride=patch_size,
            ).flatten(1)
            total_mass = patch_mass.sum(dim=1)

            gather_map = torch.arange(
                num_patches, device=images.device,
            ).unsqueeze(0).repeat(batch, 1)
            selected_patch_mask = torch.zeros(
                batch, num_patches, dtype=torch.bool, device=images.device)
            valid = total_mass > 1e-8
            selected_counts = torch.zeros(
                batch, dtype=torch.long, device=images.device)

            for sample_idx in range(batch):
                if not valid[sample_idx].item():
                    continue
                order = torch.argsort(
                    patch_mass[sample_idx], descending=True)
                cumulative = torch.cumsum(
                    patch_mass[sample_idx, order], dim=0)
                required_mass = mass_fraction * total_mass[sample_idx]
                count = int((cumulative < required_mass).sum().item()) + 1
                count = max(min_patches, min(count, max_patches))
                if count < min_patches or count < 2:
                    valid[sample_idx] = False
                    continue

                selected = order[:count]
                # 무작위 순서 위에서 cyclic shift하면 선택된 patch 모두가
                # 반드시 다른 위치로 이동한다(우연한 fixed point 방지).
                random_order = selected[torch.randperm(
                    count, device=images.device,
                    generator=self._shape_shuffle_gen)]
                gather_map[sample_idx, random_order] = random_order.roll(1)
                selected_patch_mask[sample_idx, selected] = True
                selected_counts[sample_idx] = count

        patches = images.view(
            batch, channels, grid_h, patch_size, grid_w, patch_size)
        patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
        patches = patches.view(
            batch, channels, num_patches, patch_size, patch_size)
        gather_index = gather_map[:, None, :, None, None].expand_as(patches)
        shuffled = torch.gather(patches, dim=2, index=gather_index)
        shuffled = shuffled.view(
            batch, channels, grid_h, grid_w, patch_size, patch_size)
        shuffled = shuffled.permute(0, 1, 2, 4, 3, 5).contiguous()
        shuffled = shuffled.view(batch, channels, height, width)
        foreground_mask = selected_patch_mask.view(
            batch, 1, grid_h, grid_w).to(images.dtype)
        foreground_mask = foreground_mask.repeat_interleave(
            patch_size, dim=2).repeat_interleave(patch_size, dim=3)
        # background 값뿐 아니라 shape-loss gradient도 고정한다. Background는
        # main/BN loss로는 계속 업데이트되지만 이 perturbation을 만족시키기
        # 위한 별도 shortcut으로 사용될 수 없다.
        shuffled = (shuffled * foreground_mask
                    + images.detach() * (1.0 - foreground_mask))
        return shuffled, valid, selected_counts, foreground_mask.detach()

    @staticmethod
    def _target_logit_margin(logits, labels):
        """Return target logit minus the strongest non-target logit."""
        target = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
        top2_values, top2_indices = logits.topk(k=2, dim=1)
        strongest_other = torch.where(
            top2_indices[:, 0] == labels,
            top2_values[:, 1],
            top2_values[:, 0],
        )
        return target - strongest_other

    def _bilateral_shape_view(self, images):
        """Texture를 줄이고 contour를 보존하는 differentiable bilateral view.

        입력을 ImageNet-normalized 공간에서 [0, 1] pixel 공간으로 되돌린 뒤
        bilateral filtering한다. Range weight는 detach하여 filter weight 자체를
        조작하는 우회를 막고, weighted RGB average 경로로만 gradient를 전달한다.
        """
        kernel_size = int(getattr(
            self.args, 'shape_bilateral_kernel_size', 5))
        radius = kernel_size // 2
        sigma_color = float(getattr(
            self.args, 'shape_bilateral_sigma_color', 170.0 / 255.0))
        sigma_space = float(getattr(
            self.args, 'shape_bilateral_sigma_space', 75.0))

        pixels = (images * self.norm_std + self.norm_mean).clamp(0.0, 1.0)
        guide = pixels.detach()
        padded_pixels = F.pad(
            pixels, (radius, radius, radius, radius), mode='reflect')
        padded_guide = F.pad(
            guide, (radius, radius, radius, radius), mode='reflect')

        numerator = torch.zeros_like(pixels)
        denominator = torch.zeros_like(pixels[:, :1])
        height, width = pixels.shape[-2:]
        color_denom = 2.0 * sigma_color * sigma_color
        space_denom = 2.0 * sigma_space * sigma_space
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                y0 = radius + dy
                x0 = radius + dx
                neighbor = padded_pixels[
                    :, :, y0:y0 + height, x0:x0 + width]
                guide_neighbor = padded_guide[
                    :, :, y0:y0 + height, x0:x0 + width]
                color_distance = (
                    (guide_neighbor - guide).pow(2).sum(dim=1, keepdim=True))
                spatial_weight = math.exp(
                    -(dx * dx + dy * dy) / space_denom)
                weight = (
                    torch.exp(-color_distance / color_denom)
                    * spatial_weight).detach()
                numerator = numerator + neighbor * weight
                denominator = denominator + weight

        filtered = numerator / denominator.clamp_min(1e-8)
        return (filtered - self.norm_mean) / self.norm_std

    def _grid_local_shape_suppression(self, images, transform):
        """grid=6 patch shuffle/rotation으로 local spatial structure를 깬다."""
        grid_size = int(getattr(self.args, 'shape_grid_size', 6))
        batch, channels, height, width = images.shape
        square_size = max(height, width)
        square_size = int(math.ceil(square_size / grid_size) * grid_size)
        if (height, width) != (square_size, square_size):
            work = F.interpolate(
                images, size=(square_size, square_size), mode='bilinear',
                align_corners=False)
        else:
            work = images

        patch_size = square_size // grid_size
        patches = work.view(
            batch, channels, grid_size, patch_size, grid_size, patch_size)
        patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
        patches = patches.view(
            batch, channels, grid_size * grid_size, patch_size, patch_size)

        if transform == 'shuffle':
            random_scores = torch.rand(
                batch, grid_size * grid_size, device=images.device,
                generator=self._shape_shuffle_gen)
            permutation = random_scores.argsort(dim=1)
            gather_index = permutation[:, None, :, None, None].expand(
                -1, channels, -1, patch_size, patch_size)
            patches = torch.gather(patches, dim=2, index=gather_index)
        elif transform == 'rotation':
            rotations = torch.randint(
                0, 4, (batch, grid_size * grid_size), device=images.device,
                generator=self._shape_shuffle_gen)
            rotated = patches
            for quarter_turns in (1, 2, 3):
                candidate = torch.rot90(
                    patches, k=quarter_turns, dims=(-2, -1))
                mask = (rotations == quarter_turns)[:, None, :, None, None]
                rotated = torch.where(mask, candidate, rotated)
            patches = rotated
        else:
            raise ValueError(f'Unknown local-shape transform: {transform}')

        suppressed = patches.view(
            batch, channels, grid_size, grid_size, patch_size, patch_size)
        suppressed = suppressed.permute(0, 1, 2, 4, 3, 5).contiguous()
        suppressed = suppressed.view(
            batch, channels, square_size, square_size)
        if suppressed.shape[-2:] != (height, width):
            suppressed = F.interpolate(
                suppressed, size=(height, width), mode='bilinear',
                align_corners=False)
        return suppressed

    def _strongest_cam_part_view(self, images, cam):
        """가장 강한 CAM cell 하나만 보이는 auxiliary part view를 만든다.

        CAM은 cell 선택에만 사용하고 detach한다. 최종 생성 이미지를
        마스킹하거나 해당 cell 안으로 pixel update를 제한하지 않는다.
        배경은 normalized input의 0(dataset mean)으로 채우고 mask 경계를
        feathering하여 사각 경계 자체가 분류 단서가 되는 것을 줄인다.
        """
        grid_size = int(getattr(self.args, 'shape_grid_size', 6))
        batch, _, height, width = images.shape
        with torch.no_grad():
            cam = cam.detach().clamp_min(0.0)
            cam_mass = cam.flatten(1).sum(dim=1)
            valid = cam_mass > 1e-8
            cell_scores = F.adaptive_avg_pool2d(
                cam.unsqueeze(1), (grid_size, grid_size),
            ).flatten(1)
            strongest_cell = cell_scores.argmax(dim=1, keepdim=True)
            coarse_mask = images.new_zeros(
                batch, grid_size * grid_size)
            coarse_mask.scatter_(1, strongest_cell, 1.0)
            coarse_mask = coarse_mask.view(
                batch, 1, grid_size, grid_size)
            part_mask = F.interpolate(
                coarse_mask, size=(height, width), mode='nearest')

            # 약 cell 폭의 1/4을 부드러운 경계로 사용한다.
            feather = max(3, min(height, width) // (grid_size * 4))
            if feather % 2 == 0:
                feather += 1
            part_mask = F.avg_pool2d(
                part_mask, kernel_size=feather, stride=1,
                padding=feather // 2,
            ).clamp(0.0, 1.0)
            part_mask = part_mask * valid.view(-1, 1, 1, 1)

        part_view = images * part_mask
        return part_view, valid, part_mask.detach()

    @staticmethod
    def _composition_margin_terms(whole_margin, part_margin, broken_margin,
                                  required_part_gap,
                                  required_broken_gap):
        """Whole evidence가 part/broken보다 충분히 큰지 bounded hinge로 잰다."""
        part_gap = whole_margin.detach() - part_margin
        broken_gap = whole_margin.detach() - broken_margin
        part_loss = F.relu(required_part_gap - part_gap)
        broken_loss = F.relu(required_broken_gap - broken_gap)
        return part_loss, broken_loss, part_gap, broken_gap

    def _cam_to_soft_image_mask(self, cam, image_size):
        """ReLU CAM을 differentiable threshold 기반 soft image mask로 변환.

        반환 mask는 CAM 자체로 gradient를 역전파하지 않도록 detach한다.
        이는 edge loss가 CAM 값을 조작해 mask만 넓히는 우회해를 막는다.
        """
        cam = cam.detach().clamp_min(0.0)
        peak = cam.flatten(1).amax(dim=1, keepdim=True)
        cam_normalized = cam.flatten(1) / (peak + 1e-8)
        cam_normalized = cam_normalized.view_as(cam)

        threshold = float(getattr(self.args, 'soft_cam_threshold', 0.35))
        temperature = float(getattr(self.args, 'soft_cam_temperature', 0.12))
        soft_mask = torch.sigmoid(
            (cam_normalized - threshold) / temperature).unsqueeze(1)
        valid = (peak > 1e-8).to(soft_mask.dtype).view(-1, 1, 1, 1)
        soft_mask = soft_mask * valid
        soft_mask = F.interpolate(
            soft_mask, size=image_size, mode='bilinear', align_corners=False)

        dilation = int(getattr(self.args, 'soft_cam_dilation', 0))
        if dilation > 1:
            if dilation % 2 == 0:
                dilation += 1
            soft_mask = F.max_pool2d(
                soft_mask, kernel_size=dilation, stride=1,
                padding=dilation // 2)
        return soft_mask.clamp(0.0, 1.0).detach()

    def _start_soft_cam_union(self, image, labels):
        """현재 clean CAM과 이전 iteration EMA로 edge용 mask를 만든다."""
        if not getattr(self.args, 'use_soft_cam_edge', False):
            self._soft_cam_current_union = None
            self._last_soft_cam_area = 0.0
            return None

        # main-path CAM은 random jitter 좌표에 있으므로 원본 image의 edge와
        # 직접 정렬되지 않는다. BN matcher를 오염시키지 않는 clean forward로
        # 좌표가 정확히 맞는 detached mask를 만든다.
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            with torch.no_grad():
                _ = self.teacher_model(image.detach())
                clean_cam = self._get_cam_heatmap(labels)
                clean_mask = self._cam_to_soft_image_mask(
                    clean_cam, image.shape[-2:])
        finally:
            self.bn_matcher.enabled = previous_bn_enabled
        self._soft_cam_current_union = clean_mask.clone()

        if (self._soft_cam_ema is not None
                and self._soft_cam_ema.shape == clean_mask.shape):
            edge_mask = torch.maximum(clean_mask, self._soft_cam_ema)
        else:
            edge_mask = clean_mask
        self._last_soft_cam_area = edge_mask.mean().item()
        return edge_mask.detach()

    def _accumulate_soft_cam_round(self, cam, sample_indices, image_size):
        """유효한 erase round CAM을 원래 배치 위치의 soft union에 누적."""
        if (not getattr(self.args, 'use_soft_cam_edge', False)
                or self._soft_cam_current_union is None):
            return
        round_mask = self._cam_to_soft_image_mask(cam, image_size)
        previous = self._soft_cam_current_union.index_select(0, sample_indices)
        self._soft_cam_current_union[sample_indices] = torch.maximum(
            previous, round_mask)

    def _finalize_soft_cam_union(self):
        """이번 iteration union을 EMA에 저장해 다음 iteration에서 사용."""
        current = self._soft_cam_current_union
        if current is None:
            return
        decay = float(getattr(self.args, 'soft_cam_ema_decay', 0.8))
        if self._soft_cam_ema is None or self._soft_cam_ema.shape != current.shape:
            self._soft_cam_ema = current.detach().clone()
        else:
            self._soft_cam_ema.mul_(decay).add_(current.detach(), alpha=1.0 - decay)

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
    @staticmethod
    def _cam_probability_and_centroid(features, weights):
        """Class CAM 확률분포와 정규화 좌표계의 무게중심을 계산한다."""
        B, _, H, W = features.shape
        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        cam = F.relu(cam)
        cam_flat = cam.view(B, -1)
        cam_mass = cam_flat.sum(dim=1, keepdim=True)
        cam_prob = cam_flat / (cam_mass + 1e-8)
        cam_prob = cam_prob.view(B, H, W)

        coords_y = torch.linspace(
            0, 1, H, device=features.device, dtype=features.dtype
        ).view(1, H, 1)
        coords_x = torch.linspace(
            0, 1, W, device=features.device, dtype=features.dtype
        ).view(1, 1, W)
        center_y = (coords_y * cam_prob).sum(dim=(1, 2))
        center_x = (coords_x * cam_prob).sum(dim=(1, 2))
        centroids = torch.stack((center_x, center_y), dim=1)  # [B,2], (x,y)
        return cam_prob, centroids, coords_x, coords_y, cam_mass.squeeze(1)

    def _select_nearest_cam_anchors(self, image, labels, stage_idx, iteration):
        """Jitter 없는 clean CAM에서 anchor를 배치당 한 번 선택한다.

        1/3, 1/2, 2/3으로 구성한 3x3 anchor 중 clean CAM 무게중심에
        가장 가까운 위치를 선택한다.
        선택 결과는 해당 배치의 남은 stage 동안 고정된다.
        """
        args = self.args
        if not getattr(args, 'use_cam_anchor_grid', False):
            return
        if args.lambda_cam_compact <= 0 or self._cam_anchor_targets is not None:
            return

        anchor_stage = int(getattr(args, 'cam_area_min_stage', 0))
        anchor_iter = int(getattr(args, 'cam_area_warmup_iters', 0))
        if stage_idx < anchor_stage:
            return
        if stage_idx == anchor_stage and iteration < anchor_iter:
            return

        # Anchor 선택 forward는 위치를 흔들지 않는 clean image에서 단 한 번만
        # 수행한다. BN matcher는 꺼서 main-path BN loss 통계를 오염시키지 않는다.
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            with torch.no_grad():
                _ = self.teacher_model(image.detach())
                features = self._cam_features
                weights = self._fc_weights[labels]
                _, centroids, _, _, cam_mass = self._cam_probability_and_centroid(
                    features, weights)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        values = torch.tensor(
            [1.0 / 3.0, 0.5, 2.0 / 3.0],
            device=image.device,
            dtype=centroids.dtype,
        )
        # row-major: 좌상단부터 우하단까지 anchor#0 ... anchor#8.
        anchors = torch.stack([
            torch.stack((x, y)) for y in values for x in values
        ])
        # ReLU CAM이 완전히 0인 드문 샘플은 (0,0)을 실제 무게중심으로
        # 오인하지 않고 중앙 anchor로 보낸다.
        valid_cam = cam_mass > 1e-8
        center_fallback = torch.full_like(centroids, 0.5)
        centroids = torch.where(valid_cam.unsqueeze(1), centroids, center_fallback)
        distance_sq = (centroids[:, None, :] - anchors[None, :, :]).pow(2).sum(dim=2)
        indices = distance_sq.argmin(dim=1)

        self._cam_anchor_indices = indices.detach()
        self._cam_anchor_targets = anchors[indices].detach()
        self._cam_anchor_source_centroids = centroids.detach()
        self._cam_anchor_selection_stage = stage_idx

        occupancy = torch.bincount(
            indices, minlength=anchors.shape[0]).detach().cpu().tolist()
        print(f"\n  [CAM Anchor] clean CAM 기준 nearest 3x3 anchor 고정 "
              f"(stage={stage_idx}, iter={iteration})")
        for sample_idx, (centroid, anchor, anchor_idx) in enumerate(zip(
                centroids.detach().cpu(),
                self._cam_anchor_targets.cpu(),
                indices.detach().cpu())):
            distance = torch.linalg.vector_norm(centroid - anchor).item()
            print(f"    sample {sample_idx:02d}: "
                  f"centroid=({centroid[0]:.3f},{centroid[1]:.3f}) -> "
                  f"anchor#{int(anchor_idx)}=({anchor[0]:.3f},{anchor[1]:.3f}), "
                  f"distance={distance:.3f}")
        print(f"    occupancy(row-major 3x3)={occupancy}")

    def _cam_anchor_blend_weight(self, stage_idx, iteration):
        """선택 stage에서는 CAM-area ramp, 이후 stage에서는 1을 반환한다."""
        if self._cam_anchor_targets is None:
            return 0.0
        selection_stage = int(self._cam_anchor_selection_stage)
        if stage_idx < selection_stage:
            return 0.0
        if stage_idx > selection_stage:
            return 1.0

        warmup_iters = int(getattr(self.args, 'cam_area_warmup_iters', 0))
        ramp_iters = int(getattr(self.args, 'cam_area_ramp_iters', 0))
        if iteration < warmup_iters:
            return 0.0
        if ramp_iters <= 0:
            return 1.0
        return min(1.0, max(0.0, (iteration - warmup_iters) / ramp_iters))

    def compute_cam_grid_anchor_compact_loss(self, labels, stage_idx, iteration):
        """기존 centroid compactness를 선택된 3x3 anchor 방향으로 전환한다."""
        features = self._cam_features
        weights = self._fc_weights[labels]
        cam_prob, centroids, coords_x, coords_y, _ = (
            self._cam_probability_and_centroid(features, weights))

        center_x = centroids[:, 0].view(-1, 1, 1)
        center_y = centroids[:, 1].view(-1, 1, 1)
        self_dist_sq = ((coords_x - center_x).pow(2)
                        + (coords_y - center_y).pow(2))
        self_loss = (cam_prob * self_dist_sq).sum(dim=(1, 2))

        anchor_weight = self._cam_anchor_blend_weight(stage_idx, iteration)
        if self._cam_anchor_targets is None or anchor_weight <= 0:
            self._last_cam_anchor_weight = anchor_weight
            self._last_cam_anchor_distance = 0.0
            self._last_cam_anchor_distance_max = 0.0
            return self_loss.mean()

        anchors = self._cam_anchor_targets.to(
            device=features.device, dtype=features.dtype)
        anchor_x = anchors[:, 0].view(-1, 1, 1)
        anchor_y = anchors[:, 1].view(-1, 1, 1)
        anchor_dist_sq = ((coords_x - anchor_x).pow(2)
                          + (coords_y - anchor_y).pow(2))
        anchor_loss = (cam_prob * anchor_dist_sq).sum(dim=(1, 2))

        centroid_distance = torch.linalg.vector_norm(centroids - anchors, dim=1)
        self._last_cam_anchor_weight = anchor_weight
        self._last_cam_anchor_distance = centroid_distance.mean().item()
        self._last_cam_anchor_distance_max = centroid_distance.max().item()
        return ((1.0 - anchor_weight) * self_loss
                + anchor_weight * anchor_loss).mean()

    def compute_cam_entropy_band_loss(self, labels, stage_idx, iteration):
        """CAM entropy를 ``[cam_min_entropy, cam_target_entropy]``에 유지.

        부모 구현은 upper bound만 적용하므로 CAM이 한두 판별 부위로
        과도하게 붕괴해도 loss가 0이다. Adaptive 실험에서는 lower bound도
        함께 적용해 너무 좁은 CAM과 너무 넓은 CAM을 모두 억제한다.
        """
        features = self._cam_features
        B = features.shape[0]
        weights = self._fc_weights[labels]

        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        cam = F.relu(cam)
        cam_flat = cam.view(B, -1)
        cam_prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)
        entropy = -(cam_prob * torch.log(cam_prob + 1e-8)).sum(dim=1)
        self._last_cam_entropy = entropy.mean().item()

        min_entropy = float(getattr(self.args, 'cam_min_entropy', 0.0))
        max_entropy = float(self.args.cam_target_entropy)
        min_stage = int(getattr(self.args, 'cam_entropy_min_stage', 0))
        warmup_iters = int(getattr(self.args, 'cam_entropy_warmup_iters', 0))
        ramp_iters = int(getattr(self.args, 'cam_entropy_ramp_iters', 0))
        lower_weight = 0.0
        if stage_idx >= min_stage and iteration >= warmup_iters:
            if ramp_iters > 0:
                lower_weight = min(
                    1.0,
                    max(0.0, (iteration - warmup_iters) / ramp_iters)
                )
            else:
                lower_weight = 1.0
        self._last_cam_lower_weight = lower_weight

        lower_loss = torch.clamp(min_entropy - entropy, min=0)
        upper_loss = torch.clamp(entropy - max_entropy, min=0)
        return (lower_weight * lower_loss + upper_loss).mean()

    @staticmethod
    def _binary_cam_component_metrics(binary_mask):
        """8-neighbor CAM component 통계를 반환한다.

        CAM은 최대 7x7 수준이라 GPU flood-fill을 복잡하게 구성하기보다
        detach된 작은 binary mask를 CPU에서 정확히 순회한다. 이 값은
        diagnostic/phase gate에만 사용되고 gradient에는 참여하지 않는다.
        """
        masks = binary_mask.detach().to(device='cpu', dtype=torch.bool).numpy()
        component_counts = []
        largest_ratios = []
        for mask in masks:
            height, width = mask.shape
            visited = np.zeros_like(mask, dtype=bool)
            sizes = []
            for y in range(height):
                for x in range(width):
                    if not mask[y, x] or visited[y, x]:
                        continue
                    stack = [(y, x)]
                    visited[y, x] = True
                    size = 0
                    while stack:
                        cy, cx = stack.pop()
                        size += 1
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if (0 <= ny < height and 0 <= nx < width
                                        and mask[ny, nx]
                                        and not visited[ny, nx]):
                                    visited[ny, nx] = True
                                    stack.append((ny, nx))
                    sizes.append(size)
            active = int(mask.sum())
            component_counts.append(len(sizes))
            largest_ratios.append(
                max(sizes) / active if active > 0 else 0.0)

        counts = np.asarray(component_counts, dtype=np.float64)
        lcc = np.asarray(largest_ratios, dtype=np.float64)
        return (
            float(counts.mean()),
            float(lcc.mean()),
            float((counts == 1).mean()),
        )

    def compute_cam_area_band_loss(self, labels, stage_idx, iteration):
        """Soft CAM 면적을 이미지별 허용 범위 안에 유지한다.

        CAM을 이미지별 peak로 정규화한 후 differentiable threshold를 적용한다.
        면적은 실제 RGB foreground가 아니라 7x7 class-attention footprint이므로,
        객체 크기 제어의 proxy로만 사용한다.
        """
        features = self._cam_features
        B = features.shape[0]
        weights = self._fc_weights[labels]

        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        cam = F.relu(cam)
        cam_flat = cam.view(B, -1)

        # Entropy도 계속 기록하되, area-only 실험에서는 loss로 사용하지 않는다.
        cam_prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)
        entropy = -(cam_prob * torch.log(cam_prob + 1e-8)).sum(dim=1)
        self._last_cam_entropy = entropy.mean().item()

        peak = cam_flat.max(dim=1, keepdim=True).values
        cam_norm = cam_flat / (peak + 1e-8)
        threshold = float(getattr(self.args, 'cam_area_threshold', 0.5))
        temperature = float(getattr(self.args, 'cam_area_temperature', 0.1))
        soft_mask = torch.sigmoid((cam_norm - threshold) / temperature)
        area_ratio = soft_mask.mean(dim=1)

        final_area_min = float(getattr(self.args, 'cam_area_min', 0.3))
        final_area_max = float(getattr(self.args, 'cam_area_max', 0.4))
        start_area_min = getattr(self.args, 'cam_area_start_min', None)
        start_area_max = getattr(self.args, 'cam_area_start_max', None)
        start_area_min = (final_area_min if start_area_min is None
                          else float(start_area_min))
        start_area_max = (final_area_max if start_area_max is None
                          else float(start_area_max))

        min_stage = int(getattr(self.args, 'cam_area_min_stage', 0))
        warmup_iters = int(getattr(self.args, 'cam_area_warmup_iters', 0))
        target_ramp_iters = int(getattr(
            self.args, 'cam_area_target_ramp_iters', 0))
        if stage_idx < min_stage or (
                stage_idx == min_stage and iteration < warmup_iters):
            target_progress = 0.0
        elif stage_idx > min_stage or target_ramp_iters <= 0:
            target_progress = 1.0
        else:
            target_progress = min(
                1.0,
                max(0.0, (iteration - warmup_iters) / target_ramp_iters),
            )
        area_min = (start_area_min
                    + target_progress * (final_area_min - start_area_min))
        area_max = (start_area_max
                    + target_progress * (final_area_max - start_area_max))
        area_loss = (torch.clamp(area_min - area_ratio, min=0)
                     + torch.clamp(area_ratio - area_max, min=0))

        ramp_iters = int(getattr(self.args, 'cam_area_ramp_iters', 0))
        # Warm-up/ramp는 CAM area를 처음 도입하는 stage에서 한 번만 수행한다.
        # 이후 고해상도 stage에서 weight를 다시 0으로 초기화하면, 이미 형성된
        # CAM 면적이 compactness에 의해 수축한 뒤 재확장되면서 객체 구조가
        # 손상될 수 있다. 따라서 min_stage 이후에는 처음부터 full weight 유지.
        area_weight = 0.0
        if stage_idx > min_stage:
            area_weight = 1.0
        elif stage_idx == min_stage and iteration >= warmup_iters:
            if ramp_iters > 0:
                area_weight = min(
                    1.0,
                    max(0.0, (iteration - warmup_iters) / ramp_iters)
                )
            else:
                area_weight = 1.0

        self._last_cam_area = area_ratio.mean().item()
        self._last_cam_area_min = area_ratio.min().item()
        self._last_cam_area_max = area_ratio.max().item()
        self._last_cam_area_violation = area_loss.mean().item()
        self._last_cam_area_in_band_ratio = (
            ((area_ratio >= area_min) & (area_ratio <= area_max))
            .float().mean().item()
        )
        hard_mask = (
            cam_norm.view(B, features.shape[-2], features.shape[-1])
            >= threshold)
        (self._last_cam_component_count,
         self._last_cam_lcc_ratio,
         self._last_cam_single_component_ratio) = (
            self._binary_cam_component_metrics(hard_mask))
        self._last_cam_area_target_min = area_min
        self._last_cam_area_target_max = area_max
        self._last_cam_area_target_progress = target_progress
        self._last_cam_area_weight = area_weight
        return area_weight * area_loss.mean()

    # ------------------------------------------------------------------
    # Multi-scale contour continuity
    # ------------------------------------------------------------------
    @staticmethod
    def _sobel_edge_fields(gray):
        """Return Sobel x/y gradients and magnitude for BCHW grayscale."""
        kernel_x = gray.new_tensor([
            [-1.0, 0.0, 1.0],
            [-2.0, 0.0, 2.0],
            [-1.0, 0.0, 1.0],
        ]).view(1, 1, 3, 3) / 8.0
        kernel_y = kernel_x.transpose(-1, -2)
        padded = F.pad(gray, (1, 1, 1, 1), mode='reflect')
        grad_x = F.conv2d(padded, kernel_x)
        grad_y = F.conv2d(padded, kernel_y)
        # Keep exactly flat regions at zero while retaining a finite derivative.
        magnitude = (
            torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-8) - 1e-4
        ).clamp_min(0.0)
        return grad_x, grad_y, magnitude

    @staticmethod
    def _edge_direction_and_isolation_loss(
            grad_x, grad_y, magnitude, spatial_weight=None):
        """Penalize broken orientation and edge pixels without edge neighbors."""
        eps = 1e-8
        grad_norm = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + eps)
        unit_x = grad_x / grad_norm
        unit_y = grad_y / grad_norm

        if spatial_weight is None:
            spatial_weight = torch.ones_like(magnitude)

        direction_sum = magnitude.new_zeros(())
        direction_weight = magnitude.new_zeros(())
        # Edge orientation is unsigned, so squared dot treats opposite gradient
        # directions on the same contour as aligned.
        for current, neighbor in (
                ((slice(None), slice(None), slice(None), slice(None, -1)),
                 (slice(None), slice(None), slice(None), slice(1, None))),
                ((slice(None), slice(None), slice(None, -1), slice(None)),
                 (slice(None), slice(None), slice(1, None), slice(None)))):
            dot = (unit_x[current] * unit_x[neighbor]
                   + unit_y[current] * unit_y[neighbor])
            region_weight = 0.5 * (
                spatial_weight[current] + spatial_weight[neighbor])
            pair_weight = (
                magnitude[current] * magnitude[neighbor] * region_weight)
            direction_sum = direction_sum + (
                pair_weight * (1.0 - dot.pow(2))).sum()
            direction_weight = direction_weight + pair_weight.sum()
        direction_loss = direction_sum / (direction_weight + eps)

        # Compare each edge pixel with the strongest of its eight neighbors,
        # excluding itself. An isolated dot has neighbor_max ~= 0, whereas a
        # continuous contour has a similarly strong neighbor along its tangent.
        _, _, height, width = magnitude.shape
        padded_mag = F.pad(magnitude, (1, 1, 1, 1), mode='constant', value=0)
        neighbors = []
        for offset_y in range(3):
            for offset_x in range(3):
                if offset_y == 1 and offset_x == 1:
                    continue
                neighbors.append(
                    padded_mag[:, :, offset_y:offset_y + height,
                               offset_x:offset_x + width])
        neighbor_max = torch.stack(neighbors, dim=0).amax(dim=0)
        isolated_fraction = torch.clamp(
            (magnitude - neighbor_max) / (magnitude + eps), min=0.0)
        weighted_magnitude = magnitude * spatial_weight
        isolation_loss = (
            weighted_magnitude * isolated_fraction).sum() / (
                weighted_magnitude.sum() + eps)
        return direction_loss, isolation_loss

    def compute_edge_concentration_loss(self, image, spatial_mask=None):
        """Select legacy entropy or multi-scale contour continuity loss.

        The original entropy implementation remains untouched in the parent
        class. Set ``--edge_loss_mode entropy`` (or ``EDGE_MODE=entropy`` in
        the runner) to return to that exact behavior.
        """
        mode = getattr(self.args, 'edge_loss_mode', 'entropy')
        if mode == 'entropy':
            self._last_edge_direction = 0.0
            self._last_edge_isolation = 0.0
            self._last_edge_multiscale = 0.0
            self._last_edge_background_ratio = 0.0
            self._last_edge_background_loss = 0.0
            return super().compute_edge_concentration_loss(image)

        # Work in display-pixel space so ImageNet channel normalization does
        # not change the relative edge strength of RGB channels.
        if not self.args.no_input_normalize:
            pixel = image * self.norm_std + self.norm_mean
        else:
            pixel = image
        luminance = pixel.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (pixel * luminance).sum(dim=1, keepdim=True)

        direction_terms = []
        isolation_terms = []
        magnitudes = []
        scale_masks = []
        for scale in (1, 2, 4):
            gray_scale = (gray if scale == 1 else F.avg_pool2d(
                gray, kernel_size=scale, stride=scale))
            grad_x, grad_y, magnitude = self._sobel_edge_fields(gray_scale)
            scale_mask = None
            if spatial_mask is not None:
                scale_mask = F.interpolate(
                    spatial_mask,
                    size=gray_scale.shape[-2:],
                    mode='bilinear',
                    align_corners=False,
                ).clamp(0.0, 1.0)
            direction, isolation = self._edge_direction_and_isolation_loss(
                grad_x, grad_y, magnitude, spatial_weight=scale_mask)
            direction_terms.append(direction)
            isolation_terms.append(isolation)
            magnitudes.append(magnitude)
            scale_masks.append(scale_mask)

        direction_loss = torch.stack(direction_terms).mean()
        isolation_loss = torch.stack(isolation_terms).mean()

        # Fine-only texture disappears after downsampling. Compare normalized
        # edge maps so the term measures spatial structure rather than contrast.
        fine_magnitude = magnitudes[0]
        fine_normalized = fine_magnitude / (
            fine_magnitude.mean(dim=(2, 3), keepdim=True) + 1e-8)
        multiscale_terms = []
        for coarse_magnitude in magnitudes[1:]:
            coarse_up = F.interpolate(
                coarse_magnitude,
                size=fine_magnitude.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            coarse_normalized = coarse_up / (
                coarse_up.mean(dim=(2, 3), keepdim=True) + 1e-8)
            difference = (fine_normalized - coarse_normalized).abs()
            if spatial_mask is None:
                multiscale_terms.append(difference.mean())
            else:
                fine_weight = scale_masks[0]
                multiscale_terms.append(
                    (difference * fine_weight).sum()
                    / (fine_weight.sum() + 1e-8))
        multiscale_loss = torch.stack(multiscale_terms).mean()

        background_loss = fine_magnitude.new_zeros(())
        if spatial_mask is not None:
            fine_weight = scale_masks[0]
            edge_total = fine_magnitude.sum(dim=(1, 2, 3))
            edge_background = (
                fine_magnitude * (1.0 - fine_weight)).sum(dim=(1, 2, 3))
            background_ratio = edge_background / (edge_total + 1e-8)
            background_max_ratio = float(getattr(
                self.args, 'edge_background_max_ratio', 0.65))
            background_loss = torch.clamp(
                background_ratio - background_max_ratio, min=0.0).mean()
            self._last_edge_background_ratio = (
                background_ratio.detach().mean().item())
            self._last_edge_background_loss = background_loss.detach().item()
        else:
            self._last_edge_background_ratio = 0.0
            self._last_edge_background_loss = 0.0

        direction_weight = float(getattr(
            self.args, 'edge_direction_weight', 1.0))
        isolation_weight = float(getattr(
            self.args, 'edge_isolation_weight', 0.5))
        multiscale_weight = float(getattr(
            self.args, 'edge_multiscale_weight', 0.5))
        background_weight = float(getattr(
            self.args, 'edge_background_weight', 0.0))
        contour_loss = (direction_weight * direction_loss
                        + isolation_weight * isolation_loss
                        + multiscale_weight * multiscale_loss
                        + background_weight * background_loss)

        self._last_edge_entropy = 0.0
        self._last_edge_direction = direction_loss.detach().item()
        self._last_edge_isolation = isolation_loss.detach().item()
        self._last_edge_multiscale = multiscale_loss.detach().item()
        return contour_loss

    # ------------------------------------------------------------------
    # Confidence-gated cascade erasing
    # ------------------------------------------------------------------
    def _adaptive_cascade_erase(
            self, latent, labels, initial_active, initial_conf):
        """강한 부위를 '누적' 마스킹하며 매 round erased 이미지의 CE 를 backward.

        남은 이미지의 teacher confidence 가 knee(급락)에 도달하거나 K_max 에 도달하면
        샘플별로 정지한다. 이미 정지한 샘플은 다음 round의
        teacher forward/backward에서 제외한다.

        각 round:
          1) 현재(부분 erased) 이미지의 CAM 에서 '아직 안 지운' 상위 ratio 를 추가 마스킹
          2) erased 이미지(안 지운 픽셀로만 grad) → teacher → CE → backward
          3) 남은 confidence p_k 측정 → 정지 판정
             (p_k < conf_abs) 또는 (p_k < conf_drop * p_{k-1}) 이면 stop

        Returns:
            (adv_sum, round_counts): 로깅용 CE 합(round 가중 포함,
            lambda 미포함), 샘플별 수행 round 수 [B]
        """
        args = self.args
        B = labels.shape[0]
        ratio = args.cam_erase_ratio
        k_max = int(getattr(args, 'erase_k_max', 3))
        conf_drop = float(getattr(args, 'erase_conf_drop', 0.6))
        conf_abs = float(getattr(args, 'erase_conf_abs', 0.1))
        decay = float(getattr(args, 'erase_round_decay', 1.0))

        active = initial_active.detach().clone().bool()  # [B]
        # round 1의 confidence p1도 clean confidence p0와 비교해야 한다.
        # 0으로 시작하면 첫 round에는 conf_abs만 적용되어
        # knee 감지가 한 round 늦어진다.
        prev_conf = initial_conf.detach().clone()
        round_counts = torch.zeros(B, dtype=torch.long, device=labels.device)
        erased_mask = None   # [B,1,H,W], 1=erased(가림)
        last_erased_image = None
        adv_sum = 0.0
        margin_sum = 0.0
        margin_satisfied = 0
        margin_count = 0

        for k in range(k_max):
            active_idx = active.nonzero(as_tuple=True)[0]
            if active_idx.numel() == 0:
                break

            # fresh graph. index_select의 gradient는 원본 latent의 해당 샘플로
            # scatter되므로 active subset만 teacher에 넣어도 된다.
            image2_all = self._latent_to_image(latent)
            image2 = image2_all.index_select(0, active_idx)
            labels_active = labels.index_select(0, active_idx)
            H, W = image2.shape[-2:]

            if erased_mask is None:
                erased_mask = torch.zeros(
                    B, 1, H, W, device=image2.device, dtype=image2.dtype)
                if getattr(args, 'save_cam_vis', False):
                    # erase gate를 통과하지 않은 샘플은 clean image/keep=1로
                    # 남겨 배치 시각화의 shape을 유지한다.
                    last_erased_image = image2_all.detach().clone()

            active_erased_mask = erased_mask.index_select(0, active_idx)

            # ---- 다음에 지울 영역 = 현재 이미지 CAM 의 (안 지운) 상위 ratio ----
            with torch.no_grad():
                previous_bn_enabled = self.bn_matcher.enabled
                self.bn_matcher.enabled = False
                fill = image2.detach().mean(dim=[2, 3], keepdim=True)
                probe = (image2.detach() * (1 - active_erased_mask)
                         + fill * active_erased_mask)
                _ = self.teacher_model(probe)                # hook 이 _cam_features 채움
                cam = self._get_cam_heatmap(labels_active)   # [B_active, hf, wf]
                self.bn_matcher.enabled = previous_bn_enabled

                # 이 round가 시작됐다는 것은 직전 confidence gate를 통과했다는
                # 뜻이므로, 현재 CAM은 유효한 foreground 후보로 union에 포함한다.
                self._accumulate_soft_cam_round(
                    cam, active_idx, image_size=(H, W))

                cam_up = F.interpolate(cam.unsqueeze(1), size=(H, W),
                                       mode='bilinear', align_corners=False).squeeze(1)
                cam_up = cam_up.masked_fill(
                    active_erased_mask.squeeze(1) > 0.5, float('-inf'))
                n_cells = H * W
                k_cells = min(max(int(n_cells * ratio), 1), n_cells - 1)
                thr = cam_up.flatten(1).kthvalue(
                    n_cells - k_cells, dim=1).values
                finite = torch.isfinite(thr)

                # tie 등으로 남은 유한 CAM 영역이 없는 샘플만 종료.
                # 한 샘플의 문제로 배치 전체를 break하지 않는다.
                if not finite.all():
                    active[active_idx[~finite]] = False
                    active_idx = active_idx[finite]
                    image2 = image2[finite]
                    labels_active = labels_active[finite]
                    active_erased_mask = active_erased_mask[finite]
                    cam_up = cam_up[finite]
                    thr = thr[finite]
                    if active_idx.numel() == 0:
                        break

                new_erase = (
                    cam_up >= thr.view(-1, 1, 1)).float().unsqueeze(1)
                updated_mask = torch.clamp(active_erased_mask + new_erase, 0, 1)
                erased_mask[active_idx] = updated_mask

            # ---- erased 이미지 (grad 는 안 지운 픽셀로만) → bounded loss ----
            fill = image2.detach().mean(dim=[2, 3], keepdim=True)
            erased_image = image2 * (1 - updated_mask) + fill * updated_mask
            erased_aug = self._random_jitter(
                erased_image, padding=args.jitter_padding,
                generator=self._erase_jitter_gen)
            previous_bn_enabled = self.bn_matcher.enabled
            self.bn_matcher.enabled = False
            try:
                out_er = self.teacher_model(erased_aug)
            finally:
                self.bn_matcher.enabled = previous_bn_enabled

            # ``ce``는 기존 동작이다. ``target_margin``은 erased view를
            # confidence 1까지 계속 밀지 않고, target이 strongest competitor보다
            # 지정 margin만큼 높아지는 순간 gradient를 0으로 만든다.
            loss_mode = getattr(args, 'erase_loss_mode', 'ce')
            if loss_mode == 'target_margin':
                target_margin = float(getattr(args, 'erase_margin', 1.0))
                margins = self._target_logit_margin(out_er, labels_active)
                loss_per_sample = F.relu(target_margin - margins)
                with torch.no_grad():
                    margin_sum += margins.sum().item()
                    margin_satisfied += int(
                        (margins >= target_margin).sum().item())
                    margin_count += int(margins.numel())
            else:
                loss_per_sample = F.cross_entropy(
                    out_er, labels_active, reduction='none')

            # 나중 round에 남은 몇 샘플의 gradient가 커지지 않도록
            # active 수가 아닌 원래 batch 크기로 정규화한다.
            round_loss = loss_per_sample.sum() / B
            w_k = decay ** k
            (args.lambda_adv_erase * w_k * round_loss).backward()
            adv_sum += (w_k * round_loss).item()
            round_counts[active_idx] += 1

            if getattr(args, 'save_cam_vis', False):
                last_erased_image[active_idx] = erased_image.detach()

            # ---- 샘플별 정지 판정: 남은 confidence knee ----
            with torch.no_grad():
                conf_k = F.softmax(out_er, dim=1).gather(
                    1, labels_active.unsqueeze(1)).squeeze(1)
                keep = conf_k >= conf_abs
                keep &= conf_k >= conf_drop * prev_conf[active_idx]
                active[active_idx] = keep
                prev_conf[active_idx] = conf_k

        if margin_count > 0:
            self._last_erase_margin = margin_sum / margin_count
            self._last_erase_satisfied_ratio = (
                margin_satisfied / margin_count)
        else:
            self._last_erase_margin = 0.0
            self._last_erase_satisfied_ratio = 0.0

        if getattr(args, 'save_cam_vis', False) and erased_mask is not None:
            self._last_erased_image = last_erased_image
            self._last_erase_mask = (1 - erased_mask).detach()  # 1=유지 convention

        return adv_sum, round_counts

    # ------------------------------------------------------------------
    # stage_update: 부모와 동일하되 backward pass 3(erase)만 cascade 로 교체
    # ------------------------------------------------------------------
    def stage_update(self, latent, labels, optimizer, iteration,
                     stage_idx, resolution):
        args = self.args
        self._activate_pending_cam_refinement(stage_idx, iteration)
        auto_phase = bool(getattr(args, 'cam_phase_auto_stop', False))
        cam_constraints_active = not (
            auto_phase and self._cam_refinement_active)
        self._last_cam_constraints_active = int(cam_constraints_active)
        if not auto_phase:
            self._last_cam_phase = 'legacy'
        elif self._cam_refinement_active:
            self._last_cam_phase = 'refine'
        elif (
            stage_idx < int(getattr(args, 'cam_area_min_stage', 0))
            or (
                stage_idx == int(getattr(args, 'cam_area_min_stage', 0))
                and iteration < int(getattr(
                    args, 'cam_area_warmup_iters', 0))
            )
        ):
            self._last_cam_phase = 'seed'
        else:
            self._last_cam_phase = 'grow'

        optimizer.zero_grad()
        self.bn_matcher.clear()

        image = self._latent_to_image(latent)
        self._select_nearest_cam_anchors(
            image, labels, stage_idx=stage_idx, iteration=iteration)
        aug_image = self._random_jitter(
            image, padding=args.jitter_padding)
        output = self.teacher_model(aug_image)
        bn_loss = self.bn_matcher.compute_loss()

        onehot_loss = self.criterion(output, labels)

        tv_loss = torch.zeros(1, device=self.device)
        if args.lambda_tv > 0:
            diff_h = (latent[:, :, 1:, :] - latent[:, :, :-1, :]).abs().mean()
            diff_w = (latent[:, :, :, 1:] - latent[:, :, :, :-1]).abs().mean()
            tv_loss = diff_h + diff_w

        cam_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam > 0:
            cam_loss = self.compute_cam_entropy_band_loss(
                labels, stage_idx=stage_idx, iteration=iteration)

        cam_area_loss = torch.zeros(1, device=self.device)
        if getattr(args, 'lambda_cam_area', 0.0) > 0:
            if cam_constraints_active:
                cam_area_loss = self.compute_cam_area_band_loss(
                    labels, stage_idx=stage_idx, iteration=iteration)
                self._last_cam_area_applied_weight = (
                    self._last_cam_area_weight)
            else:
                # refine에서도 drift를 관측하되 objective에는 포함하지 않는다.
                with torch.no_grad():
                    self.compute_cam_area_band_loss(
                        labels, stage_idx=stage_idx, iteration=iteration)
                self._last_cam_area_applied_weight = 0.0

        cam_compact_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam_compact > 0 and cam_constraints_active:
            if getattr(args, 'use_cam_anchor_grid', False):
                cam_compact_loss = self.compute_cam_grid_anchor_compact_loss(
                    labels, stage_idx=stage_idx, iteration=iteration)
            else:
                cam_compact_loss = self.compute_cam_compact_loss(labels)

        self._update_cam_phase_stability(
            onehot_loss, stage_idx=stage_idx, iteration=iteration)

        edge_loss = torch.zeros(1, device=self.device)
        if args.lambda_edge > 0:
            soft_cam_mask = self._start_soft_cam_union(image, labels)
            edge_loss = self.compute_edge_concentration_loss(
                image, spatial_mask=soft_cam_mask)

        l2_loss = latent.pow(2).mean()

        # ── Backward pass 1: main losses ──
        main_loss = (args.lambda_onehot * onehot_loss
                     + args.lambda_bn * bn_loss
                     + args.lambda_tv * tv_loss
                     + args.lambda_cam * cam_loss
                     + args.lambda_cam_area * cam_area_loss
                     + args.lambda_cam_compact * cam_compact_loss
                     + args.lambda_edge * edge_loss
                     + args.lambda_l2 * l2_loss)
        main_loss.backward()

        # ── Backward pass 2: Shape Shuffle Loss ──
        shape_loss = torch.zeros(1, device=self.device)
        shape_weight = 0.0
        shape_min_stage = int(getattr(args, 'shape_min_stage', 0))
        shape_warmup_iters = int(getattr(args, 'shape_warmup_iters', 0))
        shape_ramp_iters = int(getattr(args, 'shape_ramp_iters', 0))
        shape_ramp_once = bool(getattr(args, 'shape_ramp_once', False))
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
        if (args.use_shape_shuffle and args.lambda_shape > 0
                and stage_idx >= shape_min_stage):
            if shape_ramp_once and stage_idx > shape_min_stage:
                ramp_progress = 1.0
            elif iteration < shape_warmup_iters:
                ramp_progress = 0.0
            elif shape_ramp_iters > 0:
                ramp_progress = min(1.0, max(
                    0.0,
                    (iteration - shape_warmup_iters) / shape_ramp_iters,
                ))
            else:
                ramp_progress = 1.0
            shape_weight = args.lambda_shape * ramp_progress

        if shape_weight > 0:
            shape_mode = getattr(args, 'shape_loss_mode', 'legacy')
            image_shuffle = self._latent_to_image(latent)
            if shape_mode == 'target_margin':
                clean_conf = F.softmax(output.detach(), dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                active = clean_conf >= float(
                    getattr(args, 'shape_start_conf', 0.3))
                active_idx = active.nonzero(as_tuple=True)[0]
                self._last_shape_active = int(active_idx.numel())
                if active_idx.numel() > 0:
                    image_shuffle = image_shuffle.index_select(0, active_idx)
                    labels_shuffle = labels.index_select(0, active_idx)
                    shuffled = patch_shuffle(
                        image_shuffle,
                        patch_size=args.patch_size,
                        generator=self._shape_shuffle_gen,
                    )
                    self.bn_matcher.enabled = False
                    output_shuffled = self.teacher_model(shuffled)
                    self.bn_matcher.enabled = True

                    margins = self._target_logit_margin(
                        output_shuffled, labels_shuffle)
                    target_margin = float(getattr(args, 'shape_margin', 0.5))
                    # Shuffling should make the target lose by at least margin.
                    # The hinge stops pushing once spatial arrangement matters.
                    shape_loss = F.relu(margins + target_margin).sum() / labels.shape[0]
                    self._last_shape_margin = margins.detach().mean().item()
                    self._last_shape_satisfied_ratio = (
                        (margins.detach() <= -target_margin).float().mean().item())
                    (shape_weight * shape_loss).backward()
            elif shape_mode == 'cam_relative_margin':
                # 먼저 이미 target 단서가 생긴 샘플만 clean CAM probe 대상으로
                # 좁힌다. CAM probe는 mask와 clean 기준 margin을 얻는 용도이며
                # gradient/BN statistics에는 참여하지 않는다.
                clean_conf_aug = F.softmax(output.detach(), dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                candidate = clean_conf_aug >= float(
                    getattr(args, 'shape_start_conf', 0.3))
                candidate_idx = candidate.nonzero(as_tuple=True)[0]
                if candidate_idx.numel() > 0:
                    candidate_images = image_shuffle.index_select(
                        0, candidate_idx)
                    candidate_labels = labels.index_select(0, candidate_idx)
                    previous_bn_enabled = self.bn_matcher.enabled
                    self.bn_matcher.enabled = False
                    with torch.no_grad():
                        output_clean = self.teacher_model(
                            candidate_images.detach())
                        clean_cam = self._get_cam_heatmap(
                            candidate_labels).detach()
                    self.bn_matcher.enabled = previous_bn_enabled

                    (shuffled_candidates, valid_cam, selected_counts,
                     foreground_mask) = self._cam_foreground_patch_shuffle(
                         candidate_images, clean_cam)
                    # vis_interval에서 실제로 어떤 patch가 선택/이동됐는지
                    # 확인할 수 있도록 원래 batch 위치로 복원해 보관한다.
                    self._last_shape_shuffled_image = (
                        image_shuffle.detach().clone())
                    self._last_shape_shuffled_image[candidate_idx] = (
                        shuffled_candidates.detach())
                    self._last_shape_foreground_mask = image_shuffle.new_zeros(
                        image_shuffle.shape[0], 1,
                        image_shuffle.shape[2], image_shuffle.shape[3])
                    self._last_shape_foreground_mask[candidate_idx] = (
                        foreground_mask)
                    clean_conf = F.softmax(output_clean, dim=1).gather(
                        1, candidate_labels.unsqueeze(1)).squeeze(1)
                    valid = valid_cam & (
                        clean_conf >= float(
                            getattr(args, 'shape_start_conf', 0.3)))
                    valid_idx = valid.nonzero(as_tuple=True)[0]
                    self._last_shape_active = int(valid_idx.numel())

                    if valid_idx.numel() > 0:
                        selected_valid = selected_counts.index_select(
                            0, valid_idx)
                        self._last_shape_selected_patches = (
                            selected_valid.float().mean().item())
                        self._last_shape_selected_patches_min = int(
                            selected_valid.min().item())
                        self._last_shape_selected_patches_max = int(
                            selected_valid.max().item())

                        shuffled = shuffled_candidates.index_select(
                            0, valid_idx)
                        labels_shuffle = candidate_labels.index_select(
                            0, valid_idx)
                        clean_logits = output_clean.index_select(
                            0, valid_idx)

                        self.bn_matcher.enabled = False
                        output_shuffled = self.teacher_model(shuffled)
                        self.bn_matcher.enabled = previous_bn_enabled

                        clean_margin = self._target_logit_margin(
                            clean_logits, labels_shuffle).detach()
                        shuffled_margin = self._target_logit_margin(
                            output_shuffled, labels_shuffle)
                        margin_drop = clean_margin - shuffled_margin
                        required_drop = float(getattr(
                            args, 'shape_margin', 1.0))
                        # clean margin을 더 키우는 우회는 차단하고, foreground
                        # 배치가 바뀐 view의 target margin만 bounded하게 낮춘다.
                        shape_loss = F.relu(
                            required_drop - margin_drop).sum() / labels.shape[0]
                        self._last_shape_margin = (
                            margin_drop.detach().mean().item())
                        self._last_shape_satisfied_ratio = (
                            (margin_drop.detach() >= required_drop)
                            .float().mean().item())
                        (shape_weight * shape_loss).backward()
            elif shape_mode == 'composition_margin':
                # Whole-Part Composition objective:
                #   1) whole image의 target evidence는 strongest CAM part보다
                #      지정 gap 이상 커야 한다.
                #   2) whole image의 target evidence는 spatial arrangement를
                #      깨뜨린 view보다 지정 gap 이상 커야 한다.
                # Whole margin은 detach하여 이 loss를 단순히 clean confidence를
                # 높이는 방식으로 만족시키지 못하게 한다. Clean classification은
                # main onehot loss가 담당한다.
                clean_conf = F.softmax(output.detach(), dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                candidate = clean_conf >= float(
                    getattr(args, 'shape_start_conf', 0.3))
                candidate_idx = candidate.nonzero(as_tuple=True)[0]
                if candidate_idx.numel() > 0:
                    candidate_images = image_shuffle.index_select(
                        0, candidate_idx)
                    candidate_labels = labels.index_select(0, candidate_idx)
                    previous_bn_enabled = self.bn_matcher.enabled
                    self.bn_matcher.enabled = False
                    try:
                        # 좌표가 part view와 정확히 맞는 clean CAM/logit probe.
                        # BN statistics와 gradient에는 참여하지 않는다.
                        with torch.no_grad():
                            output_whole = self.teacher_model(
                                candidate_images.detach())
                            whole_cam = self._get_cam_heatmap(
                                candidate_labels).detach()
                            whole_conf = F.softmax(
                                output_whole, dim=1).gather(
                                    1, candidate_labels.unsqueeze(1)
                                ).squeeze(1)

                        part_candidates, valid_cam, part_mask = (
                            self._strongest_cam_part_view(
                                candidate_images, whole_cam))
                        valid = valid_cam & (
                            whole_conf >= float(getattr(
                                args, 'shape_start_conf', 0.3)))
                        valid_idx = valid.nonzero(as_tuple=True)[0]
                        self._last_shape_active = int(valid_idx.numel())

                        # 어느 cell이 선택됐는지 전체 batch 좌표로 저장한다.
                        self._last_shape_part_image = (
                            image_shuffle.detach().clone())
                        self._last_shape_part_image[candidate_idx] = (
                            part_candidates.detach())
                        self._last_shape_foreground_mask = image_shuffle.new_zeros(
                            image_shuffle.shape[0], 1,
                            image_shuffle.shape[2], image_shuffle.shape[3])
                        self._last_shape_foreground_mask[candidate_idx] = (
                            part_mask)

                        if valid_idx.numel() > 0:
                            active_images = candidate_images.index_select(
                                0, valid_idx)
                            labels_shape = candidate_labels.index_select(
                                0, valid_idx)
                            part_view = part_candidates.index_select(
                                0, valid_idx)
                            whole_logits = output_whole.index_select(
                                0, valid_idx)

                            # 두 suppression을 확률적으로 편중시키지 않고
                            # iteration마다 정확히 번갈아 적용한다.
                            transform = (
                                'shuffle' if iteration % 2 == 0
                                else 'rotation')
                            broken_view = self._grid_local_shape_suppression(
                                active_images, transform)
                            self._last_shape_transform = transform

                            global_valid_idx = candidate_idx.index_select(
                                0, valid_idx)
                            self._last_shape_shuffled_image = (
                                image_shuffle.detach().clone())
                            self._last_shape_shuffled_image[global_valid_idx] = (
                                broken_view.detach())

                            output_part = self.teacher_model(part_view)
                            output_broken = self.teacher_model(broken_view)

                            whole_margins = self._target_logit_margin(
                                whole_logits, labels_shape).detach()
                            part_margins = self._target_logit_margin(
                                output_part, labels_shape)
                            broken_margins = self._target_logit_margin(
                                output_broken, labels_shape)
                            required_part_gap = float(getattr(
                                args, 'shape_part_gap', 1.0))
                            required_broken_gap = float(getattr(
                                args, 'shape_broken_gap', 1.0))
                            (part_per_sample, broken_per_sample,
                             part_gaps, broken_gaps) = (
                                self._composition_margin_terms(
                                    whole_margins, part_margins,
                                    broken_margins, required_part_gap,
                                    required_broken_gap))
                            shape_loss = (
                                part_per_sample + broken_per_sample
                            ).sum() / labels.shape[0]

                            part_ok = (
                                part_gaps.detach() >= required_part_gap)
                            broken_ok = (
                                broken_gaps.detach() >= required_broken_gap)
                            self._last_shape_whole_margin = (
                                whole_margins.mean().item())
                            self._last_shape_part_margin = (
                                part_margins.detach().mean().item())
                            self._last_shape_broken_margin = (
                                broken_margins.detach().mean().item())
                            self._last_shape_part_gap = (
                                part_gaps.detach().mean().item())
                            self._last_shape_broken_gap = (
                                broken_gaps.detach().mean().item())
                            self._last_shape_part_satisfied_ratio = (
                                part_ok.float().mean().item())
                            self._last_shape_broken_satisfied_ratio = (
                                broken_ok.float().mean().item())
                            self._last_shape_margin = float(torch.minimum(
                                part_gaps.detach(), broken_gaps.detach()
                            ).mean().item())
                            self._last_shape_satisfied_ratio = (
                                (part_ok & broken_ok).float().mean().item())
                            (shape_weight * shape_loss).backward()
                    finally:
                        self.bn_matcher.enabled = previous_bn_enabled
            elif shape_mode == 'controlled_local_shape':
                # Controlled suppression objective:
                #   positive: bilateral view에서도 target margin을 유지한다.
                #   negative: 그 view의 grid-6 local arrangement를 깨면
                #             target이 더 이상 strongest class가 아니어야 한다.
                # 두 hinge를 독립적으로 제한하여 negative view만 망가뜨리는
                # 상대-margin 우회를 줄인다.
                clean_conf = F.softmax(output.detach(), dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                active = clean_conf >= float(
                    getattr(args, 'shape_start_conf', 0.3))
                active_idx = active.nonzero(as_tuple=True)[0]
                self._last_shape_active = int(active_idx.numel())
                if active_idx.numel() > 0:
                    active_images = image_shuffle.index_select(0, active_idx)
                    labels_shape = labels.index_select(0, active_idx)
                    positive_view = self._bilateral_shape_view(active_images)

                    transform_choice = int(torch.randint(
                        0, 2, (1,), device=active_images.device,
                        generator=self._shape_shuffle_gen).item())
                    transform = ('shuffle' if transform_choice == 0
                                 else 'rotation')
                    negative_view = self._grid_local_shape_suppression(
                        positive_view, transform)
                    self._last_shape_transform = transform

                    # 진단 이미지는 원래 batch 순서를 유지한다.
                    self._last_shape_lowpass_image = (
                        image_shuffle.detach().clone())
                    self._last_shape_lowpass_image[active_idx] = (
                        positive_view.detach())
                    self._last_shape_shuffled_image = (
                        image_shuffle.detach().clone())
                    self._last_shape_shuffled_image[active_idx] = (
                        negative_view.detach())

                    previous_bn_enabled = self.bn_matcher.enabled
                    self.bn_matcher.enabled = False
                    output_positive = self.teacher_model(positive_view)
                    output_negative = self.teacher_model(negative_view)
                    self.bn_matcher.enabled = previous_bn_enabled

                    positive_margins = self._target_logit_margin(
                        output_positive, labels_shape)
                    negative_margins = self._target_logit_margin(
                        output_negative, labels_shape)
                    positive_required = float(getattr(
                        args, 'shape_margin', 1.0))
                    negative_upper = float(getattr(
                        args, 'shape_negative_margin', 0.0))
                    positive_per_sample = F.relu(
                        positive_required - positive_margins)
                    negative_per_sample = F.relu(
                        negative_margins - negative_upper)
                    shape_loss = (
                        positive_per_sample + negative_per_sample
                    ).sum() / labels.shape[0]

                    positive_ok = positive_margins.detach() >= positive_required
                    negative_ok = negative_margins.detach() <= negative_upper
                    self._last_shape_positive_margin = (
                        positive_margins.detach().mean().item())
                    self._last_shape_negative_margin = (
                        negative_margins.detach().mean().item())
                    self._last_shape_margin = (
                        self._last_shape_positive_margin)
                    self._last_shape_positive_satisfied_ratio = (
                        positive_ok.float().mean().item())
                    self._last_shape_negative_satisfied_ratio = (
                        negative_ok.float().mean().item())
                    self._last_shape_satisfied_ratio = (
                        (positive_ok & negative_ok).float().mean().item())
                    (shape_weight * shape_loss).backward()
            elif shape_mode in ('lowpass_margin',
                                 'multiscale_lowpass_margin'):
                # Fine texture를 제거한 view 자체가 target을 판별할 수 있도록
                # positive structural signal을 준다. Hinge를 만족하면 더 높은
                # confidence로 계속 밀지 않아 다른 loss와의 충돌을 제한한다.
                clean_conf = F.softmax(output.detach(), dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                active = clean_conf >= float(
                    getattr(args, 'shape_start_conf', 0.3))
                active_idx = active.nonzero(as_tuple=True)[0]
                self._last_shape_active = int(active_idx.numel())
                if active_idx.numel() > 0:
                    active_images = image_shuffle.index_select(0, active_idx)
                    labels_shape = labels.index_select(0, active_idx)
                    if shape_mode == 'multiscale_lowpass_margin':
                        lowpass_sizes = getattr(
                            args, 'shape_lowpass_sizes', [28, 40, 56])
                        lowpass_size = int(
                            lowpass_sizes[iteration % len(lowpass_sizes)])
                    else:
                        lowpass_size = int(getattr(
                            args, 'shape_lowpass_size', 56))
                    self._last_shape_lowpass_size = lowpass_size
                    lowpass = F.interpolate(
                        active_images, size=(lowpass_size, lowpass_size),
                        mode='area')
                    lowpass = F.interpolate(
                        lowpass, size=active_images.shape[-2:],
                        mode='bilinear', align_corners=False)

                    # 진단 이미지는 원래 batch 순서로 복원한다. Gate 전 샘플은
                    # clean image로 남아 어느 샘플부터 loss가 켜졌는지 보인다.
                    self._last_shape_lowpass_image = (
                        image_shuffle.detach().clone())
                    self._last_shape_lowpass_image[active_idx] = (
                        lowpass.detach())

                    previous_bn_enabled = self.bn_matcher.enabled
                    self.bn_matcher.enabled = False
                    output_lowpass = self.teacher_model(lowpass)
                    self.bn_matcher.enabled = previous_bn_enabled

                    margins = self._target_logit_margin(
                        output_lowpass, labels_shape)
                    required_margin = float(getattr(
                        args, 'shape_margin', 1.0))
                    shape_loss = F.relu(
                        required_margin - margins).sum() / labels.shape[0]
                    self._last_shape_margin = margins.detach().mean().item()
                    self._last_shape_satisfied_ratio = (
                        (margins.detach() >= required_margin)
                        .float().mean().item())
                    (shape_weight * shape_loss).backward()
            else:
                # Exact legacy objective retained for rollback/A-B comparison.
                shuffled = patch_shuffle(
                    image_shuffle, patch_size=args.patch_size)
                self.bn_matcher.enabled = False
                output_shuffled = self.teacher_model(shuffled)
                self.bn_matcher.enabled = True
                shape_loss = F.softmax(
                    output_shuffled, dim=1).max(1)[0].mean()
                self._last_shape_active = int(labels.shape[0])
                (shape_weight * shape_loss).backward()

        # ── Backward pass 3: [교체] confidence-gated cascade erasing ──
        # timing 게이트: (1) stage 게이트 (2) N iter 마다 (3) clean confidence 임계
        adv_erase_loss = torch.zeros(1, device=self.device)
        erase_round_counts = torch.zeros(
            labels.shape[0], dtype=torch.long, device=labels.device)
        erase_active_start = 0
        self._last_erase_margin = 0.0
        self._last_erase_satisfied_ratio = 0.0
        if args.use_cam_erasing and args.lambda_adv_erase > 0:
            # erase를 실행하지 않은 iteration에 이전 시각화가
            # 재사용되지 않도록 매번 초기화한다.
            self._last_erased_image = None
            self._last_erase_mask = None
            schedule_gate = (
                stage_idx >= int(getattr(args, 'erase_min_stage', 0))
                and iteration % max(
                    1, int(getattr(args, 'erase_every', 1))) == 0
            )
            if schedule_gate:
                # confidence를 배치 평균으로 축약하지 않는다. 각 샘플이
                # start_conf를 넘었을 때만 자신의 erase cascade를 시작한다.
                clean_conf = F.softmax(output, dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1).detach()
                initial_active = clean_conf >= float(
                    getattr(args, 'erase_start_conf', 0.0))
                erase_active_start = int(initial_active.sum().item())
                if initial_active.any().item():
                    adv_val, erase_round_counts = self._adaptive_cascade_erase(
                        latent, labels, initial_active, clean_conf)
                else:
                    adv_val = 0.0
                adv_erase_loss = torch.tensor(adv_val, device=self.device)

        # Cascade에서 발견한 round CAM까지 포함한 union은 다음 iteration의
        # edge mask에 사용한다. 같은 iteration에 되먹임하지 않아 안정적이다.
        self._finalize_soft_cam_union()

        erase_rounds_mean = erase_round_counts.float().mean().item()
        erase_rounds_min = int(erase_round_counts.min().item())
        erase_rounds_max = int(erase_round_counts.max().item())
        erase_round_hist = torch.bincount(
            erase_round_counts,
            minlength=int(getattr(args, 'erase_k_max', 3)) + 1,
        ).detach().cpu().tolist()

        total_loss = (main_loss.detach()
                      + shape_weight * shape_loss.detach()
                      + args.lambda_adv_erase * adv_erase_loss.detach())

        # Gradient clipping (NaN-safe)
        grad_norm = 0.0
        if latent.grad is not None:
            grad_norm = latent.grad.norm().item()
            if not np.isfinite(grad_norm):
                latent.grad.zero_()
                grad_norm = 0.0
            elif grad_norm > 1.0:
                latent.grad.mul_(1.0 / grad_norm)

        optimizer.step()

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
                  f"Anchor(w={getattr(self, '_last_cam_anchor_weight', 0):.2f},"
                  f"d={getattr(self, '_last_cam_anchor_distance', 0):.3f},"
                  f"max={getattr(self, '_last_cam_anchor_distance_max', 0):.3f}) | "
                  f"{edge_str}"
                  f"{shape_str}"
                  f"{adv_erase_str}"
                  f"L2: {l2_loss.item():.4f} | "
                  f"Grad: {grad_norm:.6f} | "
                  f"Acc: {100*d_acc:.1f}%")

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
            # erase_rounds는 기존 consumer와의 호환을 위해 평균값으로 유지하고,
            # 분포를 복원할 수 있도록 추가 필드를 제공한다.
            'erase_rounds': erase_rounds_mean,
            'erase_rounds_mean': erase_rounds_mean,
            'erase_rounds_min': erase_rounds_min,
            'erase_rounds_max': erase_rounds_max,
            'erase_active_start': erase_active_start,
            'erase_round_hist': ','.join(map(str, erase_round_hist)),
        }

    def _save_loss_history(self, loss_history, batch_idx=0):
        """Adaptive erase 샘플별 round 분포를 포함한 TSV를 저장한다."""
        loss_path = os.path.join(
            self.args.output_dir,
            f'loss_history_batch{batch_idx:04d}.txt',
        )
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
                "edge\tgrad\tcam_entropy\tadv_erase\t"
                "erase_margin\terase_satisfied_ratio\t"
                "erase_rounds_mean\terase_rounds_min\terase_rounds_max\t"
                "erase_active_start\terase_round_hist\t"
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
                "cam_area_target_progress\tcam_phase_window_lcc\n"
            )
            for m in loss_history:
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
                    f"{m.get('edge', 0.0):.6f}\t{m['grad']:.6f}\t"
                    f"{m.get('cam_entropy', 0.0):.6f}\t"
                    f"{m.get('adv_erase', 0.0):.6f}\t"
                    f"{m.get('erase_margin', 0.0):.6f}\t"
                    f"{m.get('erase_satisfied_ratio', 0.0):.6f}\t"
                    f"{m.get('erase_rounds_mean', 0.0):.6f}\t"
                    f"{m.get('erase_rounds_min', 0)}\t"
                    f"{m.get('erase_rounds_max', 0)}\t"
                    f"{m.get('erase_active_start', 0)}\t"
                    f"{m.get('erase_round_hist', '')}\t"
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
                    f"{m.get('cam_phase_window_lcc', 0.0):.6f}\n"
                )
        print(f"  -> Loss history 저장: {loss_path}")


# ==============================================================================
# Argument Parser: multistage wrapper 재사용 + adaptive 전용 인자
# ==============================================================================

def parse_args():
    """adaptive 전용 인자를 sys.argv 에서 먼저 떼어내고, 나머지는
    multistage wrapper 의 parse_args 로 처리한 뒤 두 결과를 합친다.
    (원본 wrapper 를 수정하지 않기 위한 방식)"""
    # Base parser로 넘길 옵션(예: --lambda_cam)이 adaptive 전용 옵션
    # (--lambda_cam_area)의 축약형으로 잘못 소비되지 않도록 abbreviation을 끈다.
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument('--balanced_labels', action='store_true',
                    help='target_class=-1일 때 전체 생성량을 클래스별로 균등 배분')
    ap.add_argument('--batch_start', type=int, default=0,
                    help='global batch 시작 index (inclusive; 분산 생성용)')
    ap.add_argument('--batch_end', type=int, default=None,
                    help='global batch 끝 index (exclusive; 분산 생성용)')
    ap.add_argument('--erase_k_max', type=int, default=3,
                    help='cascade 최대 round 수 (forward 폭주 방지 하드캡)')
    ap.add_argument('--erase_conf_drop', type=float, default=0.6,
                    help='정지 knee: p_k < erase_conf_drop * p_(k-1) 이면 stop')
    ap.add_argument('--erase_conf_abs', type=float, default=0.1,
                    help='정지 절대하한: 남은 confidence p_k < 이 값이면 stop')
    ap.add_argument('--erase_round_decay', type=float, default=1.0,
                    help='round별 loss 가중 감쇠(w_k = decay**k)')
    ap.add_argument('--erase_loss_mode', choices=['ce', 'target_margin'],
                    default='ce',
                    help='ce=기존 erased CE, target_margin=판별 margin 달성 후 gradient 0')
    ap.add_argument('--erase_margin', type=float, default=1.0,
                    help='target_margin erase에서 target-vs-best-other logit margin')
    ap.add_argument('--erase_start_conf', type=float, default=0.0,
                    help='timing 게이트: clean confidence 가 이 값 이상일 때만 erase')
    ap.add_argument('--erase_min_stage', type=int, default=0,
                    help='timing 게이트: 이 stage 이상에서만 erase (coarse 배제)')
    ap.add_argument('--erase_every', type=int, default=1,
                    help='timing/비용: N iter 마다 cascade 수행')
    ap.add_argument('--shape_min_stage', type=int, default=0,
                    help='shape-shuffle를 적용하기 시작할 최소 stage index')
    ap.add_argument('--shape_warmup_iters', type=int, default=0,
                    help='각 적용 stage 시작 후 shape-shuffle를 끄는 iteration 수')
    ap.add_argument('--shape_ramp_iters', type=int, default=0,
                    help='warm-up 후 lambda_shape가 목표값까지 선형 증가하는 iteration 수')
    ap.add_argument('--shape_ramp_once', action='store_true',
                    help='shape ramp를 최초 적용 stage에서만 수행하고 이후 stage는 full weight')
    ap.add_argument('--shape_loss_mode',
                    choices=['legacy', 'target_margin', 'cam_relative_margin',
                             'lowpass_margin', 'multiscale_lowpass_margin',
                             'controlled_local_shape',
                             'composition_margin'],
                    default='legacy',
                    help='legacy=shuffled max-confidence 최소화, '
                         'target_margin=전체 shuffle 후 target이 경쟁 class에 지도록 bounded hinge, '
                         'cam_relative_margin=CAM foreground macro-patch만 섞은 뒤 '
                         'clean 대비 target margin 감소를 요구, '
                         'lowpass_margin=고정 저해상도 view에서 positive target margin을 요구, '
                         'multiscale_lowpass_margin=여러 저해상도를 순환, '
                         'controlled_local_shape=bilateral positive와 grid-6 '
                         'shuffle/rotation negative를 함께 사용, '
                         'composition_margin=whole이 strongest CAM part와 '
                         'broken view보다 강하도록 상대 gap을 요구')
    ap.add_argument('--shape_margin', type=float, default=0.5,
                    help='target_margin의 non-target 우위 또는 '
                         'cam_relative_margin의 clean 대비 logit-margin 감소량')
    ap.add_argument('--shape_start_conf', type=float, default=0.3,
                    help='clean target confidence가 이 값 이상인 샘플만 shape loss 적용')
    ap.add_argument('--shape_cam_mass_fraction', type=float, default=0.7,
                    help='cam_relative_margin에서 선택할 CAM 누적 질량 비율')
    ap.add_argument('--shape_cam_min_patches', type=int, default=3,
                    help='CAM foreground shuffle에 필요한 최소 macro-patch 수')
    ap.add_argument('--shape_cam_max_patches', type=int, default=8,
                    help='CAM foreground로 선택할 최대 macro-patch 수')
    ap.add_argument('--shape_lowpass_size', type=int, default=56,
                    help='lowpass_margin의 downsample 해상도')
    ap.add_argument('--shape_lowpass_sizes', type=str, default='28,40,56',
                    help='multiscale_lowpass_margin에서 순환할 해상도 목록')
    ap.add_argument('--shape_negative_margin', type=float, default=0.0,
                    help='controlled_local_shape negative view의 target-margin 상한')
    ap.add_argument('--shape_grid_size', type=int, default=6,
                    help='controlled/composition local-shape grid')
    ap.add_argument('--shape_part_gap', type=float, default=1.0,
                    help='composition_margin: whole-part logit-margin 최소 차이')
    ap.add_argument('--shape_broken_gap', type=float, default=1.0,
                    help='composition_margin: whole-broken logit-margin 최소 차이')
    ap.add_argument('--shape_bilateral_kernel_size', type=int, default=5,
                    help='differentiable bilateral positive view의 홀수 kernel 크기')
    ap.add_argument('--shape_bilateral_sigma_color', type=float,
                    default=170.0 / 255.0,
                    help='[0,1] pixel 공간에서 bilateral color sigma')
    ap.add_argument('--shape_bilateral_sigma_space', type=float, default=75.0,
                    help='bilateral spatial sigma (pixel 단위)')
    ap.add_argument('--edge_loss_mode', choices=['entropy', 'contour'],
                    default='contour',
                    help='entropy=기존 edge concentration, '
                         'contour=multi-scale contour continuity')
    ap.add_argument('--edge_direction_weight', type=float, default=1.0,
                    help='contour mode: 인접 edge 방향 일관성 가중치')
    ap.add_argument('--edge_isolation_weight', type=float, default=0.5,
                    help='contour mode: 고립된 점 edge 억제 가중치')
    ap.add_argument('--edge_multiscale_weight', type=float, default=0.5,
                    help='contour mode: 1x/2x/4x edge 일치 가중치')
    ap.add_argument('--use_soft_cam_edge', action='store_true',
                    help='clean+erase CAM soft union 내부에서 contour를 계산')
    ap.add_argument('--soft_cam_threshold', type=float, default=0.35,
                    help='peak-normalized CAM의 soft foreground threshold')
    ap.add_argument('--soft_cam_temperature', type=float, default=0.12,
                    help='soft foreground sigmoid temperature')
    ap.add_argument('--soft_cam_dilation', type=int, default=15,
                    help='soft CAM 주변부 확장 kernel (0/1이면 비활성)')
    ap.add_argument('--soft_cam_ema_decay', type=float, default=0.8,
                    help='이전 iteration erase-CAM union EMA decay')
    ap.add_argument('--edge_background_weight', type=float, default=0.0,
                    help='soft CAM 외부 edge-ratio margin loss 가중치; '
                         '0이면 metric만 기록')
    ap.add_argument('--edge_background_max_ratio', type=float, default=0.65,
                    help='허용할 soft CAM 외부 edge 비율 상한')
    ap.add_argument('--cam_min_entropy', type=float, default=0.0,
                    help='CAM entropy lower bound (0이면 부모의 upper-bound 동작과 동일)')
    ap.add_argument('--cam_entropy_min_stage', type=int, default=0,
                    help='CAM entropy lower bound를 적용하기 시작할 최소 stage index')
    ap.add_argument('--cam_entropy_warmup_iters', type=int, default=0,
                    help='각 적용 stage에서 CAM entropy lower bound의 warm-up iteration 수')
    ap.add_argument('--cam_entropy_ramp_iters', type=int, default=0,
                    help='CAM entropy lower-bound loss weight의 선형 ramp iteration 수')
    ap.add_argument('--lambda_cam_area', type=float, default=0.0,
                    help='soft CAM area band loss weight')
    ap.add_argument('--cam_area_min', type=float, default=0.3,
                    help='soft CAM area ratio lower bound')
    ap.add_argument('--cam_area_max', type=float, default=0.4,
                    help='soft CAM area ratio upper bound')
    ap.add_argument('--cam_area_threshold', type=float, default=0.5,
                    help='peak-normalized CAM의 soft-mask threshold')
    ap.add_argument('--cam_area_temperature', type=float, default=0.1,
                    help='soft-mask sigmoid temperature')
    ap.add_argument('--cam_area_min_stage', type=int, default=0,
                    help='CAM area band를 적용하기 시작할 최소 stage index')
    ap.add_argument('--cam_area_warmup_iters', type=int, default=0,
                    help='최초 적용 stage에서 CAM area loss의 warm-up iteration 수')
    ap.add_argument('--cam_area_ramp_iters', type=int, default=0,
                    help='최초 적용 stage의 warm-up 후 loss weight 선형 ramp '
                         'iteration 수; '
                         '이후 stage는 full weight 유지')
    ap.add_argument('--cam_area_start_min', type=float, default=None,
                    help='target-band ramp 시작 lower bound; 미지정 시 cam_area_min')
    ap.add_argument('--cam_area_start_max', type=float, default=None,
                    help='target-band ramp 시작 upper bound; 미지정 시 cam_area_max')
    ap.add_argument('--cam_area_target_ramp_iters', type=int, default=0,
                    help='시작 area band에서 최종 band까지 선형 이동할 iteration 수')
    ap.add_argument('--cam_phase_auto_stop', action='store_true',
                    help='CAM area가 안정되면 CAM-area와 compactness를 함께 끄고 '
                         'refinement phase로 전환')
    ap.add_argument('--cam_phase_stop_min_stage', type=int, default=-1,
                    help='조건 판정을 허용할 최소 stage; -1이면 마지막 stage만 사용')
    ap.add_argument('--cam_phase_stability_window', type=int, default=300,
                    help='refinement 전환 판정에 사용할 최근 iteration window')
    ap.add_argument('--cam_phase_area_loss_threshold', type=float,
                    default=5e-4,
                    help='window 평균 CAM-area violation 상한')
    ap.add_argument('--cam_phase_in_band_ratio', type=float, default=0.9,
                    help='window 평균 샘플별 area-band 만족 비율 하한')
    ap.add_argument('--cam_phase_onehot_threshold', type=float, default=0.01,
                    help='window 평균 one-hot CE 상한')
    ap.add_argument('--cam_phase_lcc_ratio', type=float, default=0.0,
                    help='window 평균 largest connected-component 비율 하한; '
                         '0이면 전환 조건에서 비활성')
    ap.add_argument('--use_cam_anchor_grid', action='store_true',
                    help='clean CAM 무게중심을 nearest 3x3 safe anchor에 한 번 고정하고, '
                         'CAM-area ramp로 anchor compactness를 적용')
    adaptive_ns, remaining = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    # 나머지 인자는 multistage wrapper 의 parser 로 (dataset 기본값/검증 포함)
    from shapeq_generator_config import parse_args as base_parse_args
    args = base_parse_args()
    for key, val in vars(adaptive_ns).items():
        setattr(args, key, val)
    try:
        args.shape_lowpass_sizes = [
            int(value.strip())
            for value in args.shape_lowpass_sizes.split(',')
            if value.strip()
        ]
    except ValueError as exc:
        raise ValueError(
            '--shape_lowpass_sizes must be comma-separated integers') from exc
    if min(args.edge_direction_weight,
           args.edge_isolation_weight,
           args.edge_multiscale_weight,
           args.edge_background_weight) < 0:
        raise ValueError('edge contour weights must be non-negative')
    if args.batch_start < 0:
        raise ValueError('--batch_start must be non-negative')
    if args.batch_end is not None and args.batch_end <= args.batch_start:
        raise ValueError('--batch_end must be greater than --batch_start')
    if min(args.erase_margin, args.shape_margin,
           args.shape_part_gap, args.shape_broken_gap) < 0:
        raise ValueError('erase/shape margins and gaps must be non-negative')
    if not 0 <= args.shape_start_conf <= 1:
        raise ValueError('--shape_start_conf must be in [0, 1]')
    if not 0 < args.shape_cam_mass_fraction <= 1:
        raise ValueError('--shape_cam_mass_fraction must be in (0, 1]')
    if args.shape_cam_min_patches < 2:
        raise ValueError('--shape_cam_min_patches must be at least 2')
    if args.shape_cam_max_patches < args.shape_cam_min_patches:
        raise ValueError(
            '--shape_cam_max_patches must be >= --shape_cam_min_patches')
    if not 1 <= args.shape_lowpass_size <= args.img_size:
        raise ValueError(
            '--shape_lowpass_size must be between 1 and img_size')
    if (not args.shape_lowpass_sizes
            or any(size < 1 or size > args.img_size
                   for size in args.shape_lowpass_sizes)):
        raise ValueError(
            'every --shape_lowpass_sizes value must be between 1 and img_size')
    if args.shape_grid_size < 2:
        raise ValueError('--shape_grid_size must be at least 2')
    if (args.shape_bilateral_kernel_size < 1
            or args.shape_bilateral_kernel_size % 2 == 0):
        raise ValueError(
            '--shape_bilateral_kernel_size must be a positive odd integer')
    if (args.shape_bilateral_sigma_color <= 0
            or args.shape_bilateral_sigma_space <= 0):
        raise ValueError('bilateral sigma values must be positive')
    if (args.shape_loss_mode == 'controlled_local_shape'
            and args.no_input_normalize):
        raise ValueError(
            'controlled_local_shape requires dataset input normalization')
    if (args.shape_loss_mode == 'cam_relative_margin'
            and args.img_size % args.patch_size != 0):
        raise ValueError(
            'cam_relative_margin requires img_size divisible by patch_size')
    if (args.shape_loss_mode == 'cam_relative_margin'
            and args.shape_cam_min_patches
            > (args.img_size // args.patch_size) ** 2):
        raise ValueError(
            'shape_cam_min_patches exceeds the number of macro patches')
    if not 0 <= args.soft_cam_threshold <= 1:
        raise ValueError('--soft_cam_threshold must be in [0, 1]')
    if args.soft_cam_temperature <= 0:
        raise ValueError('--soft_cam_temperature must be positive')
    if args.soft_cam_dilation < 0:
        raise ValueError('--soft_cam_dilation must be non-negative')
    if not 0 <= args.soft_cam_ema_decay < 1:
        raise ValueError('--soft_cam_ema_decay must be in [0, 1)')
    if not 0 <= args.edge_background_max_ratio <= 1:
        raise ValueError('--edge_background_max_ratio must be in [0, 1]')
    if args.cam_min_entropy < 0:
        raise ValueError('--cam_min_entropy must be non-negative')
    if args.cam_min_entropy > args.cam_target_entropy:
        raise ValueError('--cam_min_entropy must be <= --cam_target_entropy')
    if args.cam_entropy_min_stage < 0:
        raise ValueError('--cam_entropy_min_stage must be non-negative')
    if args.cam_entropy_warmup_iters < 0 or args.cam_entropy_ramp_iters < 0:
        raise ValueError('CAM entropy warm-up/ramp iterations must be non-negative')
    if args.lambda_cam_area < 0:
        raise ValueError('--lambda_cam_area must be non-negative')
    if not 0 <= args.cam_area_min <= args.cam_area_max <= 1:
        raise ValueError('CAM area bounds must satisfy 0 <= min <= max <= 1')
    if not 0 <= args.cam_area_threshold <= 1:
        raise ValueError('--cam_area_threshold must be in [0, 1]')
    if args.cam_area_temperature <= 0:
        raise ValueError('--cam_area_temperature must be positive')
    if args.cam_area_min_stage < 0:
        raise ValueError('--cam_area_min_stage must be non-negative')
    if args.cam_area_warmup_iters < 0 or args.cam_area_ramp_iters < 0:
        raise ValueError('CAM area warm-up/ramp iterations must be non-negative')
    if args.cam_area_target_ramp_iters < 0:
        raise ValueError('--cam_area_target_ramp_iters must be non-negative')
    if ((args.cam_area_start_min is None)
            != (args.cam_area_start_max is None)):
        raise ValueError(
            '--cam_area_start_min and --cam_area_start_max must be set together')
    if args.cam_area_start_min is not None:
        if not 0 <= args.cam_area_start_min <= args.cam_area_start_max <= 1:
            raise ValueError(
                'CAM start-area bounds must satisfy 0 <= min <= max <= 1')
    if args.cam_phase_stop_min_stage < -1:
        raise ValueError('--cam_phase_stop_min_stage must be -1 or non-negative')
    if args.cam_phase_stability_window <= 0:
        raise ValueError('--cam_phase_stability_window must be positive')
    if args.cam_phase_area_loss_threshold < 0:
        raise ValueError('--cam_phase_area_loss_threshold must be non-negative')
    if not 0 <= args.cam_phase_in_band_ratio <= 1:
        raise ValueError('--cam_phase_in_band_ratio must be in [0, 1]')
    if args.cam_phase_onehot_threshold < 0:
        raise ValueError('--cam_phase_onehot_threshold must be non-negative')
    if not 0 <= args.cam_phase_lcc_ratio <= 1:
        raise ValueError('--cam_phase_lcc_ratio must be in [0, 1]')
    if args.cam_phase_auto_stop:
        if args.lambda_cam_area <= 0:
            raise ValueError(
                '--cam_phase_auto_stop requires --lambda_cam_area > 0')
        if args.lambda_cam_compact <= 0:
            raise ValueError(
                '--cam_phase_auto_stop requires --lambda_cam_compact > 0')
        if args.cam_area_min_stage < 1:
            raise ValueError(
                '--cam_phase_auto_stop seed phase requires '
                '--cam_area_min_stage >= 1')
    return args


def main():
    args = parse_args()
    num_batches = math.ceil(args.total_images / args.batch_size)
    batch_start = int(args.batch_start)
    batch_end = (num_batches if args.batch_end is None
                 else int(args.batch_end))
    if batch_start >= num_batches:
        raise ValueError(
            f'batch_start={batch_start} must be smaller than num_batches={num_batches}')
    if batch_end > num_batches:
        raise ValueError(
            f'batch_end={batch_end} exceeds num_batches={num_batches}')

    print(f"\n  [Adaptive Multi-Erase Mode]")
    print(f"  k_max={args.erase_k_max}  conf_drop={args.erase_conf_drop}  "
          f"conf_abs={args.erase_conf_abs}  round_decay={args.erase_round_decay}")
    print(f"  erase_loss={args.erase_loss_mode}  margin={args.erase_margin}")
    print(f"  start_conf={args.erase_start_conf}  min_stage={args.erase_min_stage}  "
          f"every={args.erase_every}  round_ratio(cam_erase_ratio)={args.cam_erase_ratio}")
    print(f"  shape_min_stage={args.shape_min_stage}  "
          f"shape_warmup_iters={args.shape_warmup_iters}  "
          f"shape_ramp_iters={args.shape_ramp_iters}")
    if args.shape_loss_mode == 'composition_margin':
        print(f"  shape_loss={args.shape_loss_mode}  "
              f"part_gap={args.shape_part_gap}  "
              f"broken_gap={args.shape_broken_gap}  "
              f"start_conf={args.shape_start_conf}  "
              f"ramp_once={args.shape_ramp_once}")
    else:
        print(f"  shape_loss={args.shape_loss_mode}  margin={args.shape_margin}  "
              f"start_conf={args.shape_start_conf}  "
              f"ramp_once={args.shape_ramp_once}")
    if args.shape_loss_mode == 'cam_relative_margin':
        print(f"  shape_cam_foreground=mass{args.shape_cam_mass_fraction}  "
              f"patches=[{args.shape_cam_min_patches}, "
              f"{args.shape_cam_max_patches}]  patch_size={args.patch_size}")
    elif args.shape_loss_mode == 'lowpass_margin':
        print(f"  shape_lowpass_size={args.shape_lowpass_size}  "
              f"required_target_margin={args.shape_margin}")
    elif args.shape_loss_mode == 'multiscale_lowpass_margin':
        print(f"  shape_lowpass_sizes={args.shape_lowpass_sizes}  "
              f"schedule=iteration-cycle  "
              f"required_target_margin={args.shape_margin}")
    elif args.shape_loss_mode == 'controlled_local_shape':
        print(f"  shape_controlled=bilateral-positive + "
              f"grid{args.shape_grid_size}-shuffle/rotation-negative")
        print(f"  shape_margins=positive>={args.shape_margin}  "
              f"negative<={args.shape_negative_margin}")
        print(f"  bilateral=kernel{args.shape_bilateral_kernel_size}  "
              f"sigma_color={args.shape_bilateral_sigma_color}  "
              f"sigma_space={args.shape_bilateral_sigma_space}")
    elif args.shape_loss_mode == 'composition_margin':
        print(f"  shape_composition=whole vs strongest-CAM-part + "
              f"grid{args.shape_grid_size}-shuffle/rotation-broken")
        print(f"  shape_gaps=whole-part>={args.shape_part_gap}  "
              f"whole-broken>={args.shape_broken_gap}")
    print(f"  cam_entropy_band=[{args.cam_min_entropy}, "
          f"{args.cam_target_entropy}]")
    print(f"  cam_entropy_min_stage={args.cam_entropy_min_stage}  "
          f"warmup={args.cam_entropy_warmup_iters}  "
          f"ramp={args.cam_entropy_ramp_iters}")
    print(f"  cam_area=lambda{args.lambda_cam_area}  "
          f"band=[{args.cam_area_min}, {args.cam_area_max}]  "
          f"threshold={args.cam_area_threshold}  "
          f"temperature={args.cam_area_temperature}")
    print(f"  cam_area_min_stage={args.cam_area_min_stage}  "
          f"warmup={args.cam_area_warmup_iters}  "
          f"ramp={args.cam_area_ramp_iters}  ramp_once=True")
    start_area_min = (args.cam_area_min if args.cam_area_start_min is None
                      else args.cam_area_start_min)
    start_area_max = (args.cam_area_max if args.cam_area_start_max is None
                      else args.cam_area_start_max)
    print(f"  cam_area_target=[{start_area_min}, {start_area_max}] -> "
          f"[{args.cam_area_min}, {args.cam_area_max}]  "
          f"ramp={args.cam_area_target_ramp_iters}")
    if args.cam_phase_auto_stop:
        stop_stage = ("final" if args.cam_phase_stop_min_stage < 0
                      else str(args.cam_phase_stop_min_stage))
        print(
            f"  cam_phase=seed-grow-refine  stop_min_stage={stop_stage}  "
            f"window={args.cam_phase_stability_window}  "
            f"area_loss<={args.cam_phase_area_loss_threshold}  "
            f"in_band>={args.cam_phase_in_band_ratio}  "
            f"onehot<={args.cam_phase_onehot_threshold}  "
            f"lcc>={args.cam_phase_lcc_ratio}"
        )
    print(f"  cam_anchor_grid={args.use_cam_anchor_grid}  "
          f"anchors=nearest [1/3, 1/2, 2/3]^2  "
          f"selection=clean@stage{args.cam_area_min_stage}/"
          f"iter{args.cam_area_warmup_iters}")
    print(f"  총 {args.total_images}장 생성 예정 "
          f"({num_batches} global batches x {args.batch_size}); "
          f"이 process는 batch [{batch_start}, {batch_end}) 처리")

    generator = AdaptiveEraseGenerator(args)

    for batch_idx in range(batch_start, batch_end):
        print(f"\n{'#' * 70}")
        print(f"  [ADAPTIVE] Global batch {batch_idx + 1} / {num_batches} "
              f"(local {batch_idx - batch_start + 1} / {batch_end - batch_start})")
        print(f"{'#' * 70}")
        generator.optimize(batch_idx=batch_idx)

    print(f"\n  완료! 결과: {args.output_dir}")


if __name__ == '__main__':
    main()
