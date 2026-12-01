"""CAM hooks, schedules, phase control, and area objectives."""

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CamControlMixin:
    def _setup_cam(self):
        """Stage4 CAM과 metric-only stage3 Grad-CAM을 위한 hook을 건다.

        부모 구현은 모델에서 마지막 ``Conv2d``를 찾아 hook한다. pytorchcv
        ResNet50에서 그 위치는 마지막 residual branch의 BN/add/ReLU *이전*
        tensor이므로, GAP/FC가 실제로 받는 feature와 다르다. Adaptive 실험은
        ``features.stage4`` 출력(BN + residual add + ReLU 이후 7x7 feature)을
        사용하여 표준 CAM 정의와 맞춘다. CIFAR checkpoint의
        ``layer4``/``layer3`` 명명법도 동일하게 처리한다.
        """
        modules = dict(self.teacher_model.named_modules())
        layer_pairs = (
            ('features.stage4', 'features.stage3'),
            ('layer4', 'layer3'),
        )
        if self.args.dataset in ('cifar10', 'cifar100'):
            # CIFAR ResNet-20 uses three stages before the classifier.
            layer_pairs += (('features.stage3', 'features.stage2'),)
        selected_pair = next(
            (pair for pair in layer_pairs
             if pair[0] in modules and pair[1] in modules),
            None,
        )
        if selected_pair is None:
            candidates = [
                name for name in modules
                if name.endswith(('stage4', 'stage3', 'layer4', 'layer3'))
            ]
            raise ValueError(
                'CAM stage pair not found; expected one of '
                f'{layer_pairs}, candidates={candidates}'
            )
        cam_layer_name, stage3_layer_name = selected_pair

        fc_layer = None
        fc_layer_name = None
        for name, module in self.teacher_model.named_modules():
            if isinstance(module, nn.Linear):
                fc_layer = module
                fc_layer_name = name
        if fc_layer is None:
            raise ValueError('CAM setup requires a Linear classifier')

        self._cam_features = None
        self._cam_stage3_features = None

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

        def stage3_hook(_module, _inputs, output):
            if output.ndim != 4:
                raise ValueError(
                    'Stage3 feature output must be BCHW, '
                    f'got shape={tuple(output.shape)}'
                )
            self._cam_stage3_features = output

        self._cam_hook_handle = modules[cam_layer_name].register_forward_hook(
            cam_hook)
        self._cam_stage3_hook_handle = modules[
            stage3_layer_name].register_forward_hook(stage3_hook)
        self._fc_weights = fc_layer.weight

        print(f"  CAM hook: classifier feature = {cam_layer_name}")
        print(f"  Diagnostic hook: Grad-CAM feature = {stage3_layer_name}")
        print(f"  CAM classifier: {fc_layer_name}")
        print(f"  FC weights shape: {self._fc_weights.shape}")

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
