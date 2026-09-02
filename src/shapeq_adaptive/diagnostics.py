"""Metric-only Stage3 Grad-CAM and residual-evidence diagnostics."""

import math

import numpy as np
import torch
import torch.nn.functional as F


class Stage3DiagnosticsMixin:
    def _stage3_gradcam_from_output(self, output, labels):
        """Target logit의 stage3 Grad-CAM을 gradient와 분리해 반환한다.

        stage3 channel은 classifier FC와 차원이 다르므로 표준 CAM을
        직접 계산할 수 없다. Target logit의 stage3 gradient를 channel
        weight로 사용하되, create_graph=False로 진단이 objective에
        역전파되지 않게 한다.
        """
        features = self._cam_stage3_features
        if features is None:
            raise RuntimeError('Stage3 hook did not capture features')
        target_logit = output.gather(1, labels.unsqueeze(1)).sum()
        gradients = torch.autograd.grad(
            target_logit,
            features,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        gradcam = F.relu(
            (features.detach() * channel_weights.detach()).sum(dim=1))
        peak = gradcam.flatten(1).amax(dim=1, keepdim=True)
        gradcam_norm = gradcam.flatten(1) / (peak + 1e-8)
        gradcam_norm = gradcam_norm.view_as(gradcam)
        valid = (peak > 1e-8).to(gradcam_norm.dtype).view(-1, 1, 1)
        return (gradcam_norm * valid).detach()

    @staticmethod
    def _main_cam_component(cam, threshold):
        """Return the thresholded component containing each CAM maximum.

        The stage4 CAM is only used to select an intervention region.  The
        component extraction therefore runs on a detached CPU mask and never
        participates in the generation objective.
        """
        detached = cam.detach().to(device='cpu', dtype=torch.float32)
        batch, height, width = detached.shape
        components = torch.zeros(
            batch, height, width, dtype=torch.float32)
        valid = torch.zeros(batch, dtype=torch.bool)

        for sample_idx in range(batch):
            sample = detached[sample_idx]
            peak = float(sample.max())
            if peak <= 1e-8:
                continue
            valid[sample_idx] = True
            normalized = sample / peak
            binary = normalized >= threshold
            flat_max = int(sample.flatten().argmax())
            start_y, start_x = divmod(flat_max, width)
            binary[start_y, start_x] = True

            visited = torch.zeros_like(binary, dtype=torch.bool)
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            while stack:
                y, x = stack.pop()
                components[sample_idx, y, x] = 1.0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < height and 0 <= nx < width
                                and bool(binary[ny, nx])
                                and not bool(visited[ny, nx])):
                            visited[ny, nx] = True
                            stack.append((ny, nx))

        return (
            components.to(device=cam.device, dtype=cam.dtype),
            valid.to(device=cam.device),
        )

    def _main_component_image_mask(self, cam, image_size):
        """Build a softly feathered image-space erasure mask from stage4 CAM."""
        threshold = float(getattr(
            self.args, 'stage3_residual_cam_threshold', 0.5))
        component, valid = self._main_cam_component(cam, threshold)
        mask = F.interpolate(
            component.unsqueeze(1), size=image_size,
            mode='nearest')

        dilation = int(getattr(
            self.args, 'stage3_residual_dilation', 0))
        if dilation > 0:
            kernel = 2 * dilation + 1
            mask = F.max_pool2d(
                mask, kernel_size=kernel, stride=1, padding=dilation)

        feather = int(getattr(
            self.args, 'stage3_residual_mask_feather', 7))
        if feather > 1:
            if feather % 2 == 0:
                feather += 1
            mask = F.avg_pool2d(
                mask, kernel_size=feather, stride=1,
                padding=feather // 2)
        mask = mask.clamp(0.0, 1.0)
        mask = mask * valid.to(mask.dtype).view(-1, 1, 1, 1)
        return mask.detach(), component.detach(), valid.detach()

    @staticmethod
    def _masked_tensor_mean(values, valid):
        """Mean over valid samples, returning NaN when no sample is valid."""
        if bool(valid.any()):
            return float(values[valid].float().mean().item())
        return float('nan')

    def _stage3_residual_diagnostic(self, image, labels, clean_output,
                                    clean_gradcam, clean_stage4_cam):
        """Erase the main stage4 component and measure residual evidence.

        This is a causal, metric-only intervention.  A high residual target
        margin together with a residual CAM maximum outside the erased region
        indicates another spatial region that can support the target class
        independently.  It is deliberately not used as a loss or phase gate.
        """
        erase_mask, component, valid = self._main_component_image_mask(
            clean_stage4_cam, image.shape[-2:])
        fill = image.detach().mean(dim=(2, 3), keepdim=True)
        erased_image = (
            image.detach() * (1.0 - erase_mask) + fill * erase_mask)

        with torch.enable_grad():
            erased_input = erased_image.detach().requires_grad_(True)
            erased_output = self.teacher_model(erased_input)
            erased_gradcam = self._stage3_gradcam_from_output(
                erased_output, labels)

        clean_output = clean_output.detach()
        erased_output = erased_output.detach()
        clean_target = clean_output.gather(
            1, labels.unsqueeze(1)).squeeze(1)
        erased_target = erased_output.gather(
            1, labels.unsqueeze(1)).squeeze(1)
        clean_probability = F.softmax(clean_output, dim=1).gather(
            1, labels.unsqueeze(1)).squeeze(1)
        erased_probability = F.softmax(erased_output, dim=1).gather(
            1, labels.unsqueeze(1)).squeeze(1)
        clean_margin = self._target_logit_margin(clean_output, labels)
        erased_margin = self._target_logit_margin(erased_output, labels)
        margin_drop = clean_margin - erased_margin
        margin_ratio_valid = valid & (clean_margin > 1e-6)
        residual_margin_ratio = torch.full_like(clean_margin, float('nan'))
        residual_margin_ratio[margin_ratio_valid] = (
            erased_margin[margin_ratio_valid].clamp_min(0.0)
            / clean_margin[margin_ratio_valid])
        confidence_ratio = (
            erased_probability / clean_probability.clamp_min(1e-8))
        target_retained = (erased_output.argmax(dim=1) == labels).float()

        stage3_size = erased_gradcam.shape[-2:]
        erased_region_stage3 = F.interpolate(
            erase_mask, size=stage3_size, mode='bilinear',
            align_corners=False).squeeze(1).clamp(0.0, 1.0)
        residual_mass = erased_gradcam.flatten(1).sum(dim=1)
        clean_stage3_mass = clean_gradcam.flatten(1).sum(dim=1)
        spatial_valid = (
            valid & (clean_stage3_mass > 1e-8) & (residual_mass > 1e-8))
        residual_probability = (
            erased_gradcam.flatten(1)
            / residual_mass.unsqueeze(1).clamp_min(1e-8)
        ).view_as(erased_gradcam)
        residual_outside_mass = (
            residual_probability * (1.0 - erased_region_stage3)
        ).sum(dim=(1, 2))

        batch, height, width = erased_gradcam.shape
        clean_argmax = clean_gradcam.flatten(1).argmax(dim=1)
        residual_argmax = erased_gradcam.flatten(1).argmax(dim=1)
        clean_y = torch.div(clean_argmax, width, rounding_mode='floor')
        clean_x = clean_argmax % width
        residual_y = torch.div(residual_argmax, width, rounding_mode='floor')
        residual_x = residual_argmax % width
        peak_shift = torch.sqrt(
            ((residual_y - clean_y).float() / max(height - 1, 1)).pow(2)
            + ((residual_x - clean_x).float()
               / max(width - 1, 1)).pow(2)
        )
        residual_peak_mask_value = erased_region_stage3.flatten(1).gather(
            1, residual_argmax.unsqueeze(1)).squeeze(1)
        residual_peak_outside = (residual_peak_mask_value < 0.5).float()

        valid_float = valid.float()
        metrics = {
            'valid_ratio': float(valid_float.mean().item()),
            'spatial_valid_ratio': float(spatial_valid.float().mean().item()),
            'main_mask_area': self._masked_tensor_mean(
                erase_mask.mean(dim=(1, 2, 3)), valid),
            'clean_target_logit': self._masked_tensor_mean(
                clean_target, valid),
            'erased_target_logit': self._masked_tensor_mean(
                erased_target, valid),
            'clean_margin': self._masked_tensor_mean(clean_margin, valid),
            'erased_margin': self._masked_tensor_mean(erased_margin, valid),
            'margin_drop': self._masked_tensor_mean(margin_drop, valid),
            'residual_margin_ratio': self._masked_tensor_mean(
                residual_margin_ratio, margin_ratio_valid),
            'confidence_ratio': self._masked_tensor_mean(
                confidence_ratio, valid),
            'target_retained_ratio': self._masked_tensor_mean(
                target_retained, valid),
            'residual_peak_shift': self._masked_tensor_mean(
                peak_shift, spatial_valid),
            'residual_peak_outside_ratio': self._masked_tensor_mean(
                residual_peak_outside, spatial_valid),
            'residual_cam_outside_mass': self._masked_tensor_mean(
                residual_outside_mass, spatial_valid),
        }
        per_sample = {
            'valid': valid_float.detach().cpu(),
            'spatial_valid': spatial_valid.float().detach().cpu(),
            'main_mask_area': erase_mask.mean(
                dim=(1, 2, 3)).detach().cpu(),
            'clean_target_logit': clean_target.detach().cpu(),
            'erased_target_logit': erased_target.detach().cpu(),
            'clean_target_probability': clean_probability.detach().cpu(),
            'erased_target_probability': erased_probability.detach().cpu(),
            'clean_margin': clean_margin.detach().cpu(),
            'erased_margin': erased_margin.detach().cpu(),
            'margin_drop': margin_drop.detach().cpu(),
            'residual_margin_ratio': residual_margin_ratio.detach().cpu(),
            'confidence_ratio': confidence_ratio.detach().cpu(),
            'target_retained': target_retained.detach().cpu(),
            'residual_peak_shift': peak_shift.detach().cpu(),
            'residual_peak_outside': residual_peak_outside.detach().cpu(),
            'residual_cam_outside_mass': residual_outside_mass.detach().cpu(),
        }
        return {
            'metrics': metrics,
            'per_sample': per_sample,
            'erase_mask': erase_mask,
            'component': component,
            'erased_image': erased_image.detach(),
            'gradcam': erased_gradcam,
            'peak_indices': residual_argmax.detach(),
        }

    @staticmethod
    def _spatial_peak_metrics(gradcam_norm, count_threshold, min_distance):
        """Local maxima를 NMS해 secondary class-evidence를 측정한다.

        ``peak_count``는 count_threshold 이상의 분리된 peak 수이다.
        ``second/main``은 threshold와 무관하게 두 번째 local maximum의
        상대 강도를 보존해, threshold 근처의 변화도 관찰한다.
        거리는 가로·세로를 [0,1]로 정규화한 Euclidean distance이다.
        """
        cams = gradcam_norm.detach().to(device='cpu', dtype=torch.float32)
        pooled = F.max_pool2d(
            cams.unsqueeze(1), kernel_size=3, stride=1, padding=1,
        ).squeeze(1)
        candidate_masks = (
            (cams > 1e-8) & (cams >= pooled - 1e-7))
        batch, height, width = cams.shape
        rank_maps = torch.zeros(
            batch, height, width, dtype=torch.uint8)
        peak_counts = []
        second_ratios = []
        second_distances = []

        def normalized_distance(first, second):
            _, y1, x1 = first
            _, y2, x2 = second
            dy = (y1 - y2) / max(height - 1, 1)
            dx = (x1 - x2) / max(width - 1, 1)
            return math.sqrt(dx * dx + dy * dy)

        for sample_idx in range(batch):
            mask = candidate_masks[sample_idx]
            visited = torch.zeros_like(mask, dtype=torch.bool)
            representatives = []

            # Flat local-max plateau는 하나의 peak로 취급한다.
            for y in range(height):
                for x in range(width):
                    if not bool(mask[y, x]) or bool(visited[y, x]):
                        continue
                    stack = [(y, x)]
                    visited[y, x] = True
                    component = []
                    while stack:
                        cy, cx = stack.pop()
                        component.append((cy, cx))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if (0 <= ny < height and 0 <= nx < width
                                        and bool(mask[ny, nx])
                                        and not bool(visited[ny, nx])):
                                    visited[ny, nx] = True
                                    stack.append((ny, nx))
                    ry, rx = max(
                        component,
                        key=lambda coord: float(cams[
                            sample_idx, coord[0], coord[1]]),
                    )
                    representatives.append((
                        float(cams[sample_idx, ry, rx]), ry, rx))

            representatives.sort(reverse=True)
            accepted = []
            for candidate in representatives:
                if all(normalized_distance(candidate, previous)
                       >= min_distance for previous in accepted):
                    accepted.append(candidate)

            counted = [peak for peak in accepted
                       if peak[0] >= count_threshold]
            peak_counts.append(len(counted))
            if accepted:
                _, main_y, main_x = accepted[0]
                rank_maps[sample_idx, main_y, main_x] = 1
            for _, secondary_y, secondary_x in counted[1:]:
                rank_maps[sample_idx, secondary_y, secondary_x] = 2

            if len(accepted) >= 2:
                second_ratios.append(
                    accepted[1][0] / max(accepted[0][0], 1e-8))
                second_distances.append(normalized_distance(
                    accepted[0], accepted[1]))
            else:
                second_ratios.append(0.0)

        counts = np.asarray(peak_counts, dtype=np.float64)
        return ({
            'peak_count': float(counts.mean()),
            'second_peak_ratio': float(np.mean(second_ratios)),
            # Secondary local maximum이 있는 sample에서만 평균한다.
            'secondary_distance': (
                float(np.mean(second_distances))
                if second_distances else 0.0),
            'multi_peak_ratio': float((counts > 1).mean()),
        }, rank_maps.to(device=gradcam_norm.device))

    def _clean_stage3_peak_diagnostic(self, image, labels):
        """Jitter 없는 생성 이미지에서 metric-only Grad-CAM을 계산한다."""
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        residual = None
        try:
            with torch.enable_grad():
                clean_image = image.detach().requires_grad_(True)
                clean_output = self.teacher_model(clean_image)
                clean_stage4_cam = self._get_cam_heatmap(labels).detach()
                gradcam = self._stage3_gradcam_from_output(
                    clean_output, labels)
            if getattr(self.args, 'use_stage3_residual_metrics', False):
                residual = self._stage3_residual_diagnostic(
                    image, labels, clean_output.detach(), gradcam,
                    clean_stage4_cam)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        metrics, rank_map = self._spatial_peak_metrics(
            gradcam,
            count_threshold=float(getattr(
                self.args, 'stage3_peak_threshold', 0.5)),
            min_distance=float(getattr(
                self.args, 'stage3_peak_min_distance', 0.25)),
        )
        return gradcam, metrics, rank_map, residual

    def _record_clean_stage3_peak_diagnostic(
            self, image, labels, stage_idx, resolution, iteration):
        gradcam, metrics, _, residual = self._clean_stage3_peak_diagnostic(
            image, labels)
        self._last_stage3_peak_measured = 1
        self._last_stage3_peak_count = metrics['peak_count']
        self._last_stage3_second_peak_ratio = metrics['second_peak_ratio']
        self._last_stage3_secondary_distance = metrics[
            'secondary_distance']
        self._last_stage3_multi_peak_ratio = metrics['multi_peak_ratio']
        self._last_stage3_gradcam_height = int(gradcam.shape[-2])
        self._last_stage3_gradcam_width = int(gradcam.shape[-1])
        if residual is None:
            return

        residual_metrics = residual['metrics']
        self._last_stage3_residual_measured = 1
        self._last_stage3_residual_valid_ratio = residual_metrics[
            'valid_ratio']
        self._last_stage3_residual_spatial_valid_ratio = residual_metrics[
            'spatial_valid_ratio']
        self._last_stage3_main_mask_area = residual_metrics['main_mask_area']
        self._last_stage3_clean_target_logit = residual_metrics[
            'clean_target_logit']
        self._last_stage3_erased_target_logit = residual_metrics[
            'erased_target_logit']
        self._last_stage3_clean_margin = residual_metrics['clean_margin']
        self._last_stage3_erased_margin = residual_metrics['erased_margin']
        self._last_stage3_margin_drop = residual_metrics['margin_drop']
        self._last_stage3_residual_margin_ratio = residual_metrics[
            'residual_margin_ratio']
        self._last_stage3_residual_confidence_ratio = residual_metrics[
            'confidence_ratio']
        self._last_stage3_target_retained_ratio = residual_metrics[
            'target_retained_ratio']
        self._last_stage3_residual_peak_shift = residual_metrics[
            'residual_peak_shift']
        self._last_stage3_residual_peak_outside_ratio = residual_metrics[
            'residual_peak_outside_ratio']
        self._last_stage3_residual_cam_outside_mass = residual_metrics[
            'residual_cam_outside_mass']

        per_sample = residual['per_sample']
        records = getattr(self, '_stage3_residual_records', None)
        if records is None:
            self._stage3_residual_records = []
            records = self._stage3_residual_records
        for sample_idx in range(labels.shape[0]):
            record = {
                'stage': int(stage_idx),
                'resolution': int(resolution),
                'iteration': int(iteration),
                'sample': int(sample_idx),
                'label': int(labels[sample_idx].detach().cpu().item()),
            }
            for name, values in per_sample.items():
                record[name] = float(values[sample_idx].item())
            records.append(record)
