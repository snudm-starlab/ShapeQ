"""Metric-only Stage3 Grad-CAM diagnostics."""

import math

import numpy as np
import torch
import torch.nn.functional as F


STAGE3_RESIDUAL_METRICS = (
    'stage3_residual_valid_ratio',
    'stage3_residual_spatial_valid_ratio',
    'stage3_main_mask_area',
    'stage3_clean_target_logit',
    'stage3_erased_target_logit',
    'stage3_clean_margin',
    'stage3_erased_margin',
    'stage3_margin_drop',
    'stage3_residual_margin_ratio',
    'stage3_residual_confidence_ratio',
    'stage3_target_retained_ratio',
    'stage3_residual_peak_shift',
    'stage3_residual_peak_outside_ratio',
    'stage3_residual_cam_outside_mass',
)
STAGE3_RESIDUAL_SAMPLE_FIELDS = (
    'valid', 'spatial_valid', 'main_mask_area', 'clean_target_logit',
    'erased_target_logit', 'clean_target_probability', 'erased_target_probability',
    'clean_margin', 'erased_margin', 'margin_drop', 'residual_margin_ratio',
    'confidence_ratio', 'target_retained', 'residual_peak_shift',
    'residual_peak_outside', 'residual_cam_outside_mass',
)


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
        """Find the eight-connected region containing each CAM maximum."""
        detached = cam.detach().to(device='cpu', dtype=torch.float32)
        batch, height, width = detached.shape
        components = torch.zeros_like(detached)
        valid = torch.zeros(batch, dtype=torch.bool)

        for sample_idx, sample in enumerate(detached):
            peak = float(sample.max())
            if not math.isfinite(peak) or peak <= 1e-8:
                continue
            valid[sample_idx] = True
            remaining = sample >= peak * threshold
            y, x = divmod(int(sample.flatten().argmax()), width)
            remaining[y, x] = False
            stack = [(y, x)]
            while stack:
                y, x = stack.pop()
                components[sample_idx, y, x] = 1
                for ny in range(max(y - 1, 0), min(y + 2, height)):
                    for nx in range(max(x - 1, 0), min(x + 2, width)):
                        if remaining[ny, nx]:
                            remaining[ny, nx] = False
                            stack.append((ny, nx))

        return (components.to(device=cam.device, dtype=cam.dtype),
                valid.to(cam.device))

    def _main_component_image_mask(self, cam, image_size):
        threshold = getattr(self.args, 'stage3_residual_cam_threshold', 0.5)
        component, valid = self._main_cam_component(cam, threshold)
        mask = F.interpolate(component.unsqueeze(1), size=image_size, mode='nearest')
        dilation = getattr(self.args, 'stage3_residual_dilation', 0)
        if dilation > 0:
            mask = F.max_pool2d(mask, kernel_size=2 * dilation + 1,
                                stride=1, padding=dilation)
        feather = getattr(self.args, 'stage3_residual_mask_feather', 7)
        if feather > 1:
            # Keep dimensions fixed by centering an odd kernel on each pixel.
            feather += int(feather % 2 == 0)
            mask = F.avg_pool2d(mask, kernel_size=feather, stride=1,
                                padding=feather // 2)
        return mask, valid

    @staticmethod
    def _masked_tensor_mean(values, valid):
        """Average only samples with a valid measurement."""
        return values[valid].float().mean().item()

    @torch.no_grad()
    def _stage3_residual_diagnostic(self, image, labels, clean_output, clean_cam,
                                    clean_gradcam):
        """Measure the target margin after filling the main CAM region."""
        mask, valid = self._main_component_image_mask(clean_cam, image.shape[-2:])
        fill = image.mean(dim=(2, 3), keepdim=True)
        erased = image * (1 - mask) + fill * mask
        with torch.enable_grad():
            erased_input = erased.detach().requires_grad_(True)
            erased_output = self.teacher_model(erased_input)
            erased_gradcam = self._stage3_gradcam_from_output(erased_output, labels)
        erased_output = erased_output.detach()
        label_indices = labels.unsqueeze(1)
        clean_target = clean_output.gather(1, label_indices).squeeze(1)
        erased_target = erased_output.gather(1, label_indices).squeeze(1)
        clean_conf = clean_output.softmax(1).gather(1, label_indices).squeeze(1)
        erased_conf = erased_output.softmax(1).gather(1, label_indices).squeeze(1)
        clean_margin = self._target_logit_margin(clean_output, labels)
        erased_margin = self._target_logit_margin(erased_output, labels)
        margin_ratio = (erased_margin.clamp_min(0) / clean_margin.clamp_min(1e-6))
        margin_ratio = margin_ratio.masked_fill(clean_margin <= 1e-6, float('nan'))
        measurements = {
            'stage3_main_mask_area': mask.mean((1, 2, 3)),
            'stage3_clean_target_logit': clean_target,
            'stage3_erased_target_logit': erased_target,
            'stage3_clean_margin': clean_margin,
            'stage3_erased_margin': erased_margin,
            'stage3_margin_drop': clean_margin - erased_margin,
            'stage3_residual_margin_ratio': margin_ratio,
            'stage3_residual_confidence_ratio': erased_conf / clean_conf.clamp_min(1e-8),
            'stage3_target_retained_ratio': (erased_output.argmax(1) == labels).float(),
        }
        metrics = {
            name: self._masked_tensor_mean(values, valid & values.isfinite())
            for name, values in measurements.items()
        }
        metrics['stage3_residual_valid_ratio'] = valid.float().mean().item()
        spatial, spatial_valid = self._stage3_residual_spatial_measurements(
            clean_gradcam, erased_gradcam, mask, valid,
        )
        metrics.update({name: self._masked_tensor_mean(values, spatial_valid)
                        for name, values in spatial.items()})
        metrics['stage3_residual_spatial_valid_ratio'] = spatial_valid.float().mean().item()
        # Keep undefined per-sample values distinct from measured zeros.
        per_sample = {
            'valid': valid.long(),
            'spatial_valid': spatial_valid.long(),
            'main_mask_area': measurements['stage3_main_mask_area'],
            'clean_target_logit': clean_target,
            'erased_target_logit': erased_target,
            'clean_target_probability': clean_conf,
            'erased_target_probability': erased_conf,
            'clean_margin': clean_margin,
            'erased_margin': erased_margin,
            'margin_drop': measurements['stage3_margin_drop'],
            'residual_margin_ratio': margin_ratio,
            'confidence_ratio': measurements['stage3_residual_confidence_ratio'],
            'target_retained': measurements['stage3_target_retained_ratio'],
            'residual_peak_shift': spatial['stage3_residual_peak_shift'],
            'residual_peak_outside': spatial['stage3_residual_peak_outside_ratio'],
            'residual_cam_outside_mass': spatial['stage3_residual_cam_outside_mass'],
        }
        for name in STAGE3_RESIDUAL_SAMPLE_FIELDS[2:]:
            sample_valid = (spatial_valid if name.startswith('residual_peak_')
                            or name == 'residual_cam_outside_mass' else valid)
            per_sample[name] = per_sample[name].masked_fill(~sample_valid, float('nan'))
        return {
            'metrics': metrics,
            'per_sample': per_sample,
            'mask': mask,
            'erased_image': erased,
            'gradcam': erased_gradcam,
            'spatial_valid': spatial_valid,
        }

    @staticmethod
    def _stage3_residual_spatial_measurements(clean, erased, mask, valid):
        height, width = erased.shape[-2:]
        mask = F.interpolate(mask, size=(height, width), mode='bilinear',
                             align_corners=False).flatten(1)
        clean_flat = clean.flatten(1)
        erased_flat = erased.flatten(1)
        clean_peak = clean_flat.argmax(1)
        erased_peak = erased_flat.argmax(1)
        clean_mass = clean_flat.sum(1)
        erased_mass = erased_flat.sum(1)
        spatial_valid = (valid & (clean_mass > 1e-8) & (erased_mass > 1e-8)
                         & clean_mass.isfinite() & erased_mass.isfinite())
        dy = ((erased_peak // width - clean_peak // width).float()
              / max(height - 1, 1))
        dx = ((erased_peak % width - clean_peak % width).float()
              / max(width - 1, 1))
        outside_peak = mask.gather(1, erased_peak.unsqueeze(1)).squeeze(1) < 0.5
        outside_mass = (erased_flat * (1 - mask)).sum(1) / erased_mass.clamp_min(1e-8)
        return ({
            'stage3_residual_peak_shift': (dx.square() + dy.square()).sqrt(),
            'stage3_residual_peak_outside_ratio': outside_peak.float(),
            'stage3_residual_cam_outside_mass': outside_mass,
        }, spatial_valid)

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
        measure_residual = getattr(self.args, 'use_stage3_residual_metrics', False)
        residual = None
        try:
            with torch.enable_grad():
                clean_image = image.detach().requires_grad_(True)
                clean_output = self.teacher_model(clean_image)
                if measure_residual:
                    clean_cam = self._get_cam_heatmap(labels).detach()
                gradcam = self._stage3_gradcam_from_output(
                    clean_output, labels)
            if measure_residual:
                residual = self._stage3_residual_diagnostic(
                    image.detach(), labels, clean_output.detach(), clean_cam,
                    gradcam,
                )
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
        self._last_stage3_residual_metrics = None if residual is None else residual['metrics']
        if residual is not None:
            columns = [residual['per_sample'][name].tolist()
                       for name in STAGE3_RESIDUAL_SAMPLE_FIELDS]
            for sample, row in enumerate(zip(labels.tolist(), *columns)):
                self._stage3_residual_records.append(
                    (stage_idx, resolution, iteration, sample, *row))
