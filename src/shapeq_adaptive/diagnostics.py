"""Metric-only Stage3 Grad-CAM diagnostics."""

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
        try:
            with torch.enable_grad():
                clean_image = image.detach().requires_grad_(True)
                clean_output = self.teacher_model(clean_image)
                gradcam = self._stage3_gradcam_from_output(
                    clean_output, labels)
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        metrics, rank_map = self._spatial_peak_metrics(
            gradcam,
            count_threshold=float(getattr(
                self.args, 'stage3_peak_threshold', 0.5)),
            min_distance=float(getattr(
                self.args, 'stage3_peak_min_distance', 0.25)),
        )
        return gradcam, metrics, rank_map

    def _record_clean_stage3_peak_diagnostic(
            self, image, labels, stage_idx, resolution, iteration):
        gradcam, metrics, _ = self._clean_stage3_peak_diagnostic(
            image, labels)
        self._last_stage3_peak_measured = 1
        self._last_stage3_peak_count = metrics['peak_count']
        self._last_stage3_second_peak_ratio = metrics['second_peak_ratio']
        self._last_stage3_secondary_distance = metrics[
            'secondary_distance']
        self._last_stage3_multi_peak_ratio = metrics['multi_peak_ratio']
        self._last_stage3_gradcam_height = int(gradcam.shape[-2])
        self._last_stage3_gradcam_width = int(gradcam.shape[-1])
