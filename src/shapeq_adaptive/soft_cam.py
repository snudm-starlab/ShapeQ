"""Soft-CAM mask construction and temporal union state."""

import torch
import torch.nn.functional as F


class SoftCamMixin:
    def _reset_soft_cam_state(self):
        """배치 사이에서 soft-CAM union/EMA가 섞이지 않도록 초기화한다."""
        self._soft_cam_ema = None
        self._soft_cam_current_union = None
        self._last_soft_cam_area = 0.0
        self._last_edge_background_ratio = 0.0
        self._last_edge_background_loss = 0.0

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

