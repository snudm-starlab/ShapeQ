"""Class activation maps and the activation concentration objective."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CamConcentrationMixin:
    cam_warmup = 500
    cam_ramp = 1000

    def _setup_cam(self):
        modules = dict(self.teacher_model.named_modules())
        layer_name = self.profile.cam_layer
        if self.args.dataset == 'cifar100' and 'layer4' in modules:
            layer_name = 'layer4'
        classifier = [module for module in modules.values() if isinstance(module, nn.Linear)][-1]
        self._fc_weights = classifier.weight
        self._cam_features = None

        def capture(_module, _inputs, output):
            self._cam_features = output

        modules[layer_name].register_forward_hook(capture)

    def _get_cam_heatmap(self, labels):
        weights = self._fc_weights[labels, :, None, None]
        return (self._cam_features * weights).sum(dim=1).relu()

    def _cam_distribution(self, labels):
        cam = self._get_cam_heatmap(labels)
        height, width = cam.shape[-2:]
        mass = cam.flatten(1).sum(dim=1)[:, None, None]
        probability = cam / (mass + 1e-8)
        y = torch.linspace(0, 1, height, device=cam.device, dtype=cam.dtype)[None, :, None]
        x = torch.linspace(0, 1, width, device=cam.device, dtype=cam.dtype)[None, None, :]
        center = torch.stack(((x * probability).sum((1, 2)), (y * probability).sum((1, 2))), dim=1)
        return cam, probability, center, x, y, mass.flatten()

    def _select_anchors(self, image, labels, stage, iteration):
        if self._anchors is not None or (stage == 0 and iteration < self.cam_warmup):
            return
        previous_bn_state = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            with torch.no_grad():
                self.teacher_model(image)
                _, _, center, _, _, mass = self._cam_distribution(labels)
        finally:
            self.bn_matcher.enabled = previous_bn_state

        # Use the nearest interior grid point. An empty CAM starts at the center.
        grid = center.new_tensor([1 / 3, 1 / 2, 2 / 3])
        candidates = torch.cartesian_prod(grid, grid).flip((1,))
        center = torch.where(mass[:, None] > 1e-8, center, 0.5)
        distances = (center[:, None] - candidates).square().sum(dim=-1)
        self._anchors = candidates[distances.argmin(dim=1)]
        self._anchor_stage = stage

    def _activation_losses(self, labels, stage, iteration):
        cam, probability, center, x, y, _ = self._cam_distribution(labels)
        compact = self._compactness(probability, center, x, y)
        ramp = min(1.0, max(0.0, (iteration - self.cam_warmup) / self.cam_ramp))
        if self._anchors is not None:
            anchor_weight = 1.0 if stage > self._anchor_stage else ramp
            if anchor_weight > 0:
                anchored = self._compactness(probability, self._anchors, x, y)
                compact = (1 - anchor_weight) * compact + anchor_weight * anchored

        peak = cam.flatten(1).max(dim=1).values[:, None, None]
        area = torch.sigmoid((cam / (peak + 1e-8) - 0.5) / 0.1).mean(dim=(1, 2))
        area_penalty = (0.3 - area).clamp_min(0) + (area - 0.4).clamp_min(0)
        area_weight = 1.0 if stage > 0 else ramp
        return compact.mean(), area_weight * area_penalty.mean()

    @staticmethod
    def _compactness(probability, center, x, y):
        squared_distance = (x - center[:, 0, None, None]).square() + (y - center[:, 1, None, None]).square()
        return (probability * squared_distance).sum(dim=(1, 2))
