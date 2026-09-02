"""Edge concentration and contour objectives."""

import torch
import torch.nn.functional as F


class EdgeObjectiveMixin:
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
