"""Shape-specific perturbation views used by adaptive generation."""

import math

import torch
import torch.nn.functional as F


class ShapeViewMixin:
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

