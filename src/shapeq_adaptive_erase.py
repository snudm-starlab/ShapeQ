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
        self._last_erase_margin = 0.0
        self._last_erase_satisfied_ratio = 0.0
        self._blob_background_gen = None
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_blob_foreground_state()

    def _reset_cam_anchor_state(self):
        """배치마다 nearest-anchor 선택 상태를 초기화한다."""
        self._cam_anchor_targets = None
        self._cam_anchor_indices = None
        self._cam_anchor_source_centroids = None
        self._cam_anchor_selection_stage = None
        self._last_cam_anchor_weight = 0.0
        self._last_cam_anchor_distance = 0.0
        self._last_cam_anchor_distance_max = 0.0

    def optimize(self, batch_idx=0):
        # 같은 generator 인스턴스로 여러 batch를 생성하므로 이전 batch의
        # anchor가 다음 batch에 재사용되지 않도록 명시적으로 초기화한다.
        self._reset_cam_anchor_state()
        self._reset_soft_cam_state()
        self._reset_blob_foreground_state()
        return super().optimize(batch_idx=batch_idx)

    def _set_seed(self, seed):
        """Blob background RNG를 main jitter/erase RNG와 분리한다."""
        super()._set_seed(seed)
        self._blob_background_gen = torch.Generator(device=self.device)
        self._blob_background_gen.manual_seed(seed + 50021)
        if getattr(self.args, 'blob_background_mode', 'dynamic') == 'fixed':
            template = torch.empty(
                self.args.batch_size, 3,
                self.args.img_size, self.args.img_size,
                device=self.device)
            self._fixed_blob_background = self._sample_blob_background(
                template)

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

    def _reset_blob_foreground_state(self):
        """배치마다 Stage-0 CAM에서 다시 foreground 후보를 고정한다."""
        self._foreground_blob_mask = None
        self._foreground_blob_lock_stage = None
        self._fixed_blob_background = None
        self._last_blob_class_view = None
        self._last_blob_area = 0.0
        self._last_blob_grad_inside = 0.0
        self._last_blob_grad_outside = 0.0
        self._last_blob_grad_ratio = 0.0

    def _blob_foreground_active(self):
        return (bool(getattr(self.args, 'use_blob_foreground', False))
                and self._foreground_blob_mask is not None)

    def _connected_blob_component(self, cam_normalized):
        """Anchor에 가까운 CAM 활성점과 연결된 component 하나만 반환한다.

        CAM은 7x7 정도로 작고 mask는 detach해서 사용하므로, 반복적인 3x3
        dilation으로 connected component를 구해도 최적화 graph/비용에 거의
        영향을 주지 않는다.
        """
        batch, height, width = cam_normalized.shape
        threshold = float(getattr(self.args, 'blob_threshold', 0.35))
        support = cam_normalized >= threshold
        has_support = support.flatten(1).any(dim=1)
        peak_index = cam_normalized.flatten(1).argmax(dim=1)

        if (self._cam_anchor_targets is not None
                and self._cam_anchor_targets.shape[0] == batch):
            coords_y = torch.linspace(
                0, 1, height, device=cam_normalized.device,
                dtype=cam_normalized.dtype).view(1, height, 1)
            coords_x = torch.linspace(
                0, 1, width, device=cam_normalized.device,
                dtype=cam_normalized.dtype).view(1, 1, width)
            anchor_x = self._cam_anchor_targets[:, 0].view(-1, 1, 1)
            anchor_y = self._cam_anchor_targets[:, 1].view(-1, 1, 1)
            distance = (coords_x - anchor_x).pow(2) + (coords_y - anchor_y).pow(2)
            distance = distance.masked_fill(~support, float('inf'))
            anchor_seed = distance.flatten(1).argmin(dim=1)
            fallback_distance = (
                (coords_x - anchor_x).pow(2)
                + (coords_y - anchor_y).pow(2))
            fallback_seed = fallback_distance.flatten(1).argmin(dim=1)
            seed_index = torch.where(
                has_support, anchor_seed, fallback_seed)
        else:
            center_index = torch.full_like(
                peak_index, (height // 2) * width + width // 2)
            seed_index = torch.where(has_support, peak_index, center_index)

        component = torch.zeros_like(support)
        component.flatten(1).scatter_(1, seed_index.unsqueeze(1), True)
        component = torch.where(
            has_support.view(batch, 1, 1), component & support, component)
        for _ in range(height * width):
            expanded = F.max_pool2d(
                component.float().unsqueeze(1),
                kernel_size=3, stride=1, padding=1,
            ).squeeze(1).bool()
            next_component = torch.where(
                has_support.view(batch, 1, 1),
                expanded & support, component)
            if torch.equal(next_component, component):
                break
            component = next_component
        return component

    def _cam_to_fixed_blob_mask(self, cam, image_size):
        """CAM 한 component를 image 좌표의 고정 soft mask로 변환한다."""
        batch = cam.shape[0]
        flat = cam.detach().clamp_min(0).flatten(1)
        peak = flat.max(dim=1, keepdim=True).values
        cam_normalized = (flat / (peak + 1e-8)).view_as(cam)
        component = self._connected_blob_component(cam_normalized)

        temperature = float(getattr(self.args, 'blob_temperature', 0.10))
        threshold = float(getattr(self.args, 'blob_threshold', 0.35))
        soft = torch.sigmoid(
            (cam_normalized - threshold) / temperature)
        soft = soft * component.to(soft.dtype)
        # CAM이 전부 0인 드문 샘플은 anchor/중앙의 한 cell을 fallback
        # candidate로 사용한다. mask 전체가 0이 되어 class view가 사라지는
        # 실패보다 보수적인 fallback이다.
        invalid = (peak.squeeze(1) <= 1e-8).view(batch, 1, 1)
        soft = torch.where(invalid, component.to(soft.dtype), soft)
        soft = F.interpolate(
            soft.unsqueeze(1), size=image_size,
            mode='bilinear', align_corners=False)

        dilation = int(getattr(self.args, 'blob_dilation', 15))
        if dilation > 1:
            if dilation % 2 == 0:
                dilation += 1
            soft = F.max_pool2d(
                soft, kernel_size=dilation, stride=1,
                padding=dilation // 2)
        return soft.clamp(0.0, 1.0).detach()

    def _sample_blob_background(self, images):
        """Class-independent 저주파 배경 tensor를 한 번 샘플링한다."""
        batch, channels, height, width = images.shape
        grid = int(getattr(self.args, 'blob_background_grid', 7))
        amplitude = float(getattr(
            self.args, 'blob_background_amplitude', 0.10))
        noise = torch.rand(
            batch, channels, grid, grid,
            device=images.device, dtype=images.dtype,
            generator=self._blob_background_gen,
        ).mul_(2.0).sub_(1.0)
        noise = noise - noise.mean(dim=(2, 3), keepdim=True)
        noise = F.interpolate(
            noise, size=(height, width),
            mode='bilinear', align_corners=False)
        if self.args.no_input_normalize:
            background = amplitude * float(self.args.tanh_scale) * noise
        else:
            # normalized value 0은 dataset mean 색상이다. amplitude는 [0,1]
            # pixel 공간 기준이며, std로 나눠 teacher input scale로 변환한다.
            background = amplitude * noise / self.norm_std.to(
                device=images.device, dtype=images.dtype)
        return background.detach()

    def _make_blob_background(self, images, sample_indices=None):
        """fixed면 배치당 한 번 생성한 배경, dynamic이면 새 배경을 반환."""
        mode = getattr(self.args, 'blob_background_mode', 'dynamic')
        if mode == 'dynamic':
            return self._sample_blob_background(images)

        if self._fixed_blob_background is None:
            if sample_indices is None:
                template = images
            else:
                template = images.new_empty(
                    self.args.batch_size, images.shape[1],
                    images.shape[2], images.shape[3])
            self._fixed_blob_background = self._sample_blob_background(
                template)

        background = self._fixed_blob_background.to(
            device=images.device, dtype=images.dtype)
        if sample_indices is not None:
            background = background.index_select(0, sample_indices)
        elif background.shape[0] != images.shape[0]:
            raise ValueError(
                'fixed blob background requires full batch or sample_indices')
        return background

    def _make_blob_foreground_view(
            self, images, record=False, sample_indices=None):
        """Blob 내부만 원본을 보이고 외부는 선택한 중립 배경으로 교체."""
        if not self._blob_foreground_active():
            return images
        mask = self._foreground_blob_mask.to(
            device=images.device, dtype=images.dtype)
        if sample_indices is not None:
            mask = mask.index_select(0, sample_indices)
        if mask.shape[-2:] != images.shape[-2:]:
            mask = F.interpolate(
                mask, size=images.shape[-2:],
                mode='bilinear', align_corners=False)
        background = self._make_blob_background(
            images, sample_indices=sample_indices)
        foreground_view = mask * images + (1.0 - mask) * background
        if record:
            self._last_blob_class_view = foreground_view.detach()
        return foreground_view

    def _final_image_for_save(self, latent):
        """QAT에 들어갈 최종 PNG도 optimization의 class view와 일치시킨다."""
        image = self._latent_to_image(latent)
        if self._blob_foreground_active():
            return self._make_blob_foreground_view(image, record=True)
        return image

    @staticmethod
    def _target_logit_margin(logits, labels):
        """Target logit - strongest non-target logit, per sample."""
        target = logits.gather(1, labels.view(-1, 1)).squeeze(1)
        target_mask = F.one_hot(
            labels, num_classes=logits.shape[1]).to(dtype=torch.bool)
        strongest_other = logits.masked_fill(
            target_mask, float('-inf')).max(dim=1).values
        return target - strongest_other

    def _blob_bn_refine_view(self, foreground, mask, background_lowres):
        """Compose the frozen foreground with a trainable low-res background."""
        background = F.interpolate(
            background_lowres,
            size=foreground.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
        return mask * foreground + (1.0 - mask) * background, background

    def _clamp_blob_bn_background_(self, background_lowres):
        """Keep the learned neutral background inside a pixel-space amplitude."""
        max_amplitude = float(getattr(
            self.args, 'blob_bn_refine_max_amplitude', 0.25))
        with torch.no_grad():
            if self.args.no_input_normalize:
                limit = max_amplitude * float(self.args.tanh_scale)
                background_lowres.clamp_(-limit, limit)
            else:
                limit = max_amplitude / self.norm_std.to(
                    device=background_lowres.device,
                    dtype=background_lowres.dtype)
                limit = limit.view(1, -1, 1, 1)
                background_lowres.copy_(torch.maximum(
                    torch.minimum(background_lowres, limit), -limit))

    def _save_blob_bn_refine_grid(
            self, view, background, batch_idx, filename_prefix):
        out_dir = os.path.join(self.args.output_dir, 'bn_refinement')
        os.makedirs(out_dir, exist_ok=True)
        save_image(
            self._normalize_for_save(view.detach()),
            os.path.join(
                out_dir,
                f'{filename_prefix}_grid_batch{batch_idx:04d}.png'),
            nrow=8,
            padding=2,
        )
        save_image(
            self._normalize_for_save(background.detach()),
            os.path.join(
                out_dir,
                f'{filename_prefix}_background_batch{batch_idx:04d}.png'),
            nrow=8,
            padding=2,
        )

    def _refine_blob_background_bn(self, latent, labels, batch_idx):
        """Optimize only the fixed low-frequency background for BN matching.

        The final foreground image and locked blob mask are detached.  A class
        margin hinge is inactive while the synthesized class remains safe and
        only prevents BN refinement from changing the teacher decision.
        """
        args = self.args
        num_iters = int(getattr(args, 'blob_bn_refine_iters', 0))
        if num_iters <= 0:
            return
        if not self._blob_foreground_active():
            raise RuntimeError(
                'blob BN refinement requires an active locked foreground blob')
        if getattr(args, 'blob_background_mode', 'dynamic') != 'fixed':
            raise RuntimeError(
                'blob BN refinement requires --blob_background_mode fixed')

        foreground = self._latent_to_image(latent).detach()
        mask = self._foreground_blob_mask.to(
            device=foreground.device, dtype=foreground.dtype)
        if mask.shape[-2:] != foreground.shape[-2:]:
            mask = F.interpolate(
                mask, size=foreground.shape[-2:],
                mode='bilinear', align_corners=False)
        mask = mask.detach()

        fixed_background = self._make_blob_background(foreground).detach()
        grid = int(args.blob_background_grid)
        initial_lowres = F.interpolate(
            fixed_background,
            size=(grid, grid),
            mode='area',
        ).detach()
        background_lowres = nn.Parameter(initial_lowres.clone())
        optimizer = torch.optim.Adam(
            [background_lowres], lr=float(args.blob_bn_refine_lr))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_iters,
            eta_min=float(args.blob_bn_refine_lr) * 0.01,
        )

        # "before" is the exact fixed background used by the completed main
        # stages.  The trainable 7x7 tensor is only an initialization for the
        # refinement and its down/up-sampling approximation is not used as the
        # baseline metric.
        with torch.no_grad():
            before_background = fixed_background
            before_view = (
                mask * foreground + (1.0 - mask) * before_background)
            self.bn_matcher.clear()
            before_logits = self.teacher_model(before_view)
            before_bn = self.bn_matcher.compute_loss().squeeze().item()
            before_margins = self._target_logit_margin(
                before_logits, labels)
            before_accuracy = (
                before_logits.argmax(dim=1) == labels).float().mean().item()
            self._cam_features = None
            self.bn_matcher.clear()
            self._save_blob_bn_refine_grid(
                before_view, before_background, batch_idx, 'before')

        history = []
        target_streak = 0
        completed_iters = 0
        log_interval = int(args.blob_bn_refine_log_interval)
        print(f"\n{'=' * 70}")
        print('  Blob background BN refinement')
        print(f'  iterations={num_iters} lr={args.blob_bn_refine_lr} '
              f'target={args.blob_bn_refine_target}')
        print(f'  background={grid}x{grid}, foreground/mask=frozen, '
              f'class_margin_floor={args.blob_bn_refine_class_margin}')
        print(f"{'=' * 70}\n")

        for iteration in range(num_iters):
            optimizer.zero_grad()
            self.bn_matcher.clear()
            view, background = self._blob_bn_refine_view(
                foreground, mask, background_lowres)
            logits = self.teacher_model(view)
            bn_loss = self.bn_matcher.compute_loss().squeeze()
            margins = self._target_logit_margin(logits, labels)
            class_guard = F.relu(
                float(args.blob_bn_refine_class_margin) - margins).mean()

            diff_h = (background_lowres[:, :, 1:, :]
                      - background_lowres[:, :, :-1, :]).abs().mean()
            diff_w = (background_lowres[:, :, :, 1:]
                      - background_lowres[:, :, :, :-1]).abs().mean()
            background_tv = diff_h + diff_w
            background_delta = (
                background_lowres - initial_lowres).pow(2).mean()
            total = (
                bn_loss
                + float(args.blob_bn_refine_tv) * background_tv
                + float(args.blob_bn_refine_l2) * background_delta
                + float(args.blob_bn_refine_class_weight) * class_guard
            )
            total.backward()
            grad_norm = background_lowres.grad.detach().norm().item()
            optimizer.step()
            self._clamp_blob_bn_background_(background_lowres)
            scheduler.step()
            self._cam_features = None

            with torch.no_grad():
                accuracy = (logits.argmax(dim=1) == labels).float().mean()
                margin_mean = margins.mean()
                margin_min = margins.min()
                pixel_amplitude = (
                    background * self.norm_std.to(
                        device=background.device,
                        dtype=background.dtype)
                    if not args.no_input_normalize else background
                ).abs().max()

            metric = {
                'iteration': iteration,
                'total': total.detach().item(),
                'bn': bn_loss.detach().item(),
                'background_tv': background_tv.detach().item(),
                'background_delta': background_delta.detach().item(),
                'class_guard': class_guard.detach().item(),
                'margin_mean': margin_mean.item(),
                'margin_min': margin_min.item(),
                'accuracy': accuracy.item(),
                'pixel_amplitude': pixel_amplitude.item(),
                'grad': grad_norm,
            }
            history.append(metric)
            completed_iters = iteration + 1

            target_safe = (
                metric['bn'] <= float(args.blob_bn_refine_target)
                and metric['margin_min']
                >= float(args.blob_bn_refine_class_margin)
                and metric['accuracy'] == 1.0
            )
            target_streak = target_streak + 1 if target_safe else 0

            if (iteration % log_interval == 0
                    or iteration == num_iters - 1):
                print(
                    f"[BN Refine {iteration:05d}] Total: {metric['total']:.4f} "
                    f"| BN: {metric['bn']:.4f} "
                    f"| TV: {metric['background_tv']:.4f} "
                    f"| Delta: {metric['background_delta']:.4f} "
                    f"| Guard: {metric['class_guard']:.4f} "
                    f"| Margin(mean/min): {metric['margin_mean']:.3f}/"
                    f"{metric['margin_min']:.3f} "
                    f"| Acc: {100.0 * metric['accuracy']:.1f}% "
                    f"| BgAmp: {metric['pixel_amplitude']:.3f} "
                    f"| Grad: {metric['grad']:.6f}"
                )

            if target_streak >= int(args.blob_bn_refine_target_patience):
                print(
                    f"  [BN Refine Stop] BN <= {args.blob_bn_refine_target} "
                    f"and class margin safe for {target_streak} iterations")
                break

        with torch.no_grad():
            after_view, after_background = self._blob_bn_refine_view(
                foreground, mask, background_lowres)
            self._fixed_blob_background = after_background.detach()
            self._save_blob_bn_refine_grid(
                after_view, after_background, batch_idx, 'after')

            self.bn_matcher.clear()
            final_logits = self.teacher_model(after_view)
            final_bn = self.bn_matcher.compute_loss().squeeze().item()
            final_margins = self._target_logit_margin(
                final_logits, labels)
            final_accuracy = (
                final_logits.argmax(dim=1) == labels).float().mean().item()
            self._cam_features = None
            self.bn_matcher.clear()

        out_dir = os.path.join(args.output_dir, 'bn_refinement')
        history_path = os.path.join(
            out_dir, f'bn_refinement_batch{batch_idx:04d}.txt')
        with open(history_path, 'w') as f:
            f.write(
                'iteration\ttotal\tbn\tbackground_tv\tbackground_delta\t'
                'class_guard\tmargin_mean\tmargin_min\taccuracy\t'
                'pixel_amplitude\tgrad\n')
            for metric in history:
                f.write(
                    f"{metric['iteration']}\t{metric['total']:.6f}\t"
                    f"{metric['bn']:.6f}\t"
                    f"{metric['background_tv']:.6f}\t"
                    f"{metric['background_delta']:.6f}\t"
                    f"{metric['class_guard']:.6f}\t"
                    f"{metric['margin_mean']:.6f}\t"
                    f"{metric['margin_min']:.6f}\t"
                    f"{metric['accuracy']:.6f}\t"
                    f"{metric['pixel_amplitude']:.6f}\t"
                    f"{metric['grad']:.6f}\n")
        summary_path = os.path.join(
            out_dir, f'bn_refinement_summary_batch{batch_idx:04d}.txt')
        with open(summary_path, 'w') as f:
            f.write(f"before_bn\t{before_bn:.6f}\n")
            f.write(f"after_bn\t{final_bn:.6f}\n")
            f.write(f"before_accuracy\t{before_accuracy:.6f}\n")
            f.write(f"after_accuracy\t{final_accuracy:.6f}\n")
            f.write(
                f"before_margin_min\t{before_margins.min().item():.6f}\n")
            f.write(
                f"after_margin_min\t{final_margins.min().item():.6f}\n")
            f.write(f"completed_iters\t{completed_iters}\n")
        print(f'  -> BN refinement {completed_iters} iter, history: {history_path}')
        print(
            f"  -> BN before/after: {before_bn:.4f}/{final_bn:.4f}, "
            f"Acc before/after: {100.0 * before_accuracy:.1f}%/"
            f"{100.0 * final_accuracy:.1f}%")

    def _on_optimization_end(self, latent, labels, batch_idx):
        self._refine_blob_background_bn(latent, labels, batch_idx)

    def _lock_foreground_blob(self, latent, labels, stage_idx, resolution):
        """현재 clean CAM에서 foreground가 될 후보 영역을 한 번만 고정한다."""
        if (not getattr(self.args, 'use_blob_foreground', False)
                or self._foreground_blob_mask is not None):
            return
        image = self._latent_to_image(latent).detach()
        previous_bn_enabled = self.bn_matcher.enabled
        self.bn_matcher.enabled = False
        try:
            with torch.no_grad():
                _ = self.teacher_model(image)
                cam = self._get_cam_heatmap(labels)
                mask = self._cam_to_fixed_blob_mask(
                    cam, image.shape[-2:])
        finally:
            self.bn_matcher.enabled = previous_bn_enabled

        self._foreground_blob_mask = mask
        self._foreground_blob_lock_stage = stage_idx
        self._last_blob_area = mask.mean().item()
        with torch.no_grad():
            locked_view = self._make_blob_foreground_view(image, record=True)

        cam_dir = os.path.join(
            self.args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}', 'cam')
        os.makedirs(cam_dir, exist_ok=True)
        mask_vis = mask.detach().cpu().expand(-1, 3, -1, -1)
        save_image(
            mask_vis,
            os.path.join(cam_dir, 'blob_mask_locked.png'),
            nrow=8, padding=2)
        save_image(
            self._normalize_for_save(locked_view),
            os.path.join(cam_dir, 'blob_view_locked.png'),
            nrow=8, padding=2)
        print(
            f"  [Blob Foreground] stage {stage_idx} 종료 CAM component 고정: "
            f"soft_area={self._last_blob_area:.3f}, "
            f"background={getattr(self.args, 'blob_background_mode', 'dynamic')}, "
            f"outside_grad_scale={float(getattr(self.args, 'blob_outside_grad_scale', 0.1)):.3f}")

    def _on_stage_end(self, latent, labels, stage_idx, resolution):
        lock_stage = int(getattr(self.args, 'blob_lock_stage', 0))
        if stage_idx == lock_stage:
            self._lock_foreground_blob(
                latent, labels, stage_idx=stage_idx, resolution=resolution)

    def _gate_blob_latent_gradient(self, latent):
        """모든 loss의 spatial gradient를 blob 내부 1, 외부 scale로 제한한다."""
        self._last_blob_grad_inside = 0.0
        self._last_blob_grad_outside = 0.0
        self._last_blob_grad_ratio = 0.0
        if latent.grad is None or not self._blob_foreground_active():
            return

        mask = F.interpolate(
            self._foreground_blob_mask.to(
                device=latent.device, dtype=latent.dtype),
            size=latent.shape[-2:], mode='bilinear', align_corners=False)
        outside_scale = float(getattr(
            self.args, 'blob_outside_grad_scale', 0.10))
        gate = mask + outside_scale * (1.0 - mask)
        latent.grad.mul_(gate)

        with torch.no_grad():
            grad_abs = latent.grad.abs().mean(dim=1, keepdim=True)
            inside = (grad_abs * mask).sum() / (mask.sum() + 1e-8)
            outside_weight = 1.0 - mask
            outside = ((grad_abs * outside_weight).sum()
                       / (outside_weight.sum() + 1e-8))
            self._last_blob_grad_inside = inside.item()
            self._last_blob_grad_outside = outside.item()
            self._last_blob_grad_ratio = (
                inside / (outside + 1e-12)).item()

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
            suppressed_name = (
                'shape_suppressed' if self.args.shape_loss_mode
                == 'controlled_local_shape' else 'shape_shuffle')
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
        if self._foreground_blob_mask is not None:
            blob_mask_vis = self._foreground_blob_mask.detach().cpu().expand(
                -1, 3, -1, -1).clamp(0, 1)
            save_image(
                blob_mask_vis,
                os.path.join(
                    cam_dir, f'blob_mask_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
        if self._last_blob_class_view is not None:
            blob_view = self._last_blob_class_view
            save_image(
                self._normalize_for_save(blob_view),
                os.path.join(
                    cam_dir, f'blob_view_iter{iteration:05d}.png'),
                nrow=8,
                padding=2,
            )
            blob_overlay, _, _ = self._compute_cam_overlay(
                blob_view, labels,
                getattr(self.args, 'cam_vis_alpha', 0.5))
            save_image(
                blob_overlay,
                os.path.join(
                    cam_dir, f'blob_camoverlay_iter{iteration:05d}.png'),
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

        area_min = float(getattr(self.args, 'cam_area_min', 0.3))
        area_max = float(getattr(self.args, 'cam_area_max', 0.4))
        area_loss = (torch.clamp(area_min - area_ratio, min=0)
                     + torch.clamp(area_ratio - area_max, min=0))

        min_stage = int(getattr(self.args, 'cam_area_min_stage', 0))
        warmup_iters = int(getattr(self.args, 'cam_area_warmup_iters', 0))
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
        blob_mode = self._blob_foreground_active()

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
            if blob_mode:
                # Class/erase 경로는 고정 blob 밖의 latent를 보지 않는다.
                image2_all = self._make_blob_foreground_view(image2_all)
            image2 = image2_all.index_select(0, active_idx)
            labels_active = labels.index_select(0, active_idx)
            H, W = image2.shape[-2:]
            if blob_mode:
                blob_roi = self._foreground_blob_mask.to(
                    device=image2.device, dtype=image2.dtype)
                if blob_roi.shape[-2:] != (H, W):
                    blob_roi = F.interpolate(
                        blob_roi, size=(H, W),
                        mode='bilinear', align_corners=False)
                active_blob_roi = blob_roi.index_select(0, active_idx)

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
                if blob_mode:
                    fill = self._make_blob_background(
                        image2, sample_indices=active_idx)
                else:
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
                if blob_mode:
                    # 각 round의 ratio는 전체 이미지가 아니라 고정 blob 면적을
                    # 기준으로 한다. CAM이 blob 밖으로 새어도 erase 후보가 될 수 없다.
                    roi_threshold = float(getattr(
                        args, 'blob_erase_min_mask', 0.50))
                    roi = active_blob_roi.squeeze(1) >= roi_threshold
                    available = roi & (
                        active_erased_mask.squeeze(1) <= 0.5)
                    new_erase = torch.zeros_like(cam_up, dtype=torch.bool)
                    finite = torch.zeros(
                        cam_up.shape[0], dtype=torch.bool,
                        device=cam_up.device)
                    for sample_idx in range(cam_up.shape[0]):
                        available_index = available[sample_idx].flatten().nonzero(
                            as_tuple=True)[0]
                        if available_index.numel() == 0:
                            continue
                        roi_cells = int(roi[sample_idx].sum().item())
                        k_cells = min(
                            max(int(roi_cells * ratio), 1),
                            int(available_index.numel()))
                        scores = cam_up[sample_idx].flatten().index_select(
                            0, available_index)
                        selected_local = torch.topk(
                            scores, k=k_cells, largest=True).indices
                        selected = available_index.index_select(
                            0, selected_local)
                        new_erase[sample_idx].flatten()[selected] = True
                        finite[sample_idx] = True
                else:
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
                    if blob_mode:
                        active_blob_roi = active_blob_roi[finite]
                        new_erase = new_erase[finite]
                    else:
                        thr = thr[finite]
                    if active_idx.numel() == 0:
                        break

                if blob_mode:
                    new_erase = new_erase.float().unsqueeze(1)
                else:
                    new_erase = (
                        cam_up >= thr.view(-1, 1, 1)).float().unsqueeze(1)
                updated_mask = torch.clamp(active_erased_mask + new_erase, 0, 1)
                erased_mask[active_idx] = updated_mask

            # ---- erased 이미지 (grad 는 안 지운 픽셀로만) → bounded loss ----
            if blob_mode:
                fill = self._make_blob_background(
                    image2, sample_indices=active_idx)
            else:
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
        optimizer.zero_grad()
        self.bn_matcher.clear()

        image = self._latent_to_image(latent)
        self._select_nearest_cam_anchors(
            image, labels, stage_idx=stage_idx, iteration=iteration)

        # Stage-0 checkpoint에서 바로 Stage 1을 재개한 경우에도 첫 update 전에
        # 현재 latent의 CAM으로 mask를 고정한다. 일반 실행에서는 stage-end hook이
        # 이미 mask를 만들었으므로 이 경로는 실행되지 않는다.
        lock_stage = int(getattr(args, 'blob_lock_stage', 0))
        if (getattr(args, 'use_blob_foreground', False)
                and self._foreground_blob_mask is None
                and stage_idx > lock_stage):
            self._lock_foreground_blob(
                latent, labels, stage_idx=stage_idx, resolution=resolution)

        blob_active = self._blob_foreground_active()
        if blob_active:
            class_view = self._make_blob_foreground_view(image, record=True)
            aug_class_view = self._random_jitter(
                class_view, padding=args.jitter_padding)

            # 실제 저장/QAT에 쓰일 full class view에서 BN 통계를 계산한다.
            # 저주파 background는 detach되어 있으므로 BN/CE/CAM이 바꾸는
            # 학습 가능한 영역은 고정 blob뿐이다.
            output = self.teacher_model(aug_class_view)
            bn_loss = self.bn_matcher.compute_loss()
        else:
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
            cam_area_loss = self.compute_cam_area_band_loss(
                labels, stage_idx=stage_idx, iteration=iteration)

        cam_compact_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam_compact > 0:
            if getattr(args, 'use_cam_anchor_grid', False):
                cam_compact_loss = self.compute_cam_grid_anchor_compact_loss(
                    labels, stage_idx=stage_idx, iteration=iteration)
            else:
                cam_compact_loss = self.compute_cam_compact_loss(labels)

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
            if blob_active:
                image_shuffle = self._make_blob_foreground_view(image_shuffle)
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

        # Stage 1 이후에는 모든 gradient를 고정 blob에 집중시킨다.
        # BN/class/erase는 이미 view 구성에서 바깥 gradient가 0이고, 이 gate는
        # TV/L2 등 latent 직접 loss가 raw 배경을 다시 크게 바꾸는 것을 막는다.
        self._gate_blob_latent_gradient(latent)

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
                shape_str += " | "
            blob_str = ""
            if getattr(args, 'use_blob_foreground', False):
                blob_str = (
                    f"Blob(active={int(blob_active)},"
                    f"area={self._last_blob_area:.3f},"
                    f"bg={getattr(args, 'blob_background_mode', 'dynamic')},"
                    f"grad_in={self._last_blob_grad_inside:.2e},"
                    f"grad_out={self._last_blob_grad_outside:.2e},"
                    f"ratio={self._last_blob_grad_ratio:.1f}): | "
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
                  f"w={getattr(self, '_last_cam_area_weight', 0):.2f}) | "
                  f"CCompact: {cam_compact_loss.item():.4f} | "
                  f"Anchor(w={getattr(self, '_last_cam_anchor_weight', 0):.2f},"
                  f"d={getattr(self, '_last_cam_anchor_distance', 0):.3f},"
                  f"max={getattr(self, '_last_cam_anchor_distance_max', 0):.3f}) | "
                  f"{edge_str}"
                  f"{blob_str}"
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
            'blob_active': int(blob_active),
            'blob_area': self._last_blob_area,
            'blob_grad_inside': self._last_blob_grad_inside,
            'blob_grad_outside': self._last_blob_grad_outside,
            'blob_grad_ratio': self._last_blob_grad_ratio,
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
            'cam_area_weight': getattr(self, '_last_cam_area_weight', 0.0),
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
                "edge\tgrad\tcam_entropy\tadv_erase\t"
                "erase_margin\terase_satisfied_ratio\t"
                "erase_rounds_mean\terase_rounds_min\terase_rounds_max\t"
                "erase_active_start\terase_round_hist\t"
                "edge_direction\tedge_isolation\tedge_multiscale\t"
                "soft_cam_area\tedge_background_ratio\t"
                "edge_background_loss\tblob_active\tblob_area\t"
                "blob_grad_inside\tblob_grad_outside\t"
                "blob_grad_ratio\n"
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
                    f"{m.get('blob_active', 0)}\t"
                    f"{m.get('blob_area', 0.0):.6f}\t"
                    f"{m.get('blob_grad_inside', 0.0):.9f}\t"
                    f"{m.get('blob_grad_outside', 0.0):.9f}\t"
                    f"{m.get('blob_grad_ratio', 0.0):.6f}\n"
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
                             'controlled_local_shape'],
                    default='legacy',
                    help='legacy=shuffled max-confidence 최소화, '
                         'target_margin=전체 shuffle 후 target이 경쟁 class에 지도록 bounded hinge, '
                         'cam_relative_margin=CAM foreground macro-patch만 섞은 뒤 '
                         'clean 대비 target margin 감소를 요구, '
                         'lowpass_margin=고정 저해상도 view에서 positive target margin을 요구, '
                         'multiscale_lowpass_margin=여러 저해상도를 순환, '
                         'controlled_local_shape=bilateral positive와 grid-6 '
                         'shuffle/rotation negative를 함께 사용')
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
                    help='controlled_local_shape의 local-shape suppression grid')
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
                    help='최초 적용 stage의 warm-up 후 선형 ramp iteration 수; '
                         '이후 stage는 full weight 유지')
    ap.add_argument('--use_cam_anchor_grid', action='store_true',
                    help='clean CAM 무게중심을 nearest 3x3 safe anchor에 한 번 고정하고, '
                         'CAM-area ramp로 anchor compactness를 적용')
    ap.add_argument('--use_blob_foreground', action='store_true',
                    help='lock stage 종료 CAM component를 고정하고 이후 class/erase를 '
                         '그 blob 내부에만 제한')
    ap.add_argument('--blob_lock_stage', type=int, default=0,
                    help='foreground 후보 blob을 고정할 stage index')
    ap.add_argument('--blob_threshold', type=float, default=0.35,
                    help='peak-normalized CAM connected component threshold')
    ap.add_argument('--blob_temperature', type=float, default=0.10,
                    help='고정 blob 내부 CAM soft-mask sigmoid temperature')
    ap.add_argument('--blob_dilation', type=int, default=15,
                    help='고정 blob 주변부 확장 kernel (0/1이면 비활성)')
    ap.add_argument('--blob_outside_grad_scale', type=float, default=0.10,
                    help='blob 밖으로 전달할 TV/L2 등 latent 직접 gradient 비율')
    ap.add_argument('--blob_background_amplitude', type=float, default=0.10,
                    help='class view 바깥 저주파 배경의 pixel-space 진폭')
    ap.add_argument('--blob_background_grid', type=int, default=7,
                    help='class view 바깥 저주파 배경 noise grid 크기')
    ap.add_argument('--blob_background_mode', choices=['fixed', 'dynamic'],
                    default='dynamic',
                    help='fixed=배치당 한 배경을 끝까지 재사용, '
                         'dynamic=매 view마다 새 배경 생성')
    ap.add_argument('--blob_bn_refine_iters', type=int, default=0,
                    help='최종 stage 후 foreground를 고정하고 저해상도 '
                         'fixed background만 BN loss로 보정할 iteration 수; '
                         '0이면 비활성')
    ap.add_argument('--blob_bn_refine_lr', type=float, default=0.01,
                    help='background-only BN refinement learning rate')
    ap.add_argument('--blob_bn_refine_target', type=float, default=0.10,
                    help='BN refinement early-stop target')
    ap.add_argument('--blob_bn_refine_target_patience', type=int, default=20,
                    help='BN target과 class margin을 연속 만족해야 하는 횟수')
    ap.add_argument('--blob_bn_refine_tv', type=float, default=0.05,
                    help='저해상도 background TV 가중치')
    ap.add_argument('--blob_bn_refine_l2', type=float, default=0.05,
                    help='초기 fixed background 대비 변화량 가중치')
    ap.add_argument('--blob_bn_refine_class_margin', type=float, default=1.0,
                    help='BN refinement 중 보존할 최소 target logit margin')
    ap.add_argument('--blob_bn_refine_class_weight', type=float, default=1.0,
                    help='class-margin safety hinge 가중치')
    ap.add_argument('--blob_bn_refine_max_amplitude', type=float, default=0.25,
                    help='중립색 기준 배경의 최대 pixel-space 진폭')
    ap.add_argument('--blob_bn_refine_log_interval', type=int, default=10,
                    help='BN refinement 로그 주기')
    ap.add_argument('--blob_erase_min_mask', type=float, default=0.50,
                    help='erase 후보로 인정할 고정 soft-blob mask 최솟값')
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
    if args.erase_margin < 0 or args.shape_margin < 0:
        raise ValueError('erase/shape positive margins must be non-negative')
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
    if args.blob_lock_stage < 0 or args.blob_lock_stage >= len(args.resolutions):
        raise ValueError('--blob_lock_stage must index one of --resolutions')
    if not 0 <= args.blob_threshold <= 1:
        raise ValueError('--blob_threshold must be in [0, 1]')
    if args.blob_temperature <= 0:
        raise ValueError('--blob_temperature must be positive')
    if args.blob_dilation < 0:
        raise ValueError('--blob_dilation must be non-negative')
    if not 0 <= args.blob_outside_grad_scale <= 1:
        raise ValueError('--blob_outside_grad_scale must be in [0, 1]')
    if args.blob_background_amplitude < 0:
        raise ValueError('--blob_background_amplitude must be non-negative')
    if args.blob_background_grid < 2:
        raise ValueError('--blob_background_grid must be at least 2')
    if args.blob_bn_refine_iters < 0:
        raise ValueError('--blob_bn_refine_iters must be non-negative')
    if args.blob_bn_refine_iters > 0:
        if not args.use_blob_foreground:
            raise ValueError(
                '--blob_bn_refine_iters requires --use_blob_foreground')
        if args.blob_background_mode != 'fixed':
            raise ValueError(
                '--blob_bn_refine_iters requires --blob_background_mode fixed')
    if args.blob_bn_refine_lr <= 0:
        raise ValueError('--blob_bn_refine_lr must be positive')
    if args.blob_bn_refine_target <= 0:
        raise ValueError('--blob_bn_refine_target must be positive')
    if args.blob_bn_refine_target_patience < 1:
        raise ValueError('--blob_bn_refine_target_patience must be at least 1')
    if min(args.blob_bn_refine_tv,
           args.blob_bn_refine_l2,
           args.blob_bn_refine_class_weight) < 0:
        raise ValueError('blob BN refinement weights must be non-negative')
    if args.blob_bn_refine_max_amplitude <= 0:
        raise ValueError('--blob_bn_refine_max_amplitude must be positive')
    if args.blob_bn_refine_log_interval < 1:
        raise ValueError('--blob_bn_refine_log_interval must be at least 1')
    if not 0 <= args.blob_erase_min_mask <= 1:
        raise ValueError('--blob_erase_min_mask must be in [0, 1]')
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
    print(f"  shape_loss={args.shape_loss_mode}  margin={args.shape_margin}  "
          f"start_conf={args.shape_start_conf}  ramp_once={args.shape_ramp_once}")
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
    print(f"  cam_anchor_grid={args.use_cam_anchor_grid}  "
          f"anchors=nearest [1/3, 1/2, 2/3]^2  "
          f"selection=clean@stage{args.cam_area_min_stage}/"
          f"iter{args.cam_area_warmup_iters}")
    print(f"  blob_foreground={args.use_blob_foreground}  "
          f"lock_stage={args.blob_lock_stage}  "
          f"threshold/temperature/dilation={args.blob_threshold}/"
          f"{args.blob_temperature}/{args.blob_dilation}")
    print(f"  blob_outside_grad={args.blob_outside_grad_scale}  "
          f"background_amp/grid={args.blob_background_amplitude}/"
          f"{args.blob_background_grid}  "
          f"background_mode={args.blob_background_mode}  "
          f"erase_min_mask={args.blob_erase_min_mask}")
    print(f"  blob_bn_refine=iters{args.blob_bn_refine_iters} "
          f"lr={args.blob_bn_refine_lr} target={args.blob_bn_refine_target} "
          f"tv/l2={args.blob_bn_refine_tv}/{args.blob_bn_refine_l2} "
          f"margin={args.blob_bn_refine_class_margin}")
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
