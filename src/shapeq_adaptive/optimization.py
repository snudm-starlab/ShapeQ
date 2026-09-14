"""Per-iteration optimization loop for adaptive generation."""

import numpy as np
import torch
import torch.nn.functional as F

from shapeq_generator_core import patch_shuffle
from shapeq_adaptive.step_output import StepArtifacts


class OptimizationLoopMixin:
    def stage_update(self, latent, labels, optimizer, iteration,
                     stage_idx, resolution):
        args = self.args
        self._reset_stage3_peak_state()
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

        crop_consistency_loss = torch.zeros(1, device=self.device)
        crop_consistency_weight = self._crop_consistency_weight(
            stage_idx, iteration)
        self._last_crop_consistency_active = 0
        self._last_crop_consistency_agreement = 0.0
        self._last_crop_consistency_target_acc = 0.0
        if crop_consistency_weight > 0:
            # Use the same jittered full view as the main teacher forward.
            # The detached full distribution is the target; only the crop
            # path sends a gradient to the synthetic image.
            crop_consistency_loss = self.compute_crop_consistency_loss(
                aug_image, output, labels)

        l2_loss = latent.pow(2).mean()

        # ── Backward pass 1: main losses ──
        main_loss = (args.lambda_onehot * onehot_loss
                     + args.lambda_bn * bn_loss
                     + args.lambda_tv * tv_loss
                     + args.lambda_cam * cam_loss
                     + args.lambda_cam_area * cam_area_loss
                     + args.lambda_cam_compact * cam_compact_loss
                     + args.lambda_edge * edge_loss
                     + crop_consistency_weight * crop_consistency_loss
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

        # Objective와 완전히 분리된 clean-image 진단이다. Main/shape/
        # erase gradient가 모두 계산된 후 실행해 학습용 CAM state를
        # 덮어써도 현 iteration의 objective에 영향을 주지 않는다.
        peak_every = max(
            1, int(getattr(args, 'stage3_peak_metric_every', 10)))
        if (getattr(args, 'use_stage3_peak_metrics', False)
                and iteration % peak_every == 0):
            self._record_clean_stage3_peak_diagnostic(
                image, labels, stage_idx, resolution, iteration)

        optimizer.step()

        step = StepArtifacts(
            output=output,
            total_loss=total_loss,
            onehot_loss=onehot_loss,
            bn_loss=bn_loss,
            tv_loss=tv_loss,
            cam_loss=cam_loss,
            cam_area_loss=cam_area_loss,
            cam_compact_loss=cam_compact_loss,
            edge_loss=edge_loss,
            crop_consistency_loss=crop_consistency_loss,
            crop_consistency_weight=crop_consistency_weight,
            shape_loss=shape_loss,
            shape_weight=shape_weight,
            adv_erase_loss=adv_erase_loss,
            l2_loss=l2_loss,
            grad_norm=grad_norm,
            erase_rounds_mean=erase_rounds_mean,
            erase_rounds_min=erase_rounds_min,
            erase_rounds_max=erase_rounds_max,
            erase_active_start=erase_active_start,
            erase_round_hist=erase_round_hist,
        )
        self._log_iteration(step, args, labels, stage_idx, iteration)
        return self._build_history_record(step)
