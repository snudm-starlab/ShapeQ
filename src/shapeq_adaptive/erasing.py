"""Confidence-gated adaptive CAM erasing."""

import torch
import torch.nn.functional as F


class AdaptiveErasingMixin:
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
            image2 = image2_all.index_select(0, active_idx)
            labels_active = labels.index_select(0, active_idx)
            H, W = image2.shape[-2:]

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
                    thr = thr[finite]
                    if active_idx.numel() == 0:
                        break

                new_erase = (
                    cam_up >= thr.view(-1, 1, 1)).float().unsqueeze(1)
                updated_mask = torch.clamp(active_erased_mask + new_erase, 0, 1)
                erased_mask[active_idx] = updated_mask

            # ---- erased 이미지 (grad 는 안 지운 픽셀로만) → bounded loss ----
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

