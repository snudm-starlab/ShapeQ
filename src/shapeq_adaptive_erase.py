"""
Adaptive Multi-Erase 실험용 생성기 (원본 엔진 비침습 확장).

원본 shapeq_coarse2fine_advanced4.py 는 **전혀 수정하지 않고**, 여기서
CoarseToFineGenerator 를 상속해 erasing 부분만 confidence-gated cascade 로
교체한다. 새 코드가 문제 있으면 그냥 원본 wrapper 를 쓰면 되므로 되돌리기가 안전하다.

  - 원본 wrapper (shapeq_coarse2fine_multistage.py): 단일 erase (검증된 기존 동작)
  - 이 파일:                                          adaptive cascade erase
  => A/B = "원본 wrapper vs 이 파일" 을 같은 --seed 로 실행해 비교.

erasing 을 제외한 모든 로직(loss, stage, seed, viz, save_cam_vis, save_erased_cam 등)은
부모 클래스 것을 그대로 상속해서 사용한다. stage_update 만 오버라이드하며,
그 안에서 backward pass 3(단일 erase) → _adaptive_cascade_erase 로 교체한다.

인자: multistage wrapper 의 parse_args 를 재사용하고, adaptive 전용 인자만 추가한다.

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
import sys

import numpy as np
import torch
import torch.nn.functional as F

from shapeq_coarse2fine_advanced4 import CoarseToFineGenerator, patch_shuffle


class AdaptiveEraseGenerator(CoarseToFineGenerator):
    """erasing 만 confidence-gated cascade 로 교체한 생성기."""

    # ------------------------------------------------------------------
    # Confidence-gated cascade erasing
    # ------------------------------------------------------------------
    def _adaptive_cascade_erase(self, latent, labels):
        """강한 부위를 '누적' 마스킹하며 매 round erased 이미지의 CE 를 backward.

        남은 이미지의 teacher confidence 가 knee(급락)에 도달하거나 K_max 에 도달하면
        정지 → round 수가 이미지 배치에 따라 적응적으로 결정된다.

        각 round:
          1) 현재(부분 erased) 이미지의 CAM 에서 '아직 안 지운' 상위 ratio 를 추가 마스킹
          2) erased 이미지(안 지운 픽셀로만 grad) → teacher → CE → backward
          3) 남은 confidence p_k 측정 → 정지 판정
             (p_k < conf_abs) 또는 (p_k < conf_drop * p_{k-1}) 이면 stop

        Returns:
            (adv_sum, rounds): 로깅용 CE 합(round 가중 포함, lambda 미포함), 수행 round 수
        """
        args = self.args
        B = labels.shape[0]
        ratio = args.cam_erase_ratio
        k_max = int(getattr(args, 'erase_k_max', 3))
        conf_drop = float(getattr(args, 'erase_conf_drop', 0.6))
        conf_abs = float(getattr(args, 'erase_conf_abs', 0.1))
        decay = float(getattr(args, 'erase_round_decay', 1.0))

        erased_mask = None   # [B,1,H,W], 1=erased(가림)
        prev_conf = None
        adv_sum = 0.0
        rounds = 0

        for k in range(k_max):
            image2 = self._latent_to_image(latent)  # fresh graph
            H = image2.shape[-1]

            # ---- 다음에 지울 영역 = 현재 이미지 CAM 의 (안 지운) 상위 ratio ----
            with torch.no_grad():
                self.bn_matcher.enabled = False
                if erased_mask is None:
                    probe = image2.detach()
                else:
                    fill = image2.detach().mean(dim=[2, 3], keepdim=True)
                    probe = image2.detach() * (1 - erased_mask) + fill * erased_mask
                _ = self.teacher_model(probe)                # hook 이 _cam_features 채움
                cam = self._get_cam_heatmap(labels)          # [B, hf, wf]
                self.bn_matcher.enabled = True

                cam_up = F.interpolate(cam.unsqueeze(1), size=H,
                                       mode='bilinear', align_corners=False).squeeze(1)
                if erased_mask is not None:
                    cam_up = cam_up.masked_fill(
                        erased_mask.squeeze(1) > 0.5, float('-inf'))
                n_cells = H * H
                k_cells = min(max(int(n_cells * ratio), 1), n_cells - 1)
                thr = cam_up.view(B, -1).kthvalue(n_cells - k_cells, dim=1).values
                if not torch.isfinite(thr).all():
                    break   # 남은 영역 부족 → 정지
                new_erase = (cam_up >= thr.view(B, 1, 1)).float().unsqueeze(1)
                erased_mask = (new_erase if erased_mask is None
                               else torch.clamp(erased_mask + new_erase, 0, 1))

            # ---- erased 이미지 (grad 는 안 지운 픽셀로만) → CE → backward ----
            fill = image2.detach().mean(dim=[2, 3], keepdim=True)
            erased_image = image2 * (1 - erased_mask) + fill * erased_mask
            erased_aug = self._random_jitter(
                erased_image, padding=args.jitter_padding,
                generator=self._erase_jitter_gen)
            self.bn_matcher.enabled = False
            out_er = self.teacher_model(erased_aug)
            self.bn_matcher.enabled = True

            ce_k = self.criterion(out_er, labels)
            w_k = decay ** k
            (args.lambda_adv_erase * w_k * ce_k).backward()
            adv_sum += (w_k * ce_k).item()
            rounds += 1

            if getattr(args, 'save_cam_vis', False):
                self._last_erased_image = erased_image.detach()
                self._last_erase_mask = (1 - erased_mask).detach()  # 1=유지 convention

            # ---- 정지 판정: 남은 confidence knee ----
            with torch.no_grad():
                conf_k = F.softmax(out_er, dim=1).gather(
                    1, labels.unsqueeze(1)).squeeze(1).mean().item()
            if conf_k < conf_abs:
                break
            if prev_conf is not None and conf_k < conf_drop * prev_conf:
                break
            prev_conf = conf_k

        return adv_sum, rounds

    # ------------------------------------------------------------------
    # stage_update: 부모와 동일하되 backward pass 3(erase)만 cascade 로 교체
    # ------------------------------------------------------------------
    def stage_update(self, latent, labels, optimizer, iteration,
                     stage_idx, resolution):
        args = self.args
        optimizer.zero_grad()
        self.bn_matcher.clear()

        image = self._latent_to_image(latent)
        aug_image = self._random_jitter(image, padding=args.jitter_padding)
        output = self.teacher_model(aug_image)

        onehot_loss = self.criterion(output, labels)
        bn_loss = self.bn_matcher.compute_loss()

        tv_loss = torch.zeros(1, device=self.device)
        if args.lambda_tv > 0:
            diff_h = (latent[:, :, 1:, :] - latent[:, :, :-1, :]).abs().mean()
            diff_w = (latent[:, :, :, 1:] - latent[:, :, :, :-1]).abs().mean()
            tv_loss = diff_h + diff_w

        cam_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam > 0:
            cam_loss = self.compute_cam_compactness_loss(labels)

        cam_compact_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam_compact > 0:
            cam_compact_loss = self.compute_cam_compact_loss(labels)

        edge_loss = torch.zeros(1, device=self.device)
        if args.lambda_edge > 0:
            edge_loss = self.compute_edge_concentration_loss(image)

        l2_loss = latent.pow(2).mean()

        # ── Backward pass 1: main losses ──
        main_loss = (args.lambda_onehot * onehot_loss
                     + args.lambda_bn * bn_loss
                     + args.lambda_tv * tv_loss
                     + args.lambda_cam * cam_loss
                     + args.lambda_cam_compact * cam_compact_loss
                     + args.lambda_edge * edge_loss
                     + args.lambda_l2 * l2_loss)
        main_loss.backward()

        # ── Backward pass 2: Shape Shuffle Loss ──
        shape_loss = torch.zeros(1, device=self.device)
        if args.use_shape_shuffle and args.lambda_shape > 0:
            image_shuffle = self._latent_to_image(latent)
            shuffled = patch_shuffle(image_shuffle, patch_size=args.patch_size)
            self.bn_matcher.enabled = False
            output_shuffled = self.teacher_model(shuffled)
            self.bn_matcher.enabled = True
            shape_loss = F.softmax(output_shuffled, dim=1).max(1)[0].mean()
            (args.lambda_shape * shape_loss).backward()

        # ── Backward pass 3: [교체] confidence-gated cascade erasing ──
        # timing 게이트: (1) stage 게이트 (2) N iter 마다 (3) clean confidence 임계
        adv_erase_loss = torch.zeros(1, device=self.device)
        erase_rounds = 0
        if args.use_cam_erasing and args.lambda_adv_erase > 0:
            clean_conf = F.softmax(output, dim=1).gather(
                1, labels.unsqueeze(1)).squeeze(1).mean().item()
            gate = (stage_idx >= int(getattr(args, 'erase_min_stage', 0))
                    and iteration % max(1, int(getattr(args, 'erase_every', 1))) == 0
                    and clean_conf >= float(getattr(args, 'erase_start_conf', 0.0)))
            if gate:
                adv_val, erase_rounds = self._adaptive_cascade_erase(latent, labels)
                adv_erase_loss = torch.tensor(adv_val, device=self.device)

        total_loss = (main_loss.detach()
                      + args.lambda_shape * shape_loss.detach()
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

        optimizer.step()

        # 로깅
        if iteration % args.log_interval == 0:
            gt = labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            adv_erase_str = ""
            if args.use_cam_erasing and args.lambda_adv_erase > 0:
                adv_erase_str = f"AdvErasex{erase_rounds}: {adv_erase_loss.item():.4f} | "
            shape_str = ""
            if args.use_shape_shuffle and args.lambda_shape > 0:
                shape_str = f"Shape: {shape_loss.item():.4f} | "
            print(f"[Stage{stage_idx} "
                  f"Iter {iteration:05d}] "
                  f"Loss: {total_loss.item():.4f} | "
                  f"OneHot: {onehot_loss.item():.4f} | "
                  f"BN: {bn_loss.item():.4f} | "
                  f"TV: {tv_loss.item():.4f} | "
                  f"CAM: {cam_loss.item():.4f}(H={getattr(self, '_last_cam_entropy', 0):.2f}) | "
                  f"CCompact: {cam_compact_loss.item():.4f} | "
                  f"Edge: {edge_loss.item():.4f}(H={getattr(self, '_last_edge_entropy', 0):.2f}) | "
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
            'cam_compact': cam_compact_loss.item(),
            'edge': edge_loss.item(),
            'shape': shape_loss.item(),
            'adv_erase': adv_erase_loss.item(),
            'l2': l2_loss.item(),
            'grad': grad_norm,
            'cam_entropy': getattr(self, '_last_cam_entropy', 0.0),
            'erase_rounds': erase_rounds,
        }


# ==============================================================================
# Argument Parser: multistage wrapper 재사용 + adaptive 전용 인자
# ==============================================================================

def parse_args():
    """adaptive 전용 인자를 sys.argv 에서 먼저 떼어내고, 나머지는
    multistage wrapper 의 parse_args 로 처리한 뒤 두 결과를 합친다.
    (원본 wrapper 를 수정하지 않기 위한 방식)"""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--erase_k_max', type=int, default=3,
                    help='cascade 최대 round 수 (forward 폭주 방지 하드캡)')
    ap.add_argument('--erase_conf_drop', type=float, default=0.6,
                    help='정지 knee: p_k < erase_conf_drop * p_(k-1) 이면 stop')
    ap.add_argument('--erase_conf_abs', type=float, default=0.1,
                    help='정지 절대하한: 남은 confidence p_k < 이 값이면 stop')
    ap.add_argument('--erase_round_decay', type=float, default=1.0,
                    help='round별 loss 가중 감쇠(w_k = decay**k)')
    ap.add_argument('--erase_start_conf', type=float, default=0.0,
                    help='timing 게이트: clean confidence 가 이 값 이상일 때만 erase')
    ap.add_argument('--erase_min_stage', type=int, default=0,
                    help='timing 게이트: 이 stage 이상에서만 erase (coarse 배제)')
    ap.add_argument('--erase_every', type=int, default=1,
                    help='timing/비용: N iter 마다 cascade 수행')
    adaptive_ns, remaining = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    # 나머지 인자는 multistage wrapper 의 parser 로 (dataset 기본값/검증 포함)
    from shapeq_coarse2fine_multistage import parse_args as base_parse_args
    args = base_parse_args()
    for key, val in vars(adaptive_ns).items():
        setattr(args, key, val)
    return args


def main():
    args = parse_args()
    num_batches = math.ceil(args.total_images / args.batch_size)

    print(f"\n  [Adaptive Multi-Erase Mode]")
    print(f"  k_max={args.erase_k_max}  conf_drop={args.erase_conf_drop}  "
          f"conf_abs={args.erase_conf_abs}  round_decay={args.erase_round_decay}")
    print(f"  start_conf={args.erase_start_conf}  min_stage={args.erase_min_stage}  "
          f"every={args.erase_every}  round_ratio(cam_erase_ratio)={args.cam_erase_ratio}")
    print(f"  총 {args.total_images}장 생성 예정 "
          f"({num_batches} batches x {args.batch_size})")

    generator = AdaptiveEraseGenerator(args)

    for batch_idx in range(num_batches):
        print(f"\n{'#' * 70}")
        print(f"  [ADAPTIVE] Batch {batch_idx + 1} / {num_batches}")
        print(f"{'#' * 70}")
        generator.optimize(batch_idx=batch_idx)

    print(f"\n  완료! 결과: {args.output_dir}")


if __name__ == '__main__':
    main()
