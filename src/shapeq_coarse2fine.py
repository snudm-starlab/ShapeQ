"""
Coarse-to-Fine Synthetic Image Generator (Data-Free)

핵심 아이디어:
    저해상도 latent를 최적화 변수로 사용하여 bilinear upsampling 후 teacher에 전달.
    저해상도에서는 texture 표현이 물리적으로 불가능하므로 coarse shape만 형성 가능.
    Resolution을 점진적으로 높여가며 coarse shape → fine detail 순서로 형성.

    해상도 제약 하나만으로 texture shortcut을 방지:
      - 28x28 latent를 bilinear upsample하면 high-frequency 성분 생성 불가 (Nyquist 한계)
      - Texture, fine pattern, adversarial noise 모두 불가능
      - Teacher가 올바르게 분류하려면 coarse spatial structure(shape)만 가능
      - 이는 loss function이 아닌 파라미터 공간 제약으로 shape을 강제하는 것

    모든 stage에서 RGB(3ch) + BN matching을 사용:
      - BN matching은 53개 BN layer에서 dense gradient를 제공하는 핵심 신호
      - 저해상도에서 BN을 제거하면 gradient 신호가 너무 약해짐
      - 해상도 제약이 이미 texture를 방지하므로 추가 제약 불필요

Resolution Progression:
    Stage 1:  latent 28x28   (RGB, BN) -> coarse shape 형성
    Stage 2:  latent 56x56   (RGB, BN) -> 부위 분화
    Stage 3:  latent 112x112 (RGB, BN) -> 경계 선명화
    Stage 4:  latent 224x224 (RGB, BN) -> 최종 detail

Gradient 경로:
    loss -> output -> teacher(image_224) -> bilinear_upsample -> latent
    bilinear은 미분 가능 -> gradient 정상 흐름
    Teacher는 항상 224x224를 보므로 BN statistics 문제 없음
"""

import os
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.utils import save_image

from pytorchcv.model_provider import get_model as ptcv_get_model


# ==============================================================================
# BN Statistics Matching
# ==============================================================================

class BNStatisticsMatcher:
    """
    Teacher model의 BatchNorm layer에 hook을 등록하여
    BN statistics matching loss를 계산하는 클래스.
    """
    def __init__(self, teacher_model):
        self.teacher_model = teacher_model
        self.mean_list = []
        self.var_list = []
        self.teacher_running_mean = []
        self.teacher_running_var = []
        self.hooks = []
        self.mse_loss = nn.MSELoss()
        self._register_hooks()

    def _register_hooks(self):
        hook_count = 0
        for name, m in self.teacher_model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                hook = m.register_forward_hook(self._hook_fn_forward)
                self.hooks.append(hook)
                hook_count += 1
        print(f"  [BNStatisticsMatcher] {hook_count}개의 BatchNorm2d layer에 hook 등록")

    def _hook_fn_forward(self, module, _input, output):
        _input = _input[0]
        mean = _input.mean([0, 2, 3])
        var = _input.var([0, 2, 3], unbiased=False)
        self.mean_list.append(mean)
        self.var_list.append(var)
        self.teacher_running_mean.append(module.running_mean)
        self.teacher_running_var.append(module.running_var)

    def clear(self):
        self.mean_list.clear()
        self.var_list.clear()
        self.teacher_running_mean.clear()
        self.teacher_running_var.clear()

    def compute_loss(self):
        if len(self.mean_list) == 0:
            device = next(self.teacher_model.parameters()).device
            return torch.zeros(1, device=device)

        device = self.mean_list[0].device
        bns_loss = torch.zeros(1, device=device)

        for i, ith_mean in enumerate(self.mean_list):
            bns_loss = bns_loss + self.mse_loss(ith_mean, self.teacher_running_mean[i]) + \
                       self.mse_loss(self.var_list[i], self.teacher_running_var[i])

        bns_loss = bns_loss / len(self.mean_list)
        return bns_loss

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


# ==============================================================================
# Coarse-to-Fine Generator
# ==============================================================================

class CoarseToFineGenerator:
    """
    Coarse-to-Fine Pipeline으로 local shape을 가진 합성 이미지를 생성합니다.

    저해상도 latent -> bilinear upsample -> 224x224 teacher forward
    Resolution을 점진적으로 높여가며 coarse shape -> fine detail 순서로 형성.

    모든 stage에서 RGB(3ch) + BN matching 사용.
    해상도 제약만으로 texture shortcut을 방지.
    """

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Stage 설정 구성
        self.stages = self._build_stages(args)

        print(f"{'=' * 70}")
        print(f"  Coarse-to-Fine Synthetic Image Generator")
        print(f"  Device: {self.device}")
        print(f"  Stages: {self.stages}")
        print(f"  lambda_onehot={args.lambda_onehot}, lambda_bn={args.lambda_bn}")
        print(f"  lambda_tv={args.lambda_tv}")
        print(f"  Clamp: [-3, 3], target_var={args.target_var}")
        print(f"{'=' * 70}")

        # 1. Teacher model 로드
        print(f"\n[1/2] Teacher model 로드: {args.model_name}")
        self.teacher_model = self._load_teacher_model()

        # 2. BN Statistics Matcher 초기화
        print(f"\n[2/2] BN Statistics Matcher 초기화")
        self.bn_matcher = BNStatisticsMatcher(self.teacher_model)

        # Loss 함수
        self.criterion = nn.CrossEntropyLoss().to(self.device)

        # 출력 디렉토리 생성
        os.makedirs(args.output_dir, exist_ok=True)
        for stage_idx, (res, _) in enumerate(self.stages):
            os.makedirs(os.path.join(args.output_dir, f'stage{stage_idx}_{res}x{res}'), exist_ok=True)

        print(f"\n출력 디렉토리: {args.output_dir}")
        print(f"{'=' * 70}")

    def _build_stages(self, args):
        """--resolutions와 --iters_per_stage로부터 stage 리스트를 구성합니다."""
        resolutions = args.resolutions
        iters = args.iters_per_stage

        if len(iters) == 1:
            iters = iters * len(resolutions)

        if len(resolutions) != len(iters):
            raise ValueError(
                f"--resolutions ({len(resolutions)}개)와 "
                f"--iters_per_stage ({len(iters)}개)의 개수가 다릅니다."
            )

        return list(zip(resolutions, iters))

    def _load_teacher_model(self):
        """Pretrained teacher model 로드."""
        model = ptcv_get_model(self.args.model_name, pretrained=True)
        model = model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        return model

    def _random_jitter(self, images, padding=4):
        """Input jittering (Translation invariance & Robustness)."""
        B, C, H, W = images.shape
        padded = F.pad(images, (padding, padding, padding, padding), mode='reflect')

        top = torch.randint(0, 2 * padding, (B,), device=images.device)
        left = torch.randint(0, 2 * padding, (B,), device=images.device)

        jittered_list = []
        for i in range(B):
            t, l = top[i], left[i]
            jittered_list.append(padded[i:i+1, :, t:t+H, l:l+W])

        return torch.cat(jittered_list, dim=0)

    def _latent_to_image(self, latent):
        """Latent를 224x224 이미지로 변환합니다."""
        img_size = self.args.img_size

        if latent.shape[2] == img_size and latent.shape[3] == img_size:
            return latent

        return F.interpolate(latent, size=img_size, mode='bilinear',
                             align_corners=False)

    def _patch_shuffle(self, images):
        """이미지를 grid_size x grid_size 패치로 나눈 후 랜덤 셔플."""
        B, C, H, W = images.shape
        g = self.args.shuffle_grid_size
        ph, pw = H // g, W // g

        patches = images.view(B, C, g, ph, g, pw)
        patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
        patches = patches.view(B, C, g * g, ph, pw)

        shuffled = torch.zeros_like(patches)
        for i in range(B):
            perm = torch.randperm(g * g, device=images.device)
            shuffled[i] = patches[i, :, perm]

        shuffled = shuffled.view(B, C, g, g, ph, pw)
        shuffled = shuffled.permute(0, 1, 2, 4, 3, 5).contiguous()
        shuffled = shuffled.view(B, C, H, W)
        return shuffled

    def compute_patch_shuffle_loss(self, latent, labels):
        """
        Patch Shuffle Shape Loss (margin-based hinge).

        Latent 공간에서 패치를 셔플한 뒤 upsample → teacher forward.
        이렇게 하면 셔플된 이미지도 smooth하게 유지되어,
        patch 경계 불연속이 아닌 진짜 공간 배치 차이를 테스트.

        loss = max(0, margin - CE(teacher(upsample(shuffle(latent))), labels))
        """
        shuffled_latent = self._patch_shuffle(latent)
        shuffled_image = self._latent_to_image(shuffled_latent)

        self.bn_matcher.clear()
        output_shuffled = self.teacher_model(shuffled_image)
        self.bn_matcher.clear()

        ce_shuffled = self.criterion(output_shuffled, labels)
        self._last_ce_shuffled = ce_shuffled.item()
        shape_loss = torch.clamp(self.args.shape_margin - ce_shuffled, min=0)
        return shape_loss

    def hard_rescaling(self, images, target_var=1.0):
        """이미지별 Channel variance를 target으로 강제 조정."""
        for c in range(images.shape[1]):
            channel = images.data[:, c]
            curr_var = channel.var(dim=[1, 2], keepdim=True)
            valid = curr_var > 1e-8
            scale = torch.where(
                valid,
                (target_var / curr_var.clamp(min=1e-8)).sqrt(),
                torch.ones_like(curr_var)
            )
            images.data[:, c] = channel * scale

    # ------------------------------------------------------------------
    # Stage Update
    # ------------------------------------------------------------------

    def stage_update(self, latent, labels, optimizer, iteration,
                     stage_idx, resolution):
        """
        한 iteration의 업데이트를 수행합니다.

        Args:
            latent: [B, 3, res, res] - 최적화 대상 (항상 RGB 3ch)
            labels: [B] - class labels
            optimizer: Adam optimizer
            iteration: 현재 iteration (stage 내 로컬)
            stage_idx: 현재 stage 인덱스
            resolution: 현재 latent 해상도
        Returns:
            metrics: dict
        """
        args = self.args
        optimizer.zero_grad()
        self.bn_matcher.clear()

        # Latent -> 224x224 image
        image = self._latent_to_image(latent)

        # Jitter (224x224에서 적용)
        aug_image = self._random_jitter(image, padding=args.jitter_padding)

        # Teacher forward (BN stats 수집)
        output = self.teacher_model(aug_image)

        # Losses
        onehot_loss = self.criterion(output, labels)
        bn_loss = self.bn_matcher.compute_loss()

        tv_loss = torch.zeros(1, device=self.device)
        if args.lambda_tv > 0:
            diff_h = (latent[:, :, 1:, :] - latent[:, :, :-1, :]).abs().mean()
            diff_w = (latent[:, :, :, 1:] - latent[:, :, :, :-1]).abs().mean()
            tv_loss = diff_h + diff_w

        shape_loss = torch.zeros(1, device=self.device)
        if args.lambda_shape > 0:
            shape_loss = self.compute_patch_shuffle_loss(latent, labels)

        total_loss = (args.lambda_onehot * onehot_loss
                      + args.lambda_bn * bn_loss
                      + args.lambda_tv * tv_loss
                      + args.lambda_shape * shape_loss)

        total_loss.backward()

        # Gradient norm 측정
        grad_norm = 0.0
        if latent.grad is not None:
            grad_norm = latent.grad.norm().item()

        optimizer.step()

        # Latent clamp & rescaling
        with torch.no_grad():
            latent.data.clamp_(-3, 3)
            if args.target_var > 0:
                self.hard_rescaling(latent, target_var=args.target_var)

        # 로깅
        if iteration % args.log_interval == 0:
            gt = labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            print(f"[Stage{stage_idx} {resolution}x{resolution} RGB "
                  f"Iter {iteration:05d}] "
                  f"Loss: {total_loss.item():.4f} | "
                  f"OneHot: {onehot_loss.item():.4f} | "
                  f"BN: {bn_loss.item():.4f} | "
                  f"TV: {tv_loss.item():.4f} | "
                  f"Shape: {shape_loss.item():.4f}(CE_shuf={getattr(self, '_last_ce_shuffled', 0):.2f}) | "
                  f"Grad: {grad_norm:.6f} | "
                  f"Acc: {100*d_acc:.1f}%")

        return {
            'total': total_loss.item(),
            'onehot': onehot_loss.item(),
            'bn': bn_loss.item(),
            'tv': tv_loss.item(),
            'shape': shape_loss.item(),
            'grad': grad_norm,
        }

    # ------------------------------------------------------------------
    # Main Optimization Loop
    # ------------------------------------------------------------------

    def optimize(self):
        """
        Coarse-to-Fine 최적화 루프.

        Stage 전환 시:
          - 해상도 변경: bilinear upsample
          - Optimizer: 매 stage 리셋
        """
        args = self.args

        # Labels 초기화 (전 stage 공유)
        labels = torch.randint(0, args.num_classes, (args.batch_size,),
                               device=self.device)

        # 첫 stage의 latent 초기화 (항상 RGB 3ch)
        first_res = self.stages[0][0]

        latent = torch.randn(
            args.batch_size, 3, first_res, first_res,
            device=self.device
        )
        latent.requires_grad_(True)

        loss_history = []
        total_start_time = time.time()

        for stage_idx, (resolution, num_iters) in enumerate(self.stages):
            stage_start_time = time.time()

            print(f"\n{'=' * 70}")
            print(f"  Stage {stage_idx}: latent {resolution}x{resolution} (RGB)"
                  f" -> image {args.img_size}x{args.img_size}")
            print(f"  Iterations: {num_iters}")
            print(f"  lambda_onehot={args.lambda_onehot}, lambda_bn={args.lambda_bn}, "
                  f"lambda_tv={args.lambda_tv}")
            print(f"  Clamp: [-3, 3], target_var={args.target_var}")
            print(f"{'=' * 70}\n")

            # Stage별 optimizer 생성
            optimizer = torch.optim.Adam([latent], lr=args.lr)

            for iteration in range(num_iters):
                metrics = self.stage_update(
                    latent, labels, optimizer,
                    iteration, stage_idx, resolution
                )
                metrics['stage'] = stage_idx
                metrics['resolution'] = resolution
                metrics['iteration'] = iteration
                loss_history.append(metrics)

                # 시각화
                if iteration > 0 and iteration % args.vis_interval == 0:
                    self._save_stage_visualization(latent, labels, stage_idx,
                                                   resolution, iteration)

            # Stage 종료
            stage_elapsed = time.time() - stage_start_time
            print(f"\n  Stage {stage_idx} 완료 ({stage_elapsed:.1f}s)")

            self._save_stage_visualization(latent, labels, stage_idx,
                                           resolution, num_iters)

            # ----------------------------------------------------------
            # 다음 stage로 전환
            # ----------------------------------------------------------
            if stage_idx < len(self.stages) - 1:
                next_res = self.stages[stage_idx + 1][0]
                noise_sigma = args.stage_transition_noise

                with torch.no_grad():
                    latent_data = latent.data.clone()

                    # Stage 전환 noise 추가
                    if noise_sigma > 0:
                        latent_data += torch.randn_like(latent_data) * noise_sigma
                        print(f"  Stage 전환 noise 추가 (sigma={noise_sigma})")

                    # 해상도 변경
                    if resolution != next_res:
                        latent_data = F.interpolate(
                            latent_data, size=next_res, mode='bilinear',
                            align_corners=False
                        )
                        print(f"  Latent upsample: {resolution}x{resolution} -> "
                              f"{next_res}x{next_res}")

                latent = latent_data.requires_grad_(True)

        total_elapsed = time.time() - total_start_time
        print(f"\n{'=' * 70}")
        print(f"  전체 최적화 완료! 총 소요 시간: {total_elapsed:.1f}s")
        print(f"{'=' * 70}")

        # 최종 결과 저장
        self._save_final_results(latent, labels)
        self._save_loss_history(loss_history)

        return loss_history

    # ------------------------------------------------------------------
    # 저장 함수
    # ------------------------------------------------------------------

    def _normalize_for_save(self, images):
        """이미지를 [0, 1] 범위로 정규화."""
        images = images.detach().cpu()
        B = images.shape[0]
        for i in range(B):
            img_min = images[i].min()
            img_max = images[i].max()
            if img_max - img_min > 1e-8:
                images[i] = (images[i] - img_min) / (img_max - img_min)
            else:
                images[i] = images[i] * 0
        return images

    def _save_stage_visualization(self, latent, labels, stage_idx, resolution,
                                  iteration):
        """Stage 진행 중 시각화 저장."""
        stage_dir = os.path.join(
            self.args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}'
        )

        # 1. Latent 직접 시각화 (저해상도)
        latent_vis = self._normalize_for_save(latent)
        save_image(latent_vis, os.path.join(stage_dir, f'latent_iter{iteration:05d}.png'),
                   nrow=8, padding=2)

        # 2. Upsampled 224x224 이미지 시각화
        with torch.no_grad():
            image = self._latent_to_image(latent)
        image_vis = self._normalize_for_save(image)
        save_image(image_vis, os.path.join(stage_dir, f'image_iter{iteration:05d}.png'),
                   nrow=8, padding=2)

        print(f"  -> 시각화 저장: {stage_dir}/iter{iteration:05d}")

    def _save_final_results(self, latent, labels):
        """최종 합성 이미지를 저장."""
        args = self.args
        final_dir = os.path.join(args.output_dir, 'final')
        os.makedirs(final_dir, exist_ok=True)

        with torch.no_grad():
            image = self._latent_to_image(latent)

        # 그리드 저장
        image_vis = self._normalize_for_save(image)
        save_image(image_vis, os.path.join(final_dir, 'final_grid.png'),
                   nrow=8, padding=2)

        # 개별 이미지 저장
        labels_np = labels.cpu().numpy()
        for i in range(image_vis.shape[0]):
            filename = f"synthetic_class{labels_np[i]:04d}_img{i:04d}.png"
            filepath = os.path.join(final_dir, filename)
            save_image(image_vis[i], filepath)

        print(f"  -> 최종 이미지 {image_vis.shape[0]}장 저장: {final_dir}")

        # Latent도 저장 (재사용 가능)
        torch.save({
            'latent': latent.data.cpu(),
            'labels': labels.cpu(),
            'stages': self.stages,
            'metadata': {
                'model_name': args.model_name,
                'img_size': args.img_size,
                'batch_size': args.batch_size,
                'num_classes': args.num_classes,
            }
        }, os.path.join(final_dir, 'latent_checkpoint.pt'))
        print(f"  -> Latent 체크포인트 저장: {final_dir}/latent_checkpoint.pt")

    def _save_loss_history(self, loss_history):
        """Loss history를 텍스트 파일로 저장."""
        loss_path = os.path.join(self.args.output_dir, 'loss_history.txt')
        with open(loss_path, 'w') as f:
            f.write("stage\tresolution\titeration\ttotal\tonehot\tbn\ttv\tgrad\n")
            for m in loss_history:
                f.write(f"{m['stage']}\t{m['resolution']}\t{m['iteration']}\t"
                        f"{m['total']:.6f}\t{m['onehot']:.6f}\t"
                        f"{m['bn']:.6f}\t{m.get('tv', 0.0):.6f}\t"
                        f"{m['grad']:.6f}\n")
        print(f"  -> Loss history 저장: {loss_path}")


# ==============================================================================
# Argument Parser
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Coarse-to-Fine Synthetic Image Generator",
    )

    # 기본 설정
    parser.add_argument('--model_name', type=str, default='resnet50',
                        help='Teacher model 이름 (기본값: resnet50)')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--output_dir', type=str, default='./synthetic_coarse2fine_output',
                        help='출력 디렉토리')

    # 이미지 설정
    parser.add_argument('--num_classes', type=int, default=1000)
    parser.add_argument('--img_size', type=int, default=224,
                        help='Teacher model 입력 해상도 (기본값: 224)')
    parser.add_argument('--batch_size', type=int, default=64)

    # Coarse-to-Fine stage 설정
    parser.add_argument('--resolutions', type=int, nargs='+', default=[28, 56, 112, 224],
                        help='Latent 해상도 progression (기본값: 28 56 112 224)')
    parser.add_argument('--iters_per_stage', type=int, nargs='+', default=[3000],
                        help='각 stage의 iteration 수 (기본값: 500). '
                             '하나만 지정하면 모든 stage에 동일 적용')
    parser.add_argument('--stage_transition_noise', type=float, default=0.1,
                        help='Stage 전환 시 latent에 추가할 noise sigma (기본값: 0.1)')

    # 최적화 설정
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Latent 최적화 learning rate (기본값: 0.01)')

    # Loss weights
    parser.add_argument('--lambda_onehot', type=float, default=0.05,
                        help='OneHot(classification) loss weight (기본값: 0.05)')
    parser.add_argument('--lambda_bn', type=float, default=1.0,
                        help='BN loss weight (기본값: 1.0)')
    parser.add_argument('--lambda_tv', type=float, default=0.1,
                        help='Total Variation loss weight (기본값: 0.1). '
                             'Latent의 인접 픽셀 차이를 줄여 noise 억제. '
                             '0.01~0.1 권장')
    parser.add_argument('--lambda_shape', type=float, default=1.0,
                        help='Patch Shuffle Shape loss weight (기본값: 1.0)')
    parser.add_argument('--shape_margin', type=float, default=9,
                        help='Shape loss margin (기본값: 6.9 = log(1000)). '
                             'CE(shuffled)가 이 값 이상이면 shape loss=0')
    parser.add_argument('--shuffle_grid_size', type=int, default=4,
                        help='Patch shuffle grid 크기 (기본값: 4). '
                             '224x224를 4x4=16개 패치로 분할')

    # Regularization
    parser.add_argument('--target_var', type=float, default=1.0,
                        help='Hard Rescaling target variance (기본값: 1.0). '
                             '0이면 비활성화')
    parser.add_argument('--jitter_padding', type=int, default=16,
                        help='Random jitter padding (기본값: 4)')

    # 로깅 설정
    parser.add_argument('--log_interval', type=int, default=10,
                        help='로그 출력 주기 (기본값: 10)')
    parser.add_argument('--vis_interval', type=int, default=100,
                        help='시각화 저장 주기 (기본값: 100)')

    return parser.parse_args()


# ==============================================================================
# Main
# ==============================================================================

def main():
    args = parse_args()

    generator = CoarseToFineGenerator(args)
    loss_history = generator.optimize()

    print(f"\n  완료! 결과는 {args.output_dir} 에 저장되었습니다.")


if __name__ == '__main__':
    main()
