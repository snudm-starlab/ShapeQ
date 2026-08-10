"""
Two-Phase Region-based Synthetic Image Generator (Data-Free)

Phase 1 (0 ~ phase1_iters): Clean Edge 생성
    - 전체 pixel 업데이트
    - BN + OneHot + Spatial Gradient + TV Loss

Phase 2 (phase1_iters ~ num_iterations): Region-based Selective Update
    - Edge로 둘러싸인 region 내부만 선택적 업데이트
    - BN + Region Consistency Loss + Masked Gradient

Data-Free Constraint:
    - Real data 접근 불가, Target features 사용 불가
    - Teacher model (FP32)과 BN statistics만 사용 가능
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
# BN Statistics Matching (SynQ의 hook_fn_forward 차용)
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
# Utility Functions
# ==============================================================================

# ==============================================================================
# Two-Phase Generator
# ==============================================================================

class TwoPhaseGenerator:
    """
    Two-Phase Pipeline으로 local shape structure를 가진 합성 이미지를 생성합니다.
    
    Phase 1: 전체 pixel 업데이트로 clean edge 형성
    Phase 2: Edge 기반 region 내부만 선택적 업데이트로 local shape 강제
    
    기존 Generator 네트워크 방식이 아닌 직접 pixel 최적화 방식입니다.
    """
    
    def _random_jitter(self, images, padding=4):
        """
        Input jittering (Translation invariance & Robustness).
        이미지를 패딩하고 랜덤하게 크롭하여 adversarial example 생성을 방지합니다.
        
        Args:
            images: [B, C, H, W] tensor
            padding: padding size (pixels)
        Returns:
            jittered_images: [B, C, H, W] tensor
        """
        B, C, H, W = images.shape
        # Reflection padding
        padded = F.pad(images, (padding, padding, padding, padding), mode='reflect')
        
        # Random crop coordinates
        top = torch.randint(0, 2*padding, (B,), device=images.device)
        left = torch.randint(0, 2*padding, (B,), device=images.device)
        
        jittered_list = []
        for i in range(B):
            t, l = top[i], left[i]
            jittered_list.append(padded[i:i+1, :, t:t+H, l:l+W])
            
        return torch.cat(jittered_list, dim=0)
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"{'=' * 70}")
        print(f"  Two-Phase Region-based Synthetic Image Generator")
        print(f"  Device: {self.device}")
        print(f"{'=' * 70}")
        
        # 1. Teacher model 로드
        print(f"\n[1/3] Teacher model 로드: {args.model_name}")
        self.teacher_model = self._load_teacher_model()
        
        # 2. BN Statistics Matcher 초기화
        print(f"\n[2/3] BN Statistics Matcher 초기화")
        self.bn_matcher = BNStatisticsMatcher(self.teacher_model)
        
        # 3. Feature hook 등록 (layer2)
        print(f"\n[3/3] Feature hook 등록: {args.feature_layer}")
        self.features = {}
        self._register_feature_hook()
        
        # Loss 함수
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        
        # 합성 이미지 및 label 초기화
        self.synthetic_images = None
        self.labels = None
        
        # 출력 디렉토리 생성
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'phase1'), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'phase2'), exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'visualization'), exist_ok=True)
        
        print(f"\n출력 디렉토리: {args.output_dir}")
        print(f"{'=' * 70}")
    
    def _load_teacher_model(self):
        """Pretrained teacher model 로드."""
        model = ptcv_get_model(self.args.model_name, pretrained=True)
        model = model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        return model
    
    def _register_feature_hook(self):
        """Teacher model의 지정된 layer에 feature extraction hook 등록."""
        for name, module in self.teacher_model.named_modules():
            if name == self.args.feature_layer:
                module.register_forward_hook(self._hook_fn)
                print(f"  Feature hook registered: {name}")
                return
        
        print(f"  [WARNING] '{self.args.feature_layer}' layer를 찾을 수 없습니다.")
        available = [n for n, _ in self.teacher_model.named_modules() if n]
        for n in available[:15]:
            print(f"    - {n}")
    
    def _hook_fn(self, module, _input, output):
        """Feature map 저장 hook."""
        self.features['layer2'] = output
    
    def _init_images(self):
        """합성 이미지를 학습 가능 텐서로 초기화."""
        args = self.args
        # 랜덤 노이즈로 초기화 (직접 pixel 최적화)
        images = torch.randn(
            args.batch_size, args.channels, args.img_size, args.img_size,
            device=self.device
        )
        images.requires_grad_(True)
        
        # 랜덤 class label
        labels = torch.randint(0, args.num_classes, (args.batch_size,), device=self.device)
        
        return images, labels
    
    # ------------------------------------------------------------------
    # Phase 1: Clean Edge Generation
    # ------------------------------------------------------------------
    
    def phase1_update(self, iteration):
        """
        Phase 1: Teacher activation warm-up.
        이미지를 random noise에서 Teacher가 의미 있는 activation을 생성하는
        상태로 만들어 Phase 2의 FG mask 계산을 위한 준비를 합니다.
        Loss = lambda_onehot*OneHot + lambda_bn*BN + lambda_compact*Compact
        """
        args = self.args
        self.optimizer.zero_grad()
        
        # Forward (feature 수집 활성화 - L_compact에 필요)
        # Robustness를 위해 Jittering 적용
        self.bn_matcher.clear()
        self.features.clear()
        
        aug_images = self._random_jitter(self.synthetic_images, padding=4)
        output = self.teacher_model(aug_images)
        features = self.features.get('layer2', None)
        
        # Loss 계산 (OneHot + BN)
        # Jitter된 이미지로 계산하여 adversarial noise 방지
        onehot_loss = self.criterion(output, self.labels)
        bn_loss = self.bn_matcher.compute_loss()
        
        total_loss = args.lambda_onehot * onehot_loss + args.lambda_bn * bn_loss

        # L_compact: FG activation이 뭉치도록 유도
        compact_loss = torch.zeros(1, device=self.device)
        if args.lambda_compact > 0 and features is not None:
            compact_loss = self.compute_compact_loss(features)
            total_loss = total_loss + args.lambda_compact * compact_loss

        # TV Loss: high-frequency noise 억제
        tv_loss = torch.zeros(1, device=self.device)
        if args.lambda_tv > 0:
            tv_loss = self.compute_tv_loss(self.synthetic_images)
            total_loss = total_loss + args.lambda_tv * tv_loss

        # Backward + Update
        total_loss.backward()

        # Gradient Magnitude 확인
        grad_norm = 0.0
        if self.synthetic_images.grad is not None:
            grad_norm = self.synthetic_images.grad.norm().item()

        self.optimizer.step()

        # 값 범위 제한 + Hard Rescaling
        with torch.no_grad():
            self.synthetic_images.data.clamp_(-3, 3)
            if args.target_var > 0:
                self.hard_rescaling(self.synthetic_images, target_var=args.target_var)

        # Logging
        if iteration % args.log_interval == 0:
            gt = self.labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            print(f"[Phase1 Iter {iteration:05d}] "
                  f"Loss: {total_loss.item():.4f} | "
                  f"OneHot: {onehot_loss.item():.4f} | "
                  f"BN: {bn_loss.item():.4f} | "
                  f"Compact: {compact_loss.item():.4f} | "
                  f"TV: {tv_loss.item():.4f} | "
                  f"Grad: {grad_norm:.6f} | "
                  f"Acc: {100*d_acc:.1f}%")

        return {
            'total': total_loss.item(),
            'onehot': onehot_loss.item(),
            'bn': bn_loss.item(),
            'compact': compact_loss.item(),
            'tv': tv_loss.item(),
            'grad': grad_norm
        }
    
    # ------------------------------------------------------------------
    # Phase 2: Foreground-Background Separation
    # ------------------------------------------------------------------
    
    def phase2_update(self, iteration):
        """
        Phase 2: Activation 기반 Foreground-Background 분리.
        - OneHot loss: 분류 정확도 유지 (FG 내부 구조 보존)
        - Boundary sharpness: FG-BG 경계만 sharp하게
        - Local shape loss: FG 패치 shuffle 시 분류 실패 유도
        Loss = lambda_onehot*OneHot - lambda_boundary*Boundary + lambda_shape*Shape
        """
        args = self.args

        # Pixel 변화량 추적: optimizer step 전 snapshot 저장
        pixel_snapshot = self.synthetic_images.data.clone()

        self.optimizer.zero_grad()
        
        # Forward (원본 이미지)
        # Robustness를 위해 Jittering 적용 (OneHot/BN용)
        self.bn_matcher.clear()
        self.features.clear()
        
        aug_images = self._random_jitter(self.synthetic_images, padding=4)
        output = self.teacher_model(aug_images)
        features = self.features.get('layer2', None)
        
        # OneHot loss (분류 정확도 유지, FG 구조 보존)
        onehot_loss = self.criterion(output, self.labels)
        
        # BN loss
        bn_loss = self.bn_matcher.compute_loss()
        
        # Boundary sharpness (경계만 sharp하게)
        boundary_loss = torch.zeros(1, device=self.device)
        fg_ratio = 0.0
        
        if features is not None:
            boundary_loss = self.compute_boundary_sharpness(self.fixed_fg_mask)
            fg_ratio = self.fixed_fg_mask.mean().item() * 100
        
        # Local shape loss (FG 패치 shuffle 시 분류 실패 유도)
        shape_loss = torch.zeros(1, device=self.device)
        if args.lambda_shape > 0:
            shape_loss = self.compute_local_shape_loss(
                self.fixed_fg_mask, grid_size=args.shape_grid_size,
                iteration=iteration
            )
        
        # Feature Diversity Loss (선택적)
        diversity_loss = torch.zeros(1, device=self.device)
        if args.lambda_diversity > 0 and features is not None:
            diversity_loss = self.compute_feature_diversity_loss(
                features, self.fixed_fg_mask, grid_size=args.shape_grid_size
            )
        
        lambda_bn_p2 = args.lambda_bn_phase2 if args.lambda_bn_phase2 is not None else args.lambda_bn
        total_loss = args.lambda_onehot * onehot_loss \
                     + lambda_bn_p2 * bn_loss \
                     - args.lambda_boundary * boundary_loss \
                     + args.lambda_shape * shape_loss \
                     + args.lambda_diversity * diversity_loss
        
        # Backward
        total_loss.backward()
        
        # FG pixel만 업데이트: BG gradient를 0으로 마스킹
        grad_norm = 0.0
        if self.synthetic_images.grad is not None and hasattr(self, 'fixed_fg_mask'):
            with torch.no_grad():
                self.synthetic_images.grad *= self.fixed_fg_mask
                grad_norm = self.synthetic_images.grad.norm().item()
        
        self.optimizer.step()
        
        # 값 범위 제한
        with torch.no_grad():
            self.synthetic_images.data.clamp_(-3, 3)

        # Pixel 변화량 측정 (optimizer step + clamp 이후)
        with torch.no_grad():
            pixel_diff = self.synthetic_images.data - pixel_snapshot
            pixel_l2 = pixel_diff.norm().item()
            pixel_mean_abs = pixel_diff.abs().mean().item()
            pixel_max_abs = pixel_diff.abs().max().item()
            # FG 영역만의 변화량
            fg_diff = pixel_diff * self.fixed_fg_mask
            fg_mean_abs = fg_diff.abs().sum().item() / (self.fixed_fg_mask.sum().item() * 3 + 1e-8)

        # Logging
        if iteration % args.log_interval == 0:
            gt = self.labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            print(f"[Phase2 Iter {iteration:05d}] "
                  f"Loss: {total_loss.item():.4f} | "
                  f"OneHot: {onehot_loss.item():.4f} | "
                  f"BN: {bn_loss.item():.4f} | "
                  f"Boundary: {boundary_loss.item():.4f} | "
                  f"Shape: {shape_loss.item():.4f} | "
                  f"Div: {diversity_loss.item():.4f} | "
                  f"Grad: {grad_norm:.6f} | "
                  f"PixL2: {pixel_l2:.6f} | "
                  f"PixMean: {pixel_mean_abs:.8f} | "
                  f"PixMax: {pixel_max_abs:.6f} | "
                  f"FGMean: {fg_mean_abs:.8f} | "
                  f"FG%: {fg_ratio:.1f}% | "
                  f"Acc: {100*d_acc:.1f}%")

        return {
            'total': total_loss.item(),
            'onehot': onehot_loss.item(),
            'bn': bn_loss.item(),
            'boundary': boundary_loss.item(),
            'shape': shape_loss.item(),
            'diversity': diversity_loss.item(),
            'grad': grad_norm,
            'pixel_l2': pixel_l2,
            'pixel_mean_abs': pixel_mean_abs,
            'pixel_max_abs': pixel_max_abs,
            'fg_mean_abs': fg_mean_abs,
            'fg_ratio': fg_ratio
        }
    
    # ------------------------------------------------------------------
    # Loss Functions
    # ------------------------------------------------------------------

    def compute_tv_loss(self, images):
        """
        Total Variation Loss.
        인접 pixel 간 차이를 최소화하여 high-frequency noise를 억제.
        """
        diff_h = (images[:, :, 1:, :] - images[:, :, :-1, :]).abs()
        diff_v = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs()
        return diff_h.mean() + diff_v.mean()

    def hard_rescaling(self, images, target_var=1.0):
        """
        Channel별 variance를 target으로 강제 조정.
        TV loss가 이미지를 지나치게 smooth(grey blob)하게 만드는 것을 방지.
        """
        for c in range(images.shape[1]):
            channel = images.data[:, c]
            curr_var = channel.var()
            if curr_var > 1e-8:
                images.data[:, c] = channel * (target_var / curr_var).sqrt()
    
    # ------------------------------------------------------------------
    # Foreground-Background Separation
    # ------------------------------------------------------------------
    
    def compute_compact_loss(self, features, temperature=0.1):
        """
        Center of Mass Regularization.
        Soft FG mask의 무게중심 대비 분산을 최소화하여
        FG activation이 한 곳에 뭉치도록 유도합니다.
        
        Gradient chain: L_compact -> soft_fg -> activation -> features -> pixels
        
        Args:
            features: [B, C, Hf, Wf] - feature map (layer2 output)
            temperature: sigmoid 온도. 작을수록 binary에 가까움
        Returns:
            compact_loss: scalar
        """
        B, C, Hf, Wf = features.shape
        
        # Activation magnitude (미분 가능)
        activation = features.pow(2).mean(dim=1, keepdim=True)  # [B, 1, Hf, Wf]
        
        # Adaptive threshold (detach하여 threshold 자체는 고정)
        with torch.no_grad():
            threshold = torch.quantile(
                activation.view(B, -1), self.args.fg_threshold, dim=1
            ).view(B, 1, 1, 1)
        
        # Soft FG mask (sigmoid - 미분 가능)
        soft_fg = torch.sigmoid((activation - threshold) / temperature)  # [B, 1, Hf, Wf]
        
        # 좌표 grid 생성
        coords_y = torch.linspace(0, 1, Hf, device=features.device).view(1, 1, Hf, 1).expand(B, 1, Hf, Wf)
        coords_x = torch.linspace(0, 1, Wf, device=features.device).view(1, 1, 1, Wf).expand(B, 1, Hf, Wf)
        
        # 무게중심 계산
        fg_sum = soft_fg.sum(dim=[2, 3], keepdim=True) + 1e-8
        center_y = (coords_y * soft_fg).sum(dim=[2, 3], keepdim=True) / fg_sum
        center_x = (coords_x * soft_fg).sum(dim=[2, 3], keepdim=True) / fg_sum
        
        # 각 위치와 무게중심 간 거리
        dist_sq = (coords_y - center_y).pow(2) + (coords_x - center_x).pow(2)
        
        # FG 가중 평균 거리 (뭉칠수록 작아짐)
        compact_loss = (soft_fg * dist_sq).sum(dim=[2, 3]) / fg_sum.squeeze(-1).squeeze(-1)
        
        return compact_loss.mean()
    
    def compute_foreground_mask(self, features):
        """
        Feature activation magnitude 기반으로 foreground mask 생성.
        
        1. Feature activation이 높은 영역 = object (Teacher가 강하게 반응하는 곳)
        2. Morphological smoothing: 작은 조각 제거, 큰 덩어리만 유지
        
        Args:
            features: [B, C, Hf, Wf] - layer2 output
        Returns:
            fg_mask: [B, 1, H, W] - binary foreground mask (image resolution)
        """
        B, C, Hf, Wf = features.shape
        
        # Channel-wise activation magnitude
        activation = features.pow(2).mean(dim=1, keepdim=True)  # [B, 1, Hf, Wf]
        
        # Adaptive thresholding (상위 N%를 foreground로)
        threshold = torch.quantile(
            activation.view(B, -1), self.args.fg_threshold, dim=1
        )
        threshold = threshold.view(B, 1, 1, 1)
        fg_mask = (activation > threshold).float()
        
        # Image resolution으로 upscale
        img_size = self.args.img_size
        fg_mask = F.interpolate(
            fg_mask, size=(img_size, img_size),
            mode='bilinear', align_corners=False
        )
        fg_mask = (fg_mask > 0.5).float()
        
        # Morphological smoothing (PyTorch로 구현)
        # kernel_size는 반드시 홀수 (짝수면 spatial size 변경됨)
        kernel_size = self.args.fg_kernel_size
        if kernel_size % 2 == 0:
            kernel_size += 1
        padding = kernel_size // 2
        # Erosion: 작은 FG 조각 제거
        inv_mask = 1.0 - fg_mask
        inv_mask = F.max_pool2d(inv_mask, kernel_size, stride=1, padding=padding)
        fg_mask = 1.0 - inv_mask
        # Dilation: FG 영역을 다시 팽창
        fg_mask = F.max_pool2d(fg_mask, kernel_size, stride=1, padding=padding)
        
        return fg_mask
    
    def compute_boundary_sharpness(self, fg_mask):
        """
        FG-BG 경계에서의 pixel 차이를 최대화하여 sharp edge를 유도합니다.
        
        내부 smoothing은 없음 - BN loss가 내부 구조를 생성하는 역할을 담당.
        이 loss는 오직 FG-BG 경계의 contrast만 담당합니다.
        
        Args:
            fg_mask: [B, 1, H, W] - binary foreground mask
        Returns:
            sharpness: scalar (높을수록 경계가 sharp)
        """
        B, C, H, W = self.synthetic_images.shape
        fg_c = fg_mask.expand(-1, C, -1, -1)  # [B, C, H, W]
        
        # Horizontal: FG-BG 경계인 pixel 쌍만 선택
        diff_h = self.synthetic_images[:, :, 1:, :] - self.synthetic_images[:, :, :-1, :]
        same_h = fg_c[:, :, 1:, :] * fg_c[:, :, :-1, :] + \
                 (1 - fg_c[:, :, 1:, :]) * (1 - fg_c[:, :, :-1, :])
        boundary_h = 1.0 - same_h  # FG-BG 경계
        
        # Vertical: FG-BG 경계인 pixel 쌍만 선택
        diff_w = self.synthetic_images[:, :, :, 1:] - self.synthetic_images[:, :, :, :-1]
        same_w = fg_c[:, :, :, 1:] * fg_c[:, :, :, :-1] + \
                 (1 - fg_c[:, :, :, 1:]) * (1 - fg_c[:, :, :, :-1])
        boundary_w = 1.0 - same_w
        
        # 경계에서의 pixel 차이 (클수록 sharp)
        sharpness = (diff_h.pow(2) * boundary_h).mean() + \
                    (diff_w.pow(2) * boundary_w).mean()
        
        return sharpness
    
    def _get_shuffle_perm(self, b, num_fg, iteration):
        """
        Batch index b에 대한 shuffle permutation을 반환.
        shuffle_fix_iters > 0이면 해당 횟수 동안 같은 permutation을 재사용.

        Args:
            b: batch index
            num_fg: FG 패치 수
            iteration: 현재 Phase 2 iteration
        Returns:
            perm: [num_fg] permutation tensor
        """
        fix_iters = self.args.shuffle_fix_iters
        if fix_iters <= 0:
            # 매 iteration 랜덤
            return torch.randperm(num_fg)

        # fix_iters마다 새 permutation 생성, 그 사이에는 캐시 재사용
        if not hasattr(self, '_cached_perms'):
            self._cached_perms = {}
            self._cached_perms_iter = -1

        # 새 구간 시작 시 캐시 갱신
        current_group = iteration // fix_iters
        if current_group != self._cached_perms_iter:
            self._cached_perms.clear()
            self._cached_perms_iter = current_group

        # 해당 batch의 permutation이 없으면 생성
        if b not in self._cached_perms or self._cached_perms[b].shape[0] != num_fg:
            self._cached_perms[b] = torch.randperm(num_fg)

        return self._cached_perms[b]

    def create_fg_shuffled_image(self, fg_mask, grid_size=6, iteration=0):
        """
        FG 영역의 패치만 random shuffle한 이미지를 생성합니다.
        Gradient가 원본 pixel로 역전파되도록 torch.cat/indexing만 사용.

        Args:
            fg_mask: [B, 1, H, W] - binary foreground mask
            grid_size: 패치 grid 크기 (기본값: 6 - 6x6 grid)
            iteration: 현재 iteration (permutation 고정 판단용)
        Returns:
            shuffled_images: [B, C, H, W] - FG 패치가 shuffle된 이미지
        """
        B, C, H, W = self.synthetic_images.shape
        ph = H // grid_size  # patch height
        pw = W // grid_size  # patch width
        H_crop = ph * grid_size
        W_crop = pw * grid_size

        shuffled_list = []
        for b in range(B):
            img_b = self.synthetic_images[b]  # [C, H, W]
            fg_b = fg_mask[b, 0]  # [H, W]

            # 패치 추출 (각 패치는 원본의 view -> gradient 유지)
            patches = []
            fg_flags = []
            for i in range(grid_size):
                for j in range(grid_size):
                    patch = img_b[:, i*ph:(i+1)*ph, j*pw:(j+1)*pw]
                    fg_ratio = fg_b[i*ph:(i+1)*ph, j*pw:(j+1)*pw].mean().item()
                    patches.append(patch)
                    fg_flags.append(fg_ratio > 0.5)

            # FG 패치만 shuffle
            fg_indices = [k for k, f in enumerate(fg_flags) if f]
            if len(fg_indices) > 1:
                perm = self._get_shuffle_perm(b, len(fg_indices), iteration)
                shuffled_fg = [patches[fg_indices[p]] for p in perm]
                for k, idx in enumerate(fg_indices):
                    patches[idx] = shuffled_fg[k]

            # 패치 재조합으로 이미지 복원
            rows = []
            for i in range(grid_size):
                row = torch.cat(
                    [patches[i * grid_size + j] for j in range(grid_size)],
                    dim=2  # W 방향 연결
                )
                rows.append(row)
            shuffled_b = torch.cat(rows, dim=1)  # H 방향 연결, [C, H_crop, W_crop]

            # 원본 크기로 복원 (224 % 6 != 0 이므로 222 -> 224 bilinear resize)
            if H_crop != H or W_crop != W:
                shuffled_b = F.interpolate(
                    shuffled_b.unsqueeze(0), size=(H, W),
                    mode='bilinear', align_corners=False
                ).squeeze(0)

            shuffled_list.append(shuffled_b)

        return torch.stack(shuffled_list)
    
    def compute_local_shape_loss(self, fg_mask, grid_size=6, iteration=0):
        """
        Local shape preservation loss.
        FG 패치를 shuffle한 이미지가 Teacher에 의해 올바르게 분류되지 않도록 유도.

        동기: CNN이 객체를 인식할 때 local shape이 중요하다는 연구에 기반.
        FG 패치를 섬어서 local shape을 파괴하면 분류 실패 ->
        원본 이미지는 local shape에 의존해야 함 -> shape 보존

        Returns:
            shape_loss: scalar (negative CE - 최소화 시 CE 최대화)
        """
        # Shuffled 이미지 생성
        shuffled_images = self.create_fg_shuffled_image(fg_mask, grid_size, iteration)
        
        # Teacher forward (BN hooks 간섭 방지)
        self.bn_matcher.clear()
        self.features.clear()
        shuffled_output = self.teacher_model(shuffled_images)
        
        # Shuffled 이미지의 CE를 최대화 (분류 실패 유도)
        # CE gradient = (P-1) ≈ -1로 P가 0에 가까워도 gradient 유지됨
        # (확률 기반은 dP/dz ≈ P ≈ 0으로 gradient 소실)
        shuffle_ce = self.criterion(shuffled_output, self.labels)
        return -shuffle_ce

    def compute_feature_diversity_loss(self, features, fg_mask, grid_size=6):
        """
        Feature Patch Diversity Loss.
        FG 영역 내부의 Feature Patch들이 서로 다른 특징을 갖도록 유도합니다.
        (Cosine Similarity Minimization)
        
        Args:
            features: [B, C, Hf, Wf] (layer2 output)
            fg_mask: [B, 1, H, W] (upscaled mask)
            grid_size: patch grid size
        """
        B, C, Hf, Wf = features.shape
        H, W = fg_mask.shape[2], fg_mask.shape[3]
        
        # 1. Feature Map을 Grid로 Pooling
        # Hf, Wf (28x28) -> grid_size (6x6)
        feat_grid = F.adaptive_avg_pool2d(features, (grid_size, grid_size)) # [B, C, G, G]
        
        # 2. FG Mask도 Grid로 Pooling (Binary -> Ratio)
        mask_grid = F.adaptive_avg_pool2d(fg_mask, (grid_size, grid_size)) # [B, 1, G, G]
        
        loss = 0.0
        count = 0
        
        for b in range(B):
            # 3. FG 영역에 해당하는 Patch만 선택
            # mask_grid > 0.5 인 위치의 feature vector들
            mask_b = mask_grid[b, 0] > 0.5  # [G, G] boolean
            if mask_b.sum() < 2:
                continue  # 비교할 대상이 없으면 pass
                
            # 선택된 feature vectors: [N, C]
            selected_feats = feat_grid[b].permute(1, 2, 0)[mask_b] 
            
            # 4. Vector Normalize
            selected_feats = F.normalize(selected_feats, dim=1)
            
            # 5. Cosine Similarity Matrix: [N, N]
            sim_matrix = torch.mm(selected_feats, selected_feats.t())
            
            # 6. Off-diagonal elements (자기 자신 제외) 평균 최소화
            # Similarity가 낮을수록(=0에 가까울수록) 서로 다름
            # Range: -1 ~ 1. 0이 직교(가장 다름). 
            # 단순히 합을 최소화하면 -1로 가서 반전된 패턴이 될 수 있음.
            # 제곱합 최소화가 가장 안정적 (모두 직교 유도)
            
            n = selected_feats.shape[0]
            off_diag_sum = sim_matrix.pow(2).sum() - n  # 대각성분(1) 제외
            avg_sim = off_diag_sum / (n * (n - 1))
            
            loss += avg_sim
            count += 1
            
        if count > 0:
            return loss / count
        return torch.zeros(1, device=features.device)
    
    # ------------------------------------------------------------------
    # Main Optimization Loop
    # ------------------------------------------------------------------
    
    def optimize(self):
        """전체 최적화 루프: Phase 1 -> Phase 2 자동 전환."""
        args = self.args
        
        # 이미지 초기화
        self.synthetic_images, self.labels = self._init_images()
        
        # Optimizer (이미지 pixel 직접 최적화)
        self.optimizer = torch.optim.Adam(
            [self.synthetic_images], lr=args.lr
        )
        
        print(f"\n{'=' * 70}")
        print(f"  Phase 1: Teacher Activation Warm-up")
        print(f"  Iterations: 0 ~ {args.phase1_iters}")
        print(f"  lambda_onehot={args.lambda_onehot}, lambda_bn={args.lambda_bn}")
        print(f"{'=' * 70}\n")
        
        loss_history = []
        start_time = time.time()
        
        for iteration in range(args.num_iterations):
            # Phase 전환
            if iteration == args.phase1_iters:
                elapsed = time.time() - start_time
                print(f"\n{'=' * 70}")
                print(f"  Phase 2: Foreground-Background Separation")
                print(f"  Iterations: {args.phase1_iters} ~ {args.num_iterations}")
                lambda_bn_p2 = args.lambda_bn_phase2 if args.lambda_bn_phase2 is not None else args.lambda_bn
                print(f"  lambda_bn_phase2={lambda_bn_p2}, lambda_boundary={args.lambda_boundary}")
                print(f"  Phase 1 소요 시간: {elapsed:.1f}s")
                print(f"{'=' * 70}\n")
                
                # Phase 1 종료 시 중간 결과 저장
                self._save_images(
                    os.path.join(args.output_dir, 'phase1', 'phase1_result.png')
                )
                
                # Optimizer 리셋 (pixel 값 유지, Adam momentum/variance만 초기화)
                if args.reset_optimizer:
                    lr_p2 = args.lr_phase2 if args.lr_phase2 is not None else args.lr
                    self.optimizer = torch.optim.Adam(
                        [self.synthetic_images], lr=lr_p2
                    )
                    print(f"  Optimizer 리셋 완료 (lr={lr_p2})")

                # Phase 2용 FG mask를 한 번 계산하고 고정
                with torch.no_grad():
                    self.features.clear()
                    self.teacher_model(self.synthetic_images)
                    features = self.features.get('layer2', None)
                    if features is not None:
                        self.fixed_fg_mask = self.compute_foreground_mask(features)
                        fg_ratio = self.fixed_fg_mask.mean().item() * 100
                        print(f"  FG mask 고정 완료 (FG: {fg_ratio:.1f}%)")
                    else:
                        # Fallback: 중앙 원형 mask
                        H, W = args.img_size, args.img_size
                        y = torch.linspace(-1, 1, H, device=self.device)
                        x = torch.linspace(-1, 1, W, device=self.device)
                        yy, xx = torch.meshgrid(y, x, indexing='ij')
                        self.fixed_fg_mask = ((xx**2 + yy**2) < 0.5**2).float()
                        self.fixed_fg_mask = self.fixed_fg_mask.view(1, 1, H, W).expand(args.batch_size, -1, -1, -1)
                        print(f"  FG mask fallback: 중앙 원형 사용")
            
            # Phase별 업데이트
            if iteration < args.phase1_iters:
                metrics = self.phase1_update(iteration)
                metrics['phase'] = 1
            else:
                metrics = self.phase2_update(iteration)
                metrics['phase'] = 2
            
            metrics['iteration'] = iteration
            loss_history.append(metrics)
            
            # 시각화 저장 (Phase 2에서만)
            if (iteration >= args.phase1_iters and 
                iteration % args.vis_interval == 0 and
                iteration > args.phase1_iters):
                self._save_visualization(iteration)
        
        # 최종 결과 저장
        elapsed = time.time() - start_time
        print(f"\n{'=' * 70}")
        print(f"  최적화 완료! 총 소요 시간: {elapsed:.1f}s")
        print(f"{'=' * 70}")
        
        self._save_final_results()
        self._save_loss_history(loss_history)
        
        return loss_history
    
    # ------------------------------------------------------------------
    # 저장 관련 함수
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
    
    def _save_images(self, save_path, nrow=8):
        """현재 합성 이미지를 그리드로 저장."""
        images = self._normalize_for_save(self.synthetic_images)
        save_image(images, save_path, nrow=nrow, padding=2)
        print(f"  -> 이미지 저장: {save_path}")
    
    def _save_visualization(self, iteration):
        """Phase 2에서 foreground mask overlay를 시각화 저장."""
        vis_dir = os.path.join(self.args.output_dir, 'visualization')
        
        # Phase 2에서 고정된 mask 사용
        fg_mask = self.fixed_fg_mask
        
        # 현재 이미지 저장
        self._save_images(os.path.join(vis_dir, f'iter_{iteration:05d}.png'))
        
        # Foreground mask 저장
        fg_img = fg_mask[:8].cpu()
        save_image(fg_img, os.path.join(vis_dir, f'fg_mask_{iteration:05d}.png'),
                   nrow=8, padding=2)
        
        # FG overlay 저장
        self._save_fg_overlay(
            fg_mask, iteration,
            os.path.join(vis_dir, f'fg_overlay_{iteration:05d}.png')
        )
    
    def _save_fg_overlay(self, fg_mask, iteration, save_path):
        """
        Foreground mask를 이미지 위에 overlay로 시각화하여 저장.
        모든 배치 이미지를 그리드로 저장합니다.
        
        Args:
            fg_mask: [B, 1, H, W] tensor (0 or 1)
        """
        images = self._normalize_for_save(self.synthetic_images)  # [B, 3, H, W]
        fg_mask = fg_mask.cpu()  # [B, 1, H, W]
        
        # Red overlay for FG (R채널 강화, G/B채널 약화)
        # alpha blending: 0.7 * image + 0.3 * mask_color
        
        overlay_images = images.clone()
        
        # FG 영역: 붉은색 틴트 (1.0, 0.2, 0.2)
        # mask가 1인 영역에 대해:
        # R = 0.7*img + 0.3*1.0
        # G = 0.7*img + 0.3*0.2
        # B = 0.7*img + 0.3*0.2
        
        alpha = 0.3
        # FG 마스크가 1인 부분
        fg_idx = fg_mask.expand_as(images) > 0.5
        
        overlay_images[fg_idx] = overlay_images[fg_idx] * (1 - alpha)
        # R channel add
        overlay_images[:, 0:1][fg_mask > 0.5] += alpha * 1.0
        # G/B channel add (약하게)
        overlay_images[:, 1:2][fg_mask > 0.5] += alpha * 0.2
        overlay_images[:, 2:3][fg_mask > 0.5] += alpha * 0.2
        
        # BG 영역: 푸른색 틴트 (0.2, 0.2, 1.0)
        bg_mask = 1.0 - fg_mask
        bg_idx = bg_mask.expand_as(images) > 0.5
        
        overlay_images[bg_idx] = overlay_images[bg_idx] * (1 - alpha)
        overlay_images[:, 0:1][bg_mask > 0.5] += alpha * 0.2
        overlay_images[:, 1:2][bg_mask > 0.5] += alpha * 0.2
        overlay_images[:, 2:3][bg_mask > 0.5] += alpha * 1.0
        
        save_image(overlay_images.clamp(0, 1), save_path, nrow=8, padding=2)
        print(f"  -> FG Overlay 저장: {save_path}")
    
    def _save_final_results(self):
        """최종 합성 이미지를 개별 PNG 및 그리드로 저장."""
        args = self.args
        final_dir = os.path.join(args.output_dir, 'phase2')
        
        # 그리드 저장
        self._save_images(os.path.join(final_dir, 'final_grid.png'))
        
        # 개별 PNG 저장
        images = self._normalize_for_save(self.synthetic_images)
        labels_np = self.labels.cpu().numpy()
        
        for i in range(images.shape[0]):
            filename = f"synthetic_class{labels_np[i]:04d}_img{i:04d}.png"
            filepath = os.path.join(final_dir, filename)
            save_image(images[i], filepath)
        
        print(f"  -> 최종 이미지 {images.shape[0]}장 저장: {final_dir}")
    
    def _save_loss_history(self, loss_history):
        """Loss history를 텍스트 파일로 저장."""
        loss_path = os.path.join(self.args.output_dir, 'loss_history.txt')
        with open(loss_path, 'w') as f:
            f.write("iteration\tphase\ttotal\tbn\n")
            for m in loss_history:
                f.write(f"{m['iteration']}\t{m['phase']}\t"
                        f"{m['total']:.6f}\t{m['bn']:.6f}\n")
        print(f"  -> Loss history 저장: {loss_path}")


# ==============================================================================
# Main
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-Phase Region-based Synthetic Image Generator",
    )
    
    # 기본 설정
    parser.add_argument('--model_name', type=str, default='resnet50',
                        help='Teacher model 이름 (기본값: resnet50)')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--output_dir', type=str, default='./synthetic_v2_output',
                        help='출력 디렉토리')
    
    # 이미지 설정
    parser.add_argument('--num_classes', type=int, default=1000)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--channels', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=64,
                        help='직접 pixel 최적화할 이미지 수 (기본값: 256)')
    
    # 최적화 설정
    parser.add_argument('--lr', type=float, default=0.001,
                        help='이미지 pixel 최적화 learning rate (기본값: 0.01)')
    parser.add_argument('--num_iterations', type=int, default=5000,
                        help='총 iteration 수 (기본값: 1000)')
    parser.add_argument('--phase1_iters', type=int, default=1000,
                        help='Phase 1 iteration 수 (기본값: 300)')
    
    # Feature 설정
    parser.add_argument('--feature_layer', type=str, default='features.stage2',
                        help='Feature extraction layer')
    
    # Phase 1 Loss weights
    parser.add_argument('--lambda_onehot', type=float, default=0.05,
                        help='OneHot(classification) loss weight (기본값: 0.05). '
                             '너무 크면 adversarial pattern 생성, 낮추면 BN에 집중')
    parser.add_argument('--lambda_bn', type=float, default=5.0,
                        help='Phase 1 BN statistics matching loss weight (기본값: 5.0). '
                             'BN 수렴이 이미지 품질에 핵심적')
    parser.add_argument('--lambda_bn_phase2', type=float, default=None,
                        help='Phase 2 BN loss weight (기본값: None → --lambda_bn 값 사용). '
                             'Phase 2에서는 BN이 이미 수렴된 상태이므로 drift 방지 역할. '
                             '1.0~3.0 권장 (너무 크면 shape loss를 압도)')
    parser.add_argument('--lambda_compact', type=float, default=0.1,
                        help='Compact loss weight (기본값: 0.1). '
                             'FG activation을 한 곳에 뭉치도록 유도')
    parser.add_argument('--lambda_tv', type=float, default=0.5,
                        help='Total Variation loss weight (기본값: 0.5). '
                             'High-frequency noise를 억제하여 smooth한 이미지 유도')
    parser.add_argument('--target_var', type=float, default=1.0,
                        help='Hard Rescaling target variance (기본값: 1.0). '
                             'TV loss로 인한 contrast 소실 방지. 0으로 설정 시 비활성화')
    
    # Phase 2 설정 (Foreground-Background 분리)
    parser.add_argument('--fg_threshold', type=float, default=0.7,
                        help='Foreground activation threshold quantile (기본값: 0.5). '
                             '상위 N%%를 foreground로 판단')
    parser.add_argument('--lambda_boundary', type=float, default=0.0,
                        help='Boundary sharpness weight (기본값: 0.5). '
                             'FG-BG 경계의 contrast 강도')
    parser.add_argument('--lambda_shape', type=float, default=0.01,
                        help='Shape loss weight (기본값: 0.01). '
                             'FG 패치 shuffle 시 분류 실패 유도 강도. '
                             'CE 기반이므로 값이 클 수 있어 작은 weight 사용')
    parser.add_argument('--lambda_diversity', type=float, default=1.0,
                        help='Feature diversity loss weight (기본값: 1.0). '
                             'FG 패치 간 유사도를 낮춰 diversity 증가')
    parser.add_argument('--shape_grid_size', type=int, default=6,
                        help='Shape loss의 패치 grid 크기 (기본값: 6 = 6x6 grid)')
    parser.add_argument('--fg_kernel_size', type=int, default=14, help='FG kernel size')

    # Phase 2 최적화 설정
    parser.add_argument('--reset_optimizer', action='store_true',
                        help='Phase 2 시작 시 optimizer 상태(momentum/variance) 초기화. '
                             'Pixel 값은 유지되고 Adam 내부 상태만 리셋됨')
    parser.add_argument('--lr_phase2', type=float, default=None,
                        help='Phase 2 learning rate (기본값: None → --lr 값 사용). '
                             '--reset_optimizer와 함께 사용하여 Phase 2에서 다른 lr 적용 가능')
    parser.add_argument('--shuffle_fix_iters', type=int, default=0,
                        help='Shuffle permutation 고정 iteration 수 (기본값: 0 = 매 iteration 랜덤). '
                             '양수로 설정 시 해당 횟수 동안 같은 permutation 유지하여 gradient 상쇄 방지')

    # 로깅 설정
    parser.add_argument('--log_interval', type=int, default=10,
                        help='로그 출력 주기 (기본값: 10)')
    parser.add_argument('--vis_interval', type=int, default=100,
                        help='시각화 저장 주기 (기본값: 100)')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    generator = TwoPhaseGenerator(args)
    loss_history = generator.optimize()
    
    print(f"\n  완료! 결과는 {args.output_dir} 에 저장되었습니다.")

if __name__ == '__main__':
    main()
