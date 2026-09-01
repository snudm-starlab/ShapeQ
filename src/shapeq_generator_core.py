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
# Shape Shuffle Loss Helper
# ==============================================================================

def patch_shuffle(images, patch_size=4, generator=None):
    """
    Differentiable patch shuffle 함수.
    이미지를 non-overlapping 패치로 분할 후 무작위 셔플하여 재구성.

    Args:
        images: (B, C, H, W) 텐서
        patch_size: 패치 크기 (기본값 4)
        generator: optional RNG stream (main jitter와 독립적인 A/B 비교용)
    Returns:
        셔플된 이미지 (B, C, H, W)
    """
    B, C, H, W = images.shape
    assert H % patch_size == 0 and W % patch_size == 0, \
        f"Image size ({H}x{W}) must be divisible by patch_size ({patch_size})"

    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    num_patches = num_patches_h * num_patches_w

    # 패치로 분할: (B, C, num_patches_h, patch_size, num_patches_w, patch_size)
    patches = images.view(B, C, num_patches_h, patch_size, num_patches_w, patch_size)
    # (B, C, num_patches_h, num_patches_w, patch_size, patch_size)로 변환
    patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
    # (B, C, num_patches, patch_size, patch_size)로 reshape
    patches = patches.view(B, C, num_patches, patch_size, patch_size)

    # 패치 순서 셔플 (배치 내 동일한 셔플 순서 적용)
    idx = torch.randperm(
        num_patches, device=images.device, generator=generator)
    patches = patches[:, :, idx, :, :]

    # 다시 이미지로 재구성
    patches = patches.view(B, C, num_patches_h, num_patches_w, patch_size, patch_size)
    patches = patches.permute(0, 1, 2, 4, 3, 5).contiguous()
    shuffled = patches.view(B, C, H, W)

    return shuffled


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
        self.enabled = True
        self.mse_loss = nn.MSELoss()
        self._register_hooks()

    def _register_hooks(self, verbose=True):
        hook_count = 0
        for name, m in self.teacher_model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                hook = m.register_forward_hook(self._hook_fn_forward)
                self.hooks.append(hook)
                hook_count += 1
        if verbose:
            print(f"  [BNStatisticsMatcher] {hook_count}개의 BatchNorm2d layer에 hook 등록")

    def _hook_fn_forward(self, module, _input, output):
        if not self.enabled:
            return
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

        # Dataset-specific normalization constants
        if args.dataset == 'cifar10':
            norm_mean = [0.49139968, 0.48215827, 0.44653124]
            norm_std = [0.24703233, 0.24348505, 0.26158768]
        elif args.dataset == 'cifar100':
            norm_mean = [0.50705882, 0.48666667, 0.44078431]
            norm_std = [0.26745098, 0.25568627, 0.27607843]
        else:  # ImageNet
            norm_mean = [0.485, 0.456, 0.406]
            norm_std = [0.229, 0.224, 0.225]
        # shape: (1, 3, 1, 1) for broadcasting
        self.norm_mean = torch.tensor(norm_mean, device=self.device).view(1, 3, 1, 1)
        self.norm_std = torch.tensor(norm_std, device=self.device).view(1, 3, 1, 1)

        # Stage 설정 구성
        self.stages = self._build_stages(args)

        print(f"{'=' * 70}")
        print(f"  Coarse-to-Fine Synthetic Image Generator")
        print(f"  Device: {self.device}")
        print(f"{'=' * 70}")
        print(f"  [Model]")
        print(f"    model_name     = {args.model_name}")
        print(f"    dataset        = {args.dataset}")
        print(f"    num_classes    = {args.num_classes}")
        print(f"    img_size       = {args.img_size}")
        print(f"  [Data]")
        print(f"    batch_size     = {args.batch_size}")
        print(f"    total_images   = {args.total_images}")
        print(f"  [Stages]")
        print(f"    resolutions    = {args.resolutions}")
        print(f"    iters_per_stage= {args.iters_per_stage}")
        print(f"    stages         = {self.stages}")
        print(f"    transition_noise = {args.stage_transition_noise}")
        print(f"  [Optimizer]")
        print(f"    lr             = {args.lr}")
        print(f"    lr_schedule    = {args.lr_schedule}")
        print(f"    lr_min_ratio   = {args.lr_min_ratio}")
        print(f"    bn_patience    = {args.bn_patience}")
        print(f"  [Loss Weights]")
        print(f"    lambda_onehot  = {args.lambda_onehot}")
        print(f"    lambda_bn      = {args.lambda_bn}")
        print(f"    lambda_tv      = {args.lambda_tv}")
        print(f"    lambda_cam     = {args.lambda_cam}")
        print(f"    lambda_cam_compact = {args.lambda_cam_compact}")
        print(f"    lambda_edge    = {args.lambda_edge}")
        print(f"    lambda_l2      = {args.lambda_l2}")
        print(f"  [Shape Shuffle Loss]")
        print(f"    use_shape_shuffle = {args.use_shape_shuffle}")
        print(f"    lambda_shape   = {args.lambda_shape}")
        print(f"    patch_size     = {args.patch_size}")
        print(f"  [Loss Targets]")
        print(f"    cam_target_entropy  = {args.cam_target_entropy}")
        print(f"    edge_target_entropy = {args.edge_target_entropy}")
        print(f"  [CAM-guided Adversarial Erasing]")
        print(f"    use_cam_erasing   = {args.use_cam_erasing}")
        print(f"    lambda_adv_erase  = {args.lambda_adv_erase}")
        print(f"    cam_erase_ratio   = {args.cam_erase_ratio}")
        print(f"  [Regularization]")
        print(f"    input_normalize = {not args.no_input_normalize}")
        if not args.no_input_normalize:
            print(f"    norm_mean      = {self.norm_mean.flatten().tolist()}")
            print(f"    norm_std       = {self.norm_std.flatten().tolist()}")
        else:
            print(f"    tanh_scale     = {args.tanh_scale}")
        print(f"    jitter_padding = {args.jitter_padding}")
        print(f"  [Logging]")
        print(f"    log_interval   = {args.log_interval}")
        print(f"    vis_interval   = {args.vis_interval}")
        print(f"    output_dir     = {args.output_dir}")
        print(f"{'=' * 70}")

        # 1. Teacher model 로드
        print(f"\n[1/2] Teacher model 로드: {args.model_name}")
        self.teacher_model = self._load_teacher_model()

        # 2. BN Statistics Matcher 초기화
        print(f"\n[2/3] BN Statistics Matcher 초기화")
        self.bn_matcher = BNStatisticsMatcher(self.teacher_model)

        # 3. CAM Compactness 설정
        print(f"\n[3/3] CAM Compactness 설정")
        self._setup_cam()

        # Loss 함수
        self.criterion = nn.CrossEntropyLoss().to(self.device)

        # 시각화/검증용 버퍼 (erasing run에서만 채워짐)
        self._last_erased_image = None
        self._last_erase_mask = None
        # erased-path jitter 전용 generator (seed 고정 시 _set_seed에서 생성).
        # None이면 전역 RNG 사용(기존 동작 유지).
        self._erase_jitter_gen = None
        # Optional structural loss가 main-path jitter RNG를 바꾸지 않도록 분리.
        self._shape_shuffle_gen = None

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

    def _random_jitter(self, images, padding=4, generator=None):
        """Input jittering (Translation invariance & Robustness).

        generator를 넘기면 전역 RNG 대신 해당 generator에서 offset을 뽑는다.
        erasing run의 erased-path jitter를 별도 generator로 분리하여,
        main-path의 전역 RNG 시퀀스가 erasing on/off와 무관하게 동일하도록 만든다
        (A/B 비교의 공정성).
        """
        B, C, H, W = images.shape
        padded = F.pad(images, (padding, padding, padding, padding), mode='reflect')

        top = torch.randint(0, 2 * padding, (B,), device=images.device,
                            generator=generator)
        left = torch.randint(0, 2 * padding, (B,), device=images.device,
                             generator=generator)

        jittered_list = []
        for i in range(B):
            t, l = top[i], left[i]
            jittered_list.append(padded[i:i+1, :, t:t+H, l:l+W])

        return torch.cat(jittered_list, dim=0)

    def _latent_to_image(self, latent):
        """
        Latent를 img_size 이미지로 변환합니다.

        [input_normalize 모드 (기본값)]
          1. tanh → (-1, +1)
          2. [0, 1] 범위로 변환 (픽셀 공간)
          3. Dataset normalization: (pixel - mean) / std
          → Teacher가 기대하는 입력 분포로 매핑되어
            자연스러운 색상 분포의 이미지가 생성됩니다.

        [no_input_normalize 모드 (--no_input_normalize)]
          기존 방식: tanh_scale * tanh(latent)을 teacher에 직접 입력.
        """
        if self.args.no_input_normalize:
            # 기존 방식: tanh_scale * tanh(latent) 직접 사용
            image = self.args.tanh_scale * torch.tanh(latent)
            img_size = self.args.img_size
            if image.shape[2] == img_size and image.shape[3] == img_size:
                return image
            return F.interpolate(image, size=img_size, mode='bilinear',
                                 align_corners=False)

        # 정규화 모드: tanh → [0,1] → dataset normalization
        pixel = (torch.tanh(latent) + 1.0) / 2.0  # [0, 1] 범위

        img_size = self.args.img_size
        if pixel.shape[2] != img_size or pixel.shape[3] != img_size:
            pixel = F.interpolate(pixel, size=img_size, mode='bilinear',
                                  align_corners=False)

        # Teacher가 기대하는 정규화 적용
        image = (pixel - self.norm_mean) / self.norm_std
        return image

    def _setup_cam(self):
        """CAM compactness 계산을 위한 hook과 FC weights 설정."""
        # 마지막 Conv2d layer에 hook 등록 (feature map 캡처)
        self._cam_features = None
        last_conv = None
        last_conv_name = None
        for name, m in self.teacher_model.named_modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
                last_conv_name = name

        def cam_hook(module, input, output):
            self._cam_features = output
        last_conv.register_forward_hook(cam_hook)

        # FC layer weights 참조
        fc_layer = None
        for name, m in self.teacher_model.named_modules():
            if isinstance(m, nn.Linear):
                fc_layer = m
        self._fc_weights = fc_layer.weight  # [num_classes, channels]

        print(f"  CAM hook: last conv = {last_conv_name}")
        print(f"  FC weights shape: {self._fc_weights.shape}")

    def compute_cam_compactness_loss(self, labels):
        """
        CAM의 spatial compactness를 측정 (margin 방식).

        Teacher forward 후에 호출 (self._cam_features가 채워진 상태).
        CAM = FC_weights[label] * feature_map -> class별 spatial heatmap.
        이 heatmap의 spatial entropy가 target 이상이면 loss > 0,
        target 이하이면 loss = 0 (충분히 집중됨).

        7x7 heatmap 기준:
            entropy = 0    -> 1개 위치만 활성 (비현실적)
            entropy ~ 2.5  -> 약 12개 위치 활성 (적정 객체 크기)
            entropy = 3.89 -> 49개 전부 균등 (흩어진 components)

        Returns:
            cam_loss: max(0, entropy - target_entropy)의 batch 평균
        """
        features = self._cam_features  # [B, C, H, W], e.g., [B, 2048, 7, 7]
        B = features.shape[0]

        # Class-specific weights from FC layer
        weights = self._fc_weights[labels]  # [B, C]

        # CAM = weighted channel sum
        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, H, W]
        cam = F.relu(cam)  # positive contributions only

        # Normalize to spatial probability distribution
        cam_flat = cam.view(B, -1)  # [B, H*W]
        cam_prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)

        # Spatial entropy: high = spread out, low = concentrated
        entropy = -(cam_prob * torch.log(cam_prob + 1e-8)).sum(dim=1)  # [B]
        self._last_cam_entropy = entropy.mean().item()

        # Margin: entropy가 target 이하이면 loss = 0
        cam_loss = torch.clamp(entropy - self.args.cam_target_entropy, min=0)

        return cam_loss.mean()

    def compute_cam_compact_loss(self, labels):
        """
        CAM heatmap의 무게중심 대비 분산을 최소화.

        CAM entropy는 활성 위치의 "개수"만 제한하고, 그 위치들이
        공간적으로 붙어있는지 흩어져있는지는 구분하지 못한다.
        이 loss는 CAM heatmap을 확률 분포로 보고 무게중심 대비
        가중 분산을 계산하여, 활성이 한 곳에 뭉치도록 유도한다.

        CAM entropy와의 역할 분담:
            - CAM entropy: 활성 위치 개수 제한 + margin으로 과집중 방지
            - CAM compact: 활성 위치들이 공간적으로 모이도록 강제

        Returns:
            cam_compact_loss: scalar
        """
        features = self._cam_features  # [B, C, H, W]
        B, _, H, W = features.shape
        weights = self._fc_weights[labels]  # [B, C]

        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, H, W]
        cam = F.relu(cam)

        # CAM을 확률 분포로 정규화
        cam_flat = cam.view(B, -1)  # [B, H*W]
        cam_prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)
        cam_prob = cam_prob.view(B, H, W)  # [B, H, W]

        # 좌표 grid 생성 (0~1 정규화)
        coords_y = torch.linspace(0, 1, H, device=features.device).view(1, H, 1).expand(B, H, W)
        coords_x = torch.linspace(0, 1, W, device=features.device).view(1, 1, W).expand(B, H, W)

        # 무게중심 계산
        center_y = (coords_y * cam_prob).sum(dim=[1, 2], keepdim=True)  # [B, 1, 1]
        center_x = (coords_x * cam_prob).sum(dim=[1, 2], keepdim=True)  # [B, 1, 1]

        # 무게중심 대비 가중 분산
        dist_sq = (coords_y - center_y).pow(2) + (coords_x - center_x).pow(2)  # [B, H, W]
        compact_loss = (cam_prob * dist_sq).sum(dim=[1, 2])  # [B]

        return compact_loss.mean()

    def _get_cam_heatmap(self, labels):
        """
        현재 캡처된 feature map으로부터 CAM heatmap을 계산한다.
        Teacher forward 후에 호출해야 한다.

        Returns:
            cam: [B, H_feat, W_feat] (e.g., [B, 7, 7])
        """
        features = self._cam_features  # [B, C, H, W]
        weights = self._fc_weights[labels]  # [B, C]
        cam = (features * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, H, W]
        cam = F.relu(cam)
        return cam

    def cam_guided_erasing(self, image, cam, erase_ratio):
        """
        CAM 활성화가 높은 영역을 마스킹하여 adversarial erasing을 수행한다.

        Discriminative한 부분을 제거하면 나머지만으로 분류해야 하므로,
        객체의 다양한 부위를 생성하도록 유도한다.

        마스킹된 영역은 0이 아닌 channel-wise mean으로 채운다.
        0으로 채우면 Conv 경계에서 극단적 gradient가 발생하여 NaN의 원인이 된다.

        Args:
            image: [B, 3, H, W] - 현재 생성 이미지
            cam: [B, H_feat, W_feat] - CAM heatmap (e.g., 7x7)
            erase_ratio: 마스킹할 비율 (0~1)

        Returns:
            erased_image: [B, 3, H, W] - CAM 활성 영역이 mean으로 채워진 이미지
        """
        B, C, H, W = image.shape

        # CAM을 이미지 해상도로 upsample
        cam_up = F.interpolate(
            cam.detach().unsqueeze(1), size=(H, W),
            mode='bilinear', align_corners=False
        ).squeeze(1)  # [B, H, W]

        # 상위 erase_ratio 만큼의 영역을 마스킹
        cam_flat = cam_up.view(B, -1)  # [B, H*W]
        k = int(H * W * erase_ratio)
        k = max(k, 1)
        # 하위 (1-erase_ratio) 번째 값 = 상위 erase_ratio의 경계
        threshold = cam_flat.kthvalue(H * W - k, dim=1).values  # [B]

        # 활성화가 threshold 이상인 곳 = 마스킹 대상
        mask = (cam_up < threshold.view(B, 1, 1)).float()  # [B, H, W]
        mask = mask.unsqueeze(1)  # [B, 1, H, W]

        # 마스킹 영역을 channel-wise mean으로 채움 (0 대신)
        # 급격한 0 boundary에서의 gradient explosion 방지
        ch_mean = image.detach().mean(dim=[2, 3], keepdim=True)  # [B, 3, 1, 1]
        fill = ch_mean.expand_as(image)

        # 시각화/검증용: 이번 step에 어떤 영역을 가렸는지 기록 (1=유지, 0=가림)
        self._last_erase_mask = mask.detach()

        return image * mask + fill * (1 - mask)  # [B, 3, H, W]

    def compute_edge_concentration_loss(self, image):
        """
        이미지 edge의 spatial concentration을 측정.

        Edge magnitude의 spatial entropy를 계산:
            - entropy 높음 → edge가 이미지 전체에 흩어져 있음 (texture/noise)
            - entropy 낮음 → edge가 특정 위치에 집중됨 (contour/boundary)

        TV loss와의 차이:
            - TV: edge 자체를 줄임 (전체 smooth)
            - Edge concentration: edge는 허용하되 한 곳에 모이도록 유도

        Args:
            image: [B, 3, H, W] - 현재 생성 이미지

        Returns:
            edge_conc_loss: margin 적용된 entropy (scalar)
        """
        # 인접 픽셀 차이로 edge magnitude 계산 (채널 평균)
        dx = (image[:, :, :, 1:] - image[:, :, :, :-1]).pow(2).mean(dim=1)  # [B, H, W-1]
        dy = (image[:, :, 1:, :] - image[:, :, :-1, :]).pow(2).mean(dim=1)  # [B, H-1, W]

        # 크기 맞추기 (H-1, W-1)
        dx = dx[:, :-1, :]   # [B, H-1, W-1]
        dy = dy[:, :, :-1]   # [B, H-1, W-1]

        edge_mag = dx + dy  # [B, H-1, W-1], sqrt 생략 (확률 분포에서 상대 비율만 필요)

        # Spatial probability distribution
        B = edge_mag.shape[0]
        edge_flat = edge_mag.view(B, -1)  # [B, N]
        edge_prob = edge_flat / (edge_flat.sum(dim=1, keepdim=True) + 1e-8)

        # Spatial entropy
        entropy = -(edge_prob * torch.log(edge_prob + 1e-8)).sum(dim=1)  # [B]
        self._last_edge_entropy = entropy.mean().item()

        # Margin: entropy가 target 이하이면 loss = 0
        edge_loss = torch.clamp(entropy - self.args.edge_target_entropy, min=0)

        return edge_loss.mean()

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

        cam_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam > 0:
            cam_loss = self.compute_cam_compactness_loss(labels)

        cam_compact_loss = torch.zeros(1, device=self.device)
        if args.lambda_cam_compact > 0:
            cam_compact_loss = self.compute_cam_compact_loss(labels)

        edge_loss = torch.zeros(1, device=self.device)
        if args.lambda_edge > 0:
            edge_loss = self.compute_edge_concentration_loss(image)

        # L2 regularization: latent 값이 커지는 것을 억제하여 tanh 포화 방지
        l2_loss = latent.pow(2).mean()

        # ── Backward pass 1: main losses (단일 teacher forward graph) ──
        main_loss = (args.lambda_onehot * onehot_loss
                     + args.lambda_bn * bn_loss
                     + args.lambda_tv * tv_loss
                     + args.lambda_cam * cam_loss
                     + args.lambda_cam_compact * cam_compact_loss
                     + args.lambda_edge * edge_loss
                     + args.lambda_l2 * l2_loss)

        main_loss.backward()

        # ── Backward pass 2: Shape Shuffle Loss (독립 graph) ──
        # 셔플된 이미지에 대한 teacher confidence를 최소화하여
        # 공간적으로 응집된 객체 형성을 유도.
        shape_loss = torch.zeros(1, device=self.device)
        if args.use_shape_shuffle and args.lambda_shape > 0:
            image_shuffle = self._latent_to_image(latent)
            shuffled = patch_shuffle(image_shuffle, patch_size=args.patch_size)

            self.bn_matcher.enabled = False
            output_shuffled = self.teacher_model(shuffled)
            self.bn_matcher.enabled = True

            # 셔플된 이미지의 max confidence를 최소화
            shape_loss = F.softmax(output_shuffled, dim=1).max(1)[0].mean()
            (args.lambda_shape * shape_loss).backward()

        # ── Backward pass 3: CAM-guided adversarial erasing (독립 graph) ──
        # 별도의 latent→image→teacher forward를 구성하여 gradient 분리.
        # 단일 graph에 teacher 2회 forward를 넣으면 mask 경계의 불연속
        # gradient가 깊은 네트워크를 역전파하며 폭발 → NaN의 근본 원인이었음.
        adv_erase_loss = torch.zeros(1, device=self.device)
        if args.use_cam_erasing and args.lambda_adv_erase > 0:
            cam_heatmap = self._get_cam_heatmap(labels)

            # 새로운 computation graph에서 image 재생성
            image2 = self._latent_to_image(latent)
            erased_image = self.cam_guided_erasing(
                image2, cam_heatmap, erase_ratio=args.cam_erase_ratio
            )
            # 시각화/검증용: 가린 이미지를 기록 (jitter 적용 전)
            if getattr(args, 'save_cam_vis', False):
                self._last_erased_image = erased_image.detach()
            # erased-path jitter는 전용 generator에서 뽑아 전역 RNG를 건드리지 않는다
            # (main-path RNG가 erasing on/off와 무관하게 동일하도록 → 공정한 A/B)
            erased_aug = self._random_jitter(
                erased_image, padding=args.jitter_padding,
                generator=self._erase_jitter_gen
            )

            # BN 수집 비활성화: erased image의 비정상적 statistics 방지
            self.bn_matcher.enabled = False
            output_erased = self.teacher_model(erased_aug)
            self.bn_matcher.enabled = True

            adv_erase_loss = self.criterion(output_erased, labels)
            (args.lambda_adv_erase * adv_erase_loss).backward()

        total_loss = (main_loss.detach()
                      + args.lambda_shape * shape_loss.detach()
                      + args.lambda_adv_erase * adv_erase_loss.detach())

        # Gradient clipping (NaN-safe)
        grad_norm = 0.0
        if latent.grad is not None:
            grad_norm = latent.grad.norm().item()
            if not np.isfinite(grad_norm):
                # NaN/Inf gradient → 이번 step을 버림
                latent.grad.zero_()
                grad_norm = 0.0
            elif grad_norm > 1.0:
                latent.grad.mul_(1.0 / grad_norm)

        optimizer.step()

        # tanh가 soft clamp 역할을 하므로 별도의 clamp/rescaling 불필요

        # 로깅
        if iteration % args.log_interval == 0:
            gt = labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output.data.cpu().numpy(), axis=1) == gt)
            adv_erase_str = ""
            if args.use_cam_erasing and args.lambda_adv_erase > 0:
                adv_erase_str = f"AdvErase: {adv_erase_loss.item():.4f} | "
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
        }

    # ------------------------------------------------------------------
    # Main Optimization Loop
    # ------------------------------------------------------------------

    def _set_seed(self, seed):
        """모든 RNG(seed) 고정. A/B 실험에서 두 run의 초기 조건을 일치시킨다.

        cudnn deterministic까지 켜서 conv 연산의 비결정성도 최대한 제거한다
        (속도는 다소 느려지지만, erasing 외 변수를 통제하기 위함).
        """
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        # erased-path 전용 generator도 결정적으로 초기화 (전역 RNG와 분리)
        self._erase_jitter_gen = torch.Generator(device=self.device)
        self._erase_jitter_gen.manual_seed(seed + 10007)  # 전역과 다른 stream
        self._shape_shuffle_gen = torch.Generator(device=self.device)
        self._shape_shuffle_gen.manual_seed(seed + 30011)
        print(f"  [Seed] 모든 RNG seed 고정: {seed} (cudnn.deterministic=True)")

    def _create_labels(self, batch_idx):
        """Create one batch of labels.

        Subclasses may override this hook to provide a deterministic schedule.
        The default preserves the original fixed-class/random behavior.
        """
        args = self.args
        if args.target_class >= 0:
            return torch.full(
                (args.batch_size,), args.target_class,
                dtype=torch.long, device=self.device)
        return torch.randint(
            0, args.num_classes, (args.batch_size,), device=self.device)

    def _on_stage_end(self, latent, labels, stage_idx, resolution):
        """Stage transition 직전 subclass가 상태를 고정할 수 있는 hook."""
        return None

    def _on_optimization_end(self, latent, labels, batch_idx):
        """최종 저장 직전 subclass가 선택적 후처리를 수행하는 hook."""
        return None

    def optimize(self, batch_idx=0):
        """
        Coarse-to-Fine 최적화 루프.

        Stage 전환 시:
          - 해상도 변경: bilinear upsample
          - Optimizer: 매 stage 리셋

        Optional args:
          - args.lr_per_stage: stage별 LR list. 미지정 시 args.lr 사용.
          - args.save_stage0_state: Stage 0 종료 + transition 후 latent/labels 저장.
          - args.load_stage0_state: Stage 0 skip, 저장된 state에서 Stage 1부터 시작.
        """
        args = self.args

        # ----------------------------------------------------------
        # Seed 고정 (실험 재현성: 두 run의 초기 latent/jitter 시퀀스를 동일하게)
        # batch마다 다른 seed를 쓰되, A/B 두 run은 동일 batch에서 동일 seed.
        # ----------------------------------------------------------
        seed = getattr(args, 'seed', None)
        if seed is not None:
            self._set_seed(seed + batch_idx)

        # ----------------------------------------------------------
        # Stage 0 state load (지정된 경우 Stage 0 skip)
        # ----------------------------------------------------------
        load_path = getattr(args, 'load_stage0_state', None)
        start_stage_idx = 0

        if load_path is not None:
            ckpt_path = self._stage_state_path(load_path, batch_idx)
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(
                    f"--load_stage0_state='{ckpt_path}' 파일이 없습니다. "
                    f"먼저 --save_stage0_state로 저장하세요."
                )
            print(f"\n  [Stage 0 Load] {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=self.device)
            latent = ckpt['latent'].to(self.device).detach().clone()
            latent.requires_grad_(True)
            labels = ckpt['labels'].to(self.device)
            start_stage_idx = ckpt.get('next_stage_idx', 1)
            print(f"    latent: {tuple(latent.shape)}, labels: {tuple(labels.shape)}, "
                  f"resume from stage {start_stage_idx}")

            # 로드된 latent 해상도가 해당 stage의 첫 해상도와 일치하는지 검증
            expected_res = self.stages[start_stage_idx][0]
            if latent.shape[-1] != expected_res:
                raise ValueError(
                    f"Loaded latent resolution {latent.shape[-1]} != "
                    f"stage {start_stage_idx} resolution {expected_res}. "
                    f"Stage 설정이 저장 당시와 다를 수 있습니다."
                )
        else:
            # Labels 초기화 (전 stage 공유). Subclass가 balanced schedule 등으로
            # 교체할 수 있도록 hook을 통한다.
            labels = self._create_labels(batch_idx)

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
            # Stage 0 load 시 이미 완료된 stage는 skip
            if stage_idx < start_stage_idx:
                continue

            stage_start_time = time.time()

            # Stage별 LR 결정
            lr_per_stage = getattr(args, 'lr_per_stage', None)
            if lr_per_stage is not None and stage_idx < len(lr_per_stage):
                stage_lr = lr_per_stage[stage_idx]
            else:
                stage_lr = args.lr

            print(f"\n{'=' * 70}")
            print(f"  Stage {stage_idx}: latent {resolution}x{resolution} (RGB)"
                  f" -> image {args.img_size}x{args.img_size}")
            print(f"  Iterations: {num_iters}")
            print(f"  LR: {stage_lr}")
            print(f"  lambda_onehot={args.lambda_onehot}, lambda_bn={args.lambda_bn}, "
                  f"lambda_tv={args.lambda_tv}")
            print(f"  Soft clamp: tanh_scale={args.tanh_scale}")
            print(f"{'=' * 70}\n")

            # Stage별 optimizer 생성
            optimizer = torch.optim.Adam([latent], lr=stage_lr)

            # LR scheduler
            if args.lr_schedule == 'cosine':
                eta_min = stage_lr * args.lr_min_ratio
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=num_iters, eta_min=eta_min
                )
            else:
                scheduler = None

            # BN loss early stopping 상태
            best_bn_loss = float('inf')
            bn_no_improve_count = 0

            for iteration in range(num_iters):
                metrics = self.stage_update(
                    latent, labels, optimizer,
                    iteration, stage_idx, resolution
                )
                metrics['stage'] = stage_idx
                metrics['resolution'] = resolution
                metrics['iteration'] = iteration
                loss_history.append(metrics)

                if scheduler is not None:
                    scheduler.step()

                # BN loss early stopping 체크
                if args.bn_patience > 0:
                    current_bn = metrics.get('bn', float('inf'))
                    if current_bn < best_bn_loss - 1e-4:
                        best_bn_loss = current_bn
                        bn_no_improve_count = 0
                    else:
                        bn_no_improve_count += 1

                    if bn_no_improve_count >= args.bn_patience:
                        print(f"\n  [Early Stop] Stage {stage_idx}: BN loss "
                              f"{best_bn_loss:.4f}에서 {args.bn_patience} iter 동안 "
                              f"개선 없음 (iter {iteration}/{num_iters})")
                        break

                # 시각화
                if iteration > 0 and iteration % args.vis_interval == 0:
                    self._save_stage_visualization(latent, labels, stage_idx,
                                                   resolution, iteration)

            # Stage 종료
            stage_elapsed = time.time() - stage_start_time
            print(f"\n  Stage {stage_idx} 완료 ({stage_elapsed:.1f}s)")

            self._save_stage_visualization(latent, labels, stage_idx,
                                           resolution, num_iters)

            # Adaptive generator는 이 시점의 CAM으로 다음 stage에서 사용할
            # 고정 foreground support 등을 만들 수 있다. 기본 구현은 no-op.
            self._on_stage_end(latent, labels, stage_idx, resolution)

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

                # Stage 0 state 저장 (Stage 1 디버깅용)
                # 저장 시점: transition(noise + upsample) 완료 후, Stage 1 진입 직전
                save_path = getattr(args, 'save_stage0_state', None)
                if save_path is not None and stage_idx == 0:
                    out_path = self._stage_state_path(save_path, batch_idx)
                    out_dir = os.path.dirname(out_path)
                    if out_dir:
                        os.makedirs(out_dir, exist_ok=True)
                    torch.save({
                        'latent': latent.detach().cpu(),
                        'labels': labels.cpu(),
                        'next_stage_idx': stage_idx + 1,
                        'resolution': next_res,
                        'batch_idx': batch_idx,
                    }, out_path)
                    print(f"  [Stage 0 Save] {out_path}")

        # 일반 생성 단계가 끝난 후에만 실행되는 선택적 hook.
        # 기본 생성기에서는 no-op이며, subclass가 최종 저장 view의
        # 보정(calibration) 등을 구현할 때 사용한다.
        self._on_optimization_end(latent, labels, batch_idx)

        total_elapsed = time.time() - total_start_time
        print(f"\n{'=' * 70}")
        print(f"  전체 최적화 완료! 총 소요 시간: {total_elapsed:.1f}s")
        print(f"{'=' * 70}")

        # 최종 결과 저장
        self._save_final_results(latent, labels, batch_idx)
        self._save_loss_history(loss_history, batch_idx)

        return loss_history

    # ------------------------------------------------------------------
    # Paired (twin) 최적화: erasing on/off를 한 프로세스에서 동시 비교
    # ------------------------------------------------------------------
    def _get_rng_state(self):
        """전역 RNG 상태(CPU + 모든 CUDA device)를 캡처."""
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return cpu, cuda

    def _set_rng_state(self, state):
        """_get_rng_state로 캡처한 상태를 복원."""
        cpu, cuda = state
        torch.set_rng_state(cpu)
        if cuda is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda)

    def optimize_paired(self, batch_idx=0):
        """erasing OFF(A) / ON(B) 두 latent를 lockstep으로 동시 최적화.

        별도 프로세스로 두 번 돌리면 cross-process 비결정성 + 독립 trajectory로
        객체 위치 자체가 달라져 CAM 비교가 무의미해진다. 이 메서드는:

          - 동일한 초기 latent(latent0)에서 A, B를 복제해 출발
          - 매 iteration 같은 RNG 상태를 두 update에 적용 (jitter 등 동일)
          - A에는 erasing gradient를 주지 않고, B에만 준다
          - stage 전환 noise/upsample도 동일하게 적용

        => 두 trajectory의 유일한 차이가 'erasing gradient'가 되어, 같은 위치에서
           출발해 erasing 때문에만 갈라진다. 결과는 output_dir/{no_erase,with_erase}/에
           저장되어 기존 compare.py로 바로 비교 가능.
        """
        args = self.args
        base_out = args.output_dir
        out_A = os.path.join(base_out, 'no_erase')
        out_B = os.path.join(base_out, 'with_erase')

        # Seed 고정 (A/B 공통 초기 조건)
        seed = getattr(args, 'seed', None)
        if seed is not None:
            self._set_seed(seed + batch_idx)
        else:
            print("  [경고] paired 모드는 --seed 권장 (미지정 시에도 동작은 함)")

        # 두 branch의 stage 디렉토리 미리 생성 (_save_stage_visualization은 makedirs 안 함)
        for sub in (out_A, out_B):
            for sidx, (res, _) in enumerate(self.stages):
                os.makedirs(os.path.join(sub, f'stage{sidx}_{res}x{res}'),
                            exist_ok=True)

        # Labels + 공유 초기 latent
        labels = self._create_labels(batch_idx)

        first_res = self.stages[0][0]
        latent0 = torch.randn(args.batch_size, 3, first_res, first_res,
                              device=self.device)
        latent_A = latent0.clone().detach().requires_grad_(True)
        latent_B = latent0.clone().detach().requires_grad_(True)

        hist_A, hist_B = [], []
        total_start_time = time.time()

        def _run_viz(latent, sub_out, stage_idx, resolution, iteration,
                     erased=None, mask=None):
            """output_dir를 잠시 sub_out으로 바꿔 한 branch의 시각화를 저장."""
            saved_out = args.output_dir
            saved_er, saved_mk = self._last_erased_image, self._last_erase_mask
            self._last_erased_image, self._last_erase_mask = erased, mask
            args.output_dir = sub_out
            try:
                self._save_stage_visualization(latent, labels, stage_idx,
                                               resolution, iteration)
            finally:
                args.output_dir = saved_out
                self._last_erased_image, self._last_erase_mask = saved_er, saved_mk

        for stage_idx, (resolution, num_iters) in enumerate(self.stages):
            stage_start_time = time.time()

            lr_per_stage = getattr(args, 'lr_per_stage', None)
            if lr_per_stage is not None and stage_idx < len(lr_per_stage):
                stage_lr = lr_per_stage[stage_idx]
            else:
                stage_lr = args.lr

            print(f"\n{'=' * 70}")
            print(f"  [PAIRED] Stage {stage_idx}: {resolution}x{resolution}"
                  f" -> {args.img_size}x{args.img_size}, iters={num_iters}, LR={stage_lr}")
            print(f"{'=' * 70}\n")

            opt_A = torch.optim.Adam([latent_A], lr=stage_lr)
            opt_B = torch.optim.Adam([latent_B], lr=stage_lr)

            if args.lr_schedule == 'cosine':
                eta_min = stage_lr * args.lr_min_ratio
                sched_A = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt_A, T_max=num_iters, eta_min=eta_min)
                sched_B = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt_B, T_max=num_iters, eta_min=eta_min)
            else:
                sched_A = sched_B = None

            for iteration in range(num_iters):
                # 같은 RNG 상태에서 A(erase off) -> B(erase on)를 순차 실행
                rng = self._get_rng_state()

                args.use_cam_erasing = False
                self._last_erased_image = None
                self._last_erase_mask = None
                mA = self.stage_update(latent_A, labels, opt_A,
                                       iteration, stage_idx, resolution)

                self._set_rng_state(rng)   # B가 A와 동일한 jitter draw를 보도록 복원
                args.use_cam_erasing = True
                mB = self.stage_update(latent_B, labels, opt_B,
                                       iteration, stage_idx, resolution)
                erased_B = self._last_erased_image   # B viz용으로 캡처
                mask_B = self._last_erase_mask

                for m, st in ((mA, stage_idx), (mB, stage_idx)):
                    m['stage'] = st
                    m['resolution'] = resolution
                    m['iteration'] = iteration
                hist_A.append(mA)
                hist_B.append(mB)

                if sched_A is not None:
                    sched_A.step()
                    sched_B.step()

                if iteration > 0 and iteration % args.vis_interval == 0:
                    _run_viz(latent_A, out_A, stage_idx, resolution, iteration)
                    _run_viz(latent_B, out_B, stage_idx, resolution, iteration,
                             erased=erased_B, mask=mask_B)

            print(f"\n  [PAIRED] Stage {stage_idx} 완료 "
                  f"({time.time() - stage_start_time:.1f}s)")
            _run_viz(latent_A, out_A, stage_idx, resolution, num_iters)
            _run_viz(latent_B, out_B, stage_idx, resolution, num_iters,
                     erased=self._last_erased_image, mask=self._last_erase_mask)

            # 다음 stage 전환: noise/upsample을 두 latent에 '동일하게' 적용
            if stage_idx < len(self.stages) - 1:
                next_res = self.stages[stage_idx + 1][0]
                noise_sigma = args.stage_transition_noise

                with torch.no_grad():
                    data_A = latent_A.data.clone()
                    data_B = latent_B.data.clone()

                    if noise_sigma > 0:
                        shared_noise = torch.randn_like(data_A) * noise_sigma
                        data_A += shared_noise
                        data_B += shared_noise
                        print(f"  [PAIRED] 전환 noise 추가 (sigma={noise_sigma}, 공유)")

                    if resolution != next_res:
                        data_A = F.interpolate(data_A, size=next_res,
                                               mode='bilinear', align_corners=False)
                        data_B = F.interpolate(data_B, size=next_res,
                                               mode='bilinear', align_corners=False)
                        print(f"  [PAIRED] upsample {resolution} -> {next_res}")

                latent_A = data_A.requires_grad_(True)
                latent_B = data_B.requires_grad_(True)

        print(f"\n{'=' * 70}")
        print(f"  [PAIRED] 완료! 총 {time.time() - total_start_time:.1f}s")
        print(f"{'=' * 70}")

        # 최종 결과 + loss history를 branch별로 저장
        for latent, hist, sub_out in ((latent_A, hist_A, out_A),
                                      (latent_B, hist_B, out_B)):
            saved_out = args.output_dir
            args.output_dir = sub_out
            try:
                self._save_final_results(latent, labels, batch_idx)
                self._save_loss_history(hist, batch_idx)
            finally:
                args.output_dir = saved_out

        return hist_A, hist_B

    # ------------------------------------------------------------------
    # 저장 함수
    # ------------------------------------------------------------------

    @staticmethod
    def _stage_state_path(base_path, batch_idx):
        """base_path의 확장자 앞에 _batch{idx}를 삽입해 batch별 경로 생성."""
        stem, ext = os.path.splitext(base_path)
        if not ext:
            ext = '.pt'
        return f"{stem}_batch{batch_idx}{ext}"

    def _normalize_for_save(self, images):
        """이미지를 [0, 1] 범위로 변환하여 저장용으로 준비."""
        images = images.detach().cpu()

        if not self.args.no_input_normalize:
            # 정규화 모드: 역정규화하여 원래 [0,1] 픽셀 값으로 복원
            mean = self.norm_mean.cpu()
            std = self.norm_std.cpu()
            images = images * std + mean
            images = images.clamp(0, 1)
            return images

        # 기존 방식: min-max normalization
        B = images.shape[0]
        for i in range(B):
            img_min = images[i].min()
            img_max = images[i].max()
            if img_max - img_min > 1e-8:
                images[i] = (images[i] - img_min) / (img_max - img_min)
            else:
                images[i] = images[i] * 0
        return images

    def _final_image_for_save(self, latent):
        """Subclass가 실제 학습 데이터로 저장할 view를 선택하는 hook."""
        return self._latent_to_image(latent)

    def _save_stage_visualization(self, latent, labels, stage_idx, resolution,
                                  iteration):
        """Stage 진행 중 시각화 저장."""
        stage_dir = os.path.join(
            self.args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}'
        )
        os.makedirs(stage_dir, exist_ok=True)  # paired 모드 등 동적 output_dir 대비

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

        # CAM heatmap overlay / erased / mask 저장 (실험 모드)
        if getattr(self.args, 'save_cam_vis', False):
            self._save_cam_visualization(latent, labels, stage_idx,
                                         resolution, iteration)

    @staticmethod
    def _colorize_cam(cam):
        """[0,1] 정규화된 CAM [B,H,W]을 jet-like RGB heatmap [B,3,H,W]로 변환."""
        c = cam.unsqueeze(1)  # [B,1,H,W]
        r = torch.clamp(1.5 - torch.abs(4.0 * c - 3.0), 0.0, 1.0)
        g = torch.clamp(1.5 - torch.abs(4.0 * c - 2.0), 0.0, 1.0)
        b = torch.clamp(1.5 - torch.abs(4.0 * c - 1.0), 0.0, 1.0)
        return torch.cat([r, g, b], dim=1)  # [B,3,H,W]

    def _compute_cam_overlay(self, image, labels, alpha):
        """주어진 이미지에 대해 clean forward로 CAM을 구해 overlay/heat를 만든다.

        Args:
            image: [B,3,H,W] teacher 입력 (정규화 공간)
            labels: [B]
            alpha: overlay blend 비율
        Returns:
            overlay: [B,3,H,W] cpu [0,1]  (이미지 위 CAM overlay)
            heat:    [B,3,H,W] cpu [0,1]  (CAM heatmap 단독)
            entropy: float                (CAM spatial entropy, 활성 퍼짐 정도)
        """
        self.bn_matcher.enabled = False        # BN 통계 수집 방지
        with torch.no_grad():
            _ = self.teacher_model(image)                  # hook이 _cam_features 채움
            cam = self._get_cam_heatmap(labels)            # [B, hf, wf] (relu됨)

            B = cam.shape[0]
            cam_flat = cam.view(B, -1)
            # 활성 퍼짐 정도(entropy): 확률분포로 보고 -sum(p log p)
            prob = cam_flat / (cam_flat.sum(dim=1, keepdim=True) + 1e-8)
            entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=1).mean().item()
            # 시각화용 per-image min-max 정규화 [0,1]
            cmin = cam_flat.min(dim=1, keepdim=True).values
            cmax = cam_flat.max(dim=1, keepdim=True).values
            cam_norm = ((cam_flat - cmin) / (cmax - cmin + 1e-8)).view_as(cam)
            cam_up = F.interpolate(
                cam_norm.unsqueeze(1), size=image.shape[-1],
                mode='bilinear', align_corners=False
            ).squeeze(1)  # [B, H, W]
        self.bn_matcher.enabled = True

        image_vis = self._normalize_for_save(image)        # [B,3,H,W] cpu [0,1]
        heat = self._colorize_cam(cam_up).cpu()            # [B,3,H,W]
        overlay = ((1.0 - alpha) * image_vis + alpha * heat).clamp(0, 1)
        return overlay, heat, entropy

    def _save_cam_visualization(self, latent, labels, stage_idx, resolution,
                                iteration):
        """clean forward의 CAM heatmap을 현재 이미지 위에 overlay하여 저장.

        erasing run에서는 직전 step에 가린 erased 이미지/mask도 함께 저장한다.
        --save_erased_cam이 켜져 있으면, erase '전' 이미지의 CAM과 erase '후'
        (가린) 이미지의 CAM을 둘 다 저장하여, erase가 모델 attention을 어떻게
        바꾸는지 직접 비교할 수 있게 한다.
        두 run(no-erase / erase)을 동일 파일명으로 떨어뜨려 나란히 비교한다.
        """
        args = self.args
        cam_dir = os.path.join(
            args.output_dir,
            f'stage{stage_idx}_{resolution}x{resolution}', 'cam'
        )
        os.makedirs(cam_dir, exist_ok=True)
        alpha = getattr(args, 'cam_vis_alpha', 0.5)

        # (1) erase 전: clean 이미지의 CAM overlay
        with torch.no_grad():
            image = self._latent_to_image(latent)
        overlay, heat, ent_clean = self._compute_cam_overlay(image, labels, alpha)
        save_image(overlay, os.path.join(cam_dir, f'camoverlay_iter{iteration:05d}.png'),
                   nrow=8, padding=2)
        save_image(heat, os.path.join(cam_dir, f'camheat_iter{iteration:05d}.png'),
                   nrow=8, padding=2)

        # erasing run: 직전 step에 가린 이미지 / mask 저장
        erased = self._last_erased_image
        mask = self._last_erase_mask
        ent_erased = None
        if erased is not None and mask is not None:
            erased_vis = self._normalize_for_save(erased)
            save_image(erased_vis, os.path.join(cam_dir, f'erased_iter{iteration:05d}.png'),
                       nrow=8, padding=2)
            # mask: 1=유지(흰색), 0=가린 영역(검정)
            mask_vis = mask.detach().cpu().expand(-1, 3, -1, -1).clamp(0, 1)
            save_image(mask_vis, os.path.join(cam_dir, f'mask_iter{iteration:05d}.png'),
                       nrow=8, padding=2)

            # (2) erase 후: 가린 이미지의 CAM overlay (토글: --save_erased_cam)
            if getattr(args, 'save_erased_cam', False):
                e_overlay, e_heat, ent_erased = self._compute_cam_overlay(
                    erased, labels, alpha)
                save_image(e_overlay,
                           os.path.join(cam_dir, f'erased_camoverlay_iter{iteration:05d}.png'),
                           nrow=8, padding=2)
                save_image(e_heat,
                           os.path.join(cam_dir, f'erased_camheat_iter{iteration:05d}.png'),
                           nrow=8, padding=2)

        ent_msg = f"H_clean={ent_clean:.3f}"
        if ent_erased is not None:
            ent_msg += f", H_erased={ent_erased:.3f}"
        print(f"  -> CAM 시각화 저장: {cam_dir}/iter{iteration:05d} ({ent_msg})")

    def _save_final_results(self, latent, labels, batch_idx=0):
        """최종 합성 이미지를 저장."""
        args = self.args
        final_dir = os.path.join(args.output_dir, 'final')
        os.makedirs(final_dir, exist_ok=True)

        with torch.no_grad():
            image = self._final_image_for_save(latent)

        # 그리드 저장
        image_vis = self._normalize_for_save(image)
        save_image(image_vis, os.path.join(final_dir, f'final_grid_batch{batch_idx:04d}.png'),
                   nrow=8, padding=2)

        # 개별 이미지 저장
        labels_np = labels.cpu().numpy()
        offset = batch_idx * args.batch_size
        for i in range(image_vis.shape[0]):
            global_idx = offset + i
            filename = f"synthetic_class{labels_np[i]:04d}_img{global_idx:06d}.png"
            filepath = os.path.join(final_dir, filename)
            save_image(image_vis[i], filepath)

        print(f"  -> 최종 이미지 {image_vis.shape[0]}장 저장: {final_dir} "
              f"(img{offset:06d}~{offset + image_vis.shape[0] - 1:06d})")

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
                'batch_idx': batch_idx,
            }
        }, os.path.join(final_dir, f'latent_checkpoint_batch{batch_idx:04d}.pt'))

    def _save_loss_history(self, loss_history, batch_idx=0):
        """Loss history를 텍스트 파일로 저장."""
        loss_path = os.path.join(self.args.output_dir, f'loss_history_batch{batch_idx:04d}.txt')
        with open(loss_path, 'w') as f:
            f.write("stage\tresolution\titeration\ttotal\tonehot\tbn\ttv\tcam\t"
                    "shape\tedge\tgrad\tcam_entropy\tadv_erase\n")
            for m in loss_history:
                f.write(f"{m['stage']}\t{m['resolution']}\t{m['iteration']}\t"
                        f"{m['total']:.6f}\t{m['onehot']:.6f}\t"
                        f"{m['bn']:.6f}\t{m.get('tv', 0.0):.6f}\t"
                        f"{m.get('cam', 0.0):.6f}\t{m.get('shape', 0.0):.6f}\t"
                        f"{m.get('edge', 0.0):.6f}\t"
                        f"{m['grad']:.6f}\t"
                        f"{m.get('cam_entropy', 0.0):.6f}\t"
                        f"{m.get('adv_erase', 0.0):.6f}\n")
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
    parser.add_argument('--total_images', type=int, default=64,
                        help='생성할 총 이미지 수 (기본값: 64). '
                             'ceil(total_images / batch_size) 번 반복 실행')
    parser.add_argument('--target_class', type=int, default=-1,
                        help='지정하면 배치 전체를 해당 클래스로 생성. '
                             '-1이면 랜덤 (기본값: -1)')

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
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['constant', 'cosine'],
                        help='LR schedule per stage (기본값: cosine)')
    parser.add_argument('--lr_min_ratio', type=float, default=0.01,
                        help='Cosine schedule 최소 LR 비율 (기본값: 0.01). '
                             'eta_min = lr * lr_min_ratio')
    parser.add_argument('--bn_patience', type=int, default=300,
                        help='BN loss early stopping patience (기본값: 300). '
                             'BN loss가 이 iteration 동안 개선되지 않으면 stage 조기 종료. '
                             '0이면 early stopping 비활성화')

    # Loss weights
    parser.add_argument('--lambda_onehot', type=float, default=0.1,
                        help='OneHot(classification) loss weight (기본값: 0.05)')
    parser.add_argument('--lambda_bn', type=float, default=1.0,
                        help='BN loss weight (기본값: 1.0)')
    parser.add_argument('--lambda_tv', type=float, default=0.1,
                        help='Total Variation loss weight (기본값: 0.1). '
                             'Latent의 인접 픽셀 차이를 줄여 noise 억제. '
                             '0.01~0.1 권장')
    parser.add_argument('--lambda_cam', type=float, default=0.5,
                        help='CAM compactness loss weight (기본값: 1.0). '
                             'Teacher의 attention이 공간적으로 집중되도록 유도')
    parser.add_argument('--lambda_l2', type=float, default=0.01,
                        help='Latent L2 regularization weight (기본값: 0.01). '
                             'Latent 값이 커지는 것을 억제하여 tanh 포화 방지')
    parser.add_argument('--lambda_cam_compact', type=float, default=0.5,
                        help='CAM compact loss weight (기본값: 0.5). '
                             'CAM 활성의 무게중심 대비 분산을 줄여 한 곳에 뭉치도록 유도')
    parser.add_argument('--cam_target_entropy', type=float, default=1.5,
                        help='CAM entropy target (기본값: 2.5). '
                             '7x7 heatmap 기준 약 12개 위치 활성에 해당. '
                             'entropy가 이 값 이하이면 cam_loss=0')
    parser.add_argument('--lambda_edge', type=float, default=0.1,
                        help='Edge concentration loss weight (기본값: 0.1). '
                             'Edge가 특정 위치에 집중되도록 유도')
    parser.add_argument('--edge_target_entropy', type=float, default=7.5,
                        help='Edge entropy target (기본값: 9.0). '
                             '224x224 이미지의 edge entropy 최대값은 약 10.9 '
                             '(=log(223*223)). target을 낮출수록 edge가 더 집중됨. '
                             'entropy가 이 값 이하이면 edge_loss=0')

    # Shape Shuffle Loss
    parser.add_argument('--use_shape_shuffle', action='store_true',
                        help='Shape shuffle loss 사용 여부. '
                             '패치 셔플된 이미지의 teacher confidence를 최소화하여 '
                             '공간적으로 응집된 객체 형성을 유도')
    parser.add_argument('--lambda_shape', type=float, default=1.0,
                        help='Shape shuffle loss weight (기본값: 1.0). '
                             '--use_shape_shuffle 활성화 시에만 적용')
    parser.add_argument('--patch_size', type=int, default=4,
                        help='Shape shuffle 패치 크기 (기본값: 4). '
                             '이미지 크기(224)의 약수여야 함. '
                             '작을수록 fine-grained 셔플, 클수록 coarse 셔플')

    # CAM-guided Adversarial Erasing
    parser.add_argument('--use_cam_erasing', action='store_true',
                        help='CAM-guided adversarial erasing 사용 여부. '
                             '활성화하면 CAM 활성 영역을 마스킹한 후 '
                             '나머지만으로 분류를 요구하여 객체 completeness를 유도')
    parser.add_argument('--lambda_adv_erase', type=float, default=0.1,
                        help='Adversarial erasing CE loss weight (기본값: 0.1). '
                             '--use_cam_erasing 활성화 시에만 적용')
    parser.add_argument('--cam_erase_ratio', type=float, default=0.3,
                        help='CAM 상위 활성 영역 중 마스킹할 비율 (기본값: 0.3). '
                             '0.3 = 상위 30%% 활성 영역 제거')

    # Regularization
    parser.add_argument('--tanh_scale', type=float, default=3.0,
                        help='Soft clamp scale (기본값: 3.0). '
                             '--no_input_normalize 사용 시: image = scale * tanh(latent), '
                             '출력 범위: (-scale, +scale). '
                             'input_normalize 모드에서는 무시됨.')
    parser.add_argument('--no_input_normalize', action='store_true',
                        help='입력 정규화 비활성화 (기존 방식). '
                             '기본값: False (정규화 적용). '
                             '활성화하면 tanh_scale * tanh(latent)을 teacher에 직접 입력.')
    parser.add_argument('--jitter_padding', type=int, default=16,
                        help='Random jitter padding (기본값: 16)')

    # 로깅 설정
    parser.add_argument('--log_interval', type=int, default=10,
                        help='로그 출력 주기 (기본값: 10)')
    parser.add_argument('--vis_interval', type=int, default=100,
                        help='시각화 저장 주기 (기본값: 100)')

    # 실험/재현성 설정
    parser.add_argument('--seed', type=int, default=None,
                        help='RNG seed 고정 (기본값: None=미고정). '
                             '지정 시 초기 latent·jitter가 결정적이 되어 '
                             'erasing on/off A/B 비교가 공정해진다. '
                             'batch별로 seed+batch_idx 사용')
    parser.add_argument('--save_cam_vis', action='store_true',
                        help='vis_interval마다 CAM heatmap overlay를 저장. '
                             'erasing run에서는 erased 이미지/mask도 함께 저장')
    parser.add_argument('--cam_vis_alpha', type=float, default=0.5,
                        help='CAM overlay blend 비율 (기본값: 0.5). '
                             '1에 가까울수록 heatmap이 진하게 표시됨')
    parser.add_argument('--save_erased_cam', action='store_true',
                        help='erasing run에서 erase 전(clean)/후(erased) 이미지의 '
                             'CAM overlay를 둘 다 저장. erase가 모델 attention을 '
                             '어떻게 바꾸는지 비교용. --save_cam_vis와 함께 사용')

    return parser.parse_args()


# ==============================================================================
# Main
# ==============================================================================

def main():
    args = parse_args()

    import math
    num_batches = math.ceil(args.total_images / args.batch_size)

    print(f"  총 {args.total_images}장 생성 예정 "
          f"({num_batches} batches x {args.batch_size})")

    generator = CoarseToFineGenerator(args)

    for batch_idx in range(num_batches):
        print(f"\n{'#' * 70}")
        print(f"  Batch {batch_idx + 1} / {num_batches}")
        print(f"{'#' * 70}")

        generator.optimize(batch_idx=batch_idx)

    print(f"\n  완료! 총 {num_batches * args.batch_size}장 생성. "
          f"결과는 {args.output_dir} 에 저장되었습니다.")


if __name__ == '__main__':
    main()
