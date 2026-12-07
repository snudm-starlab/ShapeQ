"""Coarse-to-fine latent optimization for ShapeQ."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from pytorchcv.models.resnet import resnet18, resnet50
from pytorchcv.models.resnet_cifar import resnet20_cifar10
from shapeq_adaptive.cam_control import CamConcentrationMixin
from shapeq_adaptive.erasing import CamErasingMixin
from shapeq_generator_config import PROFILES
from utils.get_resnet34 import resnet34_get_model


TEACHERS = {
    'resnet18': resnet18,
    'resnet50': resnet50,
    'resnet20_cifar10': resnet20_cifar10,
}
TORCH_SEED_RANGE = 2**64


class BNStatisticsMatcher:
    """Measure the difference from the frozen teacher's BN statistics."""

    def __init__(self, teacher):
        self.losses = []
        self.enabled = True
        for module in teacher.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.register_forward_hook(self._capture)

    def _capture(self, module, inputs, _output):
        if self.enabled:
            activations = inputs[0]
            mean = activations.mean(dim=(0, 2, 3))
            variance = activations.var(dim=(0, 2, 3), unbiased=False)
            self.losses.append((mean, variance, module.running_mean, module.running_var))

    def compute_loss(self):
        return sum(F.mse_loss(mean, teacher_mean) + F.mse_loss(variance, teacher_variance)
                   for mean, variance, teacher_mean, teacher_variance in self.losses) / len(self.losses)


class ShapeQGenerator(CamConcentrationMixin, CamErasingMixin):
    def __init__(self, args):
        self.args = args
        self.profile = PROFILES[args.dataset]
        self.image_size = self.profile.resolutions[-1]
        self.stages = tuple(zip(args.resolutions, args.iters_per_stage))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.mean = torch.tensor(self.profile.mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.profile.std, device=self.device).view(1, 3, 1, 1)
        self.teacher_model = self._load_teacher()
        self.bn_matcher = BNStatisticsMatcher(self.teacher_model)
        self._setup_cam()
        self.labels = self._create_labels()

    def _load_teacher(self):
        name = self.args.model_name
        checkpoint = self.args.teacher_checkpoint
        if name == 'resnet34_cifar100':
            default_path = Path(__file__).resolve().parents[1] / 'checkpoints' / 'resnet34.pth'
            teacher = resnet34_get_model(checkpoint or default_path, device=self.device)
        else:
            teacher = TEACHERS[name](pretrained=checkpoint is None)
            if checkpoint is not None:
                state = torch.load(checkpoint.expanduser(), map_location='cpu', weights_only=True)
                state = state.get('state_dict', state.get('model_state_dict', state))
                teacher.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
        return teacher.to(self.device).eval().requires_grad_(False)

    def _create_labels(self):
        classes = self.profile.num_classes
        total = classes * self.args.images_per_class
        labels = (torch.arange(total) + self.args.seed % classes) % classes
        random = torch.Generator().manual_seed((self.args.seed + 20011) % TORCH_SEED_RANGE)
        return labels[torch.randperm(total, generator=random)]

    def _random_jitter(self, images, generator=None):
        padding = self.profile.jitter
        height, width = images.shape[-2:]
        padded = F.pad(images, (padding,) * 4, mode='reflect')
        top = torch.randint(2 * padding, (len(images),), device=images.device, generator=generator)
        left = torch.randint(2 * padding, (len(images),), device=images.device, generator=generator)
        return torch.stack([image[:, y:y + height, x:x + width] for image, y, x in zip(padded, top, left)])

    def _pixels(self, latent):
        pixels = (latent.tanh() + 1) / 2
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = F.interpolate(pixels, size=self.image_size, mode='bilinear', align_corners=False)
        return pixels

    def _latent_to_image(self, latent):
        return (self._pixels(latent) - self.mean) / self.std

    def _update(self, latent, labels, optimizer, stage, iteration):
        optimizer.zero_grad()
        self.bn_matcher.losses.clear()
        image = self._latent_to_image(latent)
        self._select_anchors(image, labels, stage, iteration)
        logits = self.teacher_model(self._random_jitter(image))
        classification = F.cross_entropy(logits, labels)
        bn = self.bn_matcher.compute_loss()
        self.bn_matcher.losses.clear()
        variation = ((latent[:, :, 1:, :] - latent[:, :, :-1, :]).abs().mean()
                     + (latent[:, :, :, 1:] - latent[:, :, :, :-1]).abs().mean())
        compactness, area = self._activation_losses(labels, stage, iteration)
        loss = (0.3 * classification + bn + 0.3 * variation
                + 0.5 * area + 0.1 * compactness + 0.5 * latent.square().mean())
        loss.backward()

        if stage > 0:
            self._run_cam_erasing(latent, labels, logits)

        with torch.no_grad():
            grad_norm = latent.grad.norm()
            if not grad_norm.isfinite():
                latent.grad.zero_()
            elif grad_norm > 1:
                latent.grad.mul_(1 / grad_norm)
        optimizer.step()

    def generate_batch(self, batch_index, output_dir):
        start = batch_index * self.args.batch_size
        labels = self.labels[start:start + self.args.batch_size].to(self.device)
        seed = self.args.seed + batch_index
        torch.manual_seed(seed % TORCH_SEED_RANGE)
        if self.device.type == 'cuda':
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self._erase_jitter_gen = torch.Generator(device=self.device).manual_seed(
            (seed + 10007) % TORCH_SEED_RANGE
        )
        self._anchors = None

        resolution = self.stages[0][0]
        latent = torch.randn(len(labels), 3, resolution, resolution, device=self.device)
        lr = self.profile.learning_rate
        for stage, (resolution, iterations) in enumerate(self.stages):
            if stage:
                with torch.no_grad():
                    latent = latent + 0.02 * torch.randn_like(latent)
                    latent = F.interpolate(latent, size=resolution, mode='bilinear', align_corners=False)
            latent.requires_grad_(True)
            optimizer = torch.optim.Adam([latent], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=lr * 0.01)
            print(f'  Stage {stage + 1}/{len(self.stages)}: {resolution}x{resolution}, {iterations} steps', flush=True)
            for iteration in range(iterations):
                self._update(latent, labels, optimizer, stage, iteration)
                scheduler.step()

        with torch.no_grad():
            for index, (pixels, label) in enumerate(zip(self._pixels(latent).cpu(), labels.tolist()), start):
                save_image(pixels, output_dir / f'synthetic_class{label:04d}_img{index:06d}.png')
        self._cam_features = None
