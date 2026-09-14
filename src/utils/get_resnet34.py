"""
SynQ: Accurate Zero-shot Quantization by Synthesis-aware Fine-tuning (ICLR 2025)

Authors:
- Minjun Kim (minjun.kim@snu.ac.kr), Seoul National University
- Jongjin Kim (j2kim99@snu.ac.kr), Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University

Version : 1.1

Date : Feb. 7th, 2025

Main Contact: Minjun Kim

This software is free of charge under research purposes.

For other purposes (e.g. commercial), please contact the authors.

get_resnet34.py
    - codes for getting the ResNet-34 model for CIFAR-100 dataset

This code is mainly based on
    - ZeroQ: https://github.com/amirgholami/ZeroQ
    - HAST: https://github.com/lihuantong/HAST
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init

from pytorchcv.models.resnet import ResUnit
from pytorchcv.models.common import conv3x3_block

class CIFARResNet(nn.Module):
    """
        ResNet model for CIFAR from 'Deep Residual Learning for Image Recognition'
        Reference: https://arxiv.org/abs/1512.03385.
    """
    def __init__(self,
                 channels,
                 init_block_channels,
                 bottleneck,
                 in_channels=3,
                 in_size=(32, 32),
                 num_classes=10):
        """
            Initialize the model.
            Args:
                channels: number of output channels for each unit.
                init_block_channels: number of output channels for the initial unit.
                bottleneck: whether to use a bottleneck or simple block in units.
                in_channels: number of input channels.
                in_size: spatial size of the expected input image.
                num_classes: number of classification classes.
        """
        super().__init__()
        self.in_size = in_size
        self.num_classes = num_classes

        self.features = nn.Sequential()
        self.features.add_module("init_block", conv3x3_block(
            in_channels=in_channels,
            out_channels=init_block_channels))
        in_channels = init_block_channels
        for i, channels_per_stage in enumerate(channels):
            stage = nn.Sequential()
            for j, out_channels in enumerate(channels_per_stage):
                stride = 2 if (j == 0) and (i != 0) else 1
                stage.add_module(f"unit{j+1}", ResUnit(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    stride=stride,
                    bottleneck=bottleneck,
                    conv1_stride=False))
                in_channels = out_channels
            self.features.add_module(f"stage{i+1}", stage)
        self.features.add_module("final_pool", nn.AdaptiveAvgPool2d((1, 1)))

        self.output = nn.Linear(
            in_features=in_channels,
            out_features=num_classes)

        self._init_params()

    def _init_params(self):
        """
            Initialize model parameters.
        """
        for _, module in self.named_modules():
            if isinstance(module, nn.Conv2d):
                init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def forward(self, x):
        """
            Forward pass the model.
            Args:
                x: the input data
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.output(x)
        return x


class CIFARBasicBlock(nn.Module):
    """BasicBlock used by the common ``conv1/layer*/linear`` checkpoint."""

    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride,
            padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1,
            padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes,
                    kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x))
        return out


class NamedCIFARResNet(nn.Module):
    """CIFAR ResNet with ``conv1/layer1...layer4/linear`` module names.

    Some published CIFAR-100 ResNet-34 checkpoints use this layout rather
    than pytorchcv's ``features.stage*/output`` layout.  The module names are
    part of the checkpoint contract, so the matching architecture must be
    instantiated before loading its state_dict.
    """

    def __init__(self, num_blocks=(3, 4, 6, 3), num_classes=100):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * CIFARBasicBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(CIFARBasicBlock(
                self.in_planes, planes, block_stride))
            self.in_planes = planes * CIFARBasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, output_size=1)
        out = out.view(out.size(0), -1)
        return self.linear(out)

def _checkpoint_state_dict(checkpoint):
    """일반 state_dict와 trainer checkpoint 형식을 모두 처리한다."""
    if isinstance(checkpoint, dict):
        for key in ('state_dict', 'model_state_dict'):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError('ResNet-34 checkpoint must contain a state_dict')
    return {
        (key[7:] if key.startswith('module.') else key): value
        for key, value in checkpoint.items()
    }


def _model_for_state_dict(state_dict):
    """Instantiate the ResNet-34 layout encoded by checkpoint key names."""
    keys = set(state_dict)
    if {'conv1.weight', 'layer1.0.conv1.weight', 'linear.weight'} <= keys:
        num_classes = int(state_dict['linear.weight'].shape[0])
        if num_classes != 100:
            raise ValueError(
                'resnet34_cifar100 requires a 100-class checkpoint; '
                f'linear.weight has {num_classes} outputs')
        return NamedCIFARResNet(num_classes=num_classes), 'conv1/layer*/linear'

    if {'features.init_block.conv.weight',
        'features.stage1.unit1.body.conv1.conv.weight',
        'output.weight'} <= keys:
        num_classes = int(state_dict['output.weight'].shape[0])
        if num_classes != 100:
            raise ValueError(
                'resnet34_cifar100 requires a 100-class checkpoint; '
                f'output.weight has {num_classes} outputs')
        channels = [[64, 64, 64],
                    [128, 128, 128, 128],
                    [256, 256, 256, 256, 256, 256],
                    [512, 512, 512]]
        return CIFARResNet(
            channels=channels,
            init_block_channels=64,
            bottleneck=None,
            in_channels=3,
            in_size=(32, 32),
            num_classes=num_classes,
        ), 'features.stage*/output'

    sample = ', '.join(sorted(keys)[:8])
    raise ValueError(
        'Unsupported CIFAR-100 ResNet-34 checkpoint layout. '
        f'First keys: {sample}')


def resnet34_get_model(checkpoint_path='./checkpoints/resnet34.pth',
                       map_location='cpu', device=None):
    """
        Get the ResNet-34 model for CIFAR-100 dataset
    """

    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f'CIFAR-100 ResNet-34 checkpoint not found: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = _checkpoint_state_dict(checkpoint)
    net, checkpoint_layout = _model_for_state_dict(state_dict)
    net.load_state_dict(state_dict)
    print(f'  CIFAR-100 ResNet-34 checkpoint layout: {checkpoint_layout}')

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = net.to(device)

    return net

if __name__ == '__main__':
    model = resnet34_get_model()
    model_device = next(model.parameters()).device
    dummy = torch.randn(1, 3, 32, 32, device=model_device)

    out = model(dummy)
    print(f"Inference OK! {out.shape}")
