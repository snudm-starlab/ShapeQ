"""Dataset settings for ShapeQ synthesis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetProfile:
    models: tuple[str, ...]
    num_classes: int
    resolutions: tuple[int, ...]
    iterations: tuple[int, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    learning_rate: float
    jitter: int
    cam_layer: str


PROFILES = {
    'imagenet': DatasetProfile(
        ('resnet18', 'resnet50'), 1000, (84, 140, 224), (2500, 2500, 3500),
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 0.02, 16,
        'features.stage4',
    ),
    'cifar10': DatasetProfile(
        ('resnet20_cifar10',), 10, (12, 20, 32), (1500, 1500, 2500),
        (0.49139968, 0.48215827, 0.44653124),
        (0.24703233, 0.24348505, 0.26158768), 0.01, 2, 'features.stage3',
    ),
    'cifar100': DatasetProfile(
        ('resnet34_cifar100',), 100, (12, 20, 32), (1500, 1500, 2500),
        (0.50705882, 0.48666667, 0.44078431),
        (0.26753009, 0.25648660, 0.27607843), 0.01, 2, 'features.stage4',
    ),
}
