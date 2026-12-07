# ShapeQ

ShapeQ is a PyTorch implementation for synthesizing class-balanced image
sets from a pretrained classifier. It uses the teacher's weights and stored
batch normalization statistics to generate labeled images without access to
the original training data.

![Overview of ShapeQ: activation concentration, CAM-guided erasing, and upsampling](./fig/ShapeQ.png)

ShapeQ starts each batch from random image latents and refines them at
progressively higher resolutions. **Activation concentration** encourages
the teacher's response to gather spatially. **CAM-guided erasing** masks a
strongly activated region and uses the teacher's prediction on the retained
image to guide further optimization. The teacher stays frozen throughout.

## Prerequisites

ShapeQ uses Python 3.12, PyTorch, and TorchVision. CUDA is used when
available, with CPU execution supported for smaller runs.

```bash
git clone https://github.com/snudm-starlab/ShapeQ.git
cd ShapeQ
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For CUDA setup and checkpoint details, see the [installation guide](docs/installation.rst).

## Usage

### 1. Choose a pretrained teacher

| Dataset | Classes | Supported teachers | Weights |
| --- | ---: | --- | --- |
| ImageNet | 1,000 | `resnet18` (default), `resnet50` | Downloaded on first use |
| CIFAR-10 | 10 | `resnet20_cifar10` | Downloaded on first use |
| CIFAR-100 | 100 | `resnet34_cifar100` | Local checkpoint |

Downloaded weights are cached under `~/.torch/models/`. For CIFAR-100, place
compatible ResNet-34 weights at `checkpoints/resnet34.pth` or pass the file
with `--teacher_checkpoint`. This option also accepts local weights for the
other supported teachers.

### 2. Generate images for every class

Run from the repository root. This example uses a ResNet-18 teacher and
generates one image for each of the 1,000 ImageNet classes.

```bash
python src/shapeq.py \
  --dataset imagenet \
  --model_name resnet18 \
  --images_per_class 1 \
  --output_dir outputs/shapeq-imagenet
```

`--images_per_class` controls the size of the dataset. For example, setting
it to `10` yields 10,000 ImageNet images. Use `--batch_size` to control how
many images are optimized together and `--seed` to reproduce the label order
and latent initialization under the same setup.

The default latent resolutions are `84,140,224` for ImageNet and
`12,20,32` for CIFAR. To change the synthesis schedule, supply one value
in `--iters_per_stage` for every value in `--resolutions`. See the
[command-line reference](docs/cli.rst).

### 3. Read the generated dataset

The command saves individual RGB PNGs under `outputs/shapeq-imagenet/final/`.
A file named `synthetic_class0061_img000000.png` has class label `61` and
global image index `0`. The class labels use zero-based dataset indices.
Choose a fresh `--output_dir` for each run.

## Code Description

```text
ShapeQ/
├── src/
│   ├── shapeq.py                    # Main generation command
│   ├── shapeq_generator_config.py   # Dataset and synthesis defaults
│   ├── shapeq_generator_core.py     # Teacher loading, optimization, and image saving
│   ├── shapeq_adaptive/
│   │   ├── cam_control.py           # Activation concentration
│   │   └── erasing.py               # Confidence-gated CAM erasing
│   ├── pytorchcv/                   # Supported pretrained ResNet models
│   └── utils/get_resnet34.py        # CIFAR-100 teacher checkpoint loader
├── docs/                            # Sphinx documentation
└── fig/                             # Method overview figure
```

## Documentation

The Sphinx documentation covers [installation](docs/installation.rst),
[full-dataset generation](docs/quickstart.rst), and the
[optimization procedure](docs/generation.rst). To build the HTML locally,
follow the [Sphinx build instructions](docs/installation.rst#build-the-documentation).
