# ShapeQ

ShapeQ synthesizes labeled images from a pretrained image classifier without
access to its training images. It refines image latents at progressively
higher resolutions using target classes and the teacher's batch normalization
statistics. It also supports shape objectives and class activation map (CAM)
erasing during generation.

![Overview of ShapeQ](fig/ShapeQ.png)

## Prerequisites

- Python 3.12
- PyTorch and torchvision

Clone the repository and install the dependencies in a virtual environment.

```bash
git clone https://github.com/snudm-starlab/ShapeQ.git
cd ShapeQ
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The ImageNet example downloads the ResNet-18 weights on first use if they
are missing from the model cache. See the installation guide for CUDA and
teacher checkpoint setup. [Installation guide](docs/installation.rst)

## Usage

Generate four ImageNet images for class 281 from the repository root.

```bash
python src/shapeq.py \
  --dataset imagenet --model_name resnet18 --target_class 281 \
  --resolutions 84,140,224 --iters_per_stage 2,2,3 \
  --batch_size 4 --total_images 4 --seed 0 \
  --save_cam_vis --output_dir outputs/shapeq/quickstart
```

The individual images are saved in `outputs/shapeq/quickstart/final/`.
The run directory also contains CAM previews and a loss history.
[Quick Start](docs/quickstart.rst)

## Code Description

```text
ShapeQ/
├── src/
│   ├── shapeq.py                 # Image generation entry point
│   ├── shapeq_adaptive/          # Shape objectives, CAM erasing, and diagnostics
│   ├── scripts/adaptive_erase/   # Generation and diagnostic launchers
│   └── make_pickle.py            # Image and label export
├── docs/                         # Sphinx documentation
└── fig/                          # Overview figure
```

## Documentation

The Sphinx documentation covers generation presets, reproducible experiments,
and command-line options. [Documentation index](docs/index.rst) ·
[Local HTML build](docs/installation.rst#build-the-documentation)
