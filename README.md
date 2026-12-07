# ShapeQ

ShapeQ generates class-balanced synthetic images from a pretrained teacher
without access to its training images. It combines coarse-to-fine latent
optimization, activation concentration, and CAM-guided erasing.

![Overview of ShapeQ](fig/ShapeQ.png)

## Installation

Clone the repository and install the dependencies with Python 3.12.

```bash
git clone https://github.com/snudm-starlab/ShapeQ.git
cd ShapeQ
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Generate images

Generate one image for each of the **1,000 ImageNet classes** using a
ResNet-18 teacher.

```bash
python src/shapeq.py --dataset imagenet --model_name resnet18 \
  --images_per_class 1 --output_dir outputs/shapeq-imagenet
```

Set `--images_per_class N` to generate `N` images for every class. The command
writes individual PNGs to `outputs/shapeq-imagenet/final/`, with the class ID
in each filename. The first run downloads the teacher weights if needed.

For teacher checkpoints, dataset support, and generation settings, see the
[ShapeQ documentation](docs/index.rst).
