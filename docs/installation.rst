Installation
============

From the repository root, create a virtual environment with Python 3.12 and
install the runtime dependencies:

.. code-block:: shell

   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python src/shapeq.py --help

ShapeQ selects CUDA when PyTorch reports it is available and uses the CPU
otherwise. For CUDA, use the `PyTorch installation selector
<https://pytorch.org/get-started/locally/>`_ to choose wheels for your platform.

Teacher weights
---------------

The first run with an ImageNet teacher such as ``resnet18`` downloads its
pretrained weights if they are missing from the model cache. Subsequent runs
reuse the cached weights.

For ``--model_name resnet34_cifar100 --dataset cifar100``, place the teacher
checkpoint at ``checkpoints/resnet34.pth`` or specify its location with
``--teacher_checkpoint``.
