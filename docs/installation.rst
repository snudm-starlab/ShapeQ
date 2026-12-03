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

.. _teacher-weights:

Teacher weights
---------------

ImageNet teachers such as ``resnet18`` and the CIFAR10 teacher
``resnet20_cifar10`` download pretrained weights on first use if their model
cache is empty. Later runs use the cached weights.

For ``--model_name resnet34_cifar100 --dataset cifar100``, supply a local
checkpoint with ``--teacher_checkpoint``. The default path is
``checkpoints/resnet34.pth`` in the repository. The generation launcher
accepts the same override as ``TEACHER_CHECKPOINT``.

Build the documentation
-----------------------

From the repository root, use a Python 3.12 environment to install the
documentation dependencies and build the Sphinx HTML pages.

.. code-block:: shell

   python -m pip install -r docs/requirements.txt
   python -m sphinx -b html -W docs docs/_build/html

Open ``docs/_build/html/index.html`` in your browser.
