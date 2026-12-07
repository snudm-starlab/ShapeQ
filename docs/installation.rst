Installation
============

From the repository root, install the dependencies with Python 3.12.

.. code-block:: shell

   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt

ShapeQ uses CUDA when available and falls back to the CPU. For GPU setup,
choose the appropriate wheel with the `PyTorch installation selector
<https://pytorch.org/get-started/locally/>`_.

Teacher weights
---------------

.. list-table::
   :header-rows: 1

   * - Dataset
     - Supported teachers
     - Weights
   * - ImageNet
     - ``resnet18`` (default), ``resnet50``
     - Downloaded on first use, then cached under ``~/.torch/models/``.
   * - CIFAR-10
     - ``resnet20_cifar10``
     - Downloaded on first use, then cached under ``~/.torch/models/``.
   * - CIFAR-100
     - ``resnet34_cifar100``
     - Local checkpoint at ``checkpoints/resnet34.pth`` or a path passed with
       ``--teacher_checkpoint``.

Use ``--teacher_checkpoint`` to supply local weights for the selected
teacher architecture.

Build the documentation
-----------------------

.. code-block:: shell

   python -m pip install -r docs/requirements.txt
   python -m sphinx -b html -W docs docs/_build/html

Open ``docs/_build/html/index.html``.
