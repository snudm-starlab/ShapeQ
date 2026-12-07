Command-line options
====================

.. code-block:: shell

   python src/shapeq.py --help

.. list-table::
   :header-rows: 1

   * - Option
     - Purpose
   * - ``--dataset``
     - Choose ``imagenet``, ``cifar10``, or ``cifar100``. Default ``imagenet``.
   * - ``--model_name``
     - Teacher architecture. Defaults to the teacher for the chosen dataset.
   * - ``--teacher_checkpoint``
     - Path to a local checkpoint for the selected teacher.
   * - ``--images_per_class``
     - Required number of images to generate for each class.
   * - ``--batch_size``
     - Maximum images optimized together. Default 20.
   * - ``--resolutions``, ``--iters_per_stage``
     - Comma-separated latent resolutions and optimization steps. Use the
       same number of values for both options. The last resolution must
       equal the teacher input size.
   * - ``--seed``
     - Seed for shuffling labels and initializing latent optimization.
       Default 0.
   * - ``--output_dir``
     - Run directory. ShapeQ creates ``final/`` inside it for labeled PNGs.
       Default ``outputs/shapeq``.
