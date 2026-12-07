Generate a full class-balanced dataset
======================================

After :doc:`installation`, run ShapeQ from the repository root.

.. code-block:: shell

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --images_per_class 1 --output_dir outputs/shapeq-imagenet

This run produces 1,000 images, one for every ImageNet class. Set
``--images_per_class N`` to produce exactly N images for each class. Use
``--batch_size`` to fit your available memory. ShapeQ processes a smaller
last batch when the total is uneven.

Read the outputs
----------------

Each file in ``outputs/shapeq-imagenet/final/`` is an individual RGB PNG.
For example, ``synthetic_class0281_img000000.png`` has class ID 281 and
global image index 0. IDs start at zero, and the seeded generation order
mixes classes within batches. Use a fresh ``--output_dir`` for each run.
