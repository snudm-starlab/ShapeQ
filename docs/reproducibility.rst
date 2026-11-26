Reproducible batch runs
=======================

Set ``--seed`` to reproduce the random draws for a run. ShapeQ adds the
global batch index to the supplied seed before initializing that batch. Use
the same teacher weights, generation options, device type, and software
versions when comparing outputs.

Split a run by batch index
--------------------------

``--batch_start`` is inclusive and ``--batch_end`` is exclusive. Each process
uses the full run's ``--total_images`` and ``--batch_size`` to calculate the
global batch indices. Set a separate output directory for each process so its
stage previews stay with its own results.

The following commands split eight images into two ranges of two batches.
``--balanced_labels`` assigns classes across the full eight-image schedule
and requires ``--total_images`` to be divisible by ``--batch_size``.

.. code-block:: shell

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --seed 0 --target_class -1 --balanced_labels --batch_size 2 --total_images 8 \
     --batch_start 0 --batch_end 2 --output_dir outputs/shapeq/batches_0_2

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --seed 0 --target_class -1 --balanced_labels --batch_size 2 --total_images 8 \
     --batch_start 2 --batch_end 4 --output_dir outputs/shapeq/batches_2_4

The individual images under the two ``final/`` directories can be collected
together. Their ``img`` suffixes keep the global image indices, from
``img000000`` through ``img000007`` in this example.
