Composition diagnostics
=======================

Use this diagnostic to compare the teacher's predictions on whole, partial,
and locally disrupted views of an existing ImageNet synthesis run. It
evaluates the images with a frozen teacher and saves comparison metrics and
previews. Run :doc:`quickstart` to generate a small input set.

.. code-block:: shell

   python src/diagnose_composition_views.py \
     --input_dir outputs/shapeq/quickstart/final --model_name resnet18 \
     --max_images 2 --part_blocks 2 --broken_blocks 3 --broken_trials 1 \
     --output_dir outputs/shapeq/quickstart_composition

The diagnostic reads each label from its image filename. To use a saved
grid instead, replace ``--input_dir`` with ``--grid_image`` and supply
``--grid_count`` and a common ``--target_class`` for its images. Match
``--model_name`` to the teacher that generated the input images.

The Bash launcher can run the same diagnostic using environment variables.
``TARGET_CLASS=-1`` reads class IDs from individual filenames. This example
uses a separate output directory so both reports can be inspected.

.. code-block:: shell

   INPUT_DIR=outputs/shapeq/quickstart/final MODEL=resnet18 TARGET_CLASS=-1 \
     MAX_IMAGES=2 PART_BLOCKS=2 BROKEN_BLOCKS=3 BROKEN_TRIALS=1 \
     OUT=outputs/shapeq/quickstart_composition_bash \
     bash src/scripts/adaptive_erase/run_composition_diagnostic.sh

Read the results
----------------

* ``part_metrics.tsv`` compares the whole image with a region centered on
  the strongest class activation. The masked view keeps the region in place
  and the crop view resizes it to the teacher's input size.
* ``broken_metrics.tsv`` compares the whole image with views that shuffle
  or rotate patches in a region around the strongest activation.
* ``summary.tsv`` reports the margin gap and ``active_ratio`` by view and
  block size. The gap is the whole-image target margin minus the view margin,
  where each margin is the target logit minus the strongest competitor's
  logit. ``active_ratio`` is the fraction of comparisons with a gap below
  ``--required_gap``.

Use the PNG previews to check which regions contributed to the measured gaps.
The summary shows how hard the views are for this teacher and input set.

Compare preset 5 with its no-shape control
------------------------------------------

Preset 5 of the :doc:`generation_launcher` asks for a margin gap of at least
``1.0`` between the whole image and each of two views. One keeps only the
strongest CAM cell. The other shuffles or rotates patches locally, alternating
the transform each iteration. Set ``PRESET5_GRID_SIZE`` to change the grid
size from its default of ``6`` for ImageNet or ``4`` for CIFAR10 and CIFAR100.

Generate two images with the same teacher, seed, class, and stage budget.
Both runs have CAM erasing disabled. ``NO_SHAPE_CONTROL=1`` also removes the
composition objective, giving a baseline for the margin comparison.

.. code-block:: bash

   export DATASET=imagenet MODEL=resnet18 GPU=-1 TARGET_CLASS=281
   export BATCH=1 TOTAL=1 SEED=0 STAGES_ITERS=80,120,180 STRUCTURAL_PRESET=5
   launcher=src/scripts/adaptive_erase/run_adaptive_gen.sh

   for control in 0 1; do
       run_dir="outputs/shapeq/composition_$control"
       NO_SHAPE_CONTROL="$control" OUT="$run_dir" bash "$launcher"
       python src/diagnose_composition_views.py \
         --input_dir "$run_dir/final" --model_name resnet18 --device cpu \
         --max_images 1 --part_blocks 2 --broken_blocks 3 --broken_trials 1 \
         --output_dir "$run_dir/diagnostics"
   done

Compare ``mean_gap`` for the same view type and block size in both
``summary.tsv`` files. During generation, ``shape_part_gap`` and
``shape_broken_gap`` record the margin gaps for the online views in the
loss history when ``shape_active`` is positive. The ``shape_part_iter*.png``
and ``shape_broken_iter*.png`` previews show those views when they are
available at a visualization step.
