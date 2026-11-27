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

The Bash launcher also accepts these settings through environment variables.
Set ``TARGET_CLASS=-1`` to read class IDs from individual filenames.

.. code-block:: shell

   INPUT_DIR=outputs/shapeq/quickstart/final TARGET_CLASS=-1 \
     OUT=outputs/shapeq/quickstart_composition \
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
