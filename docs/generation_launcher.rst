Generation launcher
===================

``src/scripts/adaptive_erase/run_adaptive_gen.sh`` runs the ShapeQ generator
with dataset-specific defaults. After :doc:`installation`, run the following
command from the repository root to check the launcher on the CPU. It generates
one image and saves it under ``outputs/shapeq/launcher_check/final/``.

.. code-block:: bash

   DATASET=imagenet GPU=-1 TARGET_CLASS=281 BATCH=1 TOTAL=1 \
     STAGES_ITERS=1,1,1 OUT=outputs/shapeq/launcher_check \
     bash src/scripts/adaptive_erase/run_adaptive_gen.sh

Add ``DRY_RUN=1`` to print the resolved command in a form you can paste into
Bash. The preview skips Python and creates no output files.

Dataset defaults
----------------

.. list-table::
   :header-rows: 1

   * - ``DATASET``
     - Default teacher
     - Stage resolutions
   * - ``imagenet``
     - ``resnet18``
     - 84, 140, 224
   * - ``cifar10``
     - ``resnet20_cifar10``
     - 12, 20, 32
   * - ``cifar100``
     - ``resnet34_cifar100``
     - 12, 20, 32

ImageNet and CIFAR10 download weights on first use if the teacher cache is
empty. For CIFAR100, set ``TEACHER_CHECKPOINT`` to a local checkpoint or place
it at ``checkpoints/resnet34.pth`` in the repository.

Common overrides
----------------

Set ``PYTHON_BIN`` to use a specific Python executable. Relative ``OUT`` and
``TEACHER_CHECKPOINT`` paths resolve from the directory where you run the
launcher.

``L_SHAPE`` sets the shape loss weight. To compare against a run with shape
loss enabled, reuse the same settings with ``NO_SHAPE_CONTROL=1``. The
launcher sets the shape loss weight to zero and appends ``_noshape`` to the
default output directory. Set ``L_ERASE`` to a positive weight to enable CAM
erasing and save erased CAM previews. See :doc:`cam_erasing` for how erasing
is applied. Enable ``STAGE3_RESIDUAL_METRICS=1`` to record
:doc:`residual_diagnostics`.

.. _structural-presets:

Structural presets
------------------

Set ``STRUCTURAL_PRESET`` to select a recipe. A preset applies its objective
and schedule settings after the general environment overrides. Use
``DRY_RUN=1`` to inspect the resulting arguments before launching a run.

.. list-table::
   :header-rows: 1

   * - Preset
     - Main objective
     - CAM erasing
   * - ``0`` (default)
     - Use the launcher settings directly.
     - Controlled by ``L_ERASE``
   * - ``1``
     - Reduce the target margin after shuffling patches across the image.
     - Enabled
   * - ``2``
     - Reduce the target margin after shuffling CAM-selected patches.
     - Enabled
   * - ``4``
     - Preserve the target margin across rotating low-pass sizes.
     - Enabled
   * - ``5``
     - Enforce margin gaps between the whole image and partial or disrupted views.
     - Disabled
   * - ``6``
     - Schedule CAM seeding, growth, and refinement.
     - Disabled

For presets 1, 2, 4, and 5, set ``NO_SHAPE_CONTROL=1`` to compare against the
same recipe with the shape loss disabled. With a nonzero preset the default
output path includes ``_presetN`` before any control and shard suffixes. If
you supply ``OUT``, give each comparison run a different path.

See :doc:`preset_mix` for launchers that run several ImageNet presets with a
shared sample count, batch size, and seed.

Split a run into shards
-----------------------

Set ``SHARD_ID`` and ``NUM_SHARDS`` to divide a full run into contiguous batch
ranges. Shard IDs start at zero. Each shard receives at least one batch, and
the first shards get one extra batch when the split is uneven. To specify the
range yourself, use ``BATCH_START`` (inclusive) and ``BATCH_END`` (exclusive)
in place of the shard settings.

Keep ``TOTAL``, ``BATCH``, ``SEED``, the teacher, and the other generation
settings the same across shards. Each shard uses the same global class
schedule and keeps the global image indices in its output filenames. The
default output paths end in ``_shard{SHARD_ID}of{NUM_SHARDS}``. When supplying
``OUT``, use a separate directory per shard.

The default ``BALANCED_LABELS=1`` applies when ``TARGET_CLASS=-1`` and
requires ``TOTAL`` to be divisible by ``BATCH``.

This example assigns five CIFAR10 images to three shards in groups of two,
two, and one.

.. code-block:: bash

   for shard in 0 1 2; do
       DATASET=cifar10 GPU=-1 BATCH=1 TOTAL=5 SEED=0 STAGES_ITERS=1,1,1 \
         SHARD_ID="$shard" NUM_SHARDS=3 OUT="outputs/shapeq/shard_$shard" \
         bash src/scripts/adaptive_erase/run_adaptive_gen.sh
   done

Collect the ``synthetic_*.png`` images from each shard's ``final/`` directory. See
:doc:`reproducibility` for the equivalent Python CLI options and how to compare
runs with a shared starting latent.
