Generation launcher
===================

``src/scripts/adaptive_erase/run_adaptive_gen.sh`` runs the ShapeQ generator
with dataset-specific defaults. Follow the :doc:`quickstart` for a complete
first generation. From the repository root, use ``DRY_RUN=1`` to preview a
launcher's resolved options in a command you can paste into Bash. This skips
Python and creates no output files.

.. code-block:: bash

   DRY_RUN=1 DATASET=cifar10 STRUCTURAL_PRESET=2 \
     bash src/scripts/adaptive_erase/run_adaptive_gen.sh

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

See :ref:`teacher-weights` for download and checkpoint setup.

Common overrides
----------------

Set ``PYTHON_BIN`` to use a specific Python executable. Relative ``OUT`` and
``TEACHER_CHECKPOINT`` paths resolve from the directory where you run the
launcher.

``L_SHAPE`` sets the shape loss weight. Set ``L_ERASE`` to a positive weight
to enable :doc:`cam_erasing` and save erased CAM previews. Enable
``STAGE3_RESIDUAL_METRICS=1`` to record :doc:`residual_diagnostics`.

.. _structural-presets:

Structural presets
------------------

Set ``STRUCTURAL_PRESET`` to select a recipe. A preset applies its objective
and schedule settings after the general environment overrides.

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

Set ``NO_SHAPE_CONTROL=1`` to compare a run with shape loss enabled against
the same recipe with the shape loss disabled. The default output path adds
``_presetN`` for a nonzero preset and ``_noshape`` for that control, before
any shard suffix. If you supply ``OUT``, give each comparison run a different
path.

The :ref:`foreground-shuffle-comparison` shows a complete preset 2 example
and explains how to read its sample-level outputs and loss history.

See :doc:`preset_mix` for launchers that run several ImageNet presets with a
shared sample count, batch size, and seed.

Split a run into shards
-----------------------

Set ``SHARD_ID`` and ``NUM_SHARDS`` to divide a full run into contiguous batch
ranges. Shard IDs start at zero. Each shard receives at least one batch, and
the first shards get one extra batch when the split is uneven. To specify the
range yourself, use ``BATCH_START`` (inclusive) and ``BATCH_END`` (exclusive)
in place of the shard settings.

The shard settings must satisfy ``0 <= SHARD_ID < NUM_SHARDS``.
``NUM_SHARDS`` can be at most the number of global batches, which is
``ceil(TOTAL / BATCH)``. For example, ``TOTAL=6 BATCH=2`` gives three batches
and allows at most three shards. ``NUM_SHARDS=4`` stops before generation.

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