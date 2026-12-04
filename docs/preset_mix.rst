ImageNet preset mixes
=====================

The preset mix launchers run several :ref:`structural-presets` with balanced
ImageNet labels. By default, each launcher runs presets ``1,2,4,5,6`` with
1,024 images per preset and 64 images per batch, producing 5,120 images in
total.

* ``run_imagenet_resnet18_crop_preset_mix.sh`` uses the common launcher
  presets and adds crop consistency with a default weight of ``0.05``. This
  objective uses the teacher's full-view prediction as the target for a
  cropped view.
* ``run_imagenet_resnet50_preset_mix.sh`` pins the historical stage schedule
  and shape, erasing, and CAM growth settings. Its crop consistency weight
  is zero.

Preview the commands for a subset from the repository root.

.. code-block:: bash

   DRY_RUN=1 PRESETS=2,6 \
     bash src/scripts/adaptive_erase/run_imagenet_resnet18_crop_preset_mix.sh
   DRY_RUN=1 PRESETS=2,6 \
     bash src/scripts/adaptive_erase/run_imagenet_resnet50_preset_mix.sh

Omit ``DRY_RUN=1`` to start generation. Set ``PRESETS`` to a comma-separated
list of distinct preset numbers. ``IMAGES_PER_PRESET`` sets the sample count
and ``GEN_BATCH`` sets the batch size. Use a sample count divisible by the
batch size to keep balanced-label generation valid. ``GEN_SEED`` sets the
same seed for every run in the mix.

Both launchers write each run under ``OUT_ROOT/presetN_seedS/``, where ``N``
is the preset number and ``S`` is the seed. By default their roots are
``outputs/adaptive_erase/resnet18_crop_preset_mix`` and
``outputs/adaptive_erase/resnet50_preset_mix``. Set a separate ``OUT_ROOT``
for each variant when comparing settings at the same seed.

For sharded generation, set a different ``OUT_ROOT`` for each shard. The
mix launcher sets each preset's output path using its preset number and
seed. This preview shows how two shards can use separate output roots.

.. code-block:: bash

   for shard in 0 1; do
       DRY_RUN=1 PRESETS=2 GEN_BATCH=2 IMAGES_PER_PRESET=4 \
         SHARD_ID="$shard" NUM_SHARDS=2 OUT_ROOT="outputs/shapeq/crop_shard_$shard" \
         bash src/scripts/adaptive_erase/run_imagenet_resnet18_crop_preset_mix.sh
   done

Check crop consistency on a matched pair
-----------------------------------------

Run a short ResNet-18 comparison with the same preset, label schedule, and
stage budget. These settings let the crop objective run on the first
iteration of each stage for this check.

.. code-block:: bash

   launcher=src/scripts/adaptive_erase/run_imagenet_resnet18_crop_preset_mix.sh
   common=(
     PRESETS=2 GPU=-1 GEN_BATCH=1 IMAGES_PER_PRESET=1 GEN_SEED=0 STAGES_ITERS=1,1,1
     CROP_CONSISTENCY_MIN_STAGE=0 CROP_CONSISTENCY_WARMUP_ITERS=0
     CROP_CONSISTENCY_RAMP_ITERS=0 CROP_CONSISTENCY_EVERY=1 CROP_CONSISTENCY_START_CONF=0
   )
   env "${common[@]}" L_CROP_CONSISTENCY=0 \
     OUT_ROOT=outputs/shapeq/crop_baseline bash "$launcher"
   env "${common[@]}" L_CROP_CONSISTENCY=0.05 \
     OUT_ROOT=outputs/shapeq/crop_enabled bash "$launcher"

Open ``preset2_seed0/loss_history_batch0000.txt`` under each output root.
``crop_consistency_weight`` records the scheduled weight and
``crop_consistency_active`` counts samples used by the crop objective.
Expect one active sample per iteration in the second run and zero in the
first. Match the class and image index in the filenames under ``final/``
before comparing the two outputs.

Select a balanced crop and erase mix
------------------------------------

The selector takes a ``crop`` run and an ``erase`` run for each of the five
presets. Each input must contain 1,024 individual ImageNet images covering all
1,000 classes. Pass the run directory or its ``final/`` directory. The
selector reads class IDs from individual image filenames and skips previews.

Use the ResNet-18 launcher with different ``OUT_ROOT`` values and the same
``GEN_SEED`` to prepare matched inputs. Set ``L_CROP_CONSISTENCY=0.05`` for
the crop runs and ``L_CROP_CONSISTENCY=0`` for the erase runs. Each preset
still controls its own CAM erasing objective.

Once both mixes have finished generating, check the inputs and selection
with ``--dry-run``. This example assumes both sets used generation seed 0.

.. code-block:: bash

   crop_root=outputs/shapeq/crop_mix
   erase_root=outputs/shapeq/erase_mix
   inputs=()
   for preset in 1 2 4 5 6; do
       inputs+=(
         "--crop-preset${preset}-dir" "$crop_root/preset${preset}_seed0"
         "--erase-preset${preset}-dir" "$erase_root/preset${preset}_seed0"
       )
   done
   python src/scripts/adaptive_erase/select_crop_erase_preset_mix.py \
     "${inputs[@]}" --seed 42 --output-dir outputs/shapeq/selected_mix --dry-run

Omit ``--dry-run`` to create the selection in a new output directory. The
selection seed controls which classes and images are chosen and is independent
of the generation seed.

Inspect the selected mix
------------------------

The output contains three items.

* ``images/`` holds the 5,120 selected files. Output names include the
  source, preset, and original class label. The default mode copies each
  image. Choose ``--materialize symlink`` or ``--materialize hardlink``
  to link to its source. Hard links require source and output files on the
  same filesystem.
* ``manifest.csv`` lists each image's source path, output name, class,
  preset, and whether it is a base image or one of the extras. Re-running
  with the same inputs and selection seed gives the same manifest.
* ``summary.json`` records the seed, input directories, and class counts.
  Check that every preset has 768 crop and 256 erase images and that
  ``class_count_histogram`` reports 880 classes with five images and
  120 with six.

``base_erase_class_histogram`` checks the distribution before the extras.
Across the five presets, 750 classes use an erase image once and 250 use
one twice. ``extra_class_count`` is 120 because each extra goes to a
different class.

Use :doc:`pickle_export` to package the selected ``images/`` into shard pairs.
