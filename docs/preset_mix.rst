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
list of distinct preset numbers. Set
``IMAGES_PER_PRESET`` and ``GEN_BATCH`` to change the sample count and batch
size. Use a sample count divisible by the batch size to keep balanced-label
generation valid. ``GEN_SEED`` sets the same seed for every run in the mix.

Both launchers write each run under ``OUT_ROOT/presetN_seedS/``, where ``N``
is the preset number and ``S`` is the seed. By default their roots are
``outputs/adaptive_erase/resnet18_crop_preset_mix`` and
``outputs/adaptive_erase/resnet50_preset_mix``. Set a separate ``OUT_ROOT``
for each variant when comparing settings at the same seed.
