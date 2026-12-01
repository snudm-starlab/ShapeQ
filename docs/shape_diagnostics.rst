Shape and localization diagnostics
==================================

Run the offline diagnostic on individual PNGs from a generation run. It
compares Stage 3 Grad-CAM, classifier-input CAM, and the generator's
last-convolution CAM. It also measures how the target logit changes when a
patch is replaced by the dataset mean.

.. code-block:: shell

   python src/analyze_shape_diagnostics.py \
     --image_dirs outputs/shapeq/quickstart/final --model_name resnet18 \
     --max_images 2 --occlusion_patch 56 --occlusion_stride 56 \
     --output_dir outputs/shapeq/quickstart_shape_diagnostics

Pass several ``final/`` directories to compare runs. Use the teacher and
dataset normalization that produced the images. The script reads the target
class from each filename unless you supply ``--target_class``.

Read the outputs
----------------

* ``diagnostics.csv`` records target confidence, CAM geometry, agreement
  between the two CAM variants, and the distribution of positive logit drops
  across occlusion patches.
* Each input directory has a labeled PNG overview and a ``maps/`` directory
  containing per-image NumPy archives with the underlying maps and patch
  coordinates.
* ``diagnostic_config.json`` records the options and model layers used for
  the analysis.

Use :doc:`composition_diagnostics` to measure how specific masked, cropped,
or locally disrupted views change the whole-image margin.

Compare whole-image and foreground shuffling
--------------------------------------------

Presets 1 and 2 of the :doc:`generation_launcher` use different perturbations.
Preset 1 shuffles patches across the whole image. Its objective asks for the
target logit to be at least ``0.5`` below the strongest competing logit in
the shuffled view. Preset 2 ranks patches by clean CAM mass and shuffles
three to eight selected patches. It asks for a target-margin drop of at
least ``1.0`` relative to the clean view. ``PRESET2_PATCH`` overrides the
patch width, which must divide the teacher's input size.

Run a short CIFAR10 comparison with the same teacher, seed, and target class.
The third run disables the shape loss in preset 2 and keeps its CAM erasing
objective active.

.. code-block:: bash

   export DATASET=cifar10 GPU=-1 TARGET_CLASS=7 BATCH=1 TOTAL=1 SEED=0
   export STAGES_ITERS=5,8,12
   launcher=src/scripts/adaptive_erase/run_adaptive_gen.sh

   STRUCTURAL_PRESET=1 OUT=outputs/shapeq/whole_shuffle bash "$launcher"
   STRUCTURAL_PRESET=2 OUT=outputs/shapeq/foreground_shuffle bash "$launcher"
   STRUCTURAL_PRESET=2 NO_SHAPE_CONTROL=1 OUT=outputs/shapeq/foreground_control \
     bash "$launcher"

In ``loss_history_batch0000.txt``, ``shape_active`` counts samples used in
the shape loss. Compare ``shape_satisfied_ratio`` on rows with active
samples. ``shape_margin`` records the shuffled margin for preset 1 and the
clean-to-shuffled margin drop for preset 2. For preset 2, open the
``shape_foreground_iter*.png`` mask and corresponding ``shape_shuffle_iter*.png``
in the stage's ``cam/`` directory to see which patches moved.
