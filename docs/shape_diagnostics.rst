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

Analyze CIFAR10 images
----------------------

To analyze the output of the :ref:`foreground-shuffle-comparison`, use the
CIFAR10 dataset settings and the layer names of its ResNet-20 teacher.

.. code-block:: shell

   python src/analyze_shape_diagnostics.py \
     --image_dirs outputs/shapeq/foreground_shuffle/final \
     --dataset cifar10 --model_name resnet20_cifar10 --img_size 32 \
     --gradcam_layer features.stage2 --classifier_feature_layer features.stage3 \
     --occlusion_patch 8 --occlusion_stride 8 --max_images 1 --device cpu \
     --output_dir outputs/shapeq/foreground_diagnostics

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

.. _compare-whole-image-and-foreground-shuffling:
.. _foreground-shuffle-comparison:

Compare foreground shuffling with its control
---------------------------------------------

Preset 2 of the :doc:`generation_launcher` ranks patches by CAM mass on the
clean image and shuffles three to eight selected patches. It asks for a
target-margin drop of at least ``1.0`` relative to the clean view.
``PRESET2_PATCH`` overrides the patch width, which must divide the teacher's
input size.

From the repository root, activate the environment from :doc:`installation`
and run this short CIFAR10 comparison in Bash. Both runs use the same
teacher, seed, target class, stage budget, and CAM erasing settings.
``NO_SHAPE_CONTROL=1`` disables the shape loss in the second run.

.. code-block:: bash

   launcher=src/scripts/adaptive_erase/run_adaptive_gen.sh
   common=(
     DATASET=cifar10 GPU=-1 TARGET_CLASS=7 BATCH=1 TOTAL=1 SEED=0
     STAGES_ITERS=5,8,12 STRUCTURAL_PRESET=2
   )

   env "${common[@]}" NO_SHAPE_CONTROL=0 \
     OUT=outputs/shapeq/foreground_shuffle bash "$launcher"
   env "${common[@]}" NO_SHAPE_CONTROL=1 \
     OUT=outputs/shapeq/foreground_control bash "$launcher"

Read the foreground shuffle results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both ``final/`` directories contain ``synthetic_class0007_img000000.png``.
Use this matching class and image index to place the two outputs side by
side. In ``foreground_shuffle/stage2_32x32/cam/``, open a
``shape_foreground_iter*.png`` mask alongside the ``shape_shuffle_iter*.png``
preview with the same iteration suffix to see which patches moved.

Open ``loss_history_batch0000.txt`` in each run. The control has
``shape_active=0`` throughout. In the shape run, use rows with
``shape_active > 0`` for the margin measurement. These rows include samples
that passed the target-confidence checks and had a usable CAM.

* ``shape_margin`` is the average clean target margin minus the shuffled
  target margin. The target margin is the target logit minus the strongest
  competing logit. A positive drop means shuffling reduced the margin.
* ``shape_satisfied_ratio`` is the fraction of active samples with a drop
  of at least ``1.0``. With a batch of one, expect ``1`` when the sample
  meets that threshold and ``0`` otherwise.

Preset 1 is available for a whole-image shuffle comparison. It asks for the
target logit to be at least ``0.5`` below the strongest competing logit in
the shuffled view. Its ``shape_margin`` records that view's target margin.
