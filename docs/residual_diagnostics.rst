Stage 3 residual diagnostics
============================

Use residual diagnostics to measure how much target evidence remains after
the teacher's strongest CAM region is masked. ShapeQ finds the eight-connected
component around the maximum of the Stage 4 CAM, upsamples it to image
coordinates, and fills it with the image's per-channel mean. It compares the
original and masked images using the same teacher and captures Stage 3
Grad-CAM on each view. This measurement leaves latent optimization and batch
normalization statistics unchanged.

For the three-stage CIFAR10 ResNet-20 teacher, the classifier CAM uses
``features.stage3`` and Grad-CAM uses ``features.stage2``. The startup log
prints the selected layer names under ``CAM hook`` and ``Diagnostic hook``.
Look for the resulting measurements in the ``stage3_*`` outputs described
below.

Configure the measurement
-------------------------

* Enable ``--use_stage3_peak_metrics`` and ``--use_stage3_residual_metrics``
  together. ``--stage3_peak_metric_every`` controls the measurement interval
  within each stage.
* ``--stage3_residual_cam_threshold`` selects the region relative to the
  CAM maximum and defaults to ``0.5``.
* ``--stage3_residual_dilation`` expands the region in image pixels and
  defaults to ``0``.
* ``--stage3_residual_mask_feather`` smooths the mask with a square averaging
  kernel and defaults to ``7``. Use ``1`` for a hard mask. An even kernel
  width is rounded up to the next odd width.

Read the outputs
----------------

``loss_history_batchNNNN.txt`` adds residual columns when the diagnostic is
enabled. ``stage3_residual_measured`` marks scheduled measurements. The valid
ratio counts samples with a usable Stage 4 region. The spatial valid ratio
also requires usable Stage 3 Grad-CAM in both views. Undefined values are
written as ``nan``.

The target margin is the target logit minus the strongest competitor's
logit. ``stage3_margin_drop`` is the original margin minus the masked margin.
The residual margin ratio uses the nonnegative masked margin and requires a
positive original margin. The confidence ratio compares the two target
probabilities. The retained fraction measures how often the masked view
still predicts the target class.

``stage3_residual_peak_shift`` measures the displacement of the dominant
Stage 3 peak in normalized image coordinates. The outside-peak ratio counts
peaks where the resized mask weight is below ``0.5``. Outside CAM mass is
the fraction of masked-view Grad-CAM weighted by the complement of the mask.

``stage3_residual_history_batchNNNN.tsv`` contains the per-sample values,
indexed by stage, resolution, iteration, and the sample's position in its
batch. With ``--save_cam_vis``, the stage's ``cam/`` directory contains the
selected mask, the masked image, and a residual Grad-CAM overlay that marks
the dominant peak in green when the spatial measurement is valid.

Run a matched ImageNet comparison
---------------------------------

Run these commands in Bash from the repository root. Both runs enable the
Stage 3 peak measurement. The second also measures evidence after masking.

.. code-block:: bash

   common=(
     --dataset imagenet --model_name resnet18 --target_class 281
     --resolutions 84,140,224 --iters_per_stage 2,2,3
     --batch_size 2 --total_images 2 --seed 0
     --use_stage3_peak_metrics --stage3_peak_metric_every 2 --save_cam_vis
   )
   run_dir=outputs/shapeq/residual_check

   python src/shapeq.py "${common[@]}" --output_dir "$run_dir/baseline"
   python src/shapeq.py "${common[@]}" --use_stage3_residual_metrics \
     --stage3_residual_dilation 2 --stage3_residual_mask_feather 5 \
     --output_dir "$run_dir/residual"

At a fixed seed and with the same teacher and device, the final images
from the two runs should match. The residual run should have eight sample
rows in ``stage3_residual_history_batch0000.tsv``. There are two samples
and four scheduled measurements across the three stages. Compare the
residual overlay with the original Stage 3 peak overlay in
``residual/stage2_224x224/cam/``.

Inspect the CAM growth schedule
-------------------------------

Preset 6 of the :doc:`generation_launcher` enables both diagnostics and
adds a three-phase CAM schedule to generation.

* During ``seed``, the compactness objective concentrates the CAM while
  the area objective is inactive. This lasts through stage 0 and the first
  100 iterations of stage 1.
* During ``grow``, the target area band moves from ``0.10–0.15`` to
  ``0.30–0.40`` by default. The target interpolates over 1,500 iterations
  after warm-up in stage 1 and reaches the final band by stage 2.
* During ``refine``, the area and compactness losses are switched off.
  The transition can occur in the final stage after the final band is in
  effect and a full stability window meets the area, classification, and
  largest-connected-component criteria.

This CIFAR10 example runs through the seed and grow phases on CPU.

.. code-block:: bash

   DATASET=cifar10 GPU=-1 TARGET_CLASS=7 BATCH=1 TOTAL=1 SEED=0 \
     STRUCTURAL_PRESET=6 STAGES_ITERS=2,104,3 STAGE3_PEAK_EVERY=50 \
     OUT=outputs/shapeq/cam_growth bash src/scripts/adaptive_erase/run_adaptive_gen.sh

Inspect ``cam_phase``, ``cam_area_target_min``, ``cam_area_target_max``, and
``cam_area_weight`` in ``loss_history_batch0000.txt`` to follow the schedule.
For longer runs, the ``cam_phase_window_*`` fields show the rolling values
used to decide whether to enter refinement. The residual TSV and CAM
previews described above remain available throughout the schedule.
