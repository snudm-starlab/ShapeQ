Stage 3 residual diagnostics
============================

Use residual diagnostics to measure how much target evidence remains after
the teacher's strongest CAM region is masked. ShapeQ finds the eight-connected
component around the maximum of the Stage 4 CAM, upsamples it to image
coordinates, and fills it with the image's per-channel mean. It compares the
original and masked images using the same teacher and captures Stage 3
Grad-CAM on each view. This measurement leaves latent optimization and batch
normalization statistics unchanged.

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
