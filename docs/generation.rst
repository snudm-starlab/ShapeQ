How generation works
====================

ShapeQ synthesizes a batch of images by optimizing a tensor of RGB latents. It
assigns the labels once per batch and uses them throughout all stages. The
pretrained teacher stays in evaluation mode with frozen parameters.

Coarse-to-fine stages
---------------------

Each value in ``--resolutions`` is the spatial size of the latent for one
stage. Before the teacher sees an image, ShapeQ converts the latent to an
image and resizes it to ``--img_size``. For example, with ImageNet and
``--resolutions 84,140,224``, the teacher receives a :math:`224 \times 224`
image at every stage. The smaller latent limits the detail that can be
represented early in the run.

``--iters_per_stage`` supplies one iteration budget per stage. At a stage
boundary, ShapeQ adds Gaussian noise if ``--stage_transition_noise`` is
positive, then bilinearly upsamples the latent to the next stage resolution.
Each stage starts a new Adam optimizer. Use ``--lr`` for a shared starting
learning rate or ``--lr_per_stage`` to set one rate per stage. The final
latent resolution must equal the teacher input size specified by
``--img_size``.

Optimization signals
--------------------

The classification loss rewards images that the teacher assigns to the target
label. Batch normalization matching compares teacher activations on the
synthetic batch with the running statistics stored in the pretrained model.
Total variation, latent regularization, class activation map (CAM), and edge
losses provide additional constraints. Enable the optional shape loss with
``--use_shape_shuffle`` to use teacher predictions on spatially perturbed
views during optimization. See :doc:`cli` for the main controls.

Multiscale low-pass objective
-----------------------------

Preset 4 of the :doc:`generation_launcher` trains on a low-pass view for
samples that meet the target-confidence threshold. It downsamples the image
by area averaging and upsamples it to the teacher input size. The objective
penalizes a target logit margin below ``1.0`` on this view. One size is used
per eligible iteration, selected by the stage iteration index modulo the
number of sizes.

The default sizes are ``28,40,56`` for ImageNet and ``8,12,16`` for CIFAR10
and CIFAR100. Set ``PRESET4_LOWPASS_SIZES`` to a comma-separated list of sizes
between 1 and the teacher input width. Here is a short CIFAR10 run and its
matched no-shape control.

.. code-block:: bash

   export DATASET=cifar10 GPU=-1 TARGET_CLASS=7 BATCH=1 TOTAL=1 SEED=0
   export STAGES_ITERS=5,8,12 STRUCTURAL_PRESET=4
   launcher=src/scripts/adaptive_erase/run_adaptive_gen.sh

   OUT=outputs/shapeq/lowpass bash "$launcher"
   NO_SHAPE_CONTROL=1 OUT=outputs/shapeq/lowpass_control bash "$launcher"

Check ``shape_lowpass_size`` and ``shape_margin`` in the loss history after
``shape_active`` becomes positive. The stage's ``cam/`` directory may contain
``shape_lowpass_iter*.png`` previews at visualization steps where the view was
used. Use :doc:`frequency_analysis` to compare the spectra of the final
images from longer runs with the same settings.
