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
