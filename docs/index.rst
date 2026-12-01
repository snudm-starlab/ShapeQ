ShapeQ documentation
====================

ShapeQ generates synthetic images by optimizing a coarse-to-fine image latent
against a pretrained teacher model. The generator uses class targets and the
teacher's batch normalization statistics to guide synthesis without loading
the original training images.

.. toctree::
   :maxdepth: 2

   installation
   quickstart
   generation
   generation_launcher
   cli
   reproducibility
   cam_erasing
   cascade_quickstart
   composition_diagnostics
   shape_diagnostics
   residual_diagnostics
   frequency_analysis
