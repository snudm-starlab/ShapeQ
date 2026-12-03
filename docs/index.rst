ShapeQ documentation
====================

ShapeQ synthesizes labeled images from a pretrained image classifier without
access to its original training images. It optimizes image latents at
progressively higher resolutions using target labels and the teacher's batch
normalization statistics.

.. Add the main figure below the project introduction when it is available.

The generator supports shape losses and class activation map (CAM) erasing
for controlled experiments. It saves synthetic PNGs, CAM previews, and
iteration-level loss histories so you can inspect each run.

Follow the :doc:`quickstart` to generate and inspect your first samples.
Then run the :ref:`foreground-shuffle-comparison` to compare two matched
generation runs. Use the :doc:`generation_launcher` to select a preset or
split a larger run.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 1
   :caption: Method

   generation
   cam_erasing

.. toctree::
   :maxdepth: 1
   :caption: Experiments & Diagnostics

   generation_launcher
   preset_mix
   reproducibility
   cascade_quickstart
   composition_diagnostics
   shape_diagnostics
   residual_diagnostics
   frequency_analysis

.. toctree::
   :maxdepth: 1
   :caption: Reference

   cli
   pickle_export
