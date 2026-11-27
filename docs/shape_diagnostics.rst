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
