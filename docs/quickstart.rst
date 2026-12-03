Quick start
===========

Generate four ImageNet samples for class 281 using a ResNet-18 teacher. The
following example uses a few optimization steps per stage to check that the
generator runs and writes its outputs. Use more steps for synthesis experiments.

From the repository root, activate the environment from :doc:`installation`
and run:

.. code-block:: shell

   python src/shapeq.py \
     --dataset imagenet --model_name resnet18 --target_class 281 \
     --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --batch_size 4 --total_images 4 --seed 0 \
     --save_cam_vis --output_dir outputs/shapeq/quickstart

The stage resolutions control the size of the image latent. ShapeQ upsamples
the latent to ``224 x 224`` before passing the image to the teacher at each
stage. ``--seed`` fixes the random seed for the run.

Inspect the results
-------------------

Open ``outputs/shapeq/quickstart`` and look for:

* The four individual PNGs in ``final/``. Their filenames range from
  ``synthetic_class0281_img000000.png`` to ``synthetic_class0281_img000003.png``.
* ``final/final_grid_batch0000.png``, a preview of the four samples.
* ``stage2_224x224/cam/camoverlay_iter00003.png``, the final-stage class
  activation map overlaid on the generated images.
* ``loss_history_batch0000.txt``, a tab-separated history of the optimization
  steps.

See :ref:`generation-outputs` for the file layout in multi-batch runs.

Continue with the :ref:`foreground-shuffle-comparison` to generate a matched
pair and read the shape metrics alongside the images. To package the four
samples from this run, follow :doc:`pickle_export`.
