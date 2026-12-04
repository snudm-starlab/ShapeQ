Command-line options
====================

Run the ShapeQ entry point from the repository root to see the shared
generator options alongside the ShapeQ-specific options:

.. code-block:: shell

   python src/shapeq.py --help

The options below cover the main controls for an ImageNet generation run.
See :doc:`quickstart` for a complete command.

.. list-table::
   :header-rows: 1
   :widths: 37 63

   * - Option
     - Purpose
   * - ``--dataset``, ``--model_name``
     - Select the dataset settings and the pretrained teacher.
   * - ``--resolutions``, ``--iters_per_stage``
     - Set one latent resolution and iteration budget per stage.
   * - ``--target_class``
     - Set a zero-based class ID for every image. Use ``-1`` to generate
       images across classes.
   * - ``--batch_size``, ``--total_images``
     - Set the batch size and requested sample count. An unsharded run
       writes full batches, so ``--batch_size 2 --total_images 3`` produces
       four images. With ``--balanced_labels`` and ``--target_class -1``,
       the requested count must be divisible by the batch size.
   * - ``--use_shape_shuffle``, ``--shape_loss_mode``
     - Enable the shape loss and choose how teacher predictions are evaluated
       on perturbed views.
   * - ``--lambda_cam_area``, ``--cam_area_min``, ``--cam_area_max``
     - Set the weight and target band for the soft CAM area constraint.
       A weight of ``0`` disables this constraint.
   * - ``--use_cam_erasing``, ``--lambda_adv_erase``, ``--cam_erase_ratio``
     - Enable the masked-view objective and set its weight and mask fraction.
       Erasing is disabled by default.
   * - ``--erase_min_stage``, ``--erase_every``
     - Select the first eligible stage and the iteration interval. Stage and
       iteration indices start at zero, and the interval restarts each stage.
   * - ``--erase_start_conf``
     - Require a minimum target-class probability on the main teacher view
       before erasing a sample. The default of ``0`` admits the whole batch.
   * - ``--erase_k_max``, ``--erase_conf_abs``, ``--erase_conf_drop``
     - Set the round cap and the absolute and relative confidence required
       for another round. The default cap of ``1`` gives a single round.
   * - ``--erase_round_decay``
     - Multiply the previous round weight by this value for each later
       round. ``1`` keeps all round weights equal.
   * - ``--save_erased_cam``
     - Save the erased view's CAM overlay and heatmap. See :doc:`cam_erasing`
       for the required options and example outputs.
   * - ``--use_stage3_peak_metrics``, ``--use_stage3_residual_metrics``
     - Measure Stage 3 Grad-CAM peaks and the target evidence left after
       masking the main CAM region. See :doc:`residual_diagnostics`.
   * - ``--seed``, ``--output_dir``, ``--save_cam_vis``
     - Set the random seed, choose where to save outputs, and enable CAM
       visualization.

.. _generation-outputs:

Output files
------------

ShapeQ writes these files under ``--output_dir``.

* ``final/synthetic_class*_img*.png`` contains individual labeled images.
  The ``img`` suffix is the global image index across all batch ranges.
  Use these files for diagnostics and :doc:`pickle_export`.
* ``final/final_grid_batch*.png`` and ``final/latent_checkpoint_batch*.pt``
  contain a preview grid and the final latent state for each global batch.
* ``loss_history_batch*.txt`` contains tab-separated values for each
  optimization step. Use ``stage`` and ``iteration`` together, since
  the iteration index restarts for each stage.
* ``stageN_HxH/`` contains previews for stage ``N`` at latent resolution
  ``H``. Enable ``--save_cam_vis`` for the ``cam/`` subdirectory. Preview
  filenames use the stage and iteration, so later batches can replace
  previews at the same path.

For measurements specific to a run mode, see :doc:`cam_erasing` and
:doc:`residual_diagnostics`.

Code entry points
-----------------

* ``src/shapeq.py`` runs the Python generation CLI used in the
  :doc:`quickstart`.
* ``src/scripts/adaptive_erase/run_adaptive_gen.sh`` applies dataset profiles,
  presets, and batch ranges. See the :doc:`generation_launcher`.
* ``src/scripts/adaptive_erase/select_crop_erase_preset_mix.py`` selects a
  balanced ImageNet sample set and writes its provenance. See :doc:`preset_mix`.
* ``src/make_pickle.py`` exports normalized images and labels from
  explicit image directories. See :doc:`pickle_export` for the CLI and file
  layout.
