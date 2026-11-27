CAM-guided erasing
==================

Enable ``--use_cam_erasing`` to add a masked-view loss during
synthesis. ShapeQ computes a class activation map for the target label,
masks the highest-scoring pixels, and fills them with the per-channel image
mean. The teacher evaluates the resulting view. The loss sends gradients
through the retained pixels, while the main objective continues to evaluate
the unmasked image.

Run an erasing experiment
-------------------------

.. code-block:: shell

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --target_class 281 --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --batch_size 2 --total_images 2 --seed 0 \
     --use_cam_erasing --lambda_adv_erase 0.05 --cam_erase_ratio 0.3 \
     --erase_min_stage 1 --erase_every 2 --erase_start_conf 0 \
     --save_cam_vis --save_erased_cam --output_dir outputs/shapeq/cam_erasing

With this schedule, stage 0 uses the main objective, and stages 1 and 2 can
apply erasing at iterations 0, 2, and so on. ``--erase_start_conf`` filters
samples by target-class probability on the main teacher view. A threshold
of ``0`` includes every sample on each eligible iteration. Erasing is off
by default. See :doc:`reproducibility` for using a shared checkpoint to
compare settings.

Choose the masked-view objective
--------------------------------

``--erase_loss_mode ce`` uses cross-entropy on the target class and is the
default. ``--erase_loss_mode target_margin`` applies a hinge loss that
goes to zero once the target logit exceeds the strongest competing logit
by at least ``--erase_margin``. The default required margin is ``1.0``.

Compare with an unmasked run
----------------------------

Run the same command with the erasing and erased-CAM options removed. Keep
the teacher, seed, stage schedule, class, and batch size the same, and write
the result to ``outputs/shapeq/cam_baseline``. The seeded erasing jitter uses
its own random stream so it does not shift the main-view jitter sequence.

Compare images with the same global index under both ``final/`` directories.
In the loss histories, compare the shared columns such as ``onehot`` and
``bn``. The erasing run's ``total`` also contains the weighted masked-view
loss, so it measures a different objective from the baseline's ``total``.

Inspect the outputs
-------------------

For a run with erasing enabled and a positive loss weight,
``loss_history_batch0000.txt`` includes the following columns.

* ``adv_erase`` is the unweighted sum of masked-view losses divided by the
  original batch size. The overall objective applies ``--lambda_adv_erase``
  to this value.
* ``erase_active_start`` counts the samples that passed the eligibility
  checks. Both columns are zero for a skipped iteration.
* In ``target_margin`` mode, ``erase_margin`` records the mean target logit
  margin on erased views and ``erase_satisfied_ratio`` gives the fraction
  that meets the required margin. These columns contain ``nan`` on a
  skipped iteration.

``--save_cam_vis`` writes ``erased_iter*.png`` and ``mask_iter*.png`` when
the step used for a saved preview ran erasing. The mask uses white for
retained pixels and black for erased pixels. A sample that was skipped keeps
its original position with an all-white mask. ``--save_erased_cam`` also
writes ``erased_camoverlay_iter*.png`` and ``erased_camheat_iter*.png``.
