CAM-guided erasing
==================

Enable ``--use_cam_erasing`` to add a masked-view loss during
synthesis. ShapeQ computes a class activation map for the target label,
masks the highest-scoring pixels, and fills them with the per-channel image
mean. The teacher evaluates the resulting view. The loss sends gradients
through the retained pixels, while the main objective continues to evaluate
the unmasked image.

.. _matched-cam-erasing:

Run an erasing experiment
-------------------------

Run this pair from the repository root in Bash to generate an unmasked
baseline and a run with CAM erasing. Both commands share the teacher, target
class, seed, and stage schedule.

.. code-block:: bash

   common=(
     --dataset imagenet --model_name resnet18 --target_class 281
     --resolutions 84,140,224 --iters_per_stage 2,2,3
     --batch_size 2 --total_images 2 --seed 0 --save_cam_vis
   )

   python src/shapeq.py "${common[@]}" --output_dir outputs/shapeq/cam_baseline
   python src/shapeq.py "${common[@]}" \
     --use_cam_erasing --lambda_adv_erase 0.05 --cam_erase_ratio 0.3 \
     --erase_min_stage 1 --erase_every 2 --erase_start_conf 0 \
     --save_erased_cam --output_dir outputs/shapeq/cam_erasing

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

Apply multiple rounds
---------------------

``--erase_k_max`` caps the rounds applied on each eligible optimization
step. Its default is ``1``. In subsequent rounds, ShapeQ recomputes CAM on
the unjittered masked view and selects the highest-scoring pixels that are
still visible. Each round targets the same fraction of the full image and
leaves at least one pixel visible across all rounds.

After round :math:`k`, a sample continues if its target probability
:math:`p_k` is at least ``--erase_conf_abs`` and at least
``--erase_conf_drop`` times :math:`p_{k-1}`. The initial :math:`p_0` is
the target probability on the main teacher view. The round that triggers
a stop still contributes its loss. The two thresholds default to ``0.1``
and ``0.6`` respectively.

Each round sums the loss for its active samples and divides by the original
batch size. The first round has weight ``1`` and every later round multiplies
that weight by ``--erase_round_decay``. With ``--use_soft_cam_edge``, later
rounds add their CAMs to the foreground mask used by the next optimization
step.

Compare with an unmasked run
----------------------------

Erasing jitter uses its own seeded random stream, preserving the
main-view jitter sequence across the two runs.

Compare images with the same global index under both ``final/`` directories.
In the loss histories, compare the shared columns such as ``onehot`` and
``bn``. The erasing run's ``total`` also contains the weighted masked-view
loss, so it measures a different objective from the baseline's ``total``.

Inspect the outputs
-------------------

For a run with erasing enabled and a positive loss weight,
``loss_history_batch0000.txt`` includes the following columns.

* ``adv_erase`` sums the masked-view losses across rounds after applying the
  round decay and dividing by the original batch size. The overall objective
  applies ``--lambda_adv_erase`` to this value.
* ``erase_active_start`` counts the samples that passed the eligibility
  checks. Both columns are zero for a skipped iteration.
* In ``target_margin`` mode, ``erase_margin`` averages the measured target
  logit margins across samples and rounds. ``erase_satisfied_ratio`` gives
  the fraction of those measurements that meet the required margin. Both
  columns contain ``nan`` on a skipped iteration.
* With ``--erase_k_max`` above ``1``, ``erase_rounds_mean``,
  ``erase_rounds_min``, and ``erase_rounds_max`` summarize round counts for
  the entire batch. ``erase_round_hist`` lists the sample counts starting at
  zero rounds. For example, ``1,2,0,1`` describes one skipped sample, two
  samples that ran one round, and one that ran three.

``--save_cam_vis`` writes ``erased_iter*.png`` and ``mask_iter*.png`` when
the step used for a saved preview ran erasing. The mask uses white for
retained pixels and black for erased pixels. A sample that was skipped keeps
its original position with an all-white mask. ``--save_erased_cam`` also
writes ``erased_camoverlay_iter*.png`` and ``erased_camheat_iter*.png``.
