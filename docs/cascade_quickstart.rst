Compare one and three erasing rounds
====================================

Use a shared stage 0 checkpoint to compare one erasing round with three
rounds on the same starting images. Run the commands below in Bash from the
repository root after completing :doc:`installation`.

.. code-block:: bash

   common=(
     --dataset imagenet --model_name resnet18 --target_class 281
     --resolutions 84,140,224 --iters_per_stage 2,2,3
     --batch_size 2 --total_images 2 --seed 0
   )
   run_dir=outputs/shapeq/cascade_check

   python src/shapeq.py "${common[@]}" \
     --save_stage0_state "$run_dir/shared/stage0.pt" \
     --output_dir "$run_dir/checkpoint_run"

   for rounds in 1 3; do
     python src/shapeq.py "${common[@]}" \
       --load_stage0_state "$run_dir/shared/stage0.pt" \
       --use_cam_erasing --lambda_adv_erase 0.05 --cam_erase_ratio 0.2 \
       --erase_min_stage 1 --erase_every 2 --erase_k_max "$rounds" \
       --erase_conf_abs 0 --erase_conf_drop 0 --erase_round_decay 0.5 \
       --save_cam_vis --output_dir "$run_dir/rounds_${rounds}"
   done

The zero confidence thresholds make this a fixed-round comparison. Set
``--erase_conf_abs 0.1 --erase_conf_drop 0.6`` in the three-round run to let
samples stop early. See :doc:`cam_erasing` for the thresholds and loss fields.

The three-round run's ``loss_history_batch0000.txt`` should contain
``0,0,0,2`` in ``erase_round_hist`` on scheduled iterations. That row means
both samples completed all three rounds. Compare the keep masks under
``stage2_224x224/cam/`` and the matching image indices under ``final/``.
