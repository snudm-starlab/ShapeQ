Reproducible batch runs
=======================

Set ``--seed`` to reproduce the random draws for a run. ShapeQ adds the
global batch index to the supplied seed before initializing that batch. Use
the same teacher weights, generation options, device type, and software
versions when comparing outputs.

Split a run by batch index
--------------------------

``--batch_start`` is inclusive and ``--batch_end`` is exclusive. Each process
uses the full run's ``--total_images`` and ``--batch_size`` to calculate the
global batch indices. Set a separate output directory for each process so its
stage previews stay with its own results.

The :doc:`generation_launcher` can calculate these ranges from ``SHARD_ID``
and ``NUM_SHARDS``.

The following commands split eight images into two ranges of two batches.
``--balanced_labels`` assigns classes across the full eight-image schedule
and requires ``--total_images`` to be divisible by ``--batch_size``.

.. code-block:: shell

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --seed 0 --target_class -1 --balanced_labels --batch_size 2 --total_images 8 \
     --batch_start 0 --batch_end 2 --output_dir outputs/shapeq/batches_0_2

   python src/shapeq.py --dataset imagenet --model_name resnet18 \
     --resolutions 84,140,224 --iters_per_stage 2,2,3 \
     --seed 0 --target_class -1 --balanced_labels --batch_size 2 --total_images 8 \
     --batch_start 2 --batch_end 4 --output_dir outputs/shapeq/batches_2_4

The individual images under the two ``final/`` directories can be collected
together. Their ``img`` suffixes keep the global image indices, from
``img000000`` through ``img000007`` in this example.

Start two experiments from the same latent
------------------------------------------

For a controlled comparison of later-stage objectives, save the state at the
end of stage 0 and load it in each comparison run. The checkpoint contains the
labels and the latent after its transition to stage 1. ShapeQ creates a new
optimizer for stage 1 and initializes the random streams from the run seed.

Add ``--save_stage0_state`` to the :doc:`quickstart` command and update its
``--output_dir`` to save the reference images to a dedicated directory.

.. code-block:: shell

   --save_stage0_state outputs/shapeq/shared/stage0.pt \
   --output_dir outputs/shapeq/reference_full

In both comparison runs, use the same seed, teacher, batch size, and stage
schedule as the checkpoint run. Replace the save option with
``--load_stage0_state outputs/shapeq/shared/stage0.pt`` and give each run a
distinct ``--output_dir``. Pass the base checkpoint path in both commands.
ShapeQ appends the global batch index to the filename, such as
``stage0_batch0.pt`` for batch 0.

Compare two runs that both load the checkpoint. Loading restarts the seeded
random streams at the start of the resumed run, so its later-stage jitter
sequence can differ from a run that goes through stage 0 first.
