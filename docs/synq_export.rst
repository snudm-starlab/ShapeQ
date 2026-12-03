Export images to SynQ
=====================

Use ``src/make_synq_pickle.py`` to package ShapeQ images for SynQ's
``DirectDataset``. The exporter takes explicit image directories and applies
the selected dataset's RGB normalization before writing pickle shards.

Create an export
----------------

Follow the :doc:`quickstart` with ``--total_images 4`` to generate enough
images for the default four shards. After generation, run this command from
the repository root with your ShapeQ environment active.

.. code-block:: bash

   python src/make_synq_pickle.py \
     --image_root outputs/shapeq/quickstart/final \
     --dataset imagenet --prefix shapeq_imagenet \
     --output_dir outputs/shapeq/synq_pickles

Pass each run's ``final/`` directory explicitly. For a :doc:`preset_mix`
selection, pass its ``images/`` directory. The exporter reads labels from
individual ShapeQ filenames and skips preview grids. It also accepts numeric
class directories such as ``class_0042/`` or ``42/``. Repeat ``--image_root``
to combine directories that share the same dataset and class IDs.

Choose a new ``--output_dir``. If any sample fails to decode or an input has
an invalid class or size, the exporter stops before publishing the shard set.
Use ``--size`` to resize varying inputs to a common size. Otherwise, all images
must already have the same height and width.

Shard format and SynQ configuration
-----------------------------------

Each shard number has an image file and a matching label file.

* ``shapeq_imagenet_data_shard1.pickle`` contains a list holding a NumPy
  ``float32`` array of shape ``(N, 3, H, W)`` in RGB channel order. The
  exporter scales pixels to ``[0, 1]`` and applies ``(pixel - mean) / std``
  per channel.
* ``shapeq_imagenet_label_shard1.pickle`` contains a list holding a NumPy
  ``int64`` array of shape ``(N,)``. The two arrays use the same sample order.

SynQ appends shard numbers 1 through 4 and ``.pickle`` to the paths in its
HOCON configuration. Keep the export's default ``--shards 4`` for this
loader. Set the two fields to the corresponding absolute filename prefixes.

.. code-block:: text

   generateDataPath = "/absolute/path/to/synq_pickles/shapeq_imagenet_data_shard"
   generateLabelPath = "/absolute/path/to/synq_pickles/shapeq_imagenet_label_shard"

The exporter shuffles with ``--seed 42`` by default before splitting samples
into shards of nearly equal length. Set ``--no_shuffle`` to keep input
directory order and sorted filenames within each input. Use ``--mean`` and
``--std`` if the downstream teacher expects different normalization. Each
override takes three values in RGB order.
