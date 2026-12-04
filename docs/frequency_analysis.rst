Frequency analysis
==================

Compare grayscale frequency distributions in individual images from two
generation runs. The tool sums 2D FFT amplitudes in radial bins and
normalizes the bins per image before averaging them for each directory.
It skips filenames containing ``grid`` so the comparison uses individual
samples.

Install the optional plotting dependency in the ShapeQ environment:

.. code-block:: shell

   python -m pip install matplotlib

Run :ref:`matched-cam-erasing` to create both input directories. Use the
same resize size, sampling limit, and seed for the comparison.

.. code-block:: shell

   python src/analyze_frequency.py \
     --image_dir outputs/shapeq/cam_baseline/final outputs/shapeq/cam_erasing/final \
     --labels Baseline Erasing --img_size 224 --max_images 256 --seed 0 \
     --lf_cutoff 0.25 --output_dir outputs/shapeq/frequency_comparison

``frequency_comparison.png`` shows the average distribution, cumulative
amplitude, and low-frequency ratio together. ``frequency_individual.png``
plots each run separately, and ``fft_samples_*.png`` pairs input images with
their log-amplitude FFTs.

``frequency_stats.txt`` reports the ratio of amplitude below the cutoff
(``LF_Ratio``) and the ratio of mean amplitudes above and below it
(``HF_LF_Ratio``). The ``DC_Power`` column is the normalized amplitude at
zero frequency. Keep the resize size and cutoff fixed when comparing runs.

``--lf_cutoff`` is a fraction of the retained integer-radius bins. For a
224 × 224 image there are 112 bins, so ``--lf_cutoff 0.25`` includes the
first 28 bins, from radius 0 through 27.
