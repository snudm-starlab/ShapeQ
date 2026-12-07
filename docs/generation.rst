How ShapeQ generates images
===========================

ShapeQ assigns the same number of images to every class and shuffles the
class labels with the run seed. Each image starts from a random RGB latent.
A pretrained classifier supplies target-class predictions and stored batch
normalization statistics. ShapeQ updates the image latents and keeps the
teacher parameters frozen.

Coarse-to-fine optimization
---------------------------

Each stage has a latent resolution and an iteration budget. ShapeQ resizes
the latent image to the teacher input size for each forward pass. At a stage
transition, it adds a small amount of noise, upsamples the latent, and
starts a new Adam optimizer with cosine learning rate decay. The default
ImageNet stages use resolutions 84, 140, and 224. CIFAR stages use 12, 20,
and 32.

Activation concentration
------------------------

The main objective combines target-class cross-entropy, batch normalization
matching, total variation, and latent regularization. ShapeQ interprets the
normalized class activation map as a spatial distribution. It penalizes
activations far from the CAM centroid, then gradually shifts the target to
an interior grid point selected from an unjittered image. A soft area
constraint keeps the CAM footprint within a target range.

CAM-guided erasing
------------------

After the first stage, ShapeQ can erase high-activation regions of each
image whose target-class confidence reaches 0.3. It fills the erased region
with the image's channel means and computes a classification loss on the
masked view. Gradients flow through retained pixels. ShapeQ recomputes the
CAM between erasing rounds and stops after at most three rounds or when the
confidence falls below the absolute or relative threshold.
