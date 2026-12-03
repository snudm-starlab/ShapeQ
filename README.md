# ShapeQ

ShapeQ generates labeled synthetic images from a pretrained image classifier
without access to its training images. The generator refines a latent image
across resolutions using target classes and the teacher's batch normalization
statistics. It saves individual PNGs, class activation map (CAM) previews,
and optimization logs for inspection.

## Start here

- Set up Python and teacher weights with the [installation guide](docs/installation.rst).
- Generate your first images with the [Quick Start](docs/quickstart.rst).
- Browse methods, experiments, and command-line options in the [documentation](docs/index.rst).
- [Build the documentation locally](docs/installation.rst#build-the-documentation) to read it as HTML.
