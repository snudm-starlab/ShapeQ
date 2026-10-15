# ShapeQ (masked-view loss removed)

This is the main ShapeQ working tree for development without the auxiliary
CAM-masked-view loss. The previous implementation is preserved in the sibling
`../ShapeQ_Erasing_Backup` directory. Its loss, command-line options, metrics,
diagnostics, and visualizations are not included here.

Only generation-time code is copied: the generator, its adaptive objectives,
the bundled model provider, and the CIFAR-100 ResNet-34 loader.

Run from `src`:

```bash
cd src
python3 shapeq.py \
  --model_name resnet18 \
  --dataset imagenet \
  --target_class 281 \
  --resolutions 84,140,224 \
  --iters_per_stage 1500,1500,2000 \
  --batch_size 8 \
  --total_images 8 \
  --seed 0 \
  --use_shape_shuffle \
  --output_dir ./outputs/resnet18_cls281_seed0
```

For `resnet34_cifar100`, pass `--teacher_checkpoint` or place the checkpoint at
`checkpoints/resnet34.pth` relative to this directory.
