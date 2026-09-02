# ShapeQ

ShapeQ synthetic-image generation and quantization experiments.

## Adaptive generator

The stable entry point remains:

```bash
python src/shapeq_adaptive_erase.py [arguments]
```

`src/shapeq_adaptive_erase.py` only composes the generator and preserves the
historical command. Adaptive functionality is separated by responsibility:

- `shapeq_adaptive/cam_control.py`: CAM hooks, schedules, anchors, and phases
- `shapeq_adaptive/shape_views.py`: shape perturbation views
- `shapeq_adaptive/soft_cam.py`: soft-CAM masks and temporal union
- `shapeq_adaptive/diagnostics.py`: metric-only Stage3/erasure diagnostics
- `shapeq_adaptive/edge.py`: edge objectives
- `shapeq_adaptive/erasing.py`: confidence-gated adaptive erasing
- `shapeq_adaptive/optimization.py`: one optimization iteration
- `shapeq_adaptive/step_output.py`: iteration log and history record assembly
- `shapeq_adaptive/visualization.py`: diagnostic image output
- `shapeq_adaptive/history.py`: aggregate and per-sample TSV output
- `shapeq_adaptive/cli.py`: adaptive arguments, validation, and runner

Generic multi-stage configuration is defined in
`src/shapeq_generator_config.py`; the reusable base engine is in
`src/shapeq_generator_core.py`.

New objectives should be implemented in their responsibility module and only
orchestrated from `optimization.py`. Diagnostic-only code must not be connected
to the optimization loss or phase gates unless an experiment explicitly
requires that change.
