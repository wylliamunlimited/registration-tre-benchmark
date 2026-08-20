# registration-tre-benchmark

A harness measuring how surface-based cranial registration degrades under
simulated patient motion, occlusion and sensor noise — the markerless
neuronavigation regime, where a preoperative head surface is registered to a
live depth capture and then tracked.

The metric is **TRE**: residual error at a fixed point inside the skull after
registration, in millimetres. Not surface-fit RMSE. A registration can fit the
skin well and still be several millimetres off at an internal target, and that
gap is the point.

Nothing here is novel — TRE is a standard metric and ICP is a standard
algorithm. The aim is a clean, reproducible harness for the standard metric
under swept conditions.

## Status

Step 1 only: data grounding and simulation scaffolding.

| | |
|---|---|
| `src/frame.py` | Frankfurt-normalised frame, landmarks, the TRE target point |
| `src/sim/` | Capture simulator — viewpoint, motion, occlusion, noise |
| `src/registration/` | **Stubs.** `register()` and `compute_tre()` are unimplemented by design |
| `scripts/reconstruct_from_ct.py` | Head CT → surface mesh. Scaffolded, **never executed** |
| `notes/setup.md` | The recipe, the conventions, and every caveat worth knowing |

Not yet built: the eval harness (sweep each perturbation → TRE-vs-degradation
curves, ICP as a baseline).

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest
python scripts/demo_capture.py
```

`scripts/demo_capture.py` runs against a synthetic ellipsoid, so it needs no
data files. Point it at a real mesh with `--mesh` and `--landmarks`.

For the CT reconstruction path: `pip install -e ".[ct]"`.

## Data

**Read `notes/setup.md` before downloading anything.** Source meshes and scans
carry per-entry or per-collection licences, and a surface reconstructed from a
head CT is face-reconstructable regardless of what the DICOM metadata scrub
removed. This repository ships code and a recipe, not meshes; `data/.gitignore`
enforces that.
