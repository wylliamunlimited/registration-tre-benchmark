# registration-tre-benchmark

A timeboxed **learning project**: understanding how surface-based registration
is evaluated in cranial neuronavigation. It measures how registration degrades
under simulated patient motion, occlusion and sensor noise — the markerless
regime, where a preoperative head surface is registered to a live depth capture
and then tracked. Synthetic captures only; no real sensor.

The metric is **TRE**: residual error at a fixed intracranial point after
registration, in millimetres. Not surface-fit RMSE — surface residual is
diagnostic only. A registration can fit the skin well and still be several
millimetres off at an internal target, and that gap is the point.

Nothing here is novel and none of it is ship-facing. TRE is a decades-old
standard metric (Fitzpatrick et al., IEEE TMI 1998) and ICP is a standard
algorithm.

## Status

Step 1 only: data grounding and simulation scaffolding.

| | |
|---|---|
| `src/frame.py` | Frankfurt-normalised frame, landmarks, the TRE target point |
| `src/sim/` | Capture simulator — viewpoint, motion, occlusion, noise |
| `src/registration/` | **Yours.** `register()` and `compute_tre()` — deliberately left empty; their contract is in `notes/setup.md` |
| `src/eval/` | Sweep harness. Package docstring only, **no code yet** |
| `scripts/reconstruct_from_ct.py` | Head CT → surface mesh. Scaffolded, **never executed** |
| `notes/setup.md` | The recipe, the conventions, and every caveat worth knowing |

Next: `src/eval/` — drive the sweeps, compute TRE at each point, plot
TRE-vs-degradation curves with ICP as the baseline.

> **`src/registration/` is left empty on purpose.** `CLAUDE.md` reserves it as
> hand-written. The signatures, units and — most importantly — the direction of
> every transform are specified under *Transform conventions* in
> `notes/setup.md`. Read that before implementing: an inverted transform yields
> TRE numbers of an entirely believable magnitude, so nothing looks broken.
> `tests/test_capture.py` guards the convention and needs no implementation to
> run.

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
