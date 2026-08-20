# Registration TRE benchmark

## What this is (and isn't)
A timeboxed LEARNING project to understand how surface-based registration is
evaluated in cranial neuronavigation. It measures target registration error
(TRE) under simulated motion, occlusion, and sensor noise. Synthetic data only
(a head surface mesh + simulated depth capture). No patient data, no real sensor.

This is NOT a novel contribution and NOT a user-facing product. TRE is a
decades-old standard metric (Fitzpatrick et al.); ICP is a standard algorithm.
The value here is MY understanding of the evaluation regime, not novelty.
Do not build it up as new or ship-facing.

## Rules
- `src/registration/` is hand-written by ME. Do not create or edit files there.
  (ICP registration + TRE computation — the part I'm learning.)
- The metric is TRE at a DEFINED INTRACRANIAL TARGET POINT, in millimetres.
  Never report surface-fit RMSE as the headline; surface error is diagnostic only.
- compute_tre must be the TEXTBOOK definition: Euclidean distance at the target
  point between the true and estimated transform's mapping. Do not get creative.
- All distances in mm. Preserve CT voxel spacing through meshing. Document the
  coordinate frame (Frankfurt-normalised) and units in notes/setup.md.
- The target point must be DEFINED, DOCUMENTED, REPRODUCIBLE — an anatomical
  landmark or an explicitly-placed skull-base point. Never eyeballed.
- One perturbation varied at a time per experiment, against a fixed control.
- Publish CODE + REGENERATION RECIPE, not redistributed meshes, unless a
  dataset's licence clearly permits redistribution.

## Layout
data/  src/sim/  src/registration/  src/eval/  notes/  CLAUDE.md
