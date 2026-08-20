"""Evaluation harness: sweep a perturbation, plot TRE against it.

**Not built yet.**  This package is part of the layout declared in
``CLAUDE.md``; it is where the next step goes, once ``src.registration`` is
implemented.

What belongs here:

* Sweep drivers built on :func:`src.sim.capture.sweep_configs`, which enforces
  one perturbation at a time against a fixed control.
* TRE-vs-degradation curves for each of the four knobs: applied motion,
  occlusion fraction, sensor noise, viewpoint.
* ICP as the baseline registration.

What does not belong here: anything that reports surface-fit RMSE as the
headline number.  Surface residual is diagnostic only -- the headline is TRE at
the intracranial target, in millimetres.  The gap between the two is the
finding, not a nuisance.
"""
