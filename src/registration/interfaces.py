"""Interfaces for registration and TRE.  **Stubs -- not implemented.**

Transform convention
--------------------
Getting this wrong is the classic way a TRE harness reports confident,
plausible, wrong millimetres: an inverted transform produces errors of a
believable magnitude, so nothing looks broken.  It is fixed once, here.

There are two frames:

``mesh``
    The preoperative surface, Frankfurt-normalised, in mm.  The TRE target is
    the origin, ``src.frame.TARGET_FRANKFURT_MM == (0, 0, 0)``.
``capture``
    Live sensor coordinates.  The simulator produces points here.

The patient motion is ``applied_transform``: **mesh -> capture**.  Registration
runs the other way:

    ``register(source_pts, target_mesh)`` returns **capture -> mesh**

i.e. the transform that carries the live cloud onto the preoperative surface,
which is the plain reading of "register the source to the target".  The ground
truth for that estimate is therefore ``inv(applied_transform)``, available
directly as :attr:`src.sim.capture.Capture.ground_truth_registration` -- use
that attribute rather than inverting by hand at the call site.

Since both transforms map capture -> mesh, the TRE target is expressed in
**capture** coordinates, available as
:attr:`src.sim.capture.Capture.target_point_capture`.

Putting it together::

    capture = simulate_capture(mesh, config, applied_transform)
    estimate = register(capture.points, mesh)
    tre_mm = compute_tre(
        estimate,
        capture.ground_truth_registration,
        capture.target_point_capture,
    )
"""

from __future__ import annotations

import numpy as np
import trimesh
from numpy.typing import NDArray

#: 4x4 homogeneous rigid transform, float64, ``det(R) == +1``.
Transform = NDArray[np.float64]


def register(source_pts: NDArray[np.float64], target_mesh: trimesh.Trimesh) -> Transform:
    """Estimate the rigid transform aligning a live point cloud to a surface.

    Parameters
    ----------
    source_pts
        ``(N, 3)`` float64, in **capture** coordinates, in millimetres.  A
        partial, noisy, possibly occluded view of the head -- see
        :func:`src.sim.capture.simulate_capture`.  Not all of ``target_mesh`` is
        represented, and points may have no true correspondence at all.
    target_mesh
        The preoperative surface, in **mesh** (Frankfurt) coordinates, in
        millimetres.

    Returns
    -------
    Transform
        ``(4, 4)`` mapping **capture -> mesh**, such that
        ``apply(result, source_pts)`` lands on ``target_mesh``.  Rigid only:
        6 DOF, no scale.

    Notes
    -----
    Not implemented -- yours.  The eval harness will call this once per swept
    condition and treat it as a black box, so it must be deterministic given its
    inputs, or seed its own randomness internally.

    A note on what this must *not* optimise for: minimising surface-fit residual
    is not the objective.  A pose can fit the skin to a few tenths of a mm RMS
    and still be several mm off at an intracranial target, because the face is a
    shallow patch and the target sits far behind it on a long lever arm.  That
    gap is exactly what the benchmark measures.
    """
    raise NotImplementedError("register() is yours to implement")


def compute_tre(
    estimated_transform: Transform,
    true_transform: Transform,
    target_point: NDArray[np.float64],
) -> float:
    """Target registration error at a single point, in millimetres.

    TRE is the residual distance at a fixed physical point after registration::

        TRE = || T_est @ p  -  T_true @ p ||

    Parameters
    ----------
    estimated_transform
        ``(4, 4)`` capture -> mesh, as returned by :func:`register`.
    true_transform
        ``(4, 4)`` capture -> mesh ground truth, i.e.
        ``Capture.ground_truth_registration``.  **Both arguments must be in the
        same direction**; comparing an estimate against ``applied_transform``
        instead of its inverse silently yields a wrong but plausible number.
    target_point
        ``(3,)`` the intracranial target in **capture** coordinates, i.e.
        ``Capture.target_point_capture``.  It is the frame origin in mesh
        coordinates, but it is *not* the origin in capture coordinates once the
        patient has moved.

    Returns
    -------
    float
        Euclidean distance in millimetres.  Not squared, not RMS, not a surface
        residual.

    Notes
    -----
    Not implemented -- yours.

    TRE is invariant under rigid re-framing of the whole problem, but *not*
    under rescaling, which is why the harness keeps millimetres end to end and
    never normalises the mesh.
    """
    raise NotImplementedError("compute_tre() is yours to implement")
