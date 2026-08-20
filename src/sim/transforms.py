"""Rigid transform helpers, in Frankfurt coordinates and millimetres.

All transforms are 4x4 homogeneous matrices with a proper rotation
(``det(R) == +1``) in the upper-left block.  Nothing here scales.

Rotation naming follows the Frankfurt axes (RAS):

===========  ==================  ==========================================
Axis         Rotation            Head motion
===========  ==================  ==========================================
``+x`` R     ``pitch``           nodding "yes"
``+y`` A     ``roll``            tilting an ear toward a shoulder
``+z`` S     ``yaw``             shaking "no"
===========  ==================  ==========================================
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Transform = NDArray[np.float64]
Vec3 = NDArray[np.float64]


def identity() -> Transform:
    return np.eye(4, dtype=np.float64)


def rigid(rotation: NDArray[np.float64], translation: NDArray[np.float64]) -> Transform:
    """Assemble a 4x4 from a 3x3 rotation and a 3-vector translation."""
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)
    det = float(np.linalg.det(rotation))
    if abs(det - 1.0) > 1e-6:
        raise ValueError(f"not a proper rotation: det = {det!r}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def invert(transform: Transform) -> Transform:
    """Exact inverse of a rigid transform (transpose the rotation; no solve)."""
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation.T
    out[:3, 3] = -rotation.T @ translation
    return out


def compose(*transforms: Transform) -> Transform:
    """Left-to-right composition: ``compose(A, B)`` applies ``B`` first, then ``A``."""
    out = identity()
    for transform in transforms:
        out = out @ transform
    return out


def apply(transform: Transform, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply a transform to an ``(N, 3)`` array of points."""
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    pts = points.reshape(-1, 3)
    out = pts @ transform[:3, :3].T + transform[:3, 3]
    return out[0] if single else out


def rotation_from_euler_deg(
    pitch_deg: float = 0.0, roll_deg: float = 0.0, yaw_deg: float = 0.0
) -> NDArray[np.float64]:
    """Intrinsic rotation about the Frankfurt axes, applied yaw, then roll, then pitch.

    Composition order matters for large angles; for the few-degree motions this
    harness sweeps it is a sub-degree effect, but it is fixed here so results
    are reproducible rather than order-dependent.
    """
    px, ry, yz = np.radians([pitch_deg, roll_deg, yaw_deg])
    cx, sx = np.cos(px), np.sin(px)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(yz), np.sin(yz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_x @ rot_y @ rot_z


def head_motion(
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
    translation_mm: NDArray[np.float64] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    centre_mm: NDArray[np.float64] | tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Transform:
    """A rigid head motion: rotate about ``centre_mm``, then translate.

    ``centre_mm`` is worth thinking about rather than defaulting past.  A given
    rotation produces very different *surface* displacement depending on where
    the rotation centre sits: about the head centroid a 2 degree yaw moves the
    face by a few mm; about a point in the neck, by considerably more.  The
    sweep harness should hold it fixed and state it, since it is part of what
    "2 degrees of motion" means.

    The default ``(0, 0, 0)`` is the Frankfurt origin, which is also the TRE
    target.  That is a legitimate choice -- it does *not* make TRE degenerate,
    because TRE compares two transforms at a fixed physical point rather than
    measuring displacement of that point -- but it does mean the true target
    stays put while the surface moves around it.
    """
    rotation = rotation_from_euler_deg(pitch_deg, roll_deg, yaw_deg)
    centre = np.asarray(centre_mm, dtype=np.float64).reshape(3)
    translation = np.asarray(translation_mm, dtype=np.float64).reshape(3)
    return rigid(rotation, centre - rotation @ centre + translation)


def rotation_angle_deg(transform: Transform) -> float:
    """Magnitude of the rotation, in degrees, from the matrix trace."""
    trace = float(np.trace(transform[:3, :3]))
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))
