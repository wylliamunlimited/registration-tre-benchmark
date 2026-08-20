"""Frankfurt-normalised anatomical frame, and the intracranial TRE target point.

Everything downstream of this module works in **Frankfurt coordinates, in
millimetres**.  Convert a loaded mesh once, at load time, with
:func:`mesh_to_frankfurt`, and from then on the frame is implicit:

* the origin is the porion midpoint,
* ``z = 0`` is the Frankfurt horizontal plane,
* the TRE target is exactly ``(0, 0, 0)``.

Axis convention is **RAS**: ``+x`` = subject's right, ``+y`` = anterior,
``+z`` = superior.  This matches NIfTI/nibabel and 3D Slicer.  DICOM is LPS,
so a CT-derived mesh must be converted once (negate x and y) before its
landmarks are used here; :mod:`scripts.reconstruct_from_ct` does that.

Why this frame at all
---------------------
TRE is **invariant under rigid re-framing**.  For a fixed physical point ``p``
and rigid ``F``, mapping ``p -> Fp`` and ``T -> F T F^-1`` leaves
``||T_est p - T_true p||`` unchanged, because ``F`` preserves norms.  So the
choice of frame -- and any imprecision in the landmark picks that define it --
cannot bias the metric.  The frame exists so that the target location, the
camera viewpoints and the simulated head motion can be *described* in
anatomical terms, not so that TRE comes out differently.

(Note the corollary: this holds for *rigid* re-framing only.  Rescaling the
mesh does change TRE, which is why units are mm end to end and never
normalised.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    import trimesh

Vec3 = NDArray[np.float64]
Transform = NDArray[np.float64]

#: The TRE target, in Frankfurt coordinates.  See module docstring and
#: ``notes/setup.md`` for the rationale.  This is the porion midpoint, which is
#: also the frame origin -- midline, skull base, at the level of the external
#: acoustic meati.
TARGET_FRANKFURT_MM: Vec3 = np.zeros(3, dtype=np.float64)


def _unit(v: NDArray[np.float64]) -> Vec3:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("cannot normalise a zero-length vector")
    return np.asarray(v, dtype=np.float64) / n


@dataclass(frozen=True)
class Landmarks:
    """The three (or four) cephalometric landmarks that define the frame.

    Coordinates are in the *source mesh's* own frame, in millimetres.  They are
    picked once, by hand, and then frozen in ``data/landmarks.json`` -- see
    ``notes/setup.md`` for the picking protocol and the definition of each
    landmark.  The picks are the only hand-placed input in the harness; the
    target point itself is derived from them by rule, never eyeballed.

    Left/right labelling matters: it is what fixes the handedness of the frame.
    Swapping ``porion_left`` and ``porion_right`` mirrors the result.
    """

    porion_left: Vec3
    porion_right: Vec3
    orbitale_left: Vec3
    orbitale_right: Vec3 | None = None

    def __post_init__(self) -> None:
        for name in ("porion_left", "porion_right", "orbitale_left", "orbitale_right"):
            v = getattr(self, name)
            if v is None:
                continue
            arr = np.asarray(v, dtype=np.float64).reshape(3)
            object.__setattr__(self, name, arr)

    def orbitale(self) -> Vec3:
        """Orbitale used to define the plane.

        The classical 1884 Frankfurt definition uses *left* orbitale.  If both
        orbitales were picked we use their midpoint instead, which is less
        sensitive to a single bad pick and is symmetric under a left/right
        relabelling.  Which one was used is recorded in the frame report.
        """
        if self.orbitale_right is None:
            return self.orbitale_left
        return 0.5 * (self.orbitale_left + self.orbitale_right)

    @classmethod
    def from_json(cls, path: str | Path) -> Landmarks:
        raw = json.loads(Path(path).read_text())
        return cls(
            porion_left=np.asarray(raw["porion_left"], dtype=np.float64),
            porion_right=np.asarray(raw["porion_right"], dtype=np.float64),
            orbitale_left=np.asarray(raw["orbitale_left"], dtype=np.float64),
            orbitale_right=(
                np.asarray(raw["orbitale_right"], dtype=np.float64)
                if raw.get("orbitale_right") is not None
                else None
            ),
        )

    def to_json(self, path: str | Path) -> None:
        payload = {
            "units": "mm",
            "axis_convention": "RAS (+x right, +y anterior, +z superior)",
            "porion_left": self.porion_left.tolist(),
            "porion_right": self.porion_right.tolist(),
            "orbitale_left": self.orbitale_left.tolist(),
            "orbitale_right": (
                self.orbitale_right.tolist() if self.orbitale_right is not None else None
            ),
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def frankfurt_from_world(landmarks: Landmarks) -> Transform:
    """Build the 4x4 that maps source-mesh coordinates into the Frankfurt frame.

    The construction has no sign ambiguity, which is the usual failure mode when
    a plane is built from three coplanar points:

    1. ``ex = unit(Po_R - Po_L)`` -- subject's right.  The sign comes from the
       left/right *labelling* of the picks, not from a geometric guess.
    2. ``ey`` = (orbitale - origin) with its ``ex`` component projected out.
       Orbitale is anterior to the porions, so this is unambiguously anterior;
       and because all three landmarks lie in the Frankfurt plane, so does
       ``ey``.
    3. ``ez = ex x ey`` -- superior, by right-handed RAS.

    The origin is the porion midpoint, which lies in the plane by construction.
    Consequently all three landmarks satisfy ``z ~ 0`` in the resulting frame,
    which :func:`frame_report` checks.

    Returns
    -------
    (4, 4) float64
        ``T`` such that ``p_frankfurt = T @ [p_world, 1]``.
    """
    origin = 0.5 * (landmarks.porion_left + landmarks.porion_right)
    ex = _unit(landmarks.porion_right - landmarks.porion_left)

    anterior_raw = landmarks.orbitale() - origin
    ey_raw = anterior_raw - np.dot(anterior_raw, ex) * ex
    if np.linalg.norm(ey_raw) < 1e-6:
        raise ValueError(
            "orbitale is collinear with the porion axis; the Frankfurt plane is "
            "undefined. Re-check the landmark picks."
        )
    ey = _unit(ey_raw)
    ez = np.cross(ex, ey)

    rotation = np.stack([ex, ey, ez], axis=0)  # rows are the frame's basis vectors
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ origin
    return transform


def frame_report(landmarks: Landmarks) -> dict[str, object]:
    """Diagnostics for a constructed frame. Cheap to run; run it on every load.

    ``plane_residual_mm`` is the out-of-plane distance of each landmark in the
    resulting frame. All three are zero by construction, so a nonzero value
    means a numerical or input problem, not a bad pick.
    """
    transform = frankfurt_from_world(landmarks)
    rotation = transform[:3, :3]
    named = {
        "porion_left": landmarks.porion_left,
        "porion_right": landmarks.porion_right,
        "orbitale": landmarks.orbitale(),
    }
    residuals = {
        name: float(abs((rotation @ (p - _origin_of(landmarks)))[2]))
        for name, p in named.items()
    }
    return {
        "determinant": float(np.linalg.det(rotation)),
        "orthonormality_error": float(
            np.abs(rotation @ rotation.T - np.eye(3)).max()
        ),
        "plane_residual_mm": residuals,
        "interporion_distance_mm": float(
            np.linalg.norm(landmarks.porion_right - landmarks.porion_left)
        ),
        "orbitale_source": (
            "midpoint of both orbitales"
            if landmarks.orbitale_right is not None
            else "left orbitale (classical Frankfurt definition)"
        ),
    }


def _origin_of(landmarks: Landmarks) -> Vec3:
    return 0.5 * (landmarks.porion_left + landmarks.porion_right)


def target_point_world(landmarks: Landmarks) -> Vec3:
    """The TRE target expressed in the *source mesh's* frame.

    Because the target is the frame origin, this is exactly the porion midpoint.
    Useful as a self-check: mapping it through :func:`frankfurt_from_world` must
    land on ``(0, 0, 0)``.
    """
    return _origin_of(landmarks)


def mesh_to_frankfurt(mesh: "trimesh.Trimesh", landmarks: Landmarks) -> "trimesh.Trimesh":
    """Return a copy of ``mesh`` rigidly moved into the Frankfurt frame.

    Rigid only -- no scaling, ever.  The mesh's millimetre scale is the
    measurement, and rescaling it would silently rescale TRE with it.
    """
    moved = mesh.copy()
    moved.apply_transform(frankfurt_from_world(landmarks))
    return moved
