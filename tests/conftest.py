"""Shared fixtures.

The tests use a synthetic ellipsoid rather than a real head so the suite runs
with no data files and no licence questions.  It exercises geometry and
bookkeeping -- frame construction, transform conventions, visibility, noise,
occlusion -- none of which care whether the surface is anatomical.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from src.frame import Landmarks

#: Roughly adult-head scale in mm: 150 wide, 195 deep, 160 tall.
HEAD_RADII = (75.0, 97.5, 80.0)


@pytest.fixture(scope="session")
def head_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    mesh.apply_scale(HEAD_RADII)
    return mesh


@pytest.fixture(scope="session")
def landmarks() -> Landmarks:
    """Landmarks placed on the ellipsoid, already in a Frankfurt-like pose.

    Deliberately not axis-aligned in a trivial way: the porions sit posterior to
    the centre and the orbitales anterior, as on a real head.
    """
    return Landmarks(
        porion_left=np.array([-70.0, -20.0, 0.0]),
        porion_right=np.array([70.0, -20.0, 0.0]),
        orbitale_left=np.array([-30.0, 80.0, 0.0]),
        orbitale_right=np.array([30.0, 80.0, 0.0]),
    )
