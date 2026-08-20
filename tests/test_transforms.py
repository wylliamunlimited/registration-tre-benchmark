from __future__ import annotations

import numpy as np
import pytest

from src.sim.transforms import (
    apply,
    compose,
    head_motion,
    identity,
    invert,
    rigid,
    rotation_angle_deg,
    rotation_from_euler_deg,
)


def test_invert_round_trips():
    transform = head_motion(3.0, -2.0, 5.0, (10.0, -4.0, 2.0))
    np.testing.assert_allclose(compose(transform, invert(transform)), identity(), atol=1e-12)


def test_compose_applies_right_to_left():
    a = head_motion(yaw_deg=90.0)
    b = head_motion(translation_mm=(10.0, 0.0, 0.0))
    point = np.zeros(3)
    # compose(a, b) applies b first: translate to +x, then yaw onto +y.
    np.testing.assert_allclose(apply(compose(a, b), point), [0.0, 10.0, 0.0], atol=1e-9)


def test_apply_handles_single_points_and_arrays():
    transform = head_motion(translation_mm=(1.0, 2.0, 3.0))
    assert apply(transform, np.zeros(3)).shape == (3,)
    assert apply(transform, np.zeros((7, 3))).shape == (7, 3)


def test_rotation_angle_matches_a_single_axis_rotation():
    for angle in (0.5, 3.0, 17.0):
        assert rotation_angle_deg(head_motion(pitch_deg=angle)) == pytest.approx(angle)


def test_rotation_about_a_centre_leaves_that_centre_fixed():
    centre = np.array([12.0, -30.0, 4.0])
    transform = head_motion(4.0, 2.0, -3.0, centre_mm=centre)
    np.testing.assert_allclose(apply(transform, centre), centre, atol=1e-9)


def test_rotation_centre_changes_surface_displacement():
    """Why `centre_mm` is an explicit knob rather than a hidden default."""
    surface_point = np.array([0.0, 100.0, 0.0])
    about_origin = head_motion(yaw_deg=2.0, centre_mm=(0.0, 0.0, 0.0))
    about_neck = head_motion(yaw_deg=2.0, centre_mm=(0.0, -60.0, -100.0))
    near = np.linalg.norm(apply(about_origin, surface_point) - surface_point)
    far = np.linalg.norm(apply(about_neck, surface_point) - surface_point)
    assert far > near


def test_rigid_rejects_a_scaled_matrix():
    with pytest.raises(ValueError, match="not a proper rotation"):
        rigid(2.0 * np.eye(3), np.zeros(3))


def test_rigid_rejects_a_reflection():
    with pytest.raises(ValueError, match="not a proper rotation"):
        rigid(np.diag([1.0, 1.0, -1.0]), np.zeros(3))


def test_euler_axes_match_their_anatomical_names():
    # Pitch about +x tips anterior toward superior: +y moves to +z.
    np.testing.assert_allclose(
        rotation_from_euler_deg(pitch_deg=90.0) @ np.array([0.0, 1.0, 0.0]),
        [0.0, 0.0, 1.0],
        atol=1e-9,
    )
    # Yaw about +z turns anterior toward the subject's right... in RAS, +y -> -x
    # for a positive (right-handed) rotation, i.e. the face turns left.
    np.testing.assert_allclose(
        rotation_from_euler_deg(yaw_deg=90.0) @ np.array([0.0, 1.0, 0.0]),
        [-1.0, 0.0, 0.0],
        atol=1e-9,
    )
