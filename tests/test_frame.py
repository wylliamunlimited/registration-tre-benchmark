"""The frame must be a proper rigid frame, and TRE must not depend on it."""

from __future__ import annotations

import numpy as np
import pytest

from src.frame import (
    TARGET_FRANKFURT_MM,
    Landmarks,
    frame_report,
    frankfurt_from_world,
    target_point_world,
)
from src.sim.transforms import apply, compose, head_motion, invert, rigid


def test_frame_is_a_proper_rigid_frame(landmarks):
    report = frame_report(landmarks)
    assert report["determinant"] == pytest.approx(1.0, abs=1e-9)
    assert report["orthonormality_error"] < 1e-9


def test_all_three_landmarks_lie_in_the_frankfurt_plane(landmarks):
    for residual in frame_report(landmarks)["plane_residual_mm"].values():
        assert residual < 1e-9


def test_axes_point_the_right_way(landmarks):
    transform = frankfurt_from_world(landmarks)
    # Right porion must land on +x, orbitale on +y, both at z = 0.
    right = apply(transform, landmarks.porion_right)
    assert right[0] > 0 and abs(right[1]) < 1e-9 and abs(right[2]) < 1e-9
    orbitale = apply(transform, landmarks.orbitale())
    assert orbitale[1] > 0 and abs(orbitale[2]) < 1e-9


def test_swapping_left_and_right_mirrors_the_frame(landmarks):
    mirrored = Landmarks(
        porion_left=landmarks.porion_right,
        porion_right=landmarks.porion_left,
        orbitale_left=landmarks.orbitale_left,
        orbitale_right=landmarks.orbitale_right,
    )
    original = apply(frankfurt_from_world(landmarks), landmarks.orbitale())
    flipped = apply(frankfurt_from_world(mirrored), landmarks.orbitale())
    # Anterior is preserved; superior flips.
    assert original[1] == pytest.approx(flipped[1])
    assert original[2] == pytest.approx(-flipped[2], abs=1e-9)


def test_target_is_the_frame_origin(landmarks):
    transform = frankfurt_from_world(landmarks)
    mapped = apply(transform, target_point_world(landmarks))
    np.testing.assert_allclose(mapped, TARGET_FRANKFURT_MM, atol=1e-9)


def test_collinear_landmarks_are_rejected():
    with pytest.raises(ValueError, match="collinear"):
        frankfurt_from_world(
            Landmarks(
                porion_left=np.array([-70.0, 0.0, 0.0]),
                porion_right=np.array([70.0, 0.0, 0.0]),
                orbitale_left=np.array([10.0, 0.0, 0.0]),
            )
        )


def test_tre_is_invariant_under_rigid_reframing():
    """The claim that justifies hand-picked landmarks: the frame cannot bias TRE."""
    rng = np.random.default_rng(0)
    target = np.array([3.0, -7.0, 11.0])
    true = head_motion(2.0, -1.0, 3.0, (1.0, -2.0, 0.5))
    estimate = head_motion(2.4, -0.7, 3.3, (1.6, -1.4, 0.9))
    baseline = np.linalg.norm(apply(estimate, target) - apply(true, target))

    for _ in range(5):
        # An arbitrary rigid change of frame.
        axis = rng.normal(size=3)
        reframe = compose(
            rigid(
                head_motion(*rng.uniform(-45, 45, size=3))[:3, :3],
                rng.uniform(-200, 200, size=3),
            ),
        )
        conj = lambda t: compose(reframe, t, invert(reframe))  # noqa: E731
        reframed = np.linalg.norm(
            apply(conj(estimate), apply(reframe, target))
            - apply(conj(true), apply(reframe, target))
        )
        assert reframed == pytest.approx(baseline, rel=1e-9)


def test_tre_does_scale_with_the_mesh():
    """The corollary: rescaling is not safe, which is why units stay in mm."""
    target = np.array([0.0, 0.0, 50.0])
    true = head_motion(2.0, 0.0, 0.0)
    estimate = head_motion(2.5, 0.0, 0.0)
    base = np.linalg.norm(apply(estimate, target) - apply(true, target))
    scaled = np.linalg.norm(apply(estimate, 2 * target) - apply(true, 2 * target))
    assert scaled == pytest.approx(2 * base, rel=1e-9)
