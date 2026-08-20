"""The simulator's four knobs must move independently and mean what they say."""

from __future__ import annotations

import numpy as np
import pytest

from src.frame import TARGET_FRANKFURT_MM
from src.sim.capture import (
    CaptureConfig,
    _differing_fields,
    simulate_capture,
    sweep_configs,
)
from src.sim.transforms import apply, compose, head_motion, identity, invert

FAST = dict(n_surface_samples=60_000, resolution=(160, 120))


def test_capture_is_deterministic_for_a_fixed_seed(head_mesh):
    config = CaptureConfig(**FAST, seed=7)
    a = simulate_capture(head_mesh, config)
    b = simulate_capture(head_mesh, config)
    np.testing.assert_array_equal(a.points, b.points)


def test_different_seeds_give_different_clouds(head_mesh):
    a = simulate_capture(head_mesh, CaptureConfig(**FAST, seed=1))
    b = simulate_capture(head_mesh, CaptureConfig(**FAST, seed=2))
    assert a.points.shape != b.points.shape or not np.array_equal(a.points, b.points)


def test_capture_is_partial_not_the_whole_surface(head_mesh):
    """A single viewpoint must not see the back of the head."""
    capture = simulate_capture(head_mesh, CaptureConfig(**FAST, azimuth_deg=0.0))
    # Camera is anterior, so points should be predominantly on the anterior side.
    assert np.median(capture.points[:, 1]) > 0.0
    assert capture.points[:, 1].min() > -head_mesh.extents[1] / 2


def test_viewpoint_changes_which_surface_is_seen(head_mesh):
    front = simulate_capture(head_mesh, CaptureConfig(**FAST, azimuth_deg=0.0))
    back = simulate_capture(head_mesh, CaptureConfig(**FAST, azimuth_deg=180.0))
    assert np.median(front.points[:, 1]) > 0.0 > np.median(back.points[:, 1])


def test_noiseless_points_lie_on_the_surface(head_mesh):
    capture = simulate_capture(
        head_mesh, CaptureConfig(**FAST, axial_noise_sigma_mm=0.0)
    )
    distance = np.abs(head_mesh.nearest.signed_distance(capture.points))
    assert distance.max() < 1e-6


def test_axial_noise_has_the_requested_magnitude(head_mesh):
    sigma = 1.5
    config = CaptureConfig(**FAST, axial_noise_sigma_mm=sigma)
    noisy = simulate_capture(head_mesh, config)
    clean = simulate_capture(head_mesh, CaptureConfig(**FAST, axial_noise_sigma_mm=0.0))
    # Same seed, same kept set, so the residual is exactly the injected noise.
    np.testing.assert_array_equal(noisy.points.shape, clean.points.shape)
    residual = np.linalg.norm(noisy.points - clean.points, axis=1)
    # `residual` is |N(0, sigma)|, a half-normal, whose std is sigma*sqrt(1-2/pi)
    # rather than sigma. Its RMS is sigma exactly, so test that.
    assert np.sqrt(np.mean(residual**2)) == pytest.approx(sigma, rel=0.05)


def test_lateral_noise_is_independent_of_axial_noise(head_mesh):
    base = CaptureConfig(**FAST, axial_noise_sigma_mm=0.0)
    clean = simulate_capture(head_mesh, base)
    lateral = simulate_capture(
        head_mesh, CaptureConfig(**FAST, axial_noise_sigma_mm=0.0, lateral_noise_sigma_mm=2.0)
    )
    assert np.linalg.norm(lateral.points - clean.points, axis=1).mean() > 0.5


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5])
@pytest.mark.parametrize("mode", ["patch", "random"])
def test_occlusion_removes_the_requested_fraction(head_mesh, fraction, mode):
    capture = simulate_capture(
        head_mesh,
        CaptureConfig(**FAST, occlusion_fraction=fraction, occlusion_mode=mode),
    )
    kept = len(capture) / capture.n_visible_before_occlusion
    assert kept == pytest.approx(1.0 - fraction, abs=0.01)


def test_patch_occlusion_is_contiguous_and_random_is_not(head_mesh):
    """The two modes are not interchangeable, which is the point of having both."""
    config = dict(FAST) | {"occlusion_fraction": 0.4}
    patch = simulate_capture(head_mesh, CaptureConfig(**config, occlusion_mode="patch"))
    scatter = simulate_capture(head_mesh, CaptureConfig(**config, occlusion_mode="random"))
    # A contiguous bite out of the cloud shifts its centroid; a uniform scatter
    # leaves the centroid where it was.
    full = simulate_capture(head_mesh, CaptureConfig(**FAST))
    shift = lambda c: float(np.linalg.norm(c.points.mean(0) - full.points.mean(0)))  # noqa: E731
    assert shift(patch) > 5.0 * max(shift(scatter), 1e-3)


def test_applied_transform_moves_the_cloud(head_mesh):
    motion = head_motion(5.0, 0.0, 0.0, (20.0, 0.0, 0.0))
    still = simulate_capture(head_mesh, CaptureConfig(**FAST))
    moved = simulate_capture(head_mesh, CaptureConfig(**FAST), motion)
    assert np.linalg.norm(moved.points.mean(0) - still.points.mean(0)) > 5.0


def test_ground_truth_registration_maps_the_capture_back_onto_the_mesh(head_mesh):
    """The convention check that keeps TRE from being silently inverted."""
    motion = head_motion(4.0, -2.0, 6.0, (15.0, -5.0, 3.0))
    capture = simulate_capture(
        head_mesh, CaptureConfig(**FAST, axial_noise_sigma_mm=0.0), motion
    )
    back = apply(capture.ground_truth_registration, capture.points)
    assert np.abs(head_mesh.nearest.signed_distance(back)).max() < 1e-6


def test_target_point_tracks_the_applied_motion(head_mesh):
    motion = head_motion(3.0, 0.0, 0.0, (12.0, -3.0, 1.0))
    capture = simulate_capture(head_mesh, CaptureConfig(**FAST), motion)
    np.testing.assert_allclose(
        capture.target_point_capture, apply(motion, TARGET_FRANKFURT_MM), atol=1e-9
    )
    np.testing.assert_allclose(
        apply(capture.ground_truth_registration, capture.target_point_capture),
        TARGET_FRANKFURT_MM,
        atol=1e-9,
    )


def test_a_perfect_estimate_gives_zero_tre_and_an_inverted_one_does_not(head_mesh):
    """Guards the transform convention documented in notes/setup.md."""
    motion = head_motion(4.0, 0.0, 0.0, (10.0, 0.0, 0.0))
    capture = simulate_capture(head_mesh, CaptureConfig(**FAST), motion)
    truth = capture.ground_truth_registration
    point = capture.target_point_capture

    perfect = np.linalg.norm(apply(truth, point) - apply(truth, point))
    inverted = np.linalg.norm(apply(invert(truth), point) - apply(truth, point))
    assert perfect == pytest.approx(0.0, abs=1e-12)
    assert inverted > 1.0  # an inverted estimate is plausible-looking, not zero


def test_an_impossible_viewpoint_fails_loudly(head_mesh):
    with pytest.raises(ValueError, match="no surface is visible"):
        # Aimed at a point three metres above the head, so the head is far
        # outside the frustum.
        simulate_capture(
            head_mesh, CaptureConfig(**FAST, look_at_mm=(0.0, 0.0, 3000.0))
        )


def test_sweep_starts_from_the_control():
    control = CaptureConfig()
    points = sweep_configs(control, occlusion_fraction=[0.2, 0.4])
    assert points[0].is_control
    assert points[0].config == control
    assert [p.value for p in points[1:]] == [0.2, 0.4]


def test_every_sweep_point_differs_from_the_control_in_exactly_one_knob():
    """CLAUDE.md: one perturbation varied at a time, against a fixed control."""
    control = CaptureConfig()
    points = sweep_configs(
        control,
        occlusion_fraction=[0.2, 0.4],
        axial_noise_sigma_mm=[1.0, 2.0],
        azimuth_deg=[45.0, 90.0],
    )
    assert len(points) == 7  # one control + three arms of two
    for point in points[1:]:
        differing = _differing_fields(control, point.config)
        assert differing == [point.knob]
        assert getattr(point.config, point.knob) == point.value


def test_sweeping_two_knobs_gives_independent_arms_not_a_grid():
    points = sweep_configs(
        CaptureConfig(), occlusion_fraction=[0.2, 0.4], azimuth_deg=[45.0, 90.0]
    )
    assert len(points) == 5  # not 4 combinations
    assert {p.knob for p in points} == {"control", "occlusion_fraction", "azimuth_deg"}


def test_a_value_equal_to_the_control_is_not_duplicated():
    control = CaptureConfig(occlusion_fraction=0.0)
    points = sweep_configs(control, occlusion_fraction=[0.0, 0.3])
    assert [p.knob for p in points] == ["control", "occlusion_fraction"]


def test_sweep_configs_rejects_an_unknown_knob():
    with pytest.raises(AttributeError, match="no knob"):
        sweep_configs(CaptureConfig(), nonsense=[1.0])
