"""Simulate a single-viewpoint depth capture of a head surface.

The model is a pinhole depth sensor at a fixed standoff, aimed at a point in
the Frankfurt frame.  Producing a capture is four independent steps, matching
the four knobs the harness sweeps:

1. **Applied rigid transform** -- the patient has moved.  The mesh is moved by
   ``applied_transform`` before anything is sampled.  This is the ground truth
   that registration has to recover.
2. **Viewpoint** -- azimuth/elevation/standoff place the sensor.  Dense surface
   samples are back-face culled and then z-buffered onto the sensor's angular
   pixel lattice, so only the front-most surface per pixel survives.  This is
   what makes the cloud *partial*: the back of the head is absent, and the nose
   self-occludes the cheek behind it.
3. **Occlusion** -- a further fraction of the visible points is removed, either
   as one contiguous patch (a drape, a hand, an instrument) or at random.
4. **Noise** -- Gaussian perturbation, decomposed into an axial component along
   the view ray and an optional lateral component across it.  Real depth
   sensors are much noisier axially than laterally, which is why the two are
   separate knobs.

Ordering is deliberate: occlusion removes *true* surface points, and noise is
applied to what survives.  Reversing them would let noise leak into points that
were never observed.

The input mesh is assumed to be **already in the Frankfurt frame** (see
:mod:`src.frame`), so viewpoints and motion are anatomically meaningful and the
TRE target is the origin.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

import numpy as np
import trimesh
from numpy.typing import NDArray

from src.sim.transforms import Transform, apply, identity, invert

Vec3 = NDArray[np.float64]

OcclusionMode = Literal["patch", "random"]


@dataclass(frozen=True)
class CaptureConfig:
    """Simulator knobs.  Every default is documented in ``notes/setup.md``.

    Defaults are chosen to be order-of-magnitude representative of a
    structured-light or time-of-flight head scanner working at roughly 0.4 m --
    they are a plausible starting point for a sweep, not a model of any
    specific sensor.
    """

    # --- viewpoint -------------------------------------------------------
    #: Degrees, in the Frankfurt axial plane. 0 = directly anterior (facing the
    #: face); +90 = at the subject's right; 180 = behind the head.
    azimuth_deg: float = 0.0
    #: Degrees above the Frankfurt horizontal plane. + = sensor above the head,
    #: looking down.  30 approximates a boom-mounted camera over the patient.
    elevation_deg: float = 30.0
    #: Sensor distance from ``look_at_mm``, in mm.
    standoff_mm: float = 400.0
    #: Aim point in Frankfurt coordinates. The default is the frame origin,
    #: which is also the TRE target.
    look_at_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # --- sensor lattice --------------------------------------------------
    #: Horizontal field of view in degrees. Vertical FOV follows from the
    #: pixel count, assuming square pixels.
    h_fov_deg: float = 60.0
    #: (width, height) in pixels.
    resolution: tuple[int, int] = (640, 480)
    #: Dense surface samples drawn before culling and z-buffering. Must comfortably
    #: exceed the number of visible pixel bins or the depth image comes out sparse;
    #: :attr:`Capture.samples_per_kept_point` reports the achieved ratio.
    n_surface_samples: int = 400_000

    # --- noise -----------------------------------------------------------
    #: Std. dev. of noise along the view ray, in mm.
    axial_noise_sigma_mm: float = 0.5
    #: Std. dev. of noise across the view ray, in mm. Usually much smaller than
    #: axial noise on real sensors; off by default.
    lateral_noise_sigma_mm: float = 0.0

    # --- occlusion -------------------------------------------------------
    #: Fraction of *visible* points to remove, in [0, 1).
    occlusion_fraction: float = 0.0
    #: ``"patch"`` removes one contiguous blob in the sensor image, which is what
    #: a drape or a surgeon's hand actually does. ``"random"`` removes a uniform
    #: scatter, which is a much gentler test -- ICP barely notices it.
    occlusion_mode: OcclusionMode = "patch"

    # --- determinism -----------------------------------------------------
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.occlusion_fraction < 1.0:
            raise ValueError("occlusion_fraction must be in [0, 1)")
        if self.occlusion_mode not in ("patch", "random"):
            raise ValueError(f"unknown occlusion_mode: {self.occlusion_mode!r}")
        if self.standoff_mm <= 0:
            raise ValueError("standoff_mm must be positive")
        if not 0.0 < self.h_fov_deg < 180.0:
            raise ValueError("h_fov_deg must be in (0, 180)")


@dataclass(frozen=True)
class Capture:
    """A simulated depth capture, plus everything TRE needs to be unambiguous.

    Transform conventions (this is the single most common place a TRE harness
    goes quietly wrong -- an inverted transform still produces plausible-looking
    millimetre numbers):

    * :attr:`applied_transform` maps **preop-mesh -> capture** coordinates.  It
      is the physical patient motion.
    * :attr:`ground_truth_registration` is its inverse and maps **capture ->
      preop-mesh**.  This is the convention ``register()`` returns, so this is
      what an estimate must be compared against.
    * :attr:`target_point_capture` is the TRE target in capture coordinates,
      which is the frame in which ``compute_tre`` evaluates it.
    """

    points: NDArray[np.float64]
    applied_transform: Transform
    config: CaptureConfig
    n_visible_before_occlusion: int
    n_pixel_bins: int
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def ground_truth_registration(self) -> Transform:
        """Capture -> preop-mesh.  What ``register()`` is expected to return."""
        return invert(self.applied_transform)

    @property
    def target_point_capture(self) -> Vec3:
        """The TRE target, in capture coordinates."""
        from src.frame import TARGET_FRANKFURT_MM

        return apply(self.applied_transform, TARGET_FRANKFURT_MM)

    @property
    def samples_per_kept_point(self) -> float:
        n = len(self.points)
        return float(self.config.n_surface_samples / n) if n else float("inf")

    def __len__(self) -> int:
        return int(len(self.points))


def _camera_basis(config: CaptureConfig) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Return (position, forward, right, up) for the configured viewpoint."""
    azimuth = np.radians(config.azimuth_deg)
    elevation = np.radians(config.elevation_deg)
    # Direction from the aim point out toward the sensor, in RAS.
    offset = np.array(
        [
            np.sin(azimuth) * np.cos(elevation),
            np.cos(azimuth) * np.cos(elevation),
            np.sin(elevation),
        ],
        dtype=np.float64,
    )
    look_at = np.asarray(config.look_at_mm, dtype=np.float64)
    position = look_at + config.standoff_mm * offset
    forward = -offset

    # Superior is "up" in the image, except when looking straight down the
    # z axis, where it degenerates and anterior is used instead.
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, up_hint))) > 0.999:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, forward, right, up


def _occlude(
    keep_uv: NDArray[np.float64],
    config: CaptureConfig,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Return indices to retain after removing ``occlusion_fraction`` of points."""
    n = len(keep_uv)
    n_drop = int(round(config.occlusion_fraction * n))
    if n_drop <= 0:
        return np.arange(n)
    if config.occlusion_mode == "random":
        return np.sort(rng.permutation(n)[: n - n_drop])
    # "patch": grow a contiguous blob in the sensor image from a random seed
    # point, which is what a drape or a hand actually occludes.
    seed_idx = int(rng.integers(n))
    d2 = np.sum((keep_uv - keep_uv[seed_idx]) ** 2, axis=1)
    order = np.argsort(d2, kind="stable")
    return np.sort(order[n_drop:])


def simulate_capture(
    mesh: trimesh.Trimesh,
    config: CaptureConfig | None = None,
    applied_transform: Transform | None = None,
) -> Capture:
    """Sample a partial, noisy, occluded point cloud from ``mesh``.

    Parameters
    ----------
    mesh
        The preoperative surface, **already in the Frankfurt frame** and in
        millimetres.  Not modified.
    config
        Simulator knobs.  Defaults to :class:`CaptureConfig`.
    applied_transform
        The patient motion registration must recover: a 4x4 mapping preop-mesh
        coordinates to capture coordinates.  Defaults to identity, i.e. a
        perfectly still patient, which is the useful baseline case.

    Notes
    -----
    Deterministic: the same ``(mesh, config, applied_transform)`` with the same
    ``config.seed`` produces bit-identical output.
    """
    config = config or CaptureConfig()
    applied_transform = identity() if applied_transform is None else np.asarray(
        applied_transform, dtype=np.float64
    )
    rng = np.random.default_rng(config.seed)

    moved = mesh.copy()
    moved.apply_transform(applied_transform)

    # 1. Dense surface samples, with the face normal at each sample.
    points, face_index = trimesh.sample.sample_surface(
        moved, config.n_surface_samples, seed=config.seed
    )
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(moved.face_normals, dtype=np.float64)[face_index]

    position, forward, right, up = _camera_basis(config)

    rays = points - position
    distance = np.linalg.norm(rays, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        directions = rays / distance[:, None]

    # 2a. Back-face cull. Redundant for a closed mesh (the z-buffer would drop
    # these anyway) but it halves the work and it is what keeps an *open* scan
    # mesh from producing interior points.
    facing = np.einsum("ij,ij->i", normals, directions) < 0.0

    # 2b. Project onto the sensor's angular lattice.
    fx = directions @ right
    fy = directions @ up
    fz = directions @ forward

    width, height = config.resolution
    pitch = np.radians(config.h_fov_deg) / width
    half_h = 0.5 * np.radians(config.h_fov_deg)
    half_v = 0.5 * pitch * height

    with np.errstate(invalid="ignore", divide="ignore"):
        ang_u = np.arctan2(fx, fz)
        ang_v = np.arctan2(fy, fz)

    in_view = (
        facing
        & (fz > 0.0)
        & (np.abs(ang_u) <= half_h)
        & (np.abs(ang_v) <= half_v)
    )
    idx = np.flatnonzero(in_view)
    if idx.size == 0:
        raise ValueError(
            "no surface is visible from this viewpoint -- check azimuth/elevation, "
            "standoff and look_at_mm, and that the mesh is in the Frankfurt frame"
        )

    bin_u = np.floor((ang_u[idx] + half_h) / pitch).astype(np.int64)
    bin_v = np.floor((ang_v[idx] + half_v) / pitch).astype(np.int64)
    np.clip(bin_u, 0, width - 1, out=bin_u)
    np.clip(bin_v, 0, height - 1, out=bin_v)
    bin_id = bin_v * width + bin_u

    # 2c. Z-buffer: nearest sample wins each pixel. This is what makes the nose
    # occlude the cheek behind it.
    order = np.lexsort((distance[idx], bin_id))
    sorted_bins = bin_id[order]
    first = np.ones(sorted_bins.size, dtype=bool)
    first[1:] = sorted_bins[1:] != sorted_bins[:-1]
    visible = idx[order[first]]
    n_visible = int(visible.size)

    # 3. Occlusion, on the *visible* set, in sensor-image coordinates.
    uv = np.stack([ang_u[visible], ang_v[visible]], axis=1)
    kept = visible[_occlude(uv, config, rng)]

    out = points[kept].copy()
    ray_dirs = directions[kept]

    # 4. Noise, decomposed relative to the view ray.
    if config.axial_noise_sigma_mm > 0.0:
        out += ray_dirs * rng.normal(0.0, config.axial_noise_sigma_mm, size=(len(out), 1))
    if config.lateral_noise_sigma_mm > 0.0:
        jitter = rng.normal(0.0, 1.0, size=out.shape)
        jitter -= ray_dirs * np.einsum("ij,ij->i", jitter, ray_dirs)[:, None]
        norms = np.linalg.norm(jitter, axis=1, keepdims=True)
        jitter = np.divide(jitter, norms, out=np.zeros_like(jitter), where=norms > 1e-12)
        out += jitter * rng.normal(
            0.0, config.lateral_noise_sigma_mm, size=(len(out), 1)
        )

    return Capture(
        points=out,
        applied_transform=applied_transform,
        config=config,
        n_visible_before_occlusion=n_visible,
        n_pixel_bins=width * height,
        diagnostics={
            "kept_fraction_of_visible": float(len(out) / n_visible) if n_visible else 0.0,
            "visible_fill_of_sensor": float(n_visible / (width * height)),
            "mean_standoff_mm": float(distance[kept].mean()) if len(kept) else float("nan"),
        },
    )


@dataclass(frozen=True)
class SweepPoint:
    """One point in a one-perturbation-at-a-time sweep.

    ``knob`` is ``"control"`` for the unperturbed baseline, otherwise the name
    of the single :class:`CaptureConfig` field that differs from the control.
    """

    knob: str
    value: object
    config: CaptureConfig

    @property
    def is_control(self) -> bool:
        return self.knob == CONTROL


CONTROL = "control"


def _differing_fields(a: CaptureConfig, b: CaptureConfig) -> list[str]:
    return [f.name for f in fields(a) if getattr(a, f.name) != getattr(b, f.name)]


def sweep_configs(control: CaptureConfig, **knobs: list) -> list[SweepPoint]:
    """Build a one-perturbation-at-a-time sweep against a fixed control.

    The control comes first, then one point per (knob, value), each differing
    from the control in **exactly one** field -- which this function asserts
    rather than trusts.  Values equal to the control's own are skipped, since
    that point *is* the control and including it twice would double-weight the
    baseline::

        sweep_configs(CaptureConfig(), occlusion_fraction=[0.0, 0.2, 0.4])
        # -> control, occlusion_fraction=0.2, occlusion_fraction=0.4

    Sweeping two knobs in one call still varies only one at a time; it produces
    two independent arms sharing a control, not a grid.
    """
    points = [SweepPoint(CONTROL, None, control)]
    for name, values in knobs.items():
        if name not in {f.name for f in fields(control)}:
            raise AttributeError(f"CaptureConfig has no knob {name!r}")
        for value in values:
            if value == getattr(control, name):
                continue
            config = replace(control, **{name: value})
            differing = _differing_fields(control, config)
            if differing != [name]:
                raise AssertionError(
                    f"perturbing {name!r} changed {differing!r}; a sweep point must "
                    "differ from the control in exactly one knob"
                )
            points.append(SweepPoint(name, value, config))
    return points
