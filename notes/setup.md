# Setup: data, coordinate frame, target point, simulator

Step 1 of the harness: data grounding and simulation scaffolding. Registration
and the TRE computation are deliberately not implemented here — see
`src/registration/interfaces.py`.

## Scope

A timeboxed **learning project**, to understand how surface-based registration
is evaluated in cranial neuronavigation: register a preoperative head surface to
a live depth capture, then track it, and measure how that degrades under
simulated motion, occlusion and sensor noise.

Nothing here is novel, and none of it is ship-facing. TRE is a decades-old
standard metric and ICP is a standard algorithm. The value is understanding the
evaluation regime.

**Synthetic captures only** — a head surface mesh plus a simulated depth
capture. No real sensor is involved anywhere in the harness.

**The metric is TRE, not surface-fit RMSE.** Residual error at a fixed point
inside the skull after registration, in millimetres:

> TRE = ‖ T_est · p − T_true · p ‖

for a fixed physical target point `p` — the textbook definition, after
Fitzpatrick, West & Maurer, *Predicting error in rigid-body point-based
registration*, IEEE TMI 17(5):694–702, 1998
([doi:10.1109/42.736021](https://doi.org/10.1109/42.736021)). Nothing creative.

Surface residual is **diagnostic only**, never the headline. A pose can fit the
skin to a few tenths of a mm RMS and still be several mm off at an intracranial
target, because the face is a shallow patch and the target sits behind it on a
long lever arm. That gap is the thing being measured.

## Units and conventions

| | |
|---|---|
| Units | **millimetres**, end to end. Nothing is ever rescaled or normalised. |
| Axes | **RAS**: `+x` subject's right, `+y` anterior, `+z` superior. |
| Transforms | 4×4 homogeneous, float64, `det(R) == +1`. |

RAS rather than DICOM's LPS, so nibabel and 3D Slicer affines drop in without a
flip. `scripts/reconstruct_from_ct.py` converts LPS→RAS once, at the end of
reconstruction.

Millimetres matter more than they look. TRE is invariant under *rigid*
re-framing but scales linearly with the mesh, so a mesh silently loaded in
centimetres or normalised to a unit box yields TRE numbers that are wrong by a
constant factor and look entirely plausible. `tests/test_frame.py` asserts both
halves of that.

## Step 1a — Data

Two tracks, so the simulator is not blocked on the citable one.

### Track A — placeholder, today

**[NIH 3D](https://3d.nih.gov/)** (formerly the NIH 3D Print Exchange). CT-derived
head and skull models, STL downloads, millimetre scale inherited from the source
DICOM.

Caveats, in the order they will bite:

1. **Licensing is per entry, not site-wide.** Individual entries are marked
   Public Domain, CC0, or a CC variant — the entry page is the authority. Record
   the entry ID and its licence in `data/landmarks.json` before doing anything
   else with the file.
2. **Many entries are skull-only.** Markerless facial registration needs the
   *skin* surface. Confirm the entry includes soft tissue.
3. **Entries are print-prepped.** Smoothed, decimated, sometimes hollowed, and
   sometimes sitting on a base plate or support structure. That geometry is not
   the CT isosurface, and a base plate is a large flat region that will happily
   dominate an ICP fit. Inspect before use; delete non-anatomical geometry.
4. **Verify the units on load.** Assert the bounding box is head-scale
   (roughly 130–250 mm across). An STL carries no unit metadata whatsoever, so
   this check is the only thing standing between you and a silent factor-of-10.

### Track B — citable, from open head CT

Scaffolded in `scripts/reconstruct_from_ct.py`. **Never executed** — see Status
below.

> **Worth being explicit about.** `CLAUDE.md` says synthetic data only, no
> patient data. This track pulls a real, de-identified human head CT from a
> public research archive. That is not clinical PHI and not a real *sensor*
> capture — the depth capture stays synthetic either way — but it is a real
> person's anatomy, so it sits at the edge of that rule rather than clearly
> inside it. The face-reconstructability note below is why the edge matters.
> Track A (a licensed, already-published surface mesh) avoids the question
> entirely, which is another reason to start there.

1. **Pull a head CT from [TCIA](https://www.cancerimagingarchive.net/).**
   Head-and-neck collections include Head-Neck-PET-CT, QIN-HEADNECK,
   HNSCC-3DCT-RT, CPTAC-HNSCC and Head-Neck Cetuximab. Download with the NBIA
   Data Retriever. Prefer thin slices: the reconstruction is only as good as the
   through-plane spacing, and 2–3 mm slices visibly quantise the face.
2. **Convert to Hounsfield units.** DICOM stores raw values; HU requires
   `RescaleSlope`/`RescaleIntercept` (commonly a −1024 intercept). Sanity-check
   against known values — air ≈ −1000, water ≈ 0 — before thresholding.
   `load_volume()` warns if the minimum is above −500.
3. **Threshold.** `-300 HU` for the skin/air boundary, `300 HU` for bone.
   Air is ≈ −1000 and soft tissue ≈ 0–100, so anything in the −500…−200 band
   tracks the same physical boundary to within a fraction of a voxel. For bone,
   300 HU includes trabecular bone and gives a more complete skull; 600+
   isolates cortical bone but leaves holes in thin structures — orbital walls,
   temporal squama.

   *The skin threshold cannot bias TRE in this harness.* Both the preoperative
   mesh and the simulated capture are sampled from the same mesh, so the
   threshold cancels. It would matter only when comparing against a real depth
   camera, where the CT isosurface and the optical skin surface genuinely differ.
4. **Remove the table, then take the largest connected component. Both.**
   A connectivity filter alone does not work: the table and headrest are usually
   in contact with the head, so they form a *single* component with it.
   Confirmed on VTK's `head.vti`, where thresholding at −200 HU yields one
   2.25 M-voxel component spanning 188 × 234 × 235 mm — head and table together.
   `drop_table()` crops along the posterior axis; the cut plane may need setting
   by hand per collection, and a headrest cupping the occiput will not separate
   cleanly at all.
5. **Marching cubes**, with `spacing` taken from the image affine so the output
   is in real millimetres. Pad the mask by one voxel first, or a surface
   touching the volume edge will not close.
6. **Convert LPS → RAS**, export binary PLY.

**Licensing.** TCIA collections carry per-collection licences — CC BY 3.0 or
CC BY 4.0, with a small number of older collections imposing commercial-use
restrictions. The licence is shown in each collection's Data Access table, and
use requires the full data citation and DOI. *We ship code and this recipe, not
reconstructed meshes*, unless a specific collection's licence clearly permits
redistribution. `data/.gitignore` enforces that.

**Privacy — this one is easy to miss.** A head CT is face-reconstructable; that
is precisely what step 5 does. So a surface derived from a "de-identified" scan
can carry biometric identity that the DICOM metadata scrub never touched
(see e.g. [arXiv:2005.14238](https://arxiv.org/pdf/2005.14238)). This is an
additional reason not to commit reconstructed meshes, independent of licence.

## Step 1b — Coordinate frame and target point

### The Frankfurt-normalised frame

The Frankfurt horizontal plane is defined by three landmarks:

- **Porion** (left and right) — the most superior point of the bony external
  acoustic meatus.
- **Orbitale** — the lowest point on the inferior margin of the orbital rim.
  The classical 1884 definition uses *left* orbitale; if both are picked we use
  their midpoint, which is less sensitive to a single bad pick and symmetric
  under a left/right relabelling. Which was used is recorded in `frame_report()`.

Construction (`src/frame.py:frankfurt_from_world`), ordered so that **no step
needs a sign disambiguated** — the usual failure mode when building a frame from
three coplanar points:

1. `ex = unit(Po_R − Po_L)` — subject's right. The sign comes from the
   left/right *labelling* of the picks, not from a geometric guess.
2. `ey = unit(orbitale − origin, with the ex component projected out)` —
   unambiguously anterior, since orbitale is anterior to the porions. It lies in
   the Frankfurt plane, because all three landmarks do.
3. `ez = ex × ey` — superior, by right-handed RAS.

Origin is the porion midpoint, which lies in the plane. So all three landmarks
have `z ≈ 0` in the resulting frame — checked by `frame_report()` and by
`tests/test_frame.py`.

A mesh is moved into this frame **once**, at load, by `mesh_to_frankfurt()`.
Everything downstream — the target, camera viewpoints, simulated motion — is
then in Frankfurt millimetres and anatomically meaningful.

### Why hand-picked landmarks are acceptable

The landmark picks are the only hand-placed input in the harness, and they are
frozen in `data/landmarks.json` with the picking protocol recorded alongside.
That is defensible because **TRE is invariant under rigid re-framing**: for a
fixed physical point `p` and any rigid `F`, mapping `p → Fp` and
`T → F T F⁻¹` leaves `‖T_est·p − T_true·p‖` unchanged, since `F` preserves
norms.

So imprecise picks shift what "30° elevation" or "the target sits at the skull
base" *describes* — they cannot bias the metric. The frame is for
interpretability. `tests/test_frame.py::test_tre_is_invariant_under_rigid_reframing`
asserts this, and the neighbouring test asserts the corollary that scaling is
*not* safe.

### The target point

**`TARGET_FRANKFURT_MM = (0, 0, 0)`** — the Frankfurt origin, i.e. the porion
midpoint.

Anatomically: midline, at the level of the external acoustic meati, in the
skull-base region near the clivus. Roughly 60–80 mm behind the facial surface
the registration actually sees, which is the lever arm that makes TRE diverge
from surface-fit residual.

Reproducibility: **zero free parameters.** It is the same construction that
defines the frame, so there is nothing to eyeball and nothing to tune. In source
coordinates it is exactly `midpoint(Po_L, Po_R)` — `target_point_world()` — which
doubles as a self-check: mapping it through the frame must land on the origin.

It is a *constructed* skull-base point, not a named anatomical landmark. That is
the deliberate trade: sella is the better clinical landmark, but locating it
requires the CT volume and the automation is fragile. Upgrade path, once a CT
volume is in hand: place sella (or the intracranial-volume centroid, which is
fully automatic — fill the skull mask, take the centroid), store it **once** as
an explicit mm coordinate in the Frankfurt frame in `data/landmarks.json`, and
it becomes a frozen constant thereafter. Never re-picked, never eyeballed twice.

The target coinciding with the frame origin is not degenerate. TRE compares two
transforms at a fixed *physical* point in world coordinates; the choice of frame
origin cancels nothing. It does mean that motion generated about the default
rotation centre leaves the true target stationary while the surface moves around
it, which is a legitimate configuration, not an artefact.

## Step 1c — Capture simulator

`src/sim/capture.py`. Models a pinhole depth sensor at a fixed standoff, aimed
at a point in the Frankfurt frame. Input mesh is assumed already
Frankfurt-normalised.

Four independent knobs, applied in this order:

1. **Applied rigid transform** — the mesh is moved before anything is sampled.
   This is the ground truth registration must recover.
2. **Viewpoint** — azimuth / elevation / standoff place the sensor. Dense
   surface samples are back-face culled and then z-buffered onto the sensor's
   angular pixel lattice, so only the front-most surface per pixel survives.
   This is what makes the cloud *partial*: the back of the head is absent, and
   the nose self-occludes the cheek behind it.
3. **Occlusion** — a further fraction of visible points is removed.
4. **Noise** — Gaussian, split into an axial component along the view ray and an
   optional lateral component across it. Real depth sensors are much noisier
   axially than laterally, which is why they are separate knobs.

The order is deliberate: occlusion removes *true* surface points, and noise is
applied to what survives. Reversing them would let noise leak into points that
were never observed.

### Defaults

| Knob | Default | Why |
|---|---|---|
| `azimuth_deg` | `0.0` | Directly anterior. 0 = facing the face, +90 = subject's right, 180 = behind the head. |
| `elevation_deg` | `30.0` | Above the Frankfurt plane looking down — approximates a boom-mounted camera over the patient. |
| `standoff_mm` | `400.0` | Typical working distance for a structured-light or ToF head scanner. |
| `look_at_mm` | `(0, 0, 0)` | The frame origin, which is also the TRE target. |
| `h_fov_deg` | `60.0` | Horizontal FOV; vertical follows from the pixel count, assuming square pixels. |
| `resolution` | `(640, 480)` | ≈0.094°/px, so ≈0.65 mm lateral sample spacing at 400 mm. |
| `n_surface_samples` | `400_000` | Must comfortably exceed the visible pixel-bin count or the depth image comes out sparse. At defaults this gives ≈10 dense samples per kept point. |
| `axial_noise_sigma_mm` | `0.5` | Along the view ray. |
| `lateral_noise_sigma_mm` | `0.0` | Off by default; usually far smaller than axial noise on real sensors. |
| `occlusion_fraction` | `0.0` | Fraction of *visible* points removed. |
| `occlusion_mode` | `"patch"` | See below. |
| `seed` | `0` | Same config + seed → bit-identical output. |

These are order-of-magnitude representative of a sensor working at ~0.4 m. They
are a plausible starting point for a sweep, not a model of any specific device.

**`"patch"` vs `"random"` occlusion are not interchangeable.** `patch` removes
one contiguous blob from the sensor image — a drape, a hand, an instrument —
which biases the surviving cloud's centroid and removes whole geometric
features. `random` removes a uniform scatter, which mostly just thins the cloud;
ICP barely notices it. `patch` is the honest default. `tests/test_capture.py`
asserts the two behave differently.

At defaults the simulator yields ≈41 k points covering ≈13% of the sensor, in
about 0.2 s per capture after warm-up.

### Rotation centre

`head_motion(..., centre_mm=...)` is explicit rather than hidden, because a
given rotation produces very different *surface* displacement depending on where
the centre sits: about the head centroid a 2° yaw moves the face a few mm; about
a point in the neck, considerably more. A sweep must hold it fixed and state it,
since it is part of what "2° of motion" means.

## Transform conventions

Getting this wrong is the classic way a TRE harness reports confident,
plausible, wrong millimetres — an inverted transform yields errors of a
believable magnitude, so nothing looks broken. This section is the contract
`src/sim/` is built against and `src/eval/` will consume.

Two frames: **mesh** (preoperative, Frankfurt-normalised, target at the origin)
and **capture** (live sensor coordinates).

| Object | Direction |
|---|---|
| `Capture.applied_transform` | mesh → capture. The physical patient motion. |
| `Capture.ground_truth_registration` | capture → mesh. What `register()` must return. |
| `register(source_pts, target_mesh)` | returns capture → mesh. |
| `Capture.target_point_capture` | the target in **capture** coordinates. |

### The two interfaces

Implemented by hand in `src/registration/`.

```python
def register(source_pts: NDArray[float64],      # (N, 3), capture coords, mm
             target_mesh: trimesh.Trimesh,      # mesh coords, mm
             ) -> NDArray[float64]:             # (4, 4) capture -> mesh, rigid
```

`source_pts` is a partial, noisy, possibly occluded view: not all of
`target_mesh` is represented, and points may have no true correspondence at all.
Rigid only — 6 DOF, no scale. The eval harness treats it as a black box and
calls it once per swept condition, so it must be deterministic given its inputs
or seed its own randomness internally.

```python
def compute_tre(estimated_transform: NDArray[float64],  # (4, 4) capture -> mesh
                true_transform: NDArray[float64],       # (4, 4) capture -> mesh
                target_point: NDArray[float64],         # (3,) capture coords
                ) -> float:                             # mm
```

The textbook definition and nothing else: `‖ T_est·p − T_true·p ‖`. Euclidean
distance in mm — not squared, not RMS, not a surface residual.

**Both transform arguments must point the same way.** Comparing an estimate
against `applied_transform` instead of its inverse silently yields a wrong but
entirely plausible number. And note that `target_point` is in *capture*
coordinates: it is the origin in mesh coordinates, but it is not the origin in
capture coordinates once the patient has moved.

### Wiring it up

```python
capture  = simulate_capture(mesh, config, applied_transform)
estimate = register(capture.points, mesh)
tre_mm   = compute_tre(
    estimate,
    capture.ground_truth_registration,
    capture.target_point_capture,
)
```

Use the `Capture` properties rather than inverting by hand at the call site.
`tests/test_capture.py` asserts that a perfect estimate gives exactly zero and
an inverted one gives something large but plausible — that test needs no
`register()` implementation, so it guards the convention today.

## Status

Implemented and tested (42 tests, `python -m pytest`):

- `src/frame.py` — Frankfurt frame, landmarks, target point.
- `src/sim/transforms.py` — rigid transform helpers.
- `src/sim/capture.py` — the capture simulator.

Deliberately unimplemented:

- `src/registration/` — `register()`, `compute_tre()`. **Yours**, per
  `CLAUDE.md`; the directory is deliberately left empty. Their contract is the
  Transform conventions section above.
- `src/eval/` — the sweep harness. Package and docstring only, no code.

**Unverified:**

- `scripts/reconstruct_from_ct.py` **has never been executed.** No CT volume was
  available in the environment where it was written; it is scaffolding against
  documented APIs. Treat the first run as debugging, not as a reproduction.
- The TCIA collection names and licence terms above come from web search, not
  from the live site — network egress to `cancerimagingarchive.net`,
  `3d.nih.gov` and Slicer was blocked in that environment. **Verify every
  licence claim against the collection's own Data Access table before relying
  on it.**
- The tests run against a synthetic ellipsoid, not a head. They exercise
  geometry and bookkeeping — frame construction, transform conventions,
  visibility, noise, occlusion — none of which care whether the surface is
  anatomical. They say nothing about how the simulator behaves on real facial
  geometry, which is the first thing to check once a mesh is in hand.

## Sweeps

One perturbation varied at a time, against a fixed control.
`sweep_configs()` in `src/sim/capture.py` enforces that rather than trusting it:
it emits the control first, then one `SweepPoint` per (knob, value), and
**asserts** that each point differs from the control in exactly one field.
Values equal to the control's own are skipped, so the baseline is not
double-weighted.

```python
sweep_configs(CaptureConfig(), occlusion_fraction=[0.0, 0.2, 0.4])
# -> control, occlusion_fraction=0.2, occlusion_fraction=0.4
```

Passing two knobs in one call produces two independent arms sharing a control,
not a grid — the rule is one perturbation at a time, so a grid would be a
different experiment.

## Not yet built

`src/eval/` — the harness that drives the sweeps, computes TRE at each point and
plots TRE against degradation, with ICP as the baseline registration. The
package exists with a docstring stating what belongs in it; there is no code in
it yet.
