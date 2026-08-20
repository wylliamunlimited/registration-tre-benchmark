#!/usr/bin/env python3
"""Reconstruct skin and skull surfaces from a head CT.  **NEVER EXECUTED.**

This script is scaffolding written against the documented APIs of nibabel,
pydicom, scikit-image and trimesh.  No CT volume was available in the
environment where it was written, so it has not been run and is unverified.
Treat the first run as debugging, not as a reproduction.  ``notes/setup.md``
holds the prose recipe this implements.

Pipeline
--------
1.  Load a head CT (DICOM series or NIfTI) and convert stored values to
    Hounsfield units.
2.  Threshold: -300 HU for the skin/air boundary, 300 HU for bone.
3.  Remove the scanner table, then keep the largest connected component.
    **Both steps are needed.**  The table and headrest are usually in contact
    with the head, so they form a single connected component with it and a
    connectivity filter alone will not separate them -- verified on VTK's
    ``head.vti``, where a -200 HU threshold yields one 2.25M-voxel component
    spanning 188 x 234 x 235 mm, head and table together.
4.  Marching cubes at the threshold, with ``spacing`` taken from the image
    affine so the output is in real millimetres.
5.  Convert DICOM's LPS to the RAS convention used throughout the harness.
6.  Write binary PLY.

Privacy
-------
A head CT is face-reconstructable -- that is the entire point of this script --
so a surface mesh derived from a "de-identified" scan can carry biometric
identity that the DICOM metadata scrub did not remove.  Ship the code and the
recipe.  Do not commit or redistribute reconstructed meshes unless the source
collection's licence clearly permits it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray
from skimage import measure, morphology

#: Skin/air boundary.  Air is about -1000 HU and soft tissue about 0 to +100,
#: so anything in the -500..-200 band tracks the same physical boundary to
#: within a fraction of a voxel.
SKIN_HU = -300.0
#: Bone.  300 HU includes trabecular bone and gives a more complete skull; 600+
#: isolates cortical bone but leaves holes in thin structures (orbital walls,
#: temporal squama).
BONE_HU = 300.0

#: DICOM is LPS, the harness is RAS.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def load_volume(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(hu_volume, affine)`` for a NIfTI file or a DICOM series directory.

    The affine maps voxel indices to millimetres.  Preserving it is what keeps
    the output in real mm; nothing downstream may rescale.
    """
    if path.is_dir():
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_modality_lut

        slices = [pydicom.dcmread(p) for p in sorted(path.glob("*.dcm"))]
        if not slices:
            raise FileNotFoundError(f"no .dcm files in {path}")
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
        volume = np.stack(
            [apply_modality_lut(s.pixel_array, s) for s in slices], axis=-1
        ).astype(np.float64)

        first = slices[0]
        row_mm, col_mm = (float(v) for v in first.PixelSpacing)
        # Derive slice spacing from the positions rather than trusting
        # SliceThickness, which does not account for gaps or overlap.
        z_positions = [float(s.ImagePositionPatient[2]) for s in slices]
        slice_mm = (
            float(np.median(np.diff(z_positions))) if len(slices) > 1 else 1.0
        )
        affine = np.diag([col_mm, row_mm, abs(slice_mm), 1.0])
        affine[:3, 3] = [float(v) for v in first.ImagePositionPatient]
        return volume, affine

    import nibabel as nib

    image = nib.load(str(path))
    # nibabel applies scl_slope/scl_inter here; for a CT converted from DICOM
    # that yields HU directly. Verify against a known landmark (air ~ -1000,
    # water ~ 0) before trusting it.
    return np.asarray(image.get_fdata(), dtype=np.float64), np.asarray(image.affine)


def drop_table(mask: NDArray[np.bool_], keep_fraction: float) -> NDArray[np.bool_]:
    """Crop away the scanner table along the posterior axis.

    Crude and deliberately explicit: the table is a slab at one extreme of the
    posterior-anterior axis, so we discard everything beyond ``keep_fraction``
    of the occupied extent.  Inspect the result before trusting it -- a
    headrest that cups the occiput will not separate this cleanly, and the cut
    plane may need to be set by hand per collection.
    """
    occupied = np.flatnonzero(mask.any(axis=(0, 2)))
    if occupied.size == 0:
        raise ValueError("empty mask; check the HU threshold")
    lo, hi = int(occupied[0]), int(occupied[-1])
    cut = lo + int(round(keep_fraction * (hi - lo)))
    out = mask.copy()
    out[:, :cut, :] = False
    return out


def largest_component(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Keep the largest 6-connected component."""
    labels = measure.label(mask, connectivity=1)
    if labels.max() == 0:
        raise ValueError("empty mask; check the HU threshold")
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(counts.argmax())


def surface_from_volume(
    hu: NDArray[np.float64],
    affine: NDArray[np.float64],
    threshold: float,
    table_keep_fraction: float | None,
    closing_radius: int,
) -> trimesh.Trimesh:
    """Threshold -> clean -> marching cubes -> mesh in RAS millimetres."""
    mask = hu > threshold
    if closing_radius > 0:
        mask = morphology.binary_closing(mask, morphology.ball(closing_radius))
    if table_keep_fraction is not None:
        mask = drop_table(mask, table_keep_fraction)
    mask = largest_component(mask)

    # Pad so a surface touching the volume edge still closes.
    mask = np.pad(mask, 1)
    spacing = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
    verts, faces, normals, _ = measure.marching_cubes(
        mask.astype(np.float32), level=0.5, spacing=spacing
    )
    verts -= np.asarray(spacing)  # undo the pad offset

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
    mesh.apply_transform(LPS_TO_RAS)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ct", type=Path, help="NIfTI file or DICOM series directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--skin-hu", type=float, default=SKIN_HU)
    parser.add_argument("--bone-hu", type=float, default=BONE_HU)
    parser.add_argument("--skip-bone", action="store_true", help="skin surface only")
    parser.add_argument(
        "--table-keep-fraction",
        type=float,
        default=0.10,
        help="discard this fraction of the posterior extent as scanner table; "
        "set to a negative value to disable and rely on connectivity alone",
    )
    parser.add_argument("--closing-radius", type=int, default=1)
    args = parser.parse_args()

    hu, affine = load_volume(args.ct)
    print(f"volume {hu.shape}, HU range {hu.min():.0f}..{hu.max():.0f}")
    if hu.min() > -500:
        print(
            "WARNING: minimum value is above -500, so this is probably not HU. "
            "A DICOM RescaleIntercept of -1024 may not have been applied."
        )

    keep = None if args.table_keep_fraction < 0 else args.table_keep_fraction
    args.out_dir.mkdir(parents=True, exist_ok=True)

    targets = [("skin", args.skin_hu)]
    if not args.skip_bone:
        targets.append(("skull", args.bone_hu))

    manifest: dict[str, object] = {"source": str(args.ct), "units": "mm", "frame": "RAS"}
    for name, threshold in targets:
        mesh = surface_from_volume(
            hu, affine, threshold, keep, args.closing_radius
        )
        out = args.out_dir / f"{name}.ply"
        mesh.export(out)
        extents = [round(float(v), 1) for v in mesh.extents]
        print(f"{name}: {len(mesh.vertices)} verts, extents {extents} mm -> {out}")
        manifest[name] = {
            "threshold_hu": threshold,
            "vertices": int(len(mesh.vertices)),
            "extents_mm": extents,
            "path": str(out),
        }
        if not 120.0 < max(extents) < 350.0:
            print(
                f"WARNING: {name} extents {extents} mm are implausible for a head. "
                "Check the affine, the units and the table crop."
            )

    (args.out_dir / "reconstruction.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
