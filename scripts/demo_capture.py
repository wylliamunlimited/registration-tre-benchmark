#!/usr/bin/env python3
"""Run the simulator once and print diagnostics. Uses a synthetic ellipsoid
unless a mesh is given, so it runs with no data files.

    python scripts/demo_capture.py
    python scripts/demo_capture.py --mesh data/skin.ply --landmarks data/landmarks.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

# Run from a clone without installing: put the repo root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.frame import Landmarks, frame_report, mesh_to_frankfurt
from src.sim import CaptureConfig, head_motion, simulate_capture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--occlusion", type=float, default=0.3)
    parser.add_argument("--noise-mm", type=float, default=0.5)
    parser.add_argument("--out", type=Path, help="write the point cloud as PLY")
    args = parser.parse_args()

    if args.mesh:
        mesh = trimesh.load(args.mesh, force="mesh")
        print(f"{args.mesh}: {len(mesh.vertices)} verts, "
              f"extents {np.round(mesh.extents, 1)} mm")
        if not 120.0 < max(mesh.extents) < 350.0:
            print("WARNING: extents are not head-scale. Check the units.")
        if args.landmarks:
            landmarks = Landmarks.from_json(args.landmarks)
            for key, value in frame_report(landmarks).items():
                print(f"  {key}: {value}")
            mesh = mesh_to_frankfurt(mesh, landmarks)
        else:
            print("WARNING: no --landmarks, so the mesh is NOT Frankfurt-normalised; "
                  "viewpoints and the target point are not anatomically meaningful.")
    else:
        mesh = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
        mesh.apply_scale((75.0, 97.5, 80.0))
        print("using a synthetic head-scale ellipsoid (no --mesh given)")

    motion = head_motion(pitch_deg=2.0, yaw_deg=3.0, translation_mm=(5.0, -2.0, 1.0))
    config = CaptureConfig(
        occlusion_fraction=args.occlusion, axial_noise_sigma_mm=args.noise_mm
    )
    capture = simulate_capture(mesh, config, motion)

    print(f"\ncapture: {len(capture)} points "
          f"(from {capture.n_visible_before_occlusion} visible)")
    for key, value in capture.diagnostics.items():
        print(f"  {key}: {value:.3f}")
    print(f"  samples per kept point: {capture.samples_per_kept_point:.1f}")
    print(f"  target in capture coords: {np.round(capture.target_point_capture, 2)} mm")

    if args.out:
        trimesh.PointCloud(capture.points).export(args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
