"""Capture simulator: partial, noisy, occluded point clouds from a surface mesh."""

from src.sim.capture import (
    Capture,
    CaptureConfig,
    SweepPoint,
    simulate_capture,
    sweep_configs,
)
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

__all__ = [
    "Capture",
    "CaptureConfig",
    "SweepPoint",
    "simulate_capture",
    "sweep_configs",
    "apply",
    "compose",
    "head_motion",
    "identity",
    "invert",
    "rigid",
    "rotation_angle_deg",
    "rotation_from_euler_deg",
]
