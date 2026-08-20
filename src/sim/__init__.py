"""Capture simulator: partial, noisy, occluded point clouds from a surface mesh."""

from src.sim.capture import Capture, CaptureConfig, simulate_capture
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
    "simulate_capture",
    "apply",
    "compose",
    "head_motion",
    "identity",
    "invert",
    "rigid",
    "rotation_angle_deg",
    "rotation_from_euler_deg",
]
