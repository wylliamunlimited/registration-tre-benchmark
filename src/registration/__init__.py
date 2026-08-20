"""Registration and TRE -- your implementations go here.

This package is deliberately unimplemented.  :mod:`src.registration.interfaces`
fixes the signatures and, more importantly, the transform conventions that the
simulator and the eval harness rely on.
"""

from src.registration.interfaces import compute_tre, register

__all__ = ["register", "compute_tre"]
