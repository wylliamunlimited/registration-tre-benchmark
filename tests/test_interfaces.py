"""The interfaces are stubs on purpose; assert they stay that way."""

from __future__ import annotations

import inspect

import pytest

from src.registration import compute_tre, register


@pytest.mark.parametrize("fn", [register, compute_tre])
def test_stub_is_unimplemented_but_documented(fn):
    with pytest.raises(NotImplementedError):
        fn(*[None] * len(inspect.signature(fn).parameters))
    assert fn.__doc__ and "Not implemented" in fn.__doc__


@pytest.mark.parametrize(
    ("fn", "params"),
    [(register, ["source_pts", "target_mesh"]),
     (compute_tre, ["estimated_transform", "true_transform", "target_point"])],
)
def test_signature_is_fixed(fn, params):
    assert list(inspect.signature(fn).parameters) == params
