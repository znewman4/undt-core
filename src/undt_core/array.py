"""Array configuration: element-centre coordinates of linear ultrasonic arrays.

Coordinates are ``(N, 2)`` arrays of ``(x, z)`` in metres, with z = depth and the
array face at z = 0. This is the convention used by every engine in ``undt_core``
(propagation, forward models, TFM and S-matrix).

One implementation, two historical names:

* :func:`nominal_array_coordinates` - from ultrasonic-forward-model ``src/experiment_io.py``
  (defaults: the 64-element, 0.63 mm pitch probe used in experiment_001).
* :func:`linear_array_positions` - from rul-pipeline ``synthetic/forward_toy.py``.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

#: Default probe used in experiment_001 / the ultrasonic-forward-model scripts.
ELEMENT_COUNT = 64
ELEMENT_PITCH_M = 0.63e-3


def linear_array(n_elements: int, pitch_m: float) -> FloatArray:
    """``(n_elements, 2)`` x-z centres of a linear array centred on x = 0 at z = 0."""
    x = (np.arange(n_elements) - (n_elements - 1) / 2.0) * pitch_m
    return np.column_stack((x, np.zeros(n_elements)))


def nominal_array_coordinates(
    n_elements: int = ELEMENT_COUNT, pitch_m: float = ELEMENT_PITCH_M
) -> FloatArray:
    """Return ``(N, 2)`` x-z centres of a linear array centred on x=0 at z=0."""
    return linear_array(n_elements, pitch_m)


def linear_array_positions(n_elements: int, pitch: float) -> np.ndarray:
    """(n_elements, 2) element centres [x, z] in metres, centred on x = 0, z = 0."""
    return linear_array(n_elements, pitch)


def uniform_subset_indices(n_elements: int, n_active: int) -> NDArray[np.int64]:
    """0-based indices of ``n_active`` elements spread uniformly over an ``n_elements`` aperture.

    The first and last elements are always included, so the sparse array keeps the full
    aperture; the rest are the nearest elements to equal spacing,
    ``round(linspace(0, n_elements - 1, n_active))``. When ``(n_elements - 1)`` is a
    multiple of ``(n_active - 1)`` the spacing is exactly uniform (e.g. 8 of 64: stride 9);
    otherwise gaps differ by one element (e.g. 32 of 64: thirty gaps of 2 and one of 3).
    """
    if not (isinstance(n_elements, (int, np.integer)) and isinstance(n_active, (int, np.integer))):
        raise TypeError("n_elements and n_active must be integers")
    if not 2 <= n_active <= n_elements:
        raise ValueError("need 2 <= n_active <= n_elements")
    idx = np.rint(np.linspace(0, n_elements - 1, n_active)).astype(np.int64)
    if np.unique(idx).size != n_active:
        raise ValueError("rounded indices are not unique")
    return idx


def fmc_subset(fmc: NDArray, indices) -> NDArray:
    """Sub-FMC for the given 0-based element indices: ``fmc[idx][:, idx]`` with shape (n, n, Nt).

    ``fmc`` is indexed ``(transmitter, receiver, time)``. Transmit and receive use the same
    active elements, as for a physically sparser array.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1 or np.unique(idx).size != idx.size:
        raise ValueError("indices must be a 1-D array of unique element indices")
    fmc = np.asarray(fmc)
    if fmc.ndim != 3 or fmc.shape[0] != fmc.shape[1]:
        raise ValueError("fmc must have shape (N, N, Nt)")
    if idx.min() < 0 or idx.max() >= fmc.shape[0]:
        raise IndexError("element index out of range")
    return fmc[np.ix_(idx, idx)]


def strip_node_weights(node_x, centres_x, width: float) -> NDArray:
    """Face-overlap weights of surface FE nodes for strip elements (Python twin of
    ``matlab/bristolfe/undt_fe_surface_array_weights.m``).

    Each node represents the strip halfway to its neighbours; its weight for an element is the
    overlap of that strip with ``[xc - w/2, xc + w/2]`` divided by ``w``, so each row sums to 1.
    ``W @ u_nodes`` is then the face-averaged displacement. ``node_x`` must be sorted.

    Returns:
        ``(n_elements, n_nodes)`` weights.
    """
    xs = np.asarray(node_x, dtype=float)
    if xs.ndim != 1 or np.any(np.diff(xs) <= 0):
        raise ValueError("node_x must be strictly increasing")
    mid = (xs[:-1] + xs[1:]) / 2
    lo = np.concatenate([[xs[0]], mid])
    hi = np.concatenate([mid, [xs[-1]]])
    c = np.atleast_1d(np.asarray(centres_x, dtype=float))
    a, b = c - width / 2, c + width / 2
    if a.min() < xs[0] or b.max() > xs[-1]:
        raise ValueError("an element extends beyond the nodes")
    W = np.maximum(0.0, np.minimum(hi[None, :], b[:, None]) - np.maximum(lo[None, :], a[:, None])) / width
    return W


__all__ = [
    "ELEMENT_COUNT",
    "ELEMENT_PITCH_M",
    "fmc_subset",
    "linear_array",
    "linear_array_positions",
    "nominal_array_coordinates",
    "strip_node_weights",
    "uniform_subset_indices",
]
