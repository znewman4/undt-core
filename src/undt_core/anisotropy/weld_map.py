"""Grain-orientation maps of V-butt welds on square anisotropy sub-regions (cells).

* :func:`ogilvy_orientation` - simplified Ogilvy map as used by Nowers et al. (2014) Eq. 11, with the numerator
  read as the local weld half-width (see docs/anisotropy_raytracing.md: the printed "(z - Z)" with z measured
  down from the cap gives negative half-widths; the half-width reading reproduces the stated 45-135 deg range).
* :class:`CellMap` - piecewise-constant orientation on ``cell`` x ``cell`` sub-regions (Nowers: 1 mm^2), with
  the weld region given by a membership test; cells outside the weld are the isotropic parent (NaN).

Angles: the grain (TI symmetry) axis from +x towards +z (z = depth), rad; 90 deg = vertical.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def ogilvy_orientation(x, z, *, half_width: Callable, ) -> np.ndarray:
    """``phi = atan2(w(z), x)`` with ``w(z)`` the weld half-width at depth z: 90 deg on the centreline,
    45 deg at the right-hand (x > 0) fusion face, 135 deg at the left-hand one."""
    x = np.asarray(x, float)
    return np.arctan2(np.broadcast_to(half_width(np.asarray(z, float)), x.shape), x)


@dataclass
class CellMap:
    """Orientation per cell of a regular grid ``x0 + i * cell``, ``z0 + j * cell`` (cell centres at +cell/2)."""
    x0: float
    z0: float
    cell: float
    phi: np.ndarray                 # (nz, nx) rad, NaN = isotropic parent

    @classmethod
    def from_function(cls, x_range, z_range, cell, orientation, inside):
        """``orientation(x, z)`` and ``inside(x, z)`` evaluated at cell centres."""
        nx = int(np.ceil((x_range[1] - x_range[0]) / cell))
        nz = int(np.ceil((z_range[1] - z_range[0]) / cell))
        xc = x_range[0] + (np.arange(nx) + 0.5) * cell
        zc = z_range[0] + (np.arange(nz) + 0.5) * cell
        X, Z = np.meshgrid(xc, zc)
        phi = np.where(inside(X, Z), orientation(X, Z), np.nan)
        return cls(float(x_range[0]), float(z_range[0]), float(cell), phi)

    def lookup(self, x, z) -> np.ndarray:
        """Orientation of the cell containing each point (NaN outside the weld or the grid)."""
        i = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(int)
        j = np.floor((np.asarray(z, float) - self.z0) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.phi.shape[1]) & (j >= 0) & (j < self.phi.shape[0])
        out = np.full(np.shape(i), np.nan)
        out[ok] = self.phi[j[ok], i[ok]]
        return out
