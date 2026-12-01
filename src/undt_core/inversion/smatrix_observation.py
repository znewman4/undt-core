"""S-matrix observation operator: FMC -> |S| feature vector at the defect, for the grid inversion.

Why |S| instead of raw RF: real and FE RF traces disagree by delays comparable to a quarter
period (RF correlation ~0), which flips the sign of every sample. |S| is built from complex,
band-passed focal samples, so it follows the envelope and tolerates delays of a fair fraction of
the pulse length. Re-focusing each dataset on its own TFM peak inside a common box turns a global
time-zero or velocity error into a focal-point shift, which |S| barely depends on. S is also local
to the defect, so backwall / outer-geometry mismatch largely drops out.

The amplitude gain stays explicit (``gaussian_loglik(..., gain="profiled")``); features are not
normalised. Adjacent sub-apertures share N - 1 elements, so ``stride`` thins them to reduce the
correlation an independent-noise likelihood would ignore (default N // 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..imaging.smatrix import SMatrix, SMatrixParams, extract_smatrix, find_focal_point
from ..io.bristolfe import ForwardLibrary
from ..io.real_fmc import expand_pairs


@dataclass(frozen=True)
class SMatrixFeature:
    box_x: tuple[float, float]                      # m, search box for the focal point
    box_z: tuple[float, float]
    params: SMatrixParams = field(default_factory=lambda: SMatrixParams(brain_compat=False))
    part: str = "upper"                             # "diag" | "upper" (incl. diagonal) | "full"
    stride: int | None = None                       # None -> aperture_els // 2
    focal_point: tuple[float, float] | None = None  # None -> each dataset's own TFM peak in the box
    dx: float = 0.1e-3                              # focal search grid [m]

    def describe(self) -> str:
        fp = "own TFM peak per dataset" if self.focal_point is None else f"fixed {np.multiply(self.focal_point, 1e3)} mm"
        return (f"|S| ({self.part}, stride {self._stride()}), N={self.params.aperture_els}, "
                f"fc {self.params.centre_freq / 1e6:g} MHz, bw {self.params.fract_bandwidth:g}, focal: {fp}, "
                f"box x {np.multiply(self.box_x, 1e3)} z {np.multiply(self.box_z, 1e3)} mm")

    def _stride(self) -> int:
        return self.stride or max(1, self.params.aperture_els // 2)


def smatrix_at_defect(cube, time, elements, wave_speed, feat: SMatrixFeature) -> SMatrix:
    """S-matrix of a full ``(n, n, nt)`` cube at the feature's focal point (found if not fixed)."""
    fp = feat.focal_point
    if fp is None:
        fp, *_ = find_focal_point(cube, time, elements, wave_speed, feat.box_x, feat.box_z, dx=feat.dx)
    return extract_smatrix(cube, time, elements, fp, wave_speed, feat.params)


def smatrix_feature(s: SMatrix, feat: SMatrixFeature) -> np.ndarray:
    """1-D feature vector from ``|S|``."""
    idx = np.arange(0, s.m.shape[0], feat._stride())
    m = np.abs(s.m[np.ix_(idx, idx)])
    if feat.part == "diag":
        return np.diag(m).copy()
    if feat.part == "upper":
        return m[np.triu_indices(idx.size)]
    if feat.part == "full":
        return m.ravel()
    raise ValueError(f"part must be 'diag', 'upper' or 'full'; got {feat.part!r}.")


def smatrix_observation(cube, time, elements, wave_speed, feat: SMatrixFeature):
    """``(y, S)`` for one dataset."""
    s = smatrix_at_defect(cube, time, elements, wave_speed, feat)
    return smatrix_feature(s, feat), s


def build_smatrix_library(lib: ForwardLibrary, elements, wave_speed, feat: SMatrixFeature):
    """``("crack", "pair", "time")`` library (1-based ``lib.tx/rx``) -> ``("crack", "feature")`` library + S-matrices."""
    if lib.dims != ("crack", "pair", "time") or lib.tx is None:
        raise ValueError(f"need a ('crack', 'pair', 'time') library with tx/rx; got dims {lib.dims}.")
    elements = np.asarray(elements, dtype=float)
    pairs = np.column_stack((lib.tx, lib.rx)).astype(int) - 1
    feats, smats = [], []
    for resp in lib.responses:
        y, s = smatrix_observation(expand_pairs(resp, pairs, elements.shape[0]), lib.time, elements, wave_speed, feat)
        feats.append(y)
        smats.append(s)
    out = ForwardLibrary(
        crack_sizes=lib.crack_sizes, responses=np.stack(feats), dims=("crack", "feature"),
        units={**lib.units, "responses": f"|S| of {lib.units.get('responses', 'responses')}"},
        source=lib.source, metadata={**lib.metadata, "observation": feat.describe(),
                                     "focal_points": [s.focal_point for s in smats]},
    )
    return out, smats
