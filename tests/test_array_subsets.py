import numpy as np
import pytest

from undt_core.array import fmc_subset, uniform_subset_indices


def test_uniform_subset_keeps_full_aperture():
    idx = uniform_subset_indices(64, 8)
    np.testing.assert_array_equal(idx, np.arange(0, 64, 9))
    idx32 = uniform_subset_indices(64, 32)
    assert idx32[0] == 0 and idx32[-1] == 63 and idx32.size == 32
    assert set(np.diff(idx32)) <= {2, 3}
    np.testing.assert_array_equal(uniform_subset_indices(64, 64), np.arange(64))


def test_uniform_subset_rejects_bad_sizes():
    with pytest.raises(ValueError):
        uniform_subset_indices(64, 1)
    with pytest.raises(ValueError):
        uniform_subset_indices(8, 9)


def test_fmc_subset_selects_tx_and_rx():
    n, nt = 6, 4
    fmc = np.arange(n * n * nt, dtype=float).reshape(n, n, nt)
    idx = [0, 2, 5]
    sub = fmc_subset(fmc, idx)
    assert sub.shape == (3, 3, nt)
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            np.testing.assert_array_equal(sub[a, b], fmc[i, j])
    with pytest.raises(ValueError):
        fmc_subset(fmc, [0, 0])
