import numpy as np

from undt_core import external
from undt_core.array import linear_array, linear_array_positions, nominal_array_coordinates
from undt_core.forward import linear_array_positions as toy_positions
from undt_core.io.brain_hmc import nominal_array_coordinates as hmc_nominal


def test_array_helpers_reproduce_both_original_formulas_exactly():
    for n, pitch in [(64, 0.63e-3), (16, 0.5e-3), (1, 1e-3), (7, 0.6e-3)]:
        ufm = np.column_stack(((np.arange(n) - (n - 1) / 2.0) * pitch, np.zeros(n)))
        x = (np.arange(n) - 0.5 * (n - 1)) * pitch
        rul = np.column_stack([x, np.zeros_like(x)])
        np.testing.assert_array_equal(nominal_array_coordinates(n, pitch), ufm)
        np.testing.assert_array_equal(linear_array_positions(n, pitch), rul)
        np.testing.assert_array_equal(linear_array(n, pitch), ufm)


def test_defaults_and_reexports():
    assert nominal_array_coordinates().shape == (64, 2)
    assert toy_positions is linear_array_positions
    assert hmc_nominal is nominal_array_coordinates


def test_external_paths_are_reported_not_imported():
    p = external.paths()
    assert set(p) == {"bristolfe", "bristolfe_code", "brain", "arim", "undt_matlab"}
    assert (p["undt_matlab"] / "export_forward_library.m").exists()
    cmd = external.matlab_addpath("bristolfe_code")
    assert cmd.startswith("addpath(genpath(") and "BristolFE" in cmd
