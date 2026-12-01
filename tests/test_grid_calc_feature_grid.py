"""GridCalculation's automatic num_visits feature grid.

With adaptive_features the feature axes put most of their points around the magnitudes the
parameter grid predicts, so they are not uniform but still span the same bounds as the plain grid.
"""

import numpy as np
import pyro
import pytest

from bedcosmo.grid_calc import GridCalculation
from bedcosmo.util import init_experiment


@pytest.fixture(scope="module")
def exp():
    return init_experiment(
        cosmo_exp="num_visits",
        prior_args_path="prior_args_gamma.yaml",
        design_args_path="design_args_3d.yaml",
        cosmo_model="bb",
        norm_mode="bolometric",
        device="cpu",
    )


def _feature_axes(exp, tmp_path, adaptive):
    pyro.set_rng_seed(0)  # the parameter grid's bounds come from prior draws
    calc = GridCalculation(
        exp,
        param_pts=21,
        feature_pts=31,
        adaptive_features=adaptive,
        plt_save_path=str(tmp_path),
    )
    return {name: np.asarray(calc.feature_grid.axes_in[name]) for name in calc.feature_grid.names}


def test_adaptive_feature_axes_are_denser_inside_the_same_bounds(exp, tmp_path):
    uniform = _feature_axes(exp, tmp_path, adaptive=False)
    adaptive = _feature_axes(exp, tmp_path, adaptive=True)
    assert adaptive.keys() == uniform.keys()
    for name, axis in adaptive.items():
        assert axis.shape == uniform[name].shape
        assert np.all(np.diff(axis) > 0)
        np.testing.assert_allclose(axis[[0, -1]], uniform[name][[0, -1]])
        steps = np.diff(axis)
        assert steps.min() < 0.9 * steps.max()
