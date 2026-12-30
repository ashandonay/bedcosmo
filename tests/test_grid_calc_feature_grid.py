"""GridCalculation's automatic num_visits feature grid.

With adaptive_features the feature axes put most of their points around the magnitudes the
parameter grid predicts, so they are not uniform but still span the same bounds as the plain grid.
"""

import numpy as np
import pyro
import pytest
import torch

from bedcosmo.grid_calc import GridCalculation
from bedcosmo.util import init_experiment


@pytest.fixture(scope="module")
def exp():
    return _experiment()


def _experiment(**kwargs):
    return init_experiment(
        cosmo_exp="num_visits",
        prior_args_path="prior_args_gamma.yaml",
        design_args_path="design_args_3d.yaml",
        cosmo_model="bb",
        norm_mode="bolometric",
        device="cpu",
        **kwargs,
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


def test_feature_axes_hold_the_errors_of_the_largest_galaxies(tmp_path):
    exp = _experiment(galaxy_sigma="desi")
    axes = _feature_axes(exp, tmp_path, adaptive=False)
    pyro.set_rng_seed(0)
    # A bright and a faint galaxy inside the parameter grid's redshift range, at the fewest visits.
    few = exp.designs.min(0).values.double()
    mags = exp._model_magnitudes({"z": torch.tensor([[0.2], [1.0]], dtype=torch.float64)})
    errors = exp._magnitude_errors(mags, few).clamp(max=5.0)  # every size group
    for i, band in enumerate(exp.design_labels):
        axis = axes[f"y_{band}"]
        assert axis[0] <= (mags - 4 * errors)[..., i].min()
        assert axis[-1] >= (mags + 4 * errors)[..., i].max()
