"""NumVisits.likelihood: the Gaussian magnitudes model that pyro_model samples, grid_calc and nmc score.

The mean depends on theta alone; the diagonal covariance on theta and the visits. Broadcasting
theta (n, 1) against designs (1, D) agrees with every pair evaluated alone, and unnorm_lfunc is
the same density laid out on bayesdesign grids.
"""

import contextlib

import numpy as np
import pyro
import pyro.poutine as poutine
import pytest
import torch

from bedcosmo.util import init_experiment

_MODELS = {
    "bb": ("prior_args_gamma.yaml", "bolometric"),
    "bbtm": ("prior_args_bbtm.yaml", "monochromatic"),
}


@pytest.fixture(scope="module", params=list(_MODELS))
def exp(request):
    prior, norm_mode = _MODELS[request.param]
    return init_experiment(
        cosmo_exp="num_visits",
        prior_args_path=prior,
        design_args_path="design_args_3d.yaml",
        cosmo_model=request.param,
        norm_mode=norm_mode,
        device="cpu",
    )


def _draws(exp, n=5, n_designs=3):
    pyro.set_rng_seed(0)
    with pyro.plate_stack("prior", (n,)):
        params = exp.sample_parameters((n,))  # {name: (n, 1)}
    return params, exp.designs[:n_designs].double()


def test_mean_follows_theta_and_covariance_both(exp):
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    assert mean.shape == (5, 1, exp.num_filters)
    assert cov.shape == (5, 3, exp.num_filters, exp.num_filters)


def test_broadcast_matches_every_pair_separately(exp):
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    for i in range(5):
        for d in range(3):
            m, c = exp.likelihood({k: v[i : i + 1] for k, v in params.items()}, designs[d : d + 1])
            # _luminosity_distance integrates on a grid spanning the batch's redshifts, so a
            # magnitude moves by ~1e-6 with the batch's contents.
            torch.testing.assert_close(mean[i, 0], m[0], rtol=0, atol=1e-5)
            torch.testing.assert_close(cov[i, d], c[0], rtol=1e-4, atol=0)


def test_pyro_model_samples_from_the_likelihood(exp):
    params, designs = _draws(exp)
    batch = designs[:, None].expand(3, 5, -1)  # (D, n, num_filters)
    data = {k: v[:, 0].expand(3, 5) for k, v in params.items()}
    trace = poutine.trace(poutine.condition(exp.pyro_model, data=data)).get_trace(batch)
    fn = trace.nodes[exp.observation_labels[0]]["fn"]
    mean, cov = exp.likelihood({k: v[None] for k, v in params.items()}, designs[:, None])
    torch.testing.assert_close(fn.loc, mean.expand_as(fn.loc))
    torch.testing.assert_close(fn.covariance_matrix, cov.expand_as(fn.covariance_matrix))


@pytest.mark.parametrize("stacked", [False, True])
def test_unnorm_lfunc_is_the_likelihood_density_on_bayesdesign_grids(exp, stacked):
    from bed.grid import Grid, GridStack

    axes = {"z": np.linspace(0.2, 1.5, 4)}
    if "T" in exp.cosmo_params:
        axes["T"] = np.linspace(4000.0, 9000.0, 3)
        axes["M_ref"] = np.linspace(-21.0, -19.0, 2)
    params = Grid(**axes)
    labels = exp.design_labels
    features = Grid(**{f"y_{b}": np.linspace(20.0, 28.0, 3) for b in labels})
    designs = Grid(**{b: np.array([20.0, 60.0]) for b in labels})
    stack = GridStack(features, designs, params) if stacked else contextlib.nullcontext()
    with stack:
        out = np.asarray(exp.unnorm_lfunc(params, features, designs))
    assert out.shape == tuple(features.shape) + tuple(designs.shape) + tuple(params.shape)

    grids = np.meshgrid(*axes.values(), indexing="ij")
    theta = {k: torch.tensor(g.ravel())[None, :, None] for k, g in zip(axes, grids)}
    nvisits = torch.tensor(
        np.stack(np.meshgrid(*[[20.0, 60.0]] * len(labels), indexing="ij"), -1).reshape(
            -1, len(labels)
        )
    )
    y = torch.tensor(
        np.stack(
            np.meshgrid(*[np.linspace(20.0, 28.0, 3)] * len(labels), indexing="ij"), -1
        ).reshape(-1, len(labels))
    )
    mean, cov = exp.likelihood(theta, nvisits[:, None])
    var = torch.diagonal(cov, dim1=-2, dim2=-1)  # (nD, nP, F)
    log_density = (
        -0.5 * ((y[:, None, None] - mean[None]) ** 2 / var[None]).sum(-1)
        - 0.5 * var.log().sum(-1)[None]
    )
    expected = torch.exp(log_density - log_density.max()).numpy()
    np.testing.assert_allclose(out.reshape(expected.shape), expected, rtol=1e-9, atol=1e-300)
