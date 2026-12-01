"""VariableRedshift.likelihood: the Gaussian (mean, covariance) pyro_model samples and bedcosmo.nmc scores.

Constant errors give a covariance with the design's batch only; the error table's fractional
errors scale with the predicted distances, so the covariance then follows theta too. Either way
broadcasting theta (n, 1) against designs (1, D) agrees with every pair evaluated alone.
"""

import pyro
import pyro.poutine as poutine
import pytest
import torch
import yaml

from bedcosmo.util import get_experiment_config_path
from bedcosmo.variable_redshift import VariableRedshift


def _load(name):
    with open(get_experiment_config_path("variable_redshift", name)) as f:
        return yaml.safe_load(f)


def _experiment(errors, include_D_M):
    exp = VariableRedshift(
        prior_args=_load("prior_args_hrdrag.yaml"),
        design_args=_load("design_args.yaml"),
        cosmo_model="base",
        include_D_M=include_D_M,
        device="cpu",
    )
    # The error table is read from ~/data when present; pin the error model either way.
    if errors == "constant":
        if hasattr(exp, "variable_error"):
            del exp.variable_error
    else:
        z = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
        exp.variable_error = {
            "z": z,
            "D_H": torch.tensor([0.02, 0.01, 0.03], dtype=torch.float64),
            "D_M": torch.tensor([0.03, 0.02, 0.01], dtype=torch.float64),
        }
    return exp


@pytest.fixture(
    scope="module",
    params=[("constant", False), ("constant", True), ("table", False), ("table", True)],
)
def case(request):
    errors, include_D_M = request.param
    return errors, _experiment(errors, include_D_M)


def _draws(exp, n=5, n_designs=3):
    pyro.set_rng_seed(0)
    with pyro.plate_stack("prior", (n,)):
        params = exp.sample_parameters((n,))  # {name: (n, 1)}
    return params, exp.designs[:n_designs].double()


def test_covariance_follows_theta_only_with_the_error_table(case):
    errors, exp = case
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    assert mean.shape == (5, 3, exp.observation_dim)
    assert cov.shape[:2] == ((5, 3) if errors == "table" else (1, 3))


def test_broadcast_matches_every_pair_separately(case):
    _, exp = case
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    for i in range(5):
        for d in range(3):
            m, c = exp.likelihood({k: v[i : i + 1] for k, v in params.items()}, designs[d : d + 1])
            torch.testing.assert_close(mean[i, d], m[0])
            torch.testing.assert_close(cov[min(i, cov.shape[0] - 1), d], c[0])


def test_pyro_model_samples_from_the_likelihood(case):
    _, exp = case
    params, designs = _draws(exp)
    batch = designs[:, None].expand(3, 5, -1)  # (D, n, n_redshifts)
    data = {k: v[:, 0].expand(3, 5) for k, v in params.items()}
    trace = poutine.trace(poutine.condition(exp.pyro_model, data=data)).get_trace(batch)
    fn = trace.nodes[exp.observation_labels[0]]["fn"]
    mean, cov = exp.likelihood({k: v[None] for k, v in params.items()}, designs[:, None])
    torch.testing.assert_close(fn.loc, mean.expand_as(fn.loc))
    torch.testing.assert_close(fn.covariance_matrix, cov.expand_as(fn.covariance_matrix))


@pytest.mark.parametrize("errors", ["constant", "table"])
@pytest.mark.parametrize("stacked", [False, True])
def test_unnorm_lfunc_is_the_likelihood_density_on_bayesdesign_grids(errors, stacked):
    import contextlib

    import numpy as np
    from bed.grid import Grid, GridStack

    exp = VariableRedshift(
        prior_args=_load("prior_args_hrdrag.yaml"),
        design_args={
            "labels": ["z_1"],
            "input_type": "variable",
            "step": 0.5,
            "lower": 0.5,
            "upper": 2.0,
        },
        cosmo_model="base",
        device="cpu",
    )
    if errors == "constant":
        if hasattr(exp, "variable_error"):
            del exp.variable_error
    else:
        exp.variable_error = {
            "z": torch.tensor([0.0, 3.0], dtype=torch.float64),
            "D_H": torch.tensor([0.02, 0.04], dtype=torch.float64),
        }
    params = Grid(Om=np.linspace(0.2, 0.4, 4), hrdrag=np.linspace(0.9, 1.1, 3))
    features = Grid(y_z_1=np.linspace(5.0, 30.0, 6))
    designs = Grid(z_1=np.array([0.5, 1.0]))
    stack = GridStack(features, designs, params) if stacked else contextlib.nullcontext()
    with stack:
        out = np.asarray(exp.unnorm_lfunc(params, features, designs))
    assert out.shape == (6, 2, 4, 3)

    Om, hrdrag = np.meshgrid(np.linspace(0.2, 0.4, 4), np.linspace(0.9, 1.1, 3), indexing="ij")
    theta = {
        "Om": torch.tensor(Om.ravel())[None, :, None],
        "hrdrag": torch.tensor(hrdrag.ravel())[None, :, None],
    }
    mean, cov = exp.likelihood(theta, torch.tensor([[0.5], [1.0]])[:, None])
    var = torch.diagonal(cov, dim1=-2, dim2=-1)[..., 0]  # (2, 12 or 1)
    y = torch.linspace(5.0, 30.0, 6)[:, None, None]
    density = torch.exp(-0.5 * (y - mean[..., 0]) ** 2 / var) / var.sqrt()  # (6, 2, 12)
    np.testing.assert_allclose(out.reshape(6, 2, 12), density.numpy(), rtol=1e-10, atol=1e-300)
