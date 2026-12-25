"""NumTracers.likelihood: the Gaussian (mean, covariance) that pyro_model samples and bedcosmo.nmc scores.

Parameters batched (n, 1) and designs (1, D) broadcast; each output keeps only the batch axes it
depends on, and agrees with evaluating every (theta, design) pair separately.

The emulator cases need the BAO fourier and ShapeFit checkpoints under tracer-forecast-emulator's
data root. Their networks run in float32, whose rounding depends on the batch shape.
"""

import os

import pyro
import pyro.poutine as poutine
import pytest
import torch

from bedcosmo.util import init_experiment

_EMULATOR_DIR = os.path.join(
    os.environ.get("SCRATCH", ""),
    "tracer-forecast-emulator",
    "bao",
    "models",
    "dr1",
    "base",
    "fourier",
)
needs_emulator = pytest.mark.skipif(
    not os.path.isdir(_EMULATOR_DIR),
    reason="bao dr1/base fourier emulator checkpoints not available",
)
_SHAPEFIT_DIR = os.path.join(
    os.environ.get("SCRATCH", ""), "tracer-forecast-emulator", "shapefit", "models", "dr1", "base"
)
needs_shapefit = pytest.mark.skipif(
    not os.path.isdir(_SHAPEFIT_DIR), reason="shapefit dr1/base emulator checkpoints not available"
)


def _make_exp(**overrides):
    kwargs = {
        "cosmo_exp": "num_tracers",
        "prior_args_path": "prior_args_hrdrag.yaml",
        "design_args_path": "design_args_dr1.yaml",
        "dataset": "dr1",
        "analysis": "bao",
        "cosmo_model": "base",
        "emulator_space": "fourier",
        "device": "cpu",
        "mode": "eval",
    }
    kwargs.update(overrides)
    return init_experiment(**kwargs)


_CASES = {
    "scaling": {"likelihood_mode": "scaling"},
    "fiducial": {"likelihood_mode": "emulator", "emulator_covariance": "fiducial"},
    "cosmology": {"likelihood_mode": "emulator", "emulator_covariance": "cosmology"},
    "shapefit_fiducial": {
        "likelihood_mode": "emulator",
        "analysis": "shapefit",
        "prior_args_path": "prior_args_shapefit.yaml",
        "emulator_covariance": "fiducial",
    },
    "shapefit_cosmology": {
        "likelihood_mode": "emulator",
        "analysis": "shapefit",
        "prior_args_path": "prior_args_shapefit.yaml",
        "emulator_covariance": "cosmology",
    },
}


@pytest.fixture(
    scope="module",
    params=[
        "scaling",
        pytest.param("fiducial", marks=needs_emulator),
        pytest.param("cosmology", marks=needs_emulator),
        pytest.param("shapefit_fiducial", marks=needs_shapefit),
        pytest.param("shapefit_cosmology", marks=needs_shapefit),
    ],
)
def case(request):
    return request.param, _make_exp(**_CASES[request.param])


def _draws(exp, n=5, n_designs=3):
    pyro.set_rng_seed(0)
    with pyro.plate_stack("prior", (n,)):
        params = exp.sample_parameters((n,))  # {name: (n, 1)}
    designs = exp.designs[:n_designs].double()  # (D, 4)
    return params, designs


def _assert_same(got, want):
    """(mean, covariance) pairs equal to 1e-4 sigma; the networks' float32 rounding is ~1e-6."""
    (mean, cov), (mean_want, cov_want) = got, want
    sigma = torch.diagonal(cov_want, dim1=-2, dim2=-1).sqrt()
    assert ((mean - mean_want).abs() < 1e-4 * sigma).all()
    assert ((cov - cov_want).abs() < 1e-4 * sigma.unsqueeze(-1) * sigma.unsqueeze(-2)).all()


def test_outputs_keep_only_their_dependencies(case):
    name, exp = case
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    # The BAO mean at fixed z ignores the design; ShapeFit's mean emulator takes N_tracers.
    assert mean.shape[:2] == ((5, 3) if name.startswith("shapefit") else (5, 1))
    assert cov.shape[:2] == ((5, 3) if name.endswith("cosmology") else (1, 3))


def test_broadcast_matches_every_pair_separately(case):
    _, exp = case
    params, designs = _draws(exp)
    mean, cov = exp.likelihood({k: v[:, None] for k, v in params.items()}, designs[None])
    for i in range(5):
        for d in range(3):
            m, c = exp.likelihood({k: v[i : i + 1] for k, v in params.items()}, designs[d : d + 1])
            pair = mean[i, min(d, mean.shape[1] - 1)], cov[min(i, cov.shape[0] - 1), d]
            _assert_same(pair, (m[0], c[0]))


def test_pyro_model_samples_from_the_likelihood(case):
    _, exp = case
    params, designs = _draws(exp)
    batch = designs[:, None].expand(3, 5, -1)  # (D, n, 4)
    data = {k: v[:, 0].expand(3, 5) for k, v in params.items()}
    trace = poutine.trace(poutine.condition(exp.pyro_model, data=data)).get_trace(batch)
    fn = trace.nodes[exp.observation_labels[0]]["fn"]
    mean, cov = exp.likelihood({k: v[None] for k, v in params.items()}, designs[:, None])
    assert fn.loc.shape == (3, 5, mean.shape[-1])
    _assert_same((fn.loc, fn.covariance_matrix), (mean, cov))
