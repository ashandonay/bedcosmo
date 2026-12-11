"""NumTracers builds its input bijectors (1e7 prior draws each) only when transform_input uses them."""

import pytest
import torch

import bedcosmo.base
import bedcosmo.num_tracers.experiment
from bedcosmo.util import init_experiment


def _make_exp(**overrides):
    return init_experiment(
        cosmo_exp="num_tracers",
        prior_args_path="prior_args_hrdrag.yaml",
        design_args_path="design_args_dr1.yaml",
        dataset="dr1",
        analysis="bao",
        cosmo_model="base",
        likelihood_mode="scaling",
        device="cpu",
        mode="eval",
        **overrides,
    )


def test_untransformed_experiment_draws_no_bijector_samples(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("built a Bijector without transform_input")

    monkeypatch.setattr(bedcosmo.base, "Bijector", refuse)
    monkeypatch.setattr(bedcosmo.num_tracers.experiment, "Bijector", refuse)
    exp = _make_exp()
    params = exp.sample_parameters((10,))
    mean, cov = exp.likelihood(params, exp.designs[:2])
    assert torch.isfinite(mean).all() and torch.isfinite(cov).all()


@pytest.mark.slow
def test_transformed_experiment_round_trips_through_its_bijector():
    exp = _make_exp(transform_input=True)
    params = exp.sample_parameters((1000,))
    theta = torch.cat([params[k] for k in exp.cosmo_params], dim=-1).to(torch.float64)
    z = exp.params_to_unconstrained(theta)
    assert torch.allclose(exp.params_from_unconstrained(z), theta, atol=1e-6)
    assert exp.desi_bijector is not None
