"""NumTracers builds its input bijectors (1e7 prior draws each) only when transform_input uses them."""

import pytest
import torch

import bedcosmo.base
import bedcosmo.num_tracers.experiment
from bedcosmo.nmc import FlowProposal
from bedcosmo.util import init_experiment, init_nf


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


def test_transformed_experiment_round_trips_through_its_bijector():
    exp = _make_exp(transform_input=True)
    params = exp.sample_parameters((1000,))
    theta = torch.cat([params[k] for k in exp.cosmo_params], dim=-1).to(torch.float64)
    z = exp.params_to_unconstrained(theta)
    assert torch.allclose(exp.params_from_unconstrained(z), theta, atol=1e-6)
    assert exp.desi_bijector is not None

    # nmc --proposal-run scores this flow in raw units: its density there integrates to 1 over the
    # box, and its draws are the ones that density describes.
    run_args = {"flow_type": "NSF", "n_transforms": 1, "spline_bins": 8}
    flow = init_nf(run_args, 2, exp.context_dim, "cpu", seed=0).double().eval()
    proposal = FlowProposal(exp, flow)
    design, y = exp.nominal_design.double(), exp.central_val.double().reshape(1, -1)
    box = [exp.prior[name] for name in exp.cosmo_params]
    low = torch.tensor([float(p.low) for p in box], dtype=torch.float64)
    width = torch.tensor([float(p.high) for p in box], dtype=torch.float64) - low
    with torch.no_grad():
        grid = low + width * torch.rand(200_000, 1, 2, dtype=torch.float64)
        density = proposal.log_prob(grid, y, design).exp()
        draws, log_q = proposal.sample(y, design, 50_000)
    assert float(density.mean() * width.prod()) == pytest.approx(1.0, abs=0.02)
    assert torch.equal(log_q, proposal.log_prob(draws, y, design))
    mean = (density[..., None] * grid).mean(0) * width.prod()
    assert torch.allclose(draws.mean(0), mean, rtol=0.02)
