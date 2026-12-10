"""bedcosmo.num_tracers.covariance_split on a linear-Gaussian toy: y ~ N(d * B theta, C), theta ~ N(0, I_2)."""

import math

import pytest
import torch

from bedcosmo.nmc import nmc_eig
from bedcosmo.num_tracers.covariance_split import (
    covariance_split,
    scale_covariance,
    summarize,
    volume_offset,
)

S = 0.5
DESIGNS = torch.tensor([[0.2], [1.0], [2.5]], dtype=torch.float64)
BASE = torch.tensor([[1.0, 0.0], [0.5, 1.0], [0.0, 0.3]], dtype=torch.float64)  # (n_y, p)
KW = {"n_outer": 500, "n_inner": 4000, "chunk_size": 1000, "seed": 3}


def _sample_prior(n):
    theta = torch.randn(n, 2, dtype=torch.float64)
    return {"a": theta[:, :1], "b": theta[:, 1:]}


def _mean(parameters, designs):
    theta = torch.cat([parameters["a"], parameters["b"]], dim=-1)
    return designs * (theta @ BASE.T)


def _fiducial(parameters, designs):
    cov = S**2 * torch.eye(3, dtype=torch.float64).expand(designs.shape[:-1] + (3, 3))
    return _mean(parameters, designs), cov


def _constant_cosmology(parameters, designs):
    """The fiducial covariance times 0.3, broadcast over theta: no theta-dependence."""
    mean = _mean(parameters, designs)
    return mean, 0.3 * S**2 * torch.eye(3, dtype=torch.float64).expand(mean.shape + (3,))


def _theta_cosmology(parameters, designs):
    """Error bars that grow with theta_a: the covariance itself carries information."""
    mean = _mean(parameters, designs)
    var = S**2 * torch.exp(parameters["a"]).unsqueeze(-1)  # (..., 1, 1)
    return mean, var * torch.eye(3, dtype=torch.float64).expand(mean.shape + (3,))


def test_offset_puts_matched_on_the_cosmology_mean_volume():
    torch.manual_seed(0)
    outer = _sample_prior(400)
    offset = volume_offset(_fiducial, _theta_cosmology, outer, DESIGNS)
    # 1/2 log det of S^2 e^a I_3 has mean 3/2 E[a] over the draws.
    assert torch.allclose(offset, 1.5 * outer["a"].mean().expand(3))
    matched = scale_covariance(_fiducial, 2 * offset / 3)
    assert torch.allclose(
        volume_offset(matched, _theta_cosmology, outer, DESIGNS), torch.zeros(3), atol=1e-12
    )


def test_runs_share_draws():
    out = covariance_split(_fiducial, _constant_cosmology, _sample_prior, DESIGNS, **KW)
    torch.manual_seed(KW["seed"])
    direct = nmc_eig(
        _fiducial, _sample_prior, DESIGNS, KW["n_outer"], KW["n_inner"], KW["chunk_size"]
    )[:2]
    assert all(torch.equal(a, b) for a, b in zip(out["fiducial"], direct))
    # A theta-independent cosmology covariance is a rescaled fiducial one: matching the volume
    # reproduces it, so the theta-dependence pieces vanish draw by draw.
    assert torch.allclose(out["offset"], torch.full((3,), 1.5 * math.log(0.3)))
    for a, b in (("matched", "cosmology"), ("scaled", "fiducial")):
        for x, y in zip(out[a], out[b]):
            assert torch.allclose(x, y, atol=1e-9)


def test_theta_dependence_adds_most_where_the_mean_constrains_least():
    out = covariance_split(_fiducial, _theta_cosmology, _sample_prior, DESIGNS, **KW)
    mid = {k: 0.5 * (v[0] + v[1]) for k, v in out.items() if k != "offset"}

    def se(x):
        return x.std(0) / math.sqrt(KW["n_outer"])

    for a, b in (("matched", "cosmology"), ("fiducial", "scaled")):
        diff = mid[b] - mid[a]
        # The weakest design gains clearly; the strongest, whose mean pins theta down, gains less.
        assert diff[:, 0].mean() > 4 * se(diff[:, 0])
        assert (diff[:, 0] - diff[:, 2]).mean() > 4 * se(diff[:, 0] - diff[:, 2])
    text = summarize({k: v.mean(0).numpy() / math.log(2) for k, v in mid.items()})
    assert "volume first" in text and "theta first" in text


def test_unknown_run_raises():
    with pytest.raises(ValueError, match="Unknown runs"):
        covariance_split(_fiducial, _theta_cosmology, _sample_prior, DESIGNS, runs=["exact"], **KW)
