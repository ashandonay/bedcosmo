"""Nested Monte Carlo EIG (bedcosmo.nmc) against a linear-Gaussian model with a closed-form EIG.

theta ~ N(0, I_2), y | theta, d ~ N(A(d) theta, s^2 I_3), so EIG(d) = 1/2 log det(I + A^T A / s^2).
"""

import math

import pytest
import torch

from bedcosmo.nmc import nmc_eig

S = 0.5
DESIGNS = torch.tensor([[0.2], [1.0], [2.5]], dtype=torch.float64)
BASE = torch.tensor([[1.0, 0.0], [0.5, 1.0], [0.0, 0.3]], dtype=torch.float64)  # (n_y, p)


def _sample_prior(n):
    theta = torch.randn(n, 2, dtype=torch.float64)
    return {"a": theta[:, :1], "b": theta[:, 1:]}


def _mean(parameters, designs):
    theta = torch.cat([parameters["a"], parameters["b"]], dim=-1)  # (..., p)
    return designs * (theta @ BASE.T)  # A(d) = d * BASE


def _fixed_cov_likelihood(parameters, designs):
    cov = S**2 * torch.eye(3, dtype=torch.float64).expand(designs.shape[:-1] + (3, 3))
    return _mean(parameters, designs), cov


def _theta_cov_likelihood(parameters, designs):
    """The same covariance, broadcast over theta: forces the per-pair Cholesky path."""
    mean = _mean(parameters, designs)
    return mean, S**2 * torch.eye(3, dtype=torch.float64).expand(mean.shape + (3,))


def _exact_eig():
    out = []
    for d in DESIGNS[:, 0]:
        A = d * BASE
        out.append(0.5 * torch.logdet(torch.eye(2, dtype=torch.float64) + A.T @ A / S**2))
    return torch.stack(out)


def _run(likelihood, n_inner=20_000, chunk_size=5_000):
    torch.manual_seed(0)
    return nmc_eig(
        likelihood, _sample_prior, DESIGNS, n_outer=4000, n_inner=n_inner, chunk_size=chunk_size
    )


def test_bounds_bracket_the_closed_form_eig():
    lower, upper = _run(_fixed_cov_likelihood)
    exact = _exact_eig()
    se = (0.5 * (lower + upper)).std(0) / math.sqrt(lower.shape[0])
    assert torch.all(lower.mean(0) <= upper.mean(0))
    assert torch.all(upper.mean(0) - lower.mean(0) < 0.01)
    assert torch.all((0.5 * (lower + upper).mean(0) - exact).abs() < 4 * se + 0.01)


def test_theta_dependent_covariance_path_matches_the_factored_path():
    fixed = _run(_fixed_cov_likelihood)
    per_pair = _run(_theta_cov_likelihood)
    for a, b in zip(fixed, per_pair):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-8)


def test_bracket_narrows_with_more_inner_draws():
    lower_s, upper_s = _run(_fixed_cov_likelihood, n_inner=100, chunk_size=100)
    lower_l, upper_l = _run(_fixed_cov_likelihood)
    assert (upper_l - lower_l).mean() < (upper_s - lower_s).mean()


def test_chunk_size_must_divide_n_inner():
    with pytest.raises(ValueError, match="must divide"):
        nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 10, 100, 30)


def test_job_fails_without_cuda_unless_cpu_is_asked_for(monkeypatch):
    """The job defaults to CUDA and stops, instead of falling back to CPU, when none is visible."""
    from bedcosmo import nmc

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", "unused"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(RuntimeError, match="pass --device cpu"):
        nmc.main()
    monkeypatch.setattr("sys.argv", argv + ["--device", "cpu"])
    monkeypatch.delenv("SCRATCH", raising=False)
    with pytest.raises(KeyError, match="SCRATCH"):  # got past the device check
        nmc.main()
