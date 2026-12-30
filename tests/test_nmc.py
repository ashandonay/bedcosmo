"""Nested Monte Carlo EIG (bedcosmo.nmc) against linear-Gaussian models with a closed-form EIG.

theta ~ N(0, I_2), y | theta, d ~ N(A(d) theta, s^2 I_3), so EIG(d) = 1/2 log det(I + A^T A / s^2).

Design optimization uses an allocation model: theta_i ~ N(0, v_i) independently and
y_i ~ N(theta_i, 1 / x_i), so EIG(x) = 1/2 sum log(1 + v_i x_i), maximized over a box with a fixed
sum by water-filling.

Variational NMC (``vnmc_eig``) uses the first model, whose posterior is Gaussian too, so the proposal
can be the exact posterior or a known distortion of it.

An unknown noise level makes the likelihood a mixture: theta ~ N(0, 1), y = d theta + s_k eps with s_k
drawn with weights w_k, so the EIG is the difference of two one-dimensional mixture entropies.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from bedcosmo.nmc import (
    _nmc_bounds,
    choose_n_outer_n_inner,
    design_region,
    nmc_allocation,
    nmc_eig,
    optimize_designs,
    optimize_designs_stochastic,
    project_designs,
    spread_starts,
    swap_check,
    swap_designs,
    vnmc_eig,
)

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


# Three noise levels and their weights, for a likelihood averaged over an unknown noise level.
NOISE = torch.tensor([0.1, 0.5, 2.0], dtype=torch.float64)
NOISE_WEIGHTS = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)


def _mixture_likelihood(parameters, designs):
    mean = designs * parameters["a"]
    var = (NOISE**2).reshape(3, *[1] * (designs.dim() + 1))
    return mean, var.expand(3, *designs.shape, 1), NOISE_WEIGHTS.log()


def _theta_cov_mixture_likelihood(parameters, designs):
    """The same mixture, broadcast over theta."""
    mean, cov, log_weights = _mixture_likelihood(parameters, designs)
    return mean, cov.expand(3, *mean.shape, 1), log_weights


def _exact_mixture_eig():
    y = torch.linspace(-20.0, 20.0, 400_001, dtype=torch.float64)

    def entropy(var):
        density = torch.exp(-0.5 * y[:, None] ** 2 / var) / torch.sqrt(2 * math.pi * var)
        density = density @ NOISE_WEIGHTS
        return -torch.trapezoid(torch.xlogy(density, density), y)

    return torch.stack([entropy(d**2 + NOISE**2) - entropy(NOISE**2) for d in DESIGNS[:, 0]])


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
    lower, upper, _ = _run(_fixed_cov_likelihood)
    exact = _exact_eig()
    se = (0.5 * (lower + upper)).std(0) / math.sqrt(lower.shape[0])
    assert torch.all(lower.mean(0) <= upper.mean(0))
    assert torch.all(upper.mean(0) - lower.mean(0) < 0.01)
    assert torch.all((0.5 * (lower + upper).mean(0) - exact).abs() < 4 * se + 0.01)


def test_theta_dependent_covariance_path_matches_the_factored_path():
    fixed = _run(_fixed_cov_likelihood)
    per_pair = _run(_theta_cov_likelihood)
    for a, b in zip(fixed[:2], per_pair[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-8)
    torch.testing.assert_close(fixed[2], per_pair[2], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("likelihood", [_mixture_likelihood, _theta_cov_mixture_likelihood])
def test_unknown_noise_level_is_averaged_out(likelihood):
    torch.manual_seed(0)
    lower, upper, _ = nmc_eig(likelihood, _sample_prior, DESIGNS, 2000, 8000, 2000)
    se = lower.std(0) / math.sqrt(len(lower))
    assert ((upper - lower).mean(0) < 0.01).all()
    for bound in (lower, upper):
        assert ((bound.mean(0) - _exact_mixture_eig()).abs() < 4 * se + 0.01).all()


def test_mixture_bound_gradient_in_the_design_matches_finite_differences():
    torch.manual_seed(0)
    outer, inner = _sample_prior(200), [_sample_prior(300) for _ in range(2)]

    def bound(designs):
        return _nmc_bounds(_theta_cov_mixture_likelihood, outer, inner, 3, designs)[0].mean(0)

    designs = DESIGNS.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(bound(designs).sum(), designs)
    with torch.no_grad():
        expected = (bound(DESIGNS + 1e-5) - bound(DESIGNS - 1e-5)) / 2e-5
    torch.testing.assert_close(grad[:, 0], expected, rtol=1e-5, atol=1e-8)


def test_bracket_narrows_with_more_inner_draws():
    lower_s, upper_s, _ = _run(_fixed_cov_likelihood, n_inner=100, chunk_size=100)
    lower_l, upper_l, _ = _run(_fixed_cov_likelihood)
    assert (upper_l - lower_l).mean() < (upper_s - lower_s).mean()


def test_nested_subsets_reproduce_smaller_runs():
    """upper_by_n_inner[m] is the NMC estimate from the first m inner draws, on the same outer
    draws and noise, at the chunk counts nearest a half, quarter and eighth: 7 chunks (the last
    one short) give 4, 2 and 1."""
    torch.manual_seed(0)
    outer = _sample_prior(4000)
    inner = [_sample_prior(1000) for _ in range(6)] + [_sample_prior(500)]
    _, _, diag = _nmc_bounds(_fixed_cov_likelihood, outer, inner, 7, DESIGNS)
    assert sorted(diag["upper_by_n_inner"]) == [1000, 2000, 4000, 6500]
    _, upper_sub, _ = _nmc_bounds(_fixed_cov_likelihood, outer, inner[:4], 7, DESIGNS)
    torch.testing.assert_close(diag["upper_by_n_inner"][4000], upper_sub, rtol=0, atol=1e-10)


@pytest.mark.parametrize("sizes", [(250, 500, 1000, 2000), (1000, 2000, 4000, 7000)])
def test_allocation_balances_outer_noise_and_inner_bias(sizes):
    """Synthetic terms with U(M) = EIG + b / M exactly, at halvings or uneven steps: the fit gives
    b and a local rate of 1, and at the optimum the outer standard error is sqrt(2) times the bias.
    """
    torch.manual_seed(0)
    n_outer, b, budget = 4000, 50.0, 1e9
    noise = torch.randn(n_outer, 1, dtype=torch.float64)  # shared by every inner size
    by_size = {m: 3.0 + b / m + noise.expand(n_outer, 2) for m in sizes}
    inner = {"upper_by_n_inner": by_size, "cv2": torch.full((n_outer, 2), 2 * b)}
    a = nmc_allocation(by_size[sizes[-1]], by_size[sizes[-1]], inner, budget)
    assert a["status"] == "resolved"
    assert a["alpha_fit"] == pytest.approx(1.0, abs=1e-6) and a["b"] == pytest.approx(b, rel=1e-9)
    assert a["b_ess"] == pytest.approx(b)  # 1/2 the mean squared coefficient of variation
    expected = [b * (1 / m - 1 / sizes[-1]) for m in sizes[:-1]]
    assert a["drop_to_full"] == pytest.approx(expected, rel=1e-9)
    bias_opt = b / a["n_inner_opt"]
    assert a["sigma"] / math.sqrt(a["n_outer_opt"]) == pytest.approx(math.sqrt(2) * bias_opt)
    assert a["n_outer_opt"] * a["n_inner_opt"] == pytest.approx(budget)
    assert a["rmse_opt"] == pytest.approx(math.sqrt(3) * bias_opt)


def test_allocation_bias_matches_a_paired_large_n_inner_run():
    """The halving estimate of the NMC bias agrees with the drop to a 32x larger inner sample on
    the same outer draws (whose own bias is ~3% of it)."""
    runs = {}
    for n_inner, chunk_size in ((256, 32), (8192, 1024)):
        torch.manual_seed(0)
        runs[n_inner] = nmc_eig(
            _fixed_cov_likelihood, _sample_prior, DESIGNS, 5000, n_inner, chunk_size
        )
    a = nmc_allocation(*runs[256], 5000 * 256)
    assert a["status"] == "resolved"
    # The lower bound is too low by as much as the upper one is too high.
    for change in (runs[256][1] - runs[8192][1], runs[8192][0] - runs[256][0]):
        drop = change.mean(1)
        se = float(drop.std() / math.sqrt(5000))
        assert abs(a["bias"] - float(drop.mean())) < 3 * se + 0.2 * float(drop.mean())


def test_allocation_bounds_an_unresolved_bias_and_needs_two_chunks():
    """With too few outer draws to resolve the last drop, the bias is reported as an upper bound
    (drop + 2 se, scaled to the bias at n_inner), which pushes n_inner up rather than down."""
    torch.manual_seed(0)
    few_outer = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 200, 4000, 512)
    a = nmc_allocation(*few_outer, 200 * 4000)
    assert a["status"] == "bound"
    m, n_inner = a["n_inner_sizes"][-2:]
    assert (m, n_inner) == (2048, 4000)
    assert a["bias"] == pytest.approx((max(a["step"], 0.0) + 2 * a["step_se"]) / (n_inner / m - 1))
    torch.manual_seed(0)
    one_chunk = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 100, 1000, 1000)
    with pytest.raises(ValueError, match="nested inner sample sizes"):
        nmc_allocation(*one_chunk, 100 * 1000)


def test_budget_split_lands_near_the_optimum():
    """The pilot's split of 2e7 draws is near the MSE optimum (b ~ 28 nats x draws from paired
    large-n_inner runs, sigma ~ 1.1 nats: n_inner* ~ 3000), and stays within the budget."""
    torch.manual_seed(0)
    split = choose_n_outer_n_inner(_fixed_cov_likelihood, _sample_prior, DESIGNS, 2e7, 10_000)
    pilot_cost = split["pilot_n_outer"] * split["pilot_n_inner"]
    assert pilot_cost <= 0.1 * 2e7
    assert split["chunk_size"] == math.ceil(split["n_inner"] / 8)  # the main run checks itself
    assert split["n_outer"] * split["n_inner"] + pilot_cost <= 2e7
    assert 1000 < split["n_inner"] < 9000


def test_outer_draws_are_batched_without_changing_the_bounds():
    """The outer draws go through the likelihood in inner-chunk batches; the result does not
    depend on how many batches there are."""
    torch.manual_seed(0)
    outer = _sample_prior(1000)
    inner = [_sample_prior(300) for _ in range(4)]  # 1000 outer draws: batches of 300 + a 100
    one = _nmc_bounds(_theta_cov_likelihood, outer, [_join(inner)], 3, DESIGNS)
    batched = _nmc_bounds(_theta_cov_likelihood, outer, inner, 3, DESIGNS)
    for a, b in zip(one[:2], batched[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "likelihood", [_fixed_cov_likelihood, _theta_cov_likelihood, _theta_cov_mixture_likelihood]
)
def test_outer_blocks_do_not_change_the_bounds(monkeypatch, likelihood):
    """Blocks of outer draws bound the memory when every draw has its own covariance; every
    output, including the nested-subset terms, matches the one-block run."""
    torch.manual_seed(0)
    outer = _sample_prior(1000)
    inner = [_sample_prior(300) for _ in range(5)]
    one = _nmc_bounds(likelihood, outer, inner, 3, DESIGNS)
    # 3 designs x 3 data x (1 + 3) = 36 elements per draw with a theta-dependent covariance, 9
    # without: blocks of 6 or 27 outer draws, the last one short.
    monkeypatch.setattr("bedcosmo.nmc._OUTER_BLOCK_ELEMENTS", 250)
    blocked = _nmc_bounds(likelihood, outer, inner, 3, DESIGNS)
    for a, b in zip(one[:2], blocked[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    torch.testing.assert_close(one[2]["cv2"], blocked[2]["cv2"], rtol=1e-10, atol=1e-10)
    assert one[2]["upper_by_n_inner"].keys() == blocked[2]["upper_by_n_inner"].keys()
    for m, u in one[2]["upper_by_n_inner"].items():
        torch.testing.assert_close(u, blocked[2]["upper_by_n_inner"][m], rtol=0, atol=1e-10)


def _join(chunks):
    return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


def test_a_short_last_chunk_takes_any_n_inner():
    """chunk_size need not divide n_inner: the last chunk holds the remainder."""
    torch.manual_seed(0)
    lower, upper, inner = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 10, 100, 30)
    assert sorted(inner["upper_by_n_inner"]) == [30, 60, 100]
    assert lower.shape == upper.shape == (10, 3)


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


PRIOR_VAR = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
LOWER = torch.full((3,), 0.05, dtype=torch.float64)
UPPER = torch.ones(3, dtype=torch.float64)


def _allocation_prior(n):
    theta = torch.randn(n, 3, dtype=torch.float64) * PRIOR_VAR.sqrt()
    return {f"t{i}": theta[:, i : i + 1] for i in range(3)}


def _allocation_likelihood(parameters, allocation):
    mean = torch.cat([parameters[f"t{i}"] for i in range(3)], dim=-1)  # (n, 1, 3)
    return mean, torch.diag_embed(1.0 / allocation)  # (1, D, 3, 3)


@pytest.mark.parametrize("sum_lower, sum_upper", [(1.0, 1.0), (0.8, 1.2), (0.0, 0.5)])
def test_projection_is_the_nearest_feasible_design(sum_lower, sum_upper):
    rng = np.random.default_rng(0)
    points = torch.tensor(rng.uniform(-0.5, 1.5, (20, 3)))
    projected = project_designs(points, LOWER, UPPER, sum_lower, sum_upper)
    bounds = list(zip(LOWER.tolist(), UPPER.tolist()))
    sums = [
        {"type": "ineq", "fun": lambda x: x.sum() - sum_lower},
        {"type": "ineq", "fun": lambda x: sum_upper - x.sum()},
    ]
    for v, x in zip(points.numpy(), projected.numpy()):
        ref = minimize(
            lambda z, v=v: ((z - v) ** 2).sum(),
            np.clip(v, 0.05, 1.0),
            bounds=bounds,
            constraints=sums,
            method="SLSQP",
            options={"ftol": 1e-14},
        ).x
        np.testing.assert_allclose(x, ref, atol=1e-6)


def test_projection_leaves_feasible_designs_alone():
    feasible = torch.tensor([[0.2, 0.3, 0.5], [0.05, 0.05, 0.9]], dtype=torch.float64)
    torch.testing.assert_close(project_designs(feasible, LOWER, UPPER, 1.0, 1.0), feasible)


def test_projection_rejects_an_empty_region():
    with pytest.raises(ValueError, match="Empty design region"):
        project_designs(torch.zeros(1, 3, dtype=torch.float64), LOWER, UPPER, 3.5, 4.0)


def test_optimizer_finds_the_water_filling_allocation():
    # Water level 1/(2 nu) with x_i = nu - 1/v_i on the free coordinates: x_0 sits on its lower
    # bound, and x_1 + x_2 = 0.95 gives nu = 0.85.
    optimum = torch.tensor([0.05, 0.35, 0.60], dtype=torch.float64)
    starts = torch.tensor([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [1 / 3, 1 / 3, 1 / 3]])
    torch.manual_seed(0)
    designs, bound = optimize_designs(
        _allocation_likelihood,
        _allocation_prior,
        starts.double(),
        LOWER,
        UPPER,
        1.0,
        1.0,
        n_outer=4000,
        n_inner=5000,
        chunk_size=5000,
    )
    torch.testing.assert_close(designs, optimum.expand(3, 3), rtol=0, atol=0.03)
    exact = 0.5 * torch.log1p(PRIOR_VAR * optimum).sum()
    assert (bound - exact).abs().max() < 0.05


DESIGN_ARGS = {
    "labels": ["a", "b", "c"],
    "lower": [0.05, 0.05, 0.05],
    "upper": 1.0,
    "sum_lower": 1.0,
    "sum_upper": None,
}


def test_stochastic_optimizer_finds_the_water_filling_allocation():
    # As above, but with fresh, smaller draws every step: the averaged iterates still land on it.
    optimum = torch.tensor([0.05, 0.35, 0.60], dtype=torch.float64)
    starts = torch.tensor([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [1 / 3, 1 / 3, 1 / 3]])
    torch.manual_seed(0)
    designs, bound, converged_at = optimize_designs_stochastic(
        _allocation_likelihood,
        _allocation_prior,
        starts.double(),
        LOWER,
        UPPER,
        1.0,
        1.0,
        n_outer=500,
        n_inner=1000,
        chunk_size=1000,
        max_steps=200,
    )
    assert all(50 <= at < 200 for at in converged_at)
    torch.testing.assert_close(designs, optimum.expand(3, 3), rtol=0, atol=0.01)
    assert designs.sum(-1).sub(1).abs().max() < 1e-9
    exact = 0.5 * torch.log1p(PRIOR_VAR * optimum).sum()
    assert (bound - exact).abs().max() < 0.05


def _climb_from(starts, max_steps, capsys):
    torch.manual_seed(0)
    _, _, converged_at = optimize_designs_stochastic(
        _allocation_likelihood,
        _allocation_prior,
        torch.tensor(starts, dtype=torch.float64),
        LOWER,
        UPPER,
        1.0,
        1.0,
        n_outer=200,
        n_inner=200,
        chunk_size=200,
        max_steps=max_steps,
    )
    return converged_at, capsys.readouterr().out.count("mean PCE")


def test_stochastic_optimizer_stops_a_window_after_the_last_start_converges(capsys):
    converged_at, n_steps = _climb_from([[0.05, 0.35, 0.60], [0.6, 0.2, 0.2]], 200, capsys)
    assert n_steps == max(converged_at) + 25 < 200


def test_stochastic_optimizer_reports_starts_that_did_not_converge(capsys):
    converged_at, n_steps = _climb_from([[0.6, 0.2, 0.2]], 30, capsys)
    assert (converged_at, n_steps) == ([None], 30)


def test_stochastic_optimizer_is_not_slowed_by_a_steep_start():
    # EIG = 1/2 sum log(1 + v_i x_i) with v_0 = 1e4 starting at x_0 = 1e-4: the first gradient is
    # ~50 times the later ones, and must not shrink the steps that follow.
    scale = torch.tensor([100.0, 10.0, 10.0], dtype=torch.float64)

    def sample_prior(n):
        return {"theta": torch.randn(n, 3, dtype=torch.float64) * scale}

    def likelihood(parameters, designs):
        return parameters["theta"], torch.diag_embed(1.0 / designs)

    torch.manual_seed(0)
    designs, _, converged_at = optimize_designs_stochastic(
        likelihood,
        sample_prior,
        torch.tensor([[1e-4, 0.9, 0.0999]], dtype=torch.float64),
        torch.full((3,), 1e-4, dtype=torch.float64),
        UPPER,
        1.0,
        1.0,
        n_outer=200,
        n_inner=2000,
        chunk_size=2000,
    )
    nu = (1 + 1e-4 + 2e-2) / 3
    optimum = torch.tensor([[nu - 1e-4, nu - 1e-2, nu - 1e-2]], dtype=torch.float64)
    torch.testing.assert_close(designs, optimum, rtol=0, atol=0.02)


def test_spread_starts_takes_the_best_then_the_farthest_of_the_better_half():
    designs = np.array([[0.0], [0.1], [0.5], [1.0], [5.0], [-5.0]])
    eigs = np.array([3.0, 2.9, 2.5, 2.0, 1.0, 0.5])
    lower = np.array([-10.0])
    # The better half is the first three designs; the far ones score too low to be considered.
    assert spread_starts(designs, eigs, lower, 2).tolist() == [0, 2]
    assert spread_starts(designs, eigs, lower, 3).tolist() == [0, 2, 1]
    # Asking for more than half reaches into the rest by score.
    assert sorted(spread_starts(designs, eigs, lower, 5).tolist()) == [0, 1, 2, 3, 4]


def test_spread_starts_picks_interior_designs_after_the_best():
    lower = np.array([0.01, 0.02, 0.03])
    steps = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)])
    designs = lower + steps / 6 * (1 - lower.sum())
    interior = (steps > 0).all(1)
    eigs = -np.linalg.norm(steps - [0, 2, 4], axis=1)  # the best design is on a bound
    best = int(np.argmax(eigs))
    picks = spread_starts(designs, eigs, lower, 5)
    assert picks[0] == best and not interior[best]
    assert interior[picks[1:]].all() and len(set(picks.tolist())) == 5
    # A coordinate fixed over the pool sits at its bound in every design; it does not count.
    fixed = np.column_stack([designs, np.full(len(designs), 0.1)])
    assert spread_starts(fixed, eigs, np.append(lower, 0.1), 5).tolist() == picks.tolist()


def test_spread_starts_fills_up_with_designs_on_a_bound():
    designs = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.0, 0.9]])
    eigs = np.array([1.0, 2.0, 0.5, 3.0])
    # One interior design (2); the best (3) and next best (1) on a bound complete the starts.
    assert sorted(spread_starts(designs, eigs, np.zeros(2), 3).tolist()) == [1, 2, 3]
    assert sorted(spread_starts(designs, eigs, np.zeros(2), 4).tolist()) == [0, 1, 2, 3]


class _TrapExperiment:
    """Two classes whose signal grows as the square of their share, each at high signal to noise.
    EIG = sum_i log2(1 + d_i^4 / s^2) / 2 peaks at an even split, and again with either class empty.
    """

    s = 0.05

    def __init__(self):
        self.designs = torch.tensor([[0.99, 0.01], [0.85, 0.15]], dtype=torch.float64)
        self.prior_flow_use_cache = True

    def prediction_stats(self):
        return {}

    def add_nominal_to_designs(self):
        self.designs = torch.cat([self.designs, self.designs[1:].flip(-1)])
        return len(self.designs) - 1

    def sample_parameters(self, shape):
        return {k: torch.randn(*shape, 1, dtype=torch.float64) for k in ("a", "b")}

    def likelihood(self, parameters, designs):
        mean = torch.cat([parameters["a"], parameters["b"]], dim=-1) * designs**2
        return mean, self.s**2 * torch.eye(2, dtype=torch.float64).expand(designs.shape + (2,))


def test_swap_designs_transfer_within_the_bounds():
    design = torch.tensor([0.5, 0.1, 0.4], dtype=torch.float64)
    lower = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float64)
    upper = torch.tensor([1.0, 0.3, 1.0], dtype=torch.float64)
    swaps = swap_designs(design, lower, upper)
    torch.testing.assert_close(swaps.sum(-1), torch.ones(len(swaps), dtype=torch.float64))
    assert (swaps >= lower - 1e-12).all() and (swaps <= upper + 1e-12).all()
    # Every swap moves two coordinates by opposite amounts.
    assert ((swaps - design).abs() > 1e-9).sum(-1).tolist() == [2] * len(swaps)
    # Coordinate 1 is at its lower bound, so it only receives, up to its upper bound.
    assert swaps[:, 1].min() == design[1]
    received = swaps[(swaps[:, 1] > design[1]) & (swaps[:, 2] == design[2]), 1] - design[1]
    torch.testing.assert_close(received, torch.tensor([0.02, 0.05, 0.1, 0.2], dtype=torch.float64))
    # A pair with less room than the smallest transfer is skipped.
    near = torch.tensor([0.5, 0.101, 0.399], dtype=torch.float64)
    assert swap_designs(near, lower, upper)[:, 1].min() == near[1]
    # One coordinate has nothing to trade with.
    assert swap_designs(design[:1], lower[:1], upper[:1]).shape == (0, 1)


def test_swap_check_sees_the_gain_beyond_a_local_optimum():
    exp = _TrapExperiment()
    lower, upper = (torch.full((2,), v, dtype=torch.float64) for v in (0.01, 1.0))

    def check(design):
        torch.manual_seed(0)
        design = torch.tensor(design, dtype=torch.float64)
        sample = lambda n: exp.sample_parameters((n,))  # noqa: E731
        return swap_check(exp.likelihood, sample, design, lower, upper, 2000, 4000, 1000)

    trapped, even = check([0.99, 0.01]), check([0.5, 0.5])
    # Small transfers lose and only the largest wins.
    exact = [
        0.5 * sum(math.log2(1 + d**4 / exp.s**2) for d in x) for x in ([0.99, 0.01], [0.59, 0.41])
    ]
    assert not trapped["passed"]
    assert trapped["best_swap"] == pytest.approx([0.59, 0.41])
    assert trapped["gain"] == pytest.approx(exact[1] - exact[0], abs=4 * trapped["gain_std"])
    assert even["passed"] and even["gain"] < 0
    assert not trapped["inconclusive"] and not even["inconclusive"]


@pytest.mark.parametrize("outlier", [1e4, -1e4, math.nan])
def test_swap_check_is_inconclusive_when_one_draw_swamps_a_swap(monkeypatch, outlier):
    from bedcosmo import nmc

    def spiked(*args):
        lower, upper, inner = nmc_eig(*args)
        lower[0, 1] += outlier  # one outer draw of the first swap
        return lower, upper, inner

    monkeypatch.setattr(nmc, "nmc_eig", spiked)
    exp = _TrapExperiment()
    design, lower, upper = (
        torch.tensor(v, dtype=torch.float64) for v in ([0.5, 0.5], [0.01, 0.01], [1.0, 1.0])
    )
    torch.manual_seed(0)
    check = swap_check(
        exp.likelihood,
        lambda n: exp.sample_parameters((n,)),
        design,
        lower,
        upper,
        2000,
        4000,
        1000,
    )
    assert check["inconclusive"] and not check["passed"]
    # It names the swap the noise hides.
    assert check["best_swap"] == swap_designs(design, lower, upper)[0].tolist()


def _provenance(tmp_path, **args):
    path = tmp_path / "design_provenance.json"
    path.write_text(json.dumps({"args": {**DESIGN_ARGS, **args}}))
    return str(path)


def test_design_region_broadcasts_scalar_bounds_and_opens_null_sums(tmp_path):
    lower, upper, sum_lower, sum_upper = design_region(DESIGN_ARGS, "cpu", str(tmp_path / "none"))
    torch.testing.assert_close(lower, LOWER)
    torch.testing.assert_close(upper, UPPER)
    assert (sum_lower, sum_upper) == (1.0, math.inf)


def test_design_region_accepts_the_pool_it_was_drawn_from(tmp_path):
    design_region(DESIGN_ARGS, "cpu", _provenance(tmp_path, upper=[1.0, 1.0, 1.0]))


@pytest.mark.parametrize(
    "field, value", [("lower", [0.05, 0.1, 0.05]), ("upper", 0.5), ("sum_lower", 0.9)]
)
def test_design_region_rejects_bounds_the_pool_was_not_drawn_from(tmp_path, field, value):
    with pytest.raises(ValueError, match="differs from the pool"):
        design_region(DESIGN_ARGS, "cpu", _provenance(tmp_path, **{field: value}))


def test_design_region_needs_an_upper_bound(tmp_path):
    with pytest.raises(ValueError, match="Optimizing the design needs"):
        design_region({**DESIGN_ARGS, "upper": None}, "cpu", str(tmp_path / "none"))


class _AllocationExperiment:
    """The allocation model over a 4-design pool, standing in for init_experiment's experiment."""

    def __init__(self):
        self.designs = torch.tensor(
            [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]],
            dtype=torch.float64,
        )
        self.prior_flow_use_cache = True

    def prediction_stats(self):
        return {"frac_bad": 0.25}

    def add_nominal_to_designs(self):
        nominal = torch.tensor([[0.1, 0.1, 0.1, 0.7]], dtype=torch.float64)
        self.designs = torch.cat([self.designs, nominal])
        return len(self.designs) - 1

    def sample_parameters(self, shape):
        theta = torch.randn(*shape, 4, dtype=torch.float64) * torch.tensor([1.0, 2.0, 4.0, 8.0])
        return {f"t{i}": theta[..., i : i + 1] for i in range(4)}

    def likelihood(self, parameters, allocation):
        mean = torch.cat([parameters[f"t{i}"] for i in range(4)], dim=-1)
        return mean, torch.diag_embed(1.0 / allocation)


def test_optimize_screens_the_pool_at_optimize_n_inner(tmp_path, monkeypatch):
    """--optimize-design ranks the pool at --optimize-n-inner and keeps --n-inner for the final scoring."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    def init_experiment(run, run_args, device):
        # The real one loads the run's design_args snapshot into run_args.
        run_args["design_args"] = {
            "labels": ["a", "b", "c", "d"],
            "lower": 0.05,
            "upper": 1.0,
            "sum_lower": 1.0,
            "sum_upper": 1.0,
        }
        return _AllocationExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    n_inner_calls = []

    def spy(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size):
        n_inner_calls.append(n_inner)
        return nmc_eig(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size)

    monkeypatch.setattr(nmc, "nmc_eig", spy)
    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", run_id]
    argv += ["--device", "cpu", "--n-outer", "50", "--n-inner", "400", "--chunk-size", "100"]
    argv += ["--optimize-design", "--optimize-starts", "2", "--optimize-n-inner", "200"]
    argv += ["--optimize-steps", "2"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(nmc, "SWAP_MAX_RESTARTS", 0)
    nmc.main()

    # The pool, the final scoring and the swap check.
    assert n_inner_calls == [200, 400, 200]
    artifacts = mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")
    [eig_path] = Path(artifacts).glob("eig_data_*.json")
    eig_data = json.loads(eig_path.read_text())
    assert eig_data["n_inner"] == 200
    assert eig_data["optimized"]["n_inner"] == 200
    assert eig_data["prediction_stats"] == {"frac_bad": 0.25}
    assert mlflow.get_run(run_id).data.metrics["frac_bad"] == 0.25
    assert eig_data["optimized"]["score_n_inner"] == 400


def _optimize_trap(tmp_path, monkeypatch):
    """``--optimize-design`` on _TrapExperiment from one start, in a local optimum: eig_data's block."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    def init_experiment(run, run_args, device):
        run_args["design_args"] = {
            "labels": ["a", "b"],
            "lower": 0.01,
            "upper": 1.0,
            "sum_lower": 1.0,
            "sum_upper": 1.0,
        }
        return _TrapExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    argv = ["nmc", "--cosmo-model", "base", "--attach-run-id", run_id, "--device", "cpu"]
    argv += ["--n-outer", "1000", "--n-inner", "2000", "--chunk-size", "1000", "--optimize-design"]
    argv += ["--optimize-starts", "1", "--optimize-n-outer", "500", "--optimize-n-inner", "2000"]
    monkeypatch.setattr("sys.argv", argv)
    nmc.main()

    artifacts = mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")
    [eig_path] = Path(artifacts).glob("eig_data_*.json")
    return json.loads(eig_path.read_text())["optimized"]


def test_optimize_restarts_from_a_better_swap(tmp_path, monkeypatch):
    """The only start sits in a local optimum; the swap check finds the way out."""
    optimized = _optimize_trap(tmp_path, monkeypatch)
    assert optimized["designs"][0] == pytest.approx([0.99, 0.01], abs=1e-3)  # trapped
    assert optimized["optimal_design"] == pytest.approx([0.5, 0.5], abs=0.03)
    checks = optimized["swap_checks"]
    assert not checks[0]["passed"] and checks[-1]["passed"]
    assert checks[-1]["design"] == optimized["optimal_design"]
    # Each restart adds a start (the swap), its endpoint and its convergence step.
    assert optimized["n_pool_starts"] == 1
    assert optimized["starts"][1] == checks[0]["best_swap"]
    assert len(optimized["designs"]) == len(optimized["converged_at"]) == len(checks)


def test_optimize_stops_at_an_inconclusive_swap_check(tmp_path, monkeypatch, capsys):
    """One bad draw in the swap check: no restart, no pass, and a warning."""
    from bedcosmo import nmc

    calls = []

    def spiked(*args):
        lower, upper, inner = nmc_eig(*args)
        calls.append(len(calls))
        if len(calls) == 3:  # after the pool and the final scoring
            lower[0, 1:] += 1e4
        return lower, upper, inner

    monkeypatch.setattr(nmc, "nmc_eig", spiked)
    optimized = _optimize_trap(tmp_path, monkeypatch)
    [check] = optimized["swap_checks"]
    assert check["inconclusive"] and not check["passed"]
    assert len(optimized["designs"]) == 1 and len(calls) == 3
    assert "swap check inconclusive" in capsys.readouterr().out


def test_nmc_builds_its_experiment_without_the_input_transform(tmp_path, monkeypatch):
    """train_args.yaml turns transform_input on, but NMC never uses the flow's input transform."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
    seen = {}

    def init_experiment(run, run_args, device):
        seen["transform_input"] = run_args["transform_input"]
        run_args["design_args"] = {"labels": ["a", "b", "c", "d"], "lower": 0.05}
        return _AllocationExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    argv = ["nmc", "--cosmo-model", "base", "--attach-run-id", run_id, "--transform-input"]
    argv += ["--device", "cpu", "--n-outer", "20", "--n-inner", "100", "--chunk-size", "100"]
    monkeypatch.setattr("sys.argv", argv)
    nmc.main()

    assert seen == {"transform_input": False}
    assert mlflow.get_run(run_id).data.params["transform_input"] == "False"


def test_budget_chooses_n_outer_and_n_inner(tmp_path, monkeypatch):
    """--budget runs a pilot, then the main pass at the chosen split, and records both."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    def init_experiment(run, run_args, device):
        run_args["design_args"] = {"labels": ["a", "b", "c", "d"]}
        return _AllocationExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    calls = []

    def spy(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size):
        calls.append((n_outer, n_inner))
        return nmc_eig(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size)

    monkeypatch.setattr(nmc, "nmc_eig", spy)
    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", run_id]
    monkeypatch.setattr("sys.argv", argv + ["--device", "cpu", "--budget", "2e6"])
    nmc.main()

    artifacts = mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")
    [eig_path] = Path(artifacts).glob("eig_data_*.json")
    eig_data = json.loads(eig_path.read_text())
    budget = eig_data["budget"]
    assert calls == [
        (budget["pilot_n_outer"], budget["pilot_n_inner"]),
        (budget["n_outer"], budget["n_inner"]),
    ]
    assert (eig_data["n_outer"], eig_data["n_inner"]) == (budget["n_outer"], budget["n_inner"])
    assert budget["pilot"]["status"] in ("resolved", "bound")
    # The run draws its own error budget beside eig_data.
    assert [p.stem for p in Path(artifacts).glob("nmc_allocation_*.png")] == [
        eig_path.stem.replace("eig_data", "nmc_allocation")
    ]


@pytest.mark.parametrize("method", ["stochastic", "fixed"])
def test_budget_sizes_every_optimize_stage(tmp_path, monkeypatch, method):
    """--budget with --optimize-design: the pool screen, final scoring and swap check use the pilot's chosen
    n_outer and n_inner. So does a fixed climb; a stochastic one takes 2000 x 25000 fresh draws per
    step."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    def init_experiment(run, run_args, device):
        run_args["design_args"] = {
            "labels": ["a", "b", "c", "d"],
            "lower": 0.05,
            "upper": 1.0,
            "sum_lower": 1.0,
            "sum_upper": 1.0,
        }
        return _AllocationExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    calls, climbs = [], []

    def spy(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size):
        calls.append((n_outer, n_inner))
        return nmc_eig(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size)

    name = "optimize_designs" if method == "fixed" else "optimize_designs_stochastic"
    climb = getattr(nmc, name)

    def climb_spy(likelihood, sample_prior, starts, *region_and_sizes, **kwargs):
        climbs.append(tuple(region_and_sizes[4:6]))
        return climb(likelihood, sample_prior, starts, *region_and_sizes, **kwargs)

    monkeypatch.setattr(nmc, "nmc_eig", spy)
    monkeypatch.setattr(nmc, name, climb_spy)
    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", run_id, "--device"]
    argv += ["cpu", "--budget", "2e6", "--optimize-design", "--optimize-starts", "2"]
    argv += ["--optimize-steps", "2"]
    if method == "fixed":  # stochastic is the default
        argv += ["--optimize-method", "fixed"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(nmc, "SWAP_MAX_RESTARTS", 0)
    nmc.main()

    artifacts = mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")
    [eig_path] = Path(artifacts).glob("eig_data_*.json")
    eig_data = json.loads(eig_path.read_text())
    budget = eig_data["budget"]
    chosen = (budget["n_outer"], budget["n_inner"])
    assert calls == [(budget["pilot_n_outer"], budget["pilot_n_inner"]), chosen, chosen, chosen]
    n_climb = chosen if method == "fixed" else (2000, 25_000)
    assert climbs == [n_climb]
    assert eig_data["optimized"]["method"] == method
    assert (eig_data["optimized"]["n_outer"], eig_data["optimized"]["n_inner"]) == n_climb
    # Two steps are too few to converge.
    assert eig_data["optimized"]["converged_at"] == (None if method == "fixed" else [None, None])
    assert eig_data["optimized"]["score_n_inner"] == budget["n_inner"]


def _toy_run(tmp_path, monkeypatch, n_outer, n_inner):
    """One nmc job on the allocation model; returns its artifacts directory."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    def init_experiment(run, run_args, device):
        run_args["design_args"] = {"labels": ["a", "b", "c", "d"]}
        return _AllocationExperiment()

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", run_id, "--device"]
    argv += ["cpu", "--n-outer", str(n_outer), "--n-inner", str(n_inner), "--chunk-size", "50"]
    monkeypatch.setattr("sys.argv", argv)
    nmc.main()
    return mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")


def test_sweep_plot_builds_the_curve_from_runs_at_several_n_inner(tmp_path, monkeypatch):
    """The sweep plot reads each run's eig_data and samples; the bias curve needs two n_inner."""
    from bedcosmo.plotting import plot_nmc_sweep

    small = _toy_run(tmp_path, monkeypatch, 200, 100)
    large = _toy_run(tmp_path, monkeypatch, 200, 800)
    fig = plot_nmc_sweep({"toy": [small, Path(large).parent]}, budget=200 * 800)
    [ax] = fig.axes
    # Dashed, dotted and solid curves, plus the minimum and the measured gaps.
    assert len(ax.lines) >= 5
    with pytest.raises(ValueError, match="two or more n_inner"):
        plot_nmc_sweep({"toy": [small]}, budget=200 * 100)


def test_budget_excludes_explicit_sample_sizes(monkeypatch):
    from bedcosmo import nmc

    argv = ["nmc", "--cosmo-model", "base_omegak_w_wa", "--attach-run-id", "unused"]
    monkeypatch.setattr("sys.argv", argv + ["--budget", "1e9", "--n-inner", "1000"])
    with pytest.raises(ValueError, match="drop --n-outer/--n-inner"):
        nmc.main()


class _GaussianProposal:
    """The exact posterior of the linear-Gaussian model, with its mean moved by ``shift`` posterior
    standard deviations and its width scaled by ``scale``."""

    names = ["a", "b"]

    def __init__(self, shift=0.0, scale=1.0):
        self.shift, self.scale = shift, scale

    def _posterior(self, y, design):
        A = design[0] * BASE
        cov = torch.linalg.inv(torch.eye(2, dtype=torch.float64) + A.T @ A / S**2)
        L = torch.linalg.cholesky(cov)
        mean = y @ A @ cov / S**2 + self.shift * L.sum(-1)
        return torch.distributions.MultivariateNormal(mean, scale_tril=self.scale * L)

    def sample(self, y, design, n):
        theta = self._posterior(y, design).sample((n,))
        return theta, self.log_prob(theta, y, design)

    def log_prob(self, theta, y, design):
        return self._posterior(y, design).log_prob(theta)


def _log_standard_normal(theta):
    return -0.5 * theta.pow(2).sum(-1) - 0.5 * theta.shape[-1] * math.log(2 * math.pi)


def _run_vnmc(proposal, n_inner, likelihood=_fixed_cov_likelihood, n_outer=4000, chunk_size=1000):
    torch.manual_seed(0)
    return vnmc_eig(
        likelihood,
        _sample_prior,
        _log_standard_normal,
        proposal,
        DESIGNS,
        n_outer,
        n_inner,
        chunk_size,
    )


@pytest.mark.parametrize("likelihood", [_fixed_cov_likelihood, _theta_cov_likelihood])
def test_vnmc_with_the_exact_posterior_needs_one_draw(likelihood):
    """Every posterior draw has the same weight, p(y | d), so both bounds are the exact term for
    each observation however few the draws."""
    lower, upper, inner = _run_vnmc(_GaussianProposal(), 1, likelihood)
    assert torch.allclose(lower, upper, atol=1e-9)
    lower_16, _, inner_16 = _run_vnmc(_GaussianProposal(), 16, likelihood)
    assert torch.allclose(lower, lower_16, atol=1e-9)
    assert float(inner_16["cv2"].abs().max()) < 1e-9
    se = lower.std(0) / math.sqrt(len(lower))
    assert ((lower.mean(0) - _exact_eig()).abs() < 4 * se).all()


def test_vnmc_bounds_hold_and_close_for_an_imperfect_proposal():
    """A proposal off by half a posterior width: the bounds bracket the exact terms, computed on the
    same draws, and close as n_inner grows."""
    exact = _run_vnmc(_GaussianProposal(), 1)[0]
    gaps = []
    for n_inner in (4, 64):
        lower, upper, _ = _run_vnmc(_GaussianProposal(shift=0.5, scale=1.3), n_inner)
        for bound, sign in ((lower, -1), (upper, 1)):
            error = sign * (bound - exact)
            assert (error.mean(0) > 0).all()
        gaps.append((upper - lower).mean(0))
    assert (gaps[1] < 0.1 * gaps[0]).all()
    assert (gaps[1] < 0.01).all()


class _WideProposal:
    """N(0, 1.5^2) draws for the mixture model, wider than its prior."""

    names = ["a"]
    normal = torch.distributions.Normal(0.0, 1.5)

    def sample(self, y, design, n):
        theta = self.normal.sample((n, len(y), 1)).to(torch.float64)
        return theta, self.log_prob(theta, y, design)

    def log_prob(self, theta, y, design):
        return self.normal.log_prob(theta).sum(-1)


def test_vnmc_averages_out_an_unknown_noise_level():
    lower, upper, _ = _run_vnmc(
        _WideProposal(), 4000, _theta_cov_mixture_likelihood, n_outer=1000, chunk_size=400_000
    )
    se = lower.std(0) / math.sqrt(len(lower))
    assert ((upper - lower).mean(0) < 0.03).all()
    for bound in (lower, upper):
        assert ((bound.mean(0) - _exact_mixture_eig()).abs() < 4 * se + 0.03).all()


def test_vnmc_lower_bound_survives_a_proposal_that_misses_the_posterior():
    """theta_0 is in the lower bound's inner average, so it stays below the EIG even for a proposal
    that puts almost nothing where the posterior is, and the open bracket shows the miss."""
    lower, upper, _ = _run_vnmc(_GaussianProposal(shift=6.0), 64)
    assert (lower.mean(0) < _exact_eig()).all()
    assert (upper.mean(0) > _exact_eig() + 1.0).all()


def test_vnmc_blocks_and_chunks_do_not_change_what_is_estimated():
    """n_inner above chunk_size is drawn in chunks for one observation at a time; n_inner below it
    shares a chunk between observations. The nested subsets are the first draws of each."""
    proposal = _GaussianProposal(shift=0.5, scale=1.3)
    exact = _run_vnmc(_GaussianProposal(), 1, n_outer=50)[0]
    for chunk_size in (100, 256, 5000):
        lower, upper, inner = _run_vnmc(proposal, 256, n_outer=50, chunk_size=chunk_size)
        assert list(inner["upper_by_n_inner"]) == [32, 64, 128, 256]
        assert torch.equal(inner["upper_by_n_inner"][256], upper)
        # Per observation, 256 draws of this proposal are within a few percent of the evidence.
        assert ((upper - exact).abs() < 0.5).all() and ((lower - exact).abs() < 0.5).all()


def _uniform_box_model(inside_seen):
    """theta ~ U(0, 1)^2, whose bounds the posterior of a weak measurement runs into."""

    def sample_prior(n):
        return {
            "a": torch.rand(n, 1, dtype=torch.float64),
            "b": torch.rand(n, 1, dtype=torch.float64),
        }

    def prior_log_prob(theta):
        inside = ((theta > 0) & (theta < 1)).all(-1)
        return torch.where(inside, 0.0, -math.inf)

    def likelihood(parameters, designs):
        for value in parameters.values():
            inside_seen.append(bool(((value > 0) & (value < 1)).all()))
        return _fixed_cov_likelihood(parameters, designs)

    return likelihood, sample_prior, prior_log_prob


def test_vnmc_gives_draws_outside_the_prior_no_weight():
    """A proposal that spills past a bounded prior still finds the EIG, and the likelihood is never
    called outside the prior, where an experiment may not define it."""
    inside_seen = []
    likelihood, sample_prior, prior_log_prob = _uniform_box_model(inside_seen)
    designs, eigs = DESIGNS[2:], []
    torch.manual_seed(1)
    lower, upper, _ = vnmc_eig(
        likelihood,
        sample_prior,
        prior_log_prob,
        _GaussianProposal(scale=1.5),
        designs,
        4000,
        400,
        40_000,
    )
    lower_nmc, upper_nmc, _ = nmc_eig(likelihood, sample_prior, designs, 4000, 100_000, 10_000)
    assert all(inside_seen)
    for lo, up in ((lower, upper), (lower_nmc, upper_nmc)):
        mid = 0.5 * (lo + up)
        assert float((up - lo).mean()) < 0.02
        eigs.append((float(mid.mean()), float(mid.std()) / math.sqrt(len(mid))))
    (vnmc, vnmc_se), (nmc, nmc_se) = eigs
    assert abs(vnmc - nmc) < 4 * math.hypot(vnmc_se, nmc_se)


def test_vnmc_stops_when_no_draw_has_weight():
    likelihood, sample_prior, prior_log_prob = _uniform_box_model([])
    with pytest.raises(ValueError, match="misses the posterior"):
        vnmc_eig(
            likelihood,
            sample_prior,
            prior_log_prob,
            _GaussianProposal(shift=500.0),
            DESIGNS,
            10,
            8,
            100,
        )


class _AllocationFlow:
    """The allocation model's exact posterior, called on contexts [design, y] like a trained flow."""

    def __call__(self, context):
        allocation, y = context[..., :4], context[..., 4:]
        prior_var = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64) ** 2
        var = 1.0 / (1.0 / prior_var + allocation)
        normal = torch.distributions.Normal(y * allocation * var, var.sqrt())
        return torch.distributions.Independent(normal, 1)


class _ProposalExperiment(_AllocationExperiment):
    """_AllocationExperiment with what a flow's experiment and prior_log_prob need."""

    name = "num_tracers"
    device = "cpu"
    transform_input = False
    context_dim = 8

    def __init__(self, params):
        super().__init__()
        self.cosmo_params = self.target_params = params

    def prior_log_prob(self, samples):
        scale = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
        return torch.distributions.Normal(0.0, scale).log_prob(samples).sum(-1)


def _run_nmc_with_proposal(tmp_path, monkeypatch, flow_params, extra=()):
    """``main()`` with ``--proposal-run`` on the allocation model: its eig_data and MLflow run."""
    import mlflow

    from bedcosmo import nmc

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    mlflow.set_tracking_uri(f"{tmp_path}/bedcosmo/num_tracers/mlruns")
    mlflow.set_experiment("base")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
    params = [f"t{i}" for i in range(4)]
    flow_run = mlflow.get_run(run_id)

    def init_experiment(run, run_args, device, checkpoint=None):
        run_args["design_args"] = {"labels": ["a", "b", "c", "d"]}
        return _ProposalExperiment(params if checkpoint is None else flow_params)

    monkeypatch.setattr(nmc, "init_experiment", init_experiment)
    monkeypatch.setattr(nmc, "get_run", lambda rid, exp: (flow_run, {"total_steps": 900}, None))
    monkeypatch.setattr(nmc, "get_checkpoint", lambda *args: ({"bijector_state": None}, 900))
    monkeypatch.setattr(nmc, "load_model", lambda exp, step, *args: (_AllocationFlow(), step))
    argv = ["nmc", "--cosmo-model", "base", "--attach-run-id", run_id, "--device", "cpu"]
    argv += ["--n-outer", "500", "--proposal-run", "flowrun", "--proposal-step", "700", *extra]
    monkeypatch.setattr("sys.argv", argv)
    nmc.main()
    run = mlflow.get_run(run_id)
    [eig_path] = Path(run.info.artifact_uri.removeprefix("file://")).glob("eig_data_*.json")
    return json.loads(eig_path.read_text()), run


def test_proposal_run_scores_the_pool_with_the_flow(tmp_path, monkeypatch):
    eig_data, run = _run_nmc_with_proposal(tmp_path, monkeypatch, [f"t{i}" for i in range(4)])
    assert eig_data["eig_method"] == run.data.tags["eig_method"] == "vnmc"
    assert eig_data["n_inner"] == 256
    # The flow is the exact posterior, so every draw is an effective one and the bracket is shut.
    proposal = eig_data["proposal"]
    assert (proposal["run_id"], proposal["step"]) == ("flowrun", 700)
    assert proposal["ess_median"] == pytest.approx(256)
    assert proposal["frac_unresolved"] == 0.0
    pool = eig_data["step_0"]["variable"]
    designs = torch.tensor(eig_data["input_designs"], dtype=torch.float64)
    exact = 0.5 * torch.log2(1.0 + designs * torch.tensor([1.0, 4.0, 16.0, 64.0])).sum(-1)
    assert np.allclose(pool["eigs_lower"], pool["eigs_upper"])
    error = np.abs(np.array(pool["eigs_avg"]) - exact.numpy())
    assert (error < 4 * np.array(pool["eigs_std"])).all()


def test_reports_both_bounds_and_ranks_by_the_lower(tmp_path, monkeypatch, capsys):
    """One observation that blows up a poor design's upper bound does not make it the best."""
    from bedcosmo import nmc

    def spiked(*args):
        lower, upper, inner = vnmc_eig(*args)
        upper[0, int(lower.mean(0).argmin())] += 1e5
        return lower, upper, inner

    monkeypatch.setattr(nmc, "vnmc_eig", spiked)
    eig_data, run = _run_nmc_with_proposal(tmp_path, monkeypatch, [f"t{i}" for i in range(4)])
    pool = eig_data["step_0"]["variable"]
    best, nominal = int(np.argmax(pool["eigs_lower"])), eig_data["nominal_index"]
    assert int(np.argmax(pool["eigs_upper"])) != best
    assert eig_data["optimal_design"] == eig_data["input_designs"][best]
    assert pool["eigs_avg"] == pool["eigs_lower"]
    metrics, log = run.data.metrics, capsys.readouterr().out
    for name, i in (("optimal", best), ("nominal", nominal)):
        assert eig_data[f"{name}_eig"] == metrics[f"{name}_eig"] == pool["eigs_lower"][i]
        assert eig_data[f"{name}_eig_upper"] == metrics[f"{name}_eig_upper"]
        assert eig_data[f"{name}_eig_upper"] == pool["eigs_upper"][i]
        assert f"upper bound {pool['eigs_upper'][i]:.4f}" in log


def test_proposal_run_does_not_repeat_the_training_draws(tmp_path, monkeypatch):
    """Training and the vnmc job get the same pyro_seed, and training seeds with pyro_seed + rank."""
    seeds = []
    manual_seed = torch.manual_seed
    monkeypatch.setattr(torch, "manual_seed", lambda s: seeds.append(s) or manual_seed(s))
    eig_data, run = _run_nmc_with_proposal(tmp_path, monkeypatch, [f"t{i}" for i in range(4)])
    assert eig_data["seed"] in seeds
    assert min(seeds) > int(run.data.params["pyro_seed"]) + 1000


def test_proposal_run_must_match_the_experiment(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="this job needs"):
        _run_nmc_with_proposal(tmp_path, monkeypatch, ["t1", "t0", "t2", "t3"])
    with pytest.raises(ValueError, match="--proposal-run"):
        _run_nmc_with_proposal(tmp_path, monkeypatch, ["t0"], extra=["--optimize-design"])
