"""Nested Monte Carlo EIG (bedcosmo.nmc) against linear-Gaussian models with a closed-form EIG.

theta ~ N(0, I_2), y | theta, d ~ N(A(d) theta, s^2 I_3), so EIG(d) = 1/2 log det(I + A^T A / s^2).

Design optimization uses an allocation model: theta_i ~ N(0, v_i) independently and
y_i ~ N(theta_i, 1 / x_i), so EIG(x) = 1/2 sum log(1 + v_i x_i), maximized over a box with a fixed
sum by water-filling.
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
    drop = (runs[256][1] - runs[8192][1]).mean(1)
    se = float(drop.std() / math.sqrt(5000))
    assert a["status"] == "resolved"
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


@pytest.mark.parametrize("likelihood", [_fixed_cov_likelihood, _theta_cov_likelihood])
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
        upper[0, 1] += outlier  # one outer draw of the first swap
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
            upper[0, 1:] += 1e4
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
