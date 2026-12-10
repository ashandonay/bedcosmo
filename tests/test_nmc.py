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
    design_region,
    nmc_allocation,
    nmc_eig,
    optimize_designs,
    project_designs,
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


def test_nested_halves_reproduce_smaller_runs():
    """upper_by_n_inner[m] is the NMC estimate from the first m inner draws, on the same outer
    draws and noise."""
    torch.manual_seed(0)
    outer = _sample_prior(4000)
    inner = [_sample_prior(1000) for _ in range(8)]
    _, _, diag = _nmc_bounds(_fixed_cov_likelihood, outer, inner, 7, DESIGNS)
    assert sorted(diag["upper_by_n_inner"]) == [1000, 2000, 4000, 8000]
    _, upper_half, _ = _nmc_bounds(_fixed_cov_likelihood, outer, inner[:4], 7, DESIGNS)
    torch.testing.assert_close(diag["upper_by_n_inner"][4000], upper_half, rtol=0, atol=1e-10)


def test_allocation_balances_outer_noise_and_inner_bias():
    """Synthetic terms with U(M) = EIG + b / M exactly: the fit recovers b and alpha = 1, and at the
    optimum the outer standard error is sqrt(2 alpha) times the bias."""
    torch.manual_seed(0)
    n_outer, b, budget = 4000, 50.0, 1e9
    noise = torch.randn(n_outer, 1, dtype=torch.float64)  # shared by every inner size
    by_size = {m: 3.0 + b / m + noise.expand(n_outer, 2) for m in (250, 500, 1000, 2000)}
    inner = {"upper_by_n_inner": by_size, "cv2": torch.full((n_outer, 2), 2 * b)}
    a = nmc_allocation(by_size[2000], by_size[2000], inner, budget)
    assert a["status"] == "resolved"
    assert a["alpha"] == pytest.approx(1.0, abs=1e-9) and a["b"] == pytest.approx(b, rel=1e-9)
    assert a["b_ess"] == pytest.approx(b)  # 1/2 the mean squared coefficient of variation
    bias_opt = b / a["n_inner_opt"]
    assert a["sigma"] / math.sqrt(a["n_outer_opt"]) == pytest.approx(math.sqrt(2) * bias_opt)
    assert a["n_outer_opt"] * a["n_inner_opt"] == pytest.approx(budget)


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


def test_allocation_flags_too_few_inner_draws_and_noise():
    torch.manual_seed(0)
    small = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 20000, 64, 8)
    assert nmc_allocation(*small, 20000 * 64)["status"] == "pre_asymptotic"
    torch.manual_seed(0)
    few_outer = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 200, 4096, 512)
    assert nmc_allocation(*few_outer, 200 * 4096)["status"] == "unresolved"
    torch.manual_seed(0)
    one_chunk = nmc_eig(_fixed_cov_likelihood, _sample_prior, DESIGNS, 100, 1000, 1000)
    with pytest.raises(ValueError, match="nested inner sample sizes"):
        nmc_allocation(*one_chunk, 100 * 1000)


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


def _provenance(tmp_path, **args):
    path = tmp_path / "design_provenance.json"
    path.write_text(json.dumps({"args": {**DESIGN_ARGS, **args}}))
    return str(path)


def test_design_region_broadcasts_scalar_bounds_and_opens_null_sums(tmp_path):
    lower, upper, sum_lower, sum_upper = design_region(DESIGN_ARGS, str(tmp_path / "none"), "cpu")
    torch.testing.assert_close(lower, LOWER)
    torch.testing.assert_close(upper, UPPER)
    assert (sum_lower, sum_upper) == (1.0, math.inf)


def test_design_region_accepts_the_pool_it_was_drawn_from(tmp_path):
    design_region(DESIGN_ARGS, _provenance(tmp_path, upper=[1.0, 1.0, 1.0]), "cpu")


@pytest.mark.parametrize(
    "field, value", [("lower", [0.05, 0.1, 0.05]), ("upper", 0.5), ("sum_lower", 0.9)]
)
def test_design_region_rejects_bounds_the_pool_was_not_drawn_from(tmp_path, field, value):
    with pytest.raises(ValueError, match="differs from the pool"):
        design_region(DESIGN_ARGS, _provenance(tmp_path, **{field: value}), "cpu")


def test_design_region_needs_an_upper_bound(tmp_path):
    with pytest.raises(ValueError, match="--optimize needs"):
        design_region({**DESIGN_ARGS, "upper": None}, str(tmp_path / "none"), "cpu")


class _AllocationExperiment:
    """The allocation model over a 4-design pool, standing in for init_experiment's experiment."""

    def __init__(self):
        self.designs = torch.tensor(
            [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]],
            dtype=torch.float64,
        )
        self.prior_flow_use_cache = True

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
    """--optimize ranks the pool at --optimize-n-inner and keeps --n-inner for the final scoring."""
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
    argv += ["--optimize", "--optimize-starts", "2", "--optimize-n-inner", "200"]
    argv += ["--optimize-steps", "2"]
    monkeypatch.setattr("sys.argv", argv)
    nmc.main()

    assert n_inner_calls == [200, 400]
    artifacts = mlflow.get_run(run_id).info.artifact_uri.removeprefix("file://")
    [eig_path] = Path(artifacts).glob("eig_data_*.json")
    eig_data = json.loads(eig_path.read_text())
    assert eig_data["n_inner"] == 200
    assert eig_data["optimized"]["n_inner"] == 200
    assert eig_data["optimized"]["score_n_inner"] == 400
