"""Nested Monte Carlo EIG for Gaussian likelihoods: the design pool's EIG without training a flow.

For data y ~ N(mu(theta, d), C(theta, d)) the EIG of design d is

    EIG(d) = E_{theta_0 ~ p(theta), y ~ p(y | theta_0, d)} [ log p(y | theta_0, d) - log p(y | d) ],

and p(y | d) is estimated from N inner prior draws, shared by every design so that differences
between designs carry little Monte Carlo noise. Two estimators come from the same draws and
bracket the true EIG in expectation (Foster et al. 2020, "A Unified Stochastic Gradient Approach
to Designing Bayesian-Optimal Experiments"):

    NMC (upper):  p(y | d) ~ (1/N)     sum_{j=1..N} p(y | theta_j, d)
    PCE (lower):  p(y | d) ~ (1/(N+1)) sum_{j=0..N} p(y | theta_j, d), including theta_0

Their gap is the inner-sample error and closes as N grows; report both.

The likelihood states what it depends on through its output shapes. Called with parameters
batched (n, 1) and designs (1, D), a covariance whose leading axis is 1 does not depend on
theta: each design's covariance is then factored once and every inner log-likelihood is a
whitened squared distance, so the inner sum is one matrix product per design. Otherwise every
(theta, d) pair has its own Cholesky factor and log-determinant.

Run as a job with ``./submit.sh nmc <cosmo_exp> <cosmo_model>`` (see README).
"""

import argparse
import datetime
import json
import math
import os
import time

import mlflow
import numpy as np
import pyro
import torch

from bedcosmo.artifacts import DESIGN_PROVENANCE_ARTIFACT, save_design_array
from bedcosmo.util import (
    add_config_args,
    finalize_train_run_args,
    init_experiment,
    load_train_config,
)

# Upper bound on (inner draws x outer draws) per triangular solve when the covariance depends
# on theta, which bounds the solve's memory at ~n_data x 8 bytes per element.
_SOLVE_ELEMENTS = 4_000_000


def _log_det(L):
    """log|L| of Cholesky factors (..., n, n): half the covariance's log-determinant."""
    return torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)


def _inner_logsumexp(y, mean, L):
    """logsumexp_j log N(y_i | mean_j, L_j L_j^T) per outer sample and design, up to -n/2 log 2pi.

    y: (M, D, n) observations; mean: (c, D, n) inner means; L: (1 or c, D, n, n) Cholesky
    factors, leading axis 1 when the covariance does not depend on theta. Returns (M, D).
    """
    n_outer, n_designs, _ = y.shape
    out = torch.empty(n_outer, n_designs, dtype=y.dtype, device=y.device)
    for d in range(n_designs):
        if L.shape[0] == 1:
            Ld = L[0, d]
            yw = torch.linalg.solve_triangular(Ld, y[:, d].T, upper=False)  # (n, M)
            mw = torch.linalg.solve_triangular(Ld, mean[:, d].T, upper=False)  # (n, c)
            sq = yw.pow(2).sum(0)[:, None] + mw.pow(2).sum(0)[None, :] - 2.0 * yw.T @ mw
            out[:, d] = torch.logsumexp(-0.5 * sq, dim=1) - _log_det(Ld)
            continue
        block = max(1, _SOLVE_ELEMENTS // n_outer)
        acc = torch.full((n_outer,), -math.inf, dtype=y.dtype, device=y.device)
        for s in range(0, mean.shape[0], block):
            Lj = L[s : s + block, d]  # (b, n, n)
            r = y[None, :, d] - mean[s : s + block, d, None]  # (b, M, n)
            z = torch.linalg.solve_triangular(Lj, r.transpose(1, 2), upper=False)
            ll = -0.5 * z.pow(2).sum(1) - _log_det(Lj)[:, None]  # (b, M)
            acc = torch.logaddexp(acc, torch.logsumexp(ll, dim=0))
        out[:, d] = acc
    return out


def _sample_prior(experiment, n):
    """n independent prior draws {name: (n, 1)}; the plate sets the batch of non-flow priors."""
    with pyro.plate_stack("prior", (n,)):
        return experiment.sample_parameters((n,))


def nmc_eig(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size):
    """Per-outer-sample PCE (lower) and NMC (upper) EIG terms in nats, each (n_outer, D).

    Args:
        likelihood: ``likelihood(parameters, designs) -> (mean, covariance)``, broadcasting
            parameters batch_theta + (1,) against designs batch_d + (n_design_dims,) into mean
            (..., n_data) and covariance (..., n_data, n_data).
        sample_prior: ``sample_prior(n) -> {name: (n, 1) tensor}``, independent prior draws.
        designs: (D, n_design_dims) design pool.
        n_outer: Draws of (theta_0, y) per design; the same theta_0 and noise for every design.
        n_inner: Inner prior draws for p(y | d), shared by every design.
        chunk_size: Inner draws per prior call and likelihood evaluation; divides n_inner.

    The EIG estimates are the means over axis 0; the per-sample terms give paired errors of
    differences between designs.
    """
    if n_inner % chunk_size:
        raise ValueError(f"chunk_size={chunk_size} must divide n_inner={n_inner}")
    outer = sample_prior(n_outer)
    inner = [sample_prior(chunk_size) for _ in range(n_inner // chunk_size)]
    noise_seed = int(torch.randint(2**62, ()))
    return _nmc_bounds(likelihood, outer, inner, noise_seed, designs)


def _nmc_bounds(likelihood, outer, inner, noise_seed, designs):
    """``nmc_eig`` on given draws: outer {name: (M, 1)}, inner chunks [{name: (c, 1)}], and the
    seed of the (M, n_data) standard-normal noise. Deterministic in the designs, and
    differentiable in them when grad is enabled (each inner chunk is then recomputed in the
    backward pass rather than stored)."""
    designs = designs.unsqueeze(0)
    n_designs = designs.shape[1]

    def draw(parameters):
        parameters = {k: v.unsqueeze(1) for k, v in parameters.items()}  # (n, 1, 1)
        n = next(iter(parameters.values())).shape[0]
        mean, covariance = likelihood(parameters, designs)
        # Keep the covariance's theta axis at 1 when it has none; give it the design axis.
        covariance = covariance.reshape((1,) * (4 - covariance.dim()) + covariance.shape)
        covariance = covariance.expand(-1, n_designs, -1, -1)
        if covariance.shape[0] not in (1, n):
            raise ValueError(
                f"covariance batch {tuple(covariance.shape[:-2])} does not match "
                f"({n}, {n_designs}) theta x design"
            )
        return mean.expand(n, n_designs, mean.shape[-1]), torch.linalg.cholesky(covariance)

    mean_0, L_0 = draw(outer)
    n_outer, n_data = mean_0.shape[0], mean_0.shape[-1]
    generator = torch.Generator(mean_0.device).manual_seed(noise_seed)
    eps = torch.randn(
        n_outer, 1, n_data, dtype=mean_0.dtype, device=mean_0.device, generator=generator
    )
    y = mean_0 + (L_0 @ eps.unsqueeze(-1)).squeeze(-1)
    log_lik_0 = -0.5 * eps.pow(2).sum(-1) - _log_det(L_0)  # (M, D)

    def chunk_lse(parameters):
        return _inner_logsumexp(y, *draw(parameters))

    lse = torch.full_like(log_lik_0, -math.inf)
    for parameters in inner:
        if torch.is_grad_enabled():
            term = torch.utils.checkpoint.checkpoint(chunk_lse, parameters, use_reentrant=False)
        else:
            term = chunk_lse(parameters)
        lse = torch.logaddexp(lse, term)
    n_inner = sum(next(iter(p.values())).shape[0] for p in inner)
    upper = log_lik_0 - (lse - math.log(n_inner))
    lower = log_lik_0 - (torch.logaddexp(lse, log_lik_0) - math.log(n_inner + 1))
    return lower, upper


def project_designs(designs, lower, upper, sum_lower, sum_upper):
    """Euclidean projection of designs (D, k) onto {lower <= x <= upper, sum_lower <= sum(x) <= sum_upper}.

    The projection is clamp(v - lam, lower, upper), with lam = 0 when the clamped sum is already
    inside [sum_lower, sum_upper] and otherwise the shift (found by bisection) that puts the sum
    on the violated bound.
    """
    if lower.sum() > sum_upper or upper.sum() < sum_lower:
        raise ValueError(
            f"Empty design region: bounds sum to [{lower.sum():.4g}, {upper.sum():.4g}], "
            f"outside [{sum_lower}, {sum_upper}]"
        )
    clamped = designs.clamp(lower, upper)
    total = clamped.sum(-1)
    target = total.clamp(sum_lower, sum_upper)
    # sum(clamp(v - lam)) falls from sum(upper) to sum(lower) as lam runs over [lo, hi].
    lo = (designs - upper).min(-1).values
    hi = (designs - lower).max(-1).values
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        above = (designs - mid[:, None]).clamp(lower, upper).sum(-1) > target
        lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
    shifted = (designs - (0.5 * (lo + hi))[:, None]).clamp(lower, upper)
    return torch.where((total == target)[:, None], clamped, shifted)


def optimize_designs(
    likelihood,
    sample_prior,
    starts,
    lower,
    upper,
    sum_lower,
    sum_upper,
    n_outer,
    n_inner,
    chunk_size,
    max_steps=100,
    step=0.05,
    tol=1e-5,
):
    """Maximize the PCE lower bound over a box with a bounded sum, from each start.

    The theta draws and noise are drawn once, so the bound is a deterministic, differentiable
    function of the design (a sample-average approximation) and every start sees the same draws.
    Each design's bound depends on that design alone, so the starts climb independently in one
    batched evaluation: projected gradient ascent, each start keeping its own step size (grown
    by 1.5 when a step raises the bound enough, halved when not).

    Args:
        likelihood, sample_prior, n_outer, n_inner, chunk_size: as for ``nmc_eig``.
        starts: (D, k) initial designs, projected into the region first.
        lower, upper: (k,) per-coordinate bounds; sum_lower, sum_upper bound the coordinate sum.
        max_steps: Maximum gradient evaluations per start.
        step: Initial step size, in design units per nat of gradient.
        tol: Stop once every start's proposed move is shorter than this.

    Returns:
        designs (D, k) and their PCE bounds (D,) in nats on the optimization draws, which flatter
        the optimum: score the result on fresh draws with ``nmc_eig``.
    """
    if n_inner % chunk_size:
        raise ValueError(f"chunk_size={chunk_size} must divide n_inner={n_inner}")
    outer = sample_prior(n_outer)
    inner = [sample_prior(chunk_size) for _ in range(n_inner // chunk_size)]
    noise_seed = int(torch.randint(2**62, ()))

    def bound_and_grad(x):
        x = x.detach().requires_grad_(True)
        bound = _nmc_bounds(likelihood, outer, inner, noise_seed, x)[0].mean(0)
        (grad,) = torch.autograd.grad(bound.sum(), x)
        return bound.detach(), grad

    x = project_designs(starts, lower, upper, sum_lower, sum_upper)
    bound, grad = bound_and_grad(x)
    t = torch.full_like(bound, step)
    for i in range(max_steps):
        trial = project_designs(x + t[:, None] * grad, lower, upper, sum_lower, sum_upper)
        move = (trial - x).norm(dim=-1)
        if (move < tol).all():
            break
        trial_bound, trial_grad = bound_and_grad(trial)
        accept = trial_bound >= bound + 1e-4 * (grad * (trial - x)).sum(-1)
        x = torch.where(accept[:, None], trial, x)
        bound = torch.where(accept, trial_bound, bound)
        grad = torch.where(accept[:, None], trial_grad, grad)
        t = torch.where(accept, 1.5 * t, 0.5 * t)
        print(
            f"step {i}: best PCE {bound.max() / math.log(2):.4f} bits, "
            f"accepted {int(accept.sum())}/{len(accept)}, max move {move.max():.2e}",
            flush=True,
        )
    return x, bound


def design_region(design_args, provenance_path, device):
    """The region ``--optimize`` searches: (lower, upper, sum_lower, sum_upper) from design_args.

    ``lower`` and ``upper`` are per-dimension lists or one float for every dimension; a null sum
    bound is unbounded. A pool's provenance records the bounds it was drawn from, and
    optimizing over other bounds would compare the optimum against a pool from another region,
    so the two must agree.
    """
    missing = [
        k for k in ("labels", "lower", "upper", "sum_lower", "sum_upper") if k not in design_args
    ]
    if missing or design_args["upper"] is None:
        raise ValueError(
            f"--optimize needs labels, lower, upper, sum_lower and sum_upper in design_args "
            f"(missing {missing or ['a value for upper']})"
        )
    k = len(design_args["labels"])
    lower, upper = (
        torch.as_tensor(design_args[b], dtype=torch.float64, device=device).expand(k).clone()
        for b in ("lower", "upper")
    )
    sum_lower = -math.inf if design_args["sum_lower"] is None else float(design_args["sum_lower"])
    sum_upper = math.inf if design_args["sum_upper"] is None else float(design_args["sum_upper"])
    if os.path.exists(provenance_path):
        with open(provenance_path) as f:
            pool = json.load(f)["args"]
        for name, ours in (("lower", lower), ("upper", upper)):
            if not np.allclose(np.broadcast_to(pool[name], k), ours.cpu().numpy(), atol=1e-6):
                raise ValueError(
                    f"design_args {name} {ours.tolist()} differs from the pool's {pool[name]} "
                    f"({provenance_path}); set it with --design-{name} to match the pool"
                )
        for name, ours in (("sum_lower", sum_lower), ("sum_upper", sum_upper)):
            if pool[name] is not None and not math.isclose(pool[name], ours, abs_tol=1e-6):
                raise ValueError(
                    f"design_args {name}={ours} differs from the pool's {pool[name]} "
                    f"({provenance_path}); set it with --design-{name.replace('_', '-')} to match"
                )
    return lower, upper, sum_lower, sum_upper


def main():
    torch.set_default_dtype(torch.float64)
    parser = argparse.ArgumentParser(description="Nested Monte Carlo EIG over the design pool")
    parser.add_argument("--cosmo-exp", type=str, default="num_tracers")
    parser.add_argument("--cosmo-model", type=str, required=True)
    parser.add_argument("--mlflow-exp", type=str, default="base")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device; the job fails rather than fall back to CPU when CUDA is missing",
    )
    parser.add_argument(
        "--attach-run-id",
        type=str,
        required=True,
        help="Run pre-created by submit.sh, holding the config snapshot",
    )
    parser.add_argument("--n-outer", type=int, default=2000)
    parser.add_argument("--n-inner", type=int, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument(
        "--exclude-nominal",
        action="store_true",
        help="Leave the nominal design out of the pool (by default it is added, as in eval)",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Screen the pool with --optimize-n-inner inner draws, climb the PCE bound from its "
        "best designs over design_args' lower/upper/sum bounds, and score the optimum and its "
        "starts on fresh draws with --n-inner",
    )
    parser.add_argument(
        "--optimize-starts", type=int, default=5, help="Best pool designs to start from"
    )
    parser.add_argument(
        "--optimize-n-inner",
        type=int,
        default=100_000,
        help="Inner draws for the pool screen and while optimizing (the final scoring uses "
        "--n-inner)",
    )
    parser.add_argument(
        "--optimize-steps", type=int, default=100, help="Maximum ascent steps per start"
    )
    args, _ = parser.parse_known_args()
    config = load_train_config(args.cosmo_exp, args.cosmo_model)
    add_config_args(parser, config, skip_keys={a.dest for a in parser._actions})
    args, unknown = parser.parse_known_args()
    run_args = finalize_train_run_args(vars(args), config, unknown_argv=unknown)
    device = run_args["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"--device {device} but torch sees no CUDA device (CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); pass --device cpu to run on CPU"
        )

    mlflow.set_tracking_uri(os.environ["SCRATCH"] + f"/bedcosmo/{args.cosmo_exp}/mlruns")
    mlflow.set_experiment(run_args["mlflow_exp"])
    with mlflow.start_run(run_id=args.attach_run_id) as run:
        mlflow.set_tag("submit_status", "running")
        mlflow.set_tag("eig_method", "nmc")
        for key, value in run_args.items():
            mlflow.log_param(key, value)
        artifacts_dir = run.info.artifact_uri.removeprefix("file://")

        experiment = init_experiment(run, run_args, device=device)
        save_design_array(artifacts_dir, experiment.designs, run_args["design_args"])
        n_configured = len(experiment.designs)
        nominal_index = None if args.exclude_nominal else experiment.add_nominal_to_designs()
        # Every inner draw must be fresh: the prior-flow cache reshuffles and reuses 1e5 rows.
        experiment.prior_flow_use_cache = False

        # With --optimize the pool only ranks the starts, and the starts are scored again on
        # fresh draws beside the optimum, so a full-precision pass over the pool is wasted.
        pool_n_inner = args.optimize_n_inner if args.optimize else args.n_inner
        torch.manual_seed(run_args["pyro_seed"])
        pyro.set_rng_seed(run_args["pyro_seed"])
        print(
            f"NMC EIG: {len(experiment.designs)} designs, n_outer={args.n_outer}, "
            f"n_inner={pool_n_inner}, device={device}",
            flush=True,
        )
        t0 = time.time()
        with torch.no_grad():
            lower, upper = nmc_eig(
                experiment.likelihood,
                lambda n: _sample_prior(experiment, n),
                experiment.designs.to(torch.float64),
                args.n_outer,
                pool_n_inner,
                args.chunk_size,
            )
        runtime = time.time() - t0

        # eig_data's EIGs are in bits, like the flow evaluator's.
        lower, upper = (t.cpu().numpy() / math.log(2) for t in (lower, upper))
        mid = 0.5 * (lower + upper)
        eigs_avg, eigs_std = mid.mean(0), mid.std(0) / math.sqrt(args.n_outer)
        best = int(np.argmax(eigs_avg))
        designs = experiment.designs.cpu().numpy()
        summary = {
            "optimal_eig": float(eigs_avg[best]),
            "optimal_eig_std": float(eigs_std[best]),
            "optimal_design": designs[best].tolist(),
        }
        optimized = None
        if args.optimize:
            region = design_region(
                run_args["design_args"], f"{artifacts_dir}/{DESIGN_PROVENANCE_ARTIFACT}", device
            )
            starts = experiment.designs[
                torch.as_tensor(np.argsort(-eigs_avg)[: args.optimize_starts])
            ]

            def sample_prior(n):
                return _sample_prior(experiment, n)

            print(f"Optimizing from {len(starts)} pool designs over {region}", flush=True)
            t0 = time.time()
            found, _ = optimize_designs(
                experiment.likelihood,
                sample_prior,
                starts.to(torch.float64),
                *region,
                args.n_outer,
                args.optimize_n_inner,
                args.chunk_size,
                max_steps=args.optimize_steps,
            )
            # Score the optimized designs and their starts on fresh draws: the optimization's own
            # draws flatter the optimum, and shared fresh draws pair the comparison.
            with torch.no_grad():
                opt_lower, opt_upper = nmc_eig(
                    experiment.likelihood,
                    sample_prior,
                    torch.cat([found, starts.to(torch.float64)]),
                    args.n_outer,
                    args.n_inner,
                    args.chunk_size,
                )
            opt_runtime = time.time() - t0
            opt_lower, opt_upper = (t.cpu().numpy() / math.log(2) for t in (opt_lower, opt_upper))
            opt_mid = 0.5 * (opt_lower + opt_upper)
            n_found = len(found)
            i_found = int(np.argmax(opt_mid[:, :n_found].mean(0)))
            i_start = n_found + int(np.argmax(opt_mid[:, n_found:].mean(0)))
            gain = opt_mid[:, i_found] - opt_mid[:, i_start]
            optimized = {
                "starts": starts.cpu().numpy().tolist(),
                "designs": found.cpu().numpy().tolist(),
                # Fresh-draw scores of designs then starts, in bits.
                "eigs_avg": opt_mid.mean(0).tolist(),
                "eigs_std": (opt_mid.std(0) / math.sqrt(args.n_outer)).tolist(),
                "eigs_lower": opt_lower.mean(0).tolist(),
                "eigs_upper": opt_upper.mean(0).tolist(),
                "optimal_design": found[i_found].cpu().numpy().tolist(),
                "optimal_eig": float(opt_mid[:, i_found].mean()),
                "optimal_eig_std": float(opt_mid[:, i_found].std() / math.sqrt(args.n_outer)),
                # Paired with the best start on the same draws.
                "gain_over_pool": float(gain.mean()),
                "gain_over_pool_std": float(gain.std() / math.sqrt(args.n_outer)),
                "lower": region[0].cpu().numpy().tolist(),
                "upper": region[1].cpu().numpy().tolist(),
                "sum_lower": region[2],
                "sum_upper": region[3],
                "n_inner": args.optimize_n_inner,
                "score_n_inner": args.n_inner,
                "runtime_s": opt_runtime,
            }

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        eig_data = {
            "status": "complete",
            "eig_method": "nmc",
            "seed": run_args["pyro_seed"],
            "n_outer": args.n_outer,
            "n_inner": pool_n_inner,
            "runtime_s": runtime,
            "input_designs": designs.tolist(),
            "nominal_index": nominal_index,
            "nominal_added": len(designs) > n_configured,
            "eval_step": 0,
            # No training step: step_0 keeps the eig_data layout the comparison plots read.
            "step_0": {
                "variable": {
                    "eigs_avg": eigs_avg.tolist(),
                    "eigs_std": eigs_std.tolist(),
                    "eigs_lower": lower.mean(0).tolist(),
                    "eigs_upper": upper.mean(0).tolist(),
                    **summary,
                }
            },
            **summary,
        }
        if nominal_index is not None:
            eig_data["nominal_design"] = designs[nominal_index].tolist()
            eig_data["nominal_eig"] = float(eigs_avg[nominal_index])
            eig_data["nominal_eig_std"] = float(eigs_std[nominal_index])
        if optimized is not None:
            eig_data["optimized"] = optimized
        eig_path = f"{artifacts_dir}/eig_data_{stamp}.json"
        with open(eig_path, "w") as f:
            json.dump(eig_data, f, indent=2)
        # Per-outer-sample terms (bits), for paired differences between designs.
        samples = {"lower": lower, "upper": upper}
        if optimized is not None:
            samples.update(optimized_lower=opt_lower, optimized_upper=opt_upper)
        np.savez(f"{artifacts_dir}/nmc_samples_{stamp}.npz", **samples)

        bracket = float(np.max(upper.mean(0) - lower.mean(0)))
        mlflow.log_metric("optimal_eig", summary["optimal_eig"])
        mlflow.log_metric("max_bracket_width", bracket)
        if nominal_index is not None:
            mlflow.log_metric("nominal_eig", eig_data["nominal_eig"])
        print(f"Wrote {eig_path}")
        print(
            f"Runtime {runtime:.0f}s. Max PCE-NMC bracket {bracket:.4f} bits "
            f"(shrink it with --n-inner if it rivals the differences between designs)."
        )
        print(
            f"Optimal design {summary['optimal_design']}: {summary['optimal_eig']:.4f} "
            f"+/- {summary['optimal_eig_std']:.4f} bits"
        )
        if nominal_index is not None:
            print(
                f"Nominal: {eig_data['nominal_eig']:.4f} +/- {eig_data['nominal_eig_std']:.4f} bits"
            )
        if optimized is not None:
            mlflow.log_metric("optimized_eig", optimized["optimal_eig"])
            mlflow.log_metric("optimized_gain", optimized["gain_over_pool"])
            print(
                f"Optimized design {optimized['optimal_design']}: {optimized['optimal_eig']:.4f} "
                f"+/- {optimized['optimal_eig_std']:.4f} bits, "
                f"{optimized['gain_over_pool']:+.4f} +/- {optimized['gain_over_pool_std']:.4f} "
                f"over the best start (paired, fresh draws)"
            )
        print("NMC EIG completed.")


if __name__ == "__main__":
    main()
