"""Nested Monte Carlo EIG for Gaussian likelihoods: the design pool's EIG without training a flow.

Notation: N outer draws, M inner draws (Rainforth et al. 2018); the code says n_outer, n_inner.

What is computed. For data y ~ N(mu(theta, d), C(theta, d)) the EIG of design d is

    EIG(d) = E_{theta_0 ~ p(theta), y ~ p(y | theta_0, d)} [ log p(y | theta_0, d) - log p(y | d) ],

where the evidence p(y | d) = E_theta[p(y | theta, d)] has no closed form, so it is itself a Monte
Carlo average over M inner prior draws, nested inside the average over N outer draws (theta_0, y).
Two estimators come from the same draws and bracket the true EIG in expectation (Foster et al.
2020, "A Unified Stochastic Gradient Approach to Designing Bayesian-Optimal Experiments"):

    NMC (upper):  p(y | d) ~ (1/M)     sum_{j=1..M} p(y | theta_j, d)
    PCE (lower):  p(y | d) ~ (1/(M+1)) sum_{j=0..M} p(y | theta_j, d), including theta_0

NMC overshoots because the log of a noisy average is too low on average (Jensen); PCE is capped
at log(M+1). Their gap is the inner-sample error and closes as M grows. The job reports both, in
bits, and ranks designs by the lower one: a few outer draws whose evidence is badly undersampled can
raise the mean upper bound by any amount, but no draw can raise the lower one above log(M+1).

How (``nmc_eig`` -> ``_nmc_bounds``):

1. Draw N outer theta_0 and M inner theta_j (in chunks of ``chunk_size``; the last may be short)
   from the experiment's prior, and one seed for the standard-normal noise eps.
2. Every design uses the same theta_0, eps and theta_j, so differences between designs carry little
   Monte Carlo noise (the per-outer-draw terms give their paired errors).
3. y = mu(theta_0) + L eps with C = L L^T, so log p(y | theta_0) = -|eps|^2 / 2 - log|L| (the
   -n/2 log 2 pi cancels). The outer draws go through the likelihood in chunk-size batches, since
   an emulator on every outer draw at once can exceed GPU memory, and steps 3-5 run on blocks of
   outer draws (``_OUTER_BLOCK_ELEMENTS``), so memory does not grow with N when every draw has
   its own covariance; each block re-evaluates the inner chunks.
4. For each inner chunk, accumulate logsumexp_j log p(y | theta_j) in log space
   (``_inner_logsumexp``). The likelihood states what depends on theta through its output shapes:
   called with parameters (n, 1) and designs (1, D), a covariance with leading axis 1 does not
   depend on theta, so each design's covariance is factored once and the inner sum is one matrix
   product of whitened vectors per design. Otherwise every (theta, d) pair has its own Cholesky
   factor and log-determinant, which is far slower.
5. After the whole chunks nearest a half, quarter and eighth of M, keep the NMC terms so far
   (``inner["upper_by_n_inner"]``), for the bias estimate below.

When the noise depends on an unknown that is not a parameter, such as a galaxy's size in num_visits,
the likelihood returns the K Gaussians and log-weights of its average over that unknown. y is then
drawn from one of them, the same one at every design, and log p(y | theta) in steps 3 and 4 is
logsumexp_k [log w_k + log N(y; mu(theta), C_k(theta))]. The EIG is that of the parameters alone.

Error and sample sizes. The pool-mean EIG (mean over designs and outer draws) has mean squared
error ~ sigma^2 / N + (b / M)^2: sigma is the spread of the per-draw terms (outer noise, falls with
N) and b / M the NMC bias (inner, falls only with M), b = 1/2 E_y[Var_theta p(y | theta) / p(y)^2].
``nmc_allocation`` measures both from one run without the true EIG: the NMC estimate on the first m
inner draws, U(m) ~ EIG + b / m, gives U(m) - U(M) = b (1/m - 1/M) on shared draws. At a fixed
budget T = N M the error is smallest at M* = (2 b^2 T / sigma^2)^(1/3), N* = T / M*, where the
outer noise is sqrt(2) times the bias. The 1/M rate is asymptotic; when rare prior draws dominate
the inner sum the bias falls more slowly (M^-alpha, alpha < 1) and M* reads low. With ``--budget
T``, ``choose_n_outer_n_inner`` measures sigma and b on a pilot (``PILOT_FRACTION`` of T) and
spends the rest at that split. ``plotting.plot_nmc_allocation`` draws a run's error budget, and
``plotting.plot_nmc_sweep`` the same curve from several runs at different M.

A trained flow as the proposal (``--proposal-run``, ``vnmc_eig``; ``./submit.sh vnmc`` trains the flow
first). Steps 2-4 fail when the posterior is a tiny part of the prior: almost no prior draw explains
y. Variational NMC (Foster et al. 2019, "Variational Bayesian Optimal Experimental Design") takes the
inner draws from an approximate posterior q(theta | y, d) instead and weights each by
p(theta) / q(theta | y, d), which leaves the evidence unchanged:

    p(y | d) = E_{theta ~ q(. | y, d)} [ p(y | theta, d) p(theta) / q(theta | y, d) ].

The bounds are the ones above with these weighted likelihoods, and hold for any q that can produce
every theta in the posterior; averaging in theta_0, weighted the same way, gives the lower one (ACE,
Foster et al. 2020). A better q only narrows them: with the exact posterior every draw returns
p(y | d) itself. q depends on y, so unlike prior draws the inner draws are not shared: the cost is
D x N x M flow draws and likelihood evaluations. The paper trains q by minimizing the upper bound;
here it is trained as for ``train``, by maximizing E[log q(theta_0 | y, d)], which penalizes a q that
misses part of the posterior.

Design optimization (``--optimize-design``): projected gradient ascent on the pool-mean PCE bound from the
pool's best design and well-separated good designs off the lower bounds (``spread_starts``), inside
design_args' box and sum bounds (``design_region``, ``project_designs``).
By default (``optimize_designs_stochastic``) every step draws theta and noise afresh, the climb
stops once every start has converged, and the last iterates are averaged. ``--optimize-method fixed`` (``optimize_designs``) draws them once, which
makes the bound a deterministic function of the design and takes fewer steps, but its optimum fits
that one sample. Either way the result is scored again on fresh draws. Then ``swap_check`` moves
finite amounts between every two coordinates of the best design; if one of those designs is better,
the climb restarts from it, and the check is repeated on the new best design. With ``--budget`` too, the
screen and the final scoring use the chosen N* and M*, as does a ``fixed`` climb; a stochastic one
keeps its own sizes per step. The budget sets that split, not the job's total cost.

Outputs (in the run's artifacts): ``eig_data_<stamp>.json`` in bits (per-design ``eigs_lower``,
``eigs_upper`` and their errors under ``step_0``, where ``eigs_avg``, the EIG every plot reads, is the
lower bound; plus ``allocation``, ``budget`` and ``optimized``), ``nmc_samples_<stamp>.npz`` with the
per-outer-draw lower and upper terms, and ``nmc_allocation_<stamp>.png``. Compare EIGs within one
run; across runs each carries its own outer noise and bias.

Run as a job with ``./submit.sh nmc <cosmo_exp> <cosmo_model>``, or ``vnmc`` for a flow proposal (flags
and examples in the README).
"""

import argparse
import datetime
import itertools
import json
import math
import os
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pyro
import torch

from bedcosmo.artifacts import DESIGN_PROVENANCE_ARTIFACT, save_design_array
from bedcosmo.plotting import plot_nmc_allocation
from bedcosmo.util import (
    add_config_args,
    finalize_train_run_args,
    get_checkpoint,
    get_run,
    init_experiment,
    load_model,
    load_train_config,
)

# Upper bound on (inner draws x outer draws) per triangular solve when the covariance depends
# on theta, which bounds the solve's memory at ~n_data x 8 bytes per element.
_SOLVE_ELEMENTS = 4_000_000
# Upper bound on (outer draws x the likelihood elements each holds: mean, and Cholesky factors
# when the covariance depends on theta) per block of outer draws, about 2 GB in float64. Every
# inner chunk is evaluated once per block, so larger blocks are faster.
_OUTER_BLOCK_ELEMENTS = 250_000_000

# With --proposal-run: the default number of inner draws, and the effective number of them below
# which an (outer draw, design) pair counts as unresolved.
PROPOSAL_N_INNER = 256
MIN_ESS = 10
# Added to pyro_seed with --proposal-run; more than any number of training ranks.
PROPOSAL_SEED_OFFSET = 1_000_000


def _log_det(L):
    """log|L| of Cholesky factors (..., n, n): half the covariance's log-determinant."""
    return torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)


def _gaussians(likelihood, parameters, designs):
    """The likelihood as a mixture of K Gaussians with one mean (K = 1 unless it returns weights).

    Returns the mean (..., n_data), Cholesky factors (K, n, D, n_data, n_data), whose parameter and
    design axes are 1 when the covariance does not depend on them, and log-weights (K,).
    """
    mean, covariance, *log_weights = likelihood(parameters, designs)
    if not log_weights:
        covariance, log_weights = covariance[None], [mean.new_zeros(1)]
    batch = covariance.shape[1:-2]
    covariance = covariance.reshape(
        len(covariance), *(1,) * (2 - len(batch)), *batch, *covariance.shape[-2:]
    )
    return mean, torch.linalg.cholesky(covariance), *log_weights


def _log_mixture(residual, L, log_weights):
    """log sum_k w_k N(residual | 0, L_k L_k^T) up to -n/2 log 2pi, for residuals (..., n) and
    Cholesky factors (K, ..., n, n)."""
    z = torch.linalg.solve_triangular(L, residual.unsqueeze(-1), upper=False).squeeze(-1)
    log_densities = -0.5 * z.pow(2).sum(-1) - _log_det(L)
    return (log_densities.movedim(0, -1) + log_weights).logsumexp(-1)


def _inner_logsumexp(y, mean, L, log_weights):
    """logsumexp_j of log p(y_i | theta_j) and of twice it, per outer sample and design, up to
    -n/2 log 2pi (doubled for the second), where p(. | theta_j) is a mixture of N(mean_j, L_kj L_kj^T).

    y: (N, D, n) observations; mean: (c, D, n) inner means; L: (K, 1 or c, D, n, n) Cholesky
    factors, second axis 1 when the covariance does not depend on theta; log_weights: (K,).
    Returns two (N, D).
    """
    n_outer, n_designs, _ = y.shape
    out = torch.empty(2, n_outer, n_designs, dtype=y.dtype, device=y.device)
    for d in range(n_designs):
        if L.shape[:2] == (1, 1):
            Ld = L[0, 0, d]
            yw = torch.linalg.solve_triangular(Ld, y[:, d].T, upper=False)  # (n, N)
            mw = torch.linalg.solve_triangular(Ld, mean[:, d].T, upper=False)  # (n, c)
            sq = yw.pow(2).sum(0)[:, None] + mw.pow(2).sum(0)[None, :] - 2.0 * yw.T @ mw
            out[0, :, d] = torch.logsumexp(-0.5 * sq, dim=1) - _log_det(Ld)
            out[1, :, d] = torch.logsumexp(-sq, dim=1) - 2.0 * _log_det(Ld)
            continue
        block = max(1, _SOLVE_ELEMENTS // (n_outer * len(L)))
        Ld = L[:, :, d].expand(-1, len(mean), -1, -1)
        acc = torch.full((2, n_outer), -math.inf, dtype=y.dtype, device=y.device)
        for s in range(0, len(mean), block):
            Lj = Ld[:, s : s + block]  # (K, b, n, n)
            r = y[None, :, d] - mean[s : s + block, d, None]  # (b, N, n)
            z = torch.linalg.solve_triangular(Lj, r.transpose(1, 2), upper=False)
            ll = -0.5 * z.pow(2).sum(2) - _log_det(Lj)[:, :, None]  # (K, b, N)
            ll = (ll + log_weights[:, None, None]).logsumexp(0)
            acc = torch.logaddexp(acc, torch.stack([ll, 2.0 * ll]).logsumexp(dim=1))
        out[:, :, d] = acc
    return out[0], out[1]


def _sample_prior(experiment, n):
    """n independent prior draws {name: (n, 1)}; the plate sets the batch of non-flow priors."""
    with pyro.plate_stack("prior", (n,)):
        return experiment.sample_parameters((n,))


def nmc_eig(likelihood, sample_prior, designs, n_outer, n_inner, chunk_size):
    """Per-outer-sample PCE (lower) and NMC (upper) EIG terms in nats, each (n_outer, D), and the
    inner-sample diagnostics that ``nmc_allocation`` reads.

    Args:
        likelihood: ``likelihood(parameters, designs) -> (mean, covariance)``, broadcasting
            parameters batch_theta + (1,) against designs batch_d + (n_design_dims,) into mean
            (..., n_data) and covariance (..., n_data, n_data); or ``(mean, covariance,
            log_weights)`` for a mixture (``BaseExperiment.likelihood``).
        sample_prior: ``sample_prior(n) -> {name: (n, 1) tensor}``, independent prior draws.
        designs: (D, n_design_dims) design pool.
        n_outer: Draws of (theta_0, y) per design; the same theta_0 and noise for every design.
        n_inner: Inner prior draws for p(y | d), shared by every design.
        chunk_size: Inner draws per prior call and likelihood evaluation; the last chunk holds
            the remainder when it does not divide n_inner.

    The EIG estimates are the means over axis 0; the per-sample terms give paired errors of
    differences between designs.

    Returns:
        ``(lower, upper, inner)``. ``inner["upper_by_n_inner"]`` maps inner sample sizes to NMC
        terms (n_outer, D) computed from the first that many inner draws: n_inner and the whole
        numbers of chunks nearest its half, quarter and eighth. ``inner["cv2"]`` (n_outer, D) is the
        squared coefficient of variation of the n_inner inner likelihoods, n_inner / ESS - 1.
    """
    outer = sample_prior(n_outer)
    inner = [sample_prior(min(chunk_size, n_inner - s)) for s in range(0, n_inner, chunk_size)]
    noise_seed = int(torch.randint(2**62, ()))
    return _nmc_bounds(likelihood, outer, inner, noise_seed, designs)


def _nmc_bounds(likelihood, outer, inner, noise_seed, designs):
    """``nmc_eig`` on given draws: outer {name: (N, 1)}, inner chunks [{name: (c, 1)}], and the
    seed of the (N, n_data) standard-normal noise. Deterministic in the designs, and
    differentiable in them when grad is enabled (each inner chunk is then recomputed in the
    backward pass rather than stored). The result does not depend on how the outer draws are
    split into blocks."""
    designs = designs.unsqueeze(0)
    n_designs = designs.shape[1]

    def draw(parameters):
        parameters = {k: v.unsqueeze(1) for k, v in parameters.items()}  # (n, 1, 1)
        n = next(iter(parameters.values())).shape[0]
        mean, L, log_weights = _gaussians(likelihood, parameters, designs)
        if L.shape[1] not in (1, n) or L.shape[2] not in (1, n_designs):
            raise ValueError(
                f"covariance batch {tuple(L.shape[1:3])} does not match ({n}, {n_designs}) theta x design"
            )
        L = L.expand(-1, -1, n_designs, -1, -1)
        return mean.expand(n, n_designs, mean.shape[-1]), L, log_weights

    # The outer draws go through the likelihood in batches of the inner chunk size: an emulator's
    # activations for every outer draw at once can exceed GPU memory.
    batch = next(iter(inner[0].values())).shape[0]
    n_outer = next(iter(outer.values())).shape[0]
    # Two draws tell whether the covariance depends on theta, and so how much each outer draw
    # holds: its mean (D, n_data) and, if so, its Cholesky factors (K, D, n_data, n_data).
    with torch.no_grad():
        probe_mean, probe_L, log_weights = draw({k: v[:2] for k, v in outer.items()})
    n_data = probe_mean.shape[-1]
    per_draw = n_designs * n_data * (1 + (len(probe_L) * n_data if probe_L.shape[1] > 1 else 0))
    block = max(1, _OUTER_BLOCK_ELEMENTS // per_draw)
    generator = torch.Generator(probe_mean.device).manual_seed(noise_seed)
    eps = torch.randn(
        n_outer, 1, n_data, dtype=probe_mean.dtype, device=probe_mean.device, generator=generator
    )
    # The mixture component behind each outer draw's data, the same at every design.
    component = torch.multinomial(log_weights.exp(), n_outer, replacement=True, generator=generator)
    snapshots = {max(1, round(len(inner) / 2**k)) for k in (1, 2, 3)} - {len(inner)}
    blocks = []
    for b in range(0, n_outer, block):
        outer_b = {k: v[b : b + block] for k, v in outer.items()}
        n_b = next(iter(outer_b.values())).shape[0]
        parts = [
            draw({k: v[s : s + batch] for k, v in outer_b.items()}) for s in range(0, n_b, batch)
        ]
        mean_0 = torch.cat([mean for mean, _, _ in parts])
        # A covariance with no theta axis comes back with that axis 1 from every batch.
        fixed = batch > 1 and all(L.shape[1] == 1 for _, L, _ in parts)
        L_0 = parts[0][1] if fixed else torch.cat([L for _, L, _ in parts], dim=1)
        eps_b = eps[b : b + block]
        if len(L_0) > 1:
            L_y = L_0.expand(-1, n_b, -1, -1, -1)[component[b : b + block], torch.arange(n_b)]
            noise = (L_y @ eps_b.unsqueeze(-1)).squeeze(-1)
            log_lik_0 = _log_mixture(noise, L_0, log_weights)  # (n_b, D)
        else:
            if fixed:
                # matmul over a broadcast outer axis would copy the factors for every outer draw;
                # this gives (D, n_b, n_data), transposed to (n_b, D, n_data).
                noise = (eps_b[:, 0] @ L_0[0, 0].mT).transpose(0, 1)
            else:
                noise = (L_0[0] @ eps_b.unsqueeze(-1)).squeeze(-1)
            log_lik_0 = -0.5 * eps_b.pow(2).sum(-1) - _log_det(L_0[0])  # (n_b, D)
        y = mean_0 + noise
        blocks.append(_inner_terms(draw, y, log_lik_0, inner, snapshots))
    upper_by_n_inner = {m: torch.cat([u[m] for _, _, u, _ in blocks]) for m in blocks[0][2]}
    lower = torch.cat([lo for lo, _, _, _ in blocks])
    upper = torch.cat([up for _, up, _, _ in blocks])
    cv2 = torch.cat([c for _, _, _, c in blocks])
    return lower, upper, {"upper_by_n_inner": upper_by_n_inner, "cv2": cv2}


def _inner_terms(draw, y, log_lik_0, inner, snapshots):
    """One block of outer draws against every inner chunk: lower, upper and cv2 (n_b, D), and the
    NMC terms after each chunk count in ``snapshots`` and at the end, keyed by inner draws."""

    def chunk_lse(parameters):
        return torch.stack(_inner_logsumexp(y, *draw(parameters)))  # (2, n_b, D)

    lse = torch.full_like(log_lik_0, -math.inf)
    lse_sq = torch.full_like(log_lik_0, -math.inf)
    upper_by_n_inner = {}
    n_inner = 0
    for i, parameters in enumerate(inner, start=1):
        if torch.is_grad_enabled():
            term = torch.utils.checkpoint.checkpoint(chunk_lse, parameters, use_reentrant=False)
        else:
            term = chunk_lse(parameters)
        lse = torch.logaddexp(lse, term[0])
        lse_sq = torch.logaddexp(lse_sq, term[1])
        n_inner += next(iter(parameters.values())).shape[0]
        if i in snapshots:
            upper_by_n_inner[n_inner] = log_lik_0 - (lse - math.log(n_inner))
    upper = log_lik_0 - (lse - math.log(n_inner))
    lower = log_lik_0 - (torch.logaddexp(lse, log_lik_0) - math.log(n_inner + 1))
    upper_by_n_inner[n_inner] = upper
    cv2 = torch.exp(math.log(n_inner) + lse_sq - 2.0 * lse) - 1.0
    return lower, upper, upper_by_n_inner, cv2


class FlowProposal:
    """A trained flow q(theta | y, d) as ``vnmc_eig``'s proposal, in raw parameter units.

    ``experiment`` is the flow's own, whose input transform it was trained under. ``names`` orders
    the parameter columns.
    """

    def __init__(self, experiment, flow):
        self.experiment = experiment
        self.flow = flow
        self.names = experiment.cosmo_params
        # A flow with an internal transform already works in raw units.
        self.transformed = experiment.transform_input and not getattr(
            experiment, "internal_prior_transform", False
        )

    def _posterior(self, y, design):
        return self.flow(torch.cat([design.expand(len(y), -1), y], dim=-1))

    def sample(self, y, design, n):
        """n draws per observation y (R, n_data): theta (n, R, n_params) and log q (n, R)."""
        theta = self._posterior(y, design).sample((n,))
        if self.transformed:
            theta = self.experiment.params_from_unconstrained(theta)
        # Scored at theta rather than at the flow's own draw: the transform's tables end at a
        # finite quantile, and draws beyond it land on that end.
        return theta, self.log_prob(theta, y, design)

    def log_prob(self, theta, y, design):
        """log q(theta | y, d) for theta (..., R, n_params) and y (R, n_data)."""
        if not self.transformed:
            return self._posterior(y, design).log_prob(theta)
        u = self.experiment.params_to_unconstrained(theta)
        log_det = self.experiment._transform_log_abs_det_flat(self.experiment.param_bijector, theta)
        return self._posterior(y, design).log_prob(u) + log_det.reshape(theta.shape[:-1])


def load_flow_proposal(run_id, step, experiment):
    """The flow of training run ``run_id`` at checkpoint ``step`` (or "last") as the proposal for
    ``experiment``, which must have the same parameters and data vector. Returns it and the step.

    The run's prior, likelihood and designs may differ from ``experiment``'s: the bounds hold for
    any proposal, but widen the less the flow resembles this experiment's posterior.
    """
    run_obj, run_args, _ = get_run(run_id, experiment.name)
    checkpoints = f"{run_obj.info.artifact_uri.removeprefix('file://')}/checkpoints"
    # Any checkpoint holds the input transform, which is fixed during training.
    checkpoint, _ = get_checkpoint(
        "last", checkpoints, experiment.device, 0, run_args["total_steps"]
    )
    flow_experiment = init_experiment(
        run_obj, run_args, device=experiment.device, checkpoint=checkpoint
    )
    flow, step = load_model(flow_experiment, step, run_obj, run_args, experiment.device)

    def layout(exp, params):
        multipliers = [getattr(exp, f"{name}_multiplier", None) for name in params]
        return {"parameters": params, "multipliers": multipliers, "context_dim": exp.context_dim}

    ours = layout(experiment, experiment.cosmo_params)
    theirs = layout(flow_experiment, flow_experiment.target_params)
    if ours != theirs:
        raise ValueError(f"Flow {run_id} infers {theirs}, but this job needs {ours}")
    return FlowProposal(flow_experiment, flow), step


@torch.no_grad()
def vnmc_eig(
    likelihood, sample_prior, prior_log_prob, proposal, designs, n_outer, n_inner, chunk_size
):
    """``nmc_eig`` with inner draws from ``proposal`` instead of the prior (variational NMC).

    Args:
        likelihood, sample_prior, designs, n_outer: as for ``nmc_eig``. theta_0 and the noise are
            shared by every design.
        prior_log_prob: ``prior_log_prob(theta) -> (...)``, the normalized log-density of
            ``sample_prior``'s draws at theta (..., n_params), -inf outside the support.
        proposal: ``FlowProposal`` or any object with its ``names``, ``sample`` and ``log_prob``.
        n_inner: Proposal draws for each (outer draw, design), not shared.
        chunk_size: Proposal draws per flow and likelihood evaluation.

    Returns:
        ``(lower, upper, inner)`` as ``nmc_eig``, in nats. ``inner["cv2"]`` is that of the weighted
        likelihoods, so n_inner / (1 + cv2) is the effective number of draws.
    """
    parameters = sample_prior(n_outer)
    theta_0 = torch.cat([parameters[name] for name in proposal.names], dim=-1)  # (N, n_params)
    log_prior_0 = prior_log_prob(theta_0)

    def gaussians(theta, design):
        """Mean (m, R, n_data), Cholesky factors (K, m or 1, R or 1, n_data, n_data), log-weights."""
        parameters = {name: theta[..., i : i + 1] for i, name in enumerate(proposal.names)}
        return _gaussians(likelihood, parameters, design.reshape(1, 1, -1))

    mean, _, log_weights = gaussians(theta_0[None, :1], designs[0])
    eps = torch.randn(n_outer, mean.shape[-1], dtype=theta_0.dtype, device=theta_0.device)
    # The mixture component behind each outer draw's data, the same at every design.
    component = torch.zeros(n_outer, dtype=torch.long, device=theta_0.device)
    if len(log_weights) > 1:
        component = torch.multinomial(log_weights.exp(), n_outer, replacement=True)
    sizes = sorted({max(1, n_inner // k) for k in (1, 2, 4, 8)})
    lower, cv2 = theta_0.new_empty(2, n_outer, len(designs))
    upper = {m: torch.empty_like(lower) for m in sizes}
    block = max(1, chunk_size // n_inner)
    for d, design in enumerate(designs):
        for b in range(0, n_outer, block):
            rows = slice(b, b + block)
            theta_b, eps_b = theta_0[rows], eps[rows]
            mean_0, L_0, _ = gaussians(theta_b[None], design)
            L_0 = L_0[:, 0].expand(-1, len(theta_b), -1, -1)  # (K, R, n_data, n_data)
            L_y = L_0[component[rows], torch.arange(len(theta_b))]
            noise = (L_y @ eps_b.unsqueeze(-1)).squeeze(-1)
            y = mean_0[0] + noise  # (R, n_data)
            log_lik_0 = _log_mixture(noise, L_0, log_weights)  # (R,)
            log_w = []
            for s in range(0, n_inner, chunk_size):
                theta, log_q = proposal.sample(y, design, min(chunk_size, n_inner - s))
                log_prior = prior_log_prob(theta)
                inside = log_prior > -math.inf
                # A draw outside the prior has weight 0, and the likelihood may not be defined there.
                theta = torch.where(inside.unsqueeze(-1), theta, theta_b)
                mean, L, _ = gaussians(theta, design)
                log_lik = _log_mixture(y - mean, L, log_weights)
                log_w.append(torch.where(inside, log_lik + log_prior - log_q, -math.inf))
            log_w = torch.cat(log_w)  # (n_inner, R)
            log_w_0 = log_lik_0 + log_prior_0[rows] - proposal.log_prob(theta_b, y, design)
            lse = log_w.logsumexp(0)
            missed = ~(torch.isfinite(lse) & torch.isfinite(log_w_0))
            if missed.any():
                raise ValueError(
                    f"The proposal misses the posterior of {int(missed.sum())} of {len(y)} simulated "
                    f"observations at design {design.tolist()}: no draw has a finite weight, or it "
                    "gives the true parameters no density. Use a flow trained on this prior"
                )
            for m in sizes:
                upper[m][rows, d] = log_lik_0 - (log_w[:m].logsumexp(0) - math.log(m))
            lower[rows, d] = log_lik_0 - (torch.logaddexp(lse, log_w_0) - math.log(n_inner + 1))
            cv2[rows, d] = torch.exp(math.log(n_inner) + (2 * log_w).logsumexp(0) - 2 * lse) - 1
    return lower, upper[n_inner], {"upper_by_n_inner": upper, "cv2": cv2}


def _rate_ratio(m, alpha):
    """log of (m0^-a - m1^-a) / (m1^-a - m2^-a) for sizes m = (m0, m1, m2): the ratio of
    successive drops of b / M^alpha, which grows with alpha (alpha log 2 for halvings)."""
    x = [(m[2] / v) ** alpha for v in m]
    return math.log((x[0] - x[1]) / (x[1] - 1.0))


def nmc_allocation(lower, upper, inner, budget):
    """Outer noise and inner bias of the pool-mean EIG, and the sample sizes that minimise its
    mean squared error at ``budget`` = n_outer x n_inner draws.

    With N outer and M inner draws, MSE ~ sigma^2 / N + (b / M)^2. sigma is the standard deviation
    of the per-draw pool-mean lower bound. The bias comes from the pool-mean NMC estimate on nested
    subsets of the inner sample, U(m) = EIG + b / m, whose differences do not involve the true
    EIG: from the last subset m to all M draws it drops by U(m) - U(M) = b (1/m - 1/M), so the
    bias at M is b / M = drop / (M/m - 1). At N = T / M the MSE is smallest at

        M* = (2 b^2 T / sigma^2)^(1/3),   N* = T / M*,

    where sigma / sqrt(N*) = sqrt(2) b / M*. The PCE bound's bias is -b / M to the same order.

    The 1/M rate is Rainforth et al.'s asymptotic one. When rare prior draws dominate the inner
    sum the bias falls more slowly, as M^-alpha with alpha < 1, until M samples them; 1/M then
    underestimates the bias above this run's n_inner and M* reads low. ``alpha_fit`` is the
    local rate that matches the ratio of the last two drops. It is a diagnostic only: it is
    driven by the same rare draws and varies between runs far beyond ``alpha_fit_se``, so it is
    not used for M*. ``b_ess`` is the delta-method b, 1/2 E[Var_theta p(y | theta) / p(y)^2],
    from the inner likelihoods' spread (``inner["cv2"]``); it misses rare large likelihoods, so it
    reads low when the inner sum is heavy-tailed.

    Args:
        lower, upper, inner: ``nmc_eig``'s outputs, in nats.
        budget: Total draws T = n_outer x n_inner to allocate.

    Returns:
        Dict in nats (b in nats x draws). ``step`` is the last drop U(m) - U(M);
        ``drop_to_full`` and ``drop_to_full_se`` are U(m) - U(M) for every smaller size in
        ``n_inner_sizes``. ``status`` is
        "resolved" when it exceeds twice its standard error, and "bound" otherwise: the bias is
        then below what this run measures, and ``bias`` is its upper bound, from the drop plus
        twice its standard error, so M* errs high.
    """
    sizes = sorted(inner["upper_by_n_inner"])
    if len(sizes) < 2:
        raise ValueError(
            f"Need at least two nested inner sample sizes, got {sizes}: use two or more chunks"
        )
    n_outer = lower.shape[0]
    pool = [inner["upper_by_n_inner"][m].mean(1) for m in sizes]  # per-draw pool mean, (N,) each
    drops = [a - b for a, b in zip(pool[:-1], pool[1:])]  # per-draw drop between sizes
    last = float(drops[-1].mean())
    last_se = float(drops[-1].std() / math.sqrt(n_outer))
    # U(m) - U(n_inner) at each smaller size, paired over the outer draws, for plots.
    to_full = [p - pool[-1] for p in pool[:-1]]
    alpha_fit = alpha_fit_se = None
    if len(drops) >= 2:
        prev = float(drops[-2].mean())
        m = sizes[-3:]
        target = math.log(prev / last) if prev > 0 and last > 0 else None
        # The ratio runs from its alpha -> 0 limit up as alpha grows; solve by bisection.
        if target is not None and _rate_ratio(m, 1e-6) < target < _rate_ratio(m, 10.0):
            lo, hi = 1e-6, 10.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _rate_ratio(m, mid) < target else (lo, mid)
            alpha_fit = 0.5 * (lo + hi)
            cov = torch.cov(torch.stack([drops[-2], drops[-1]]))
            var = cov[0, 0] / prev**2 + cov[1, 1] / last**2 - 2.0 * cov[0, 1] / (prev * last)
            slope = (_rate_ratio(m, alpha_fit + 1e-4) - _rate_ratio(m, alpha_fit - 1e-4)) / 2e-4
            alpha_fit_se = float(var.sqrt()) / (slope * math.sqrt(n_outer))
    resolved = last > 2.0 * last_se
    bias = (last if resolved else max(last, 0.0) + 2.0 * last_se) / (sizes[-1] / sizes[-2] - 1.0)
    b = bias * sizes[-1]
    sigma = float(lower.mean(1).std())
    n_inner_opt = (2.0 * b**2 * budget / sigma**2) ** (1.0 / 3.0)
    n_outer_opt = budget / n_inner_opt
    return {
        "sigma": sigma,
        "n_inner_sizes": sizes,
        "step": last,
        "step_se": last_se,
        "drop_to_full": [float(d.mean()) for d in to_full],
        "drop_to_full_se": [float(d.std() / math.sqrt(n_outer)) for d in to_full],
        "status": "resolved" if resolved else "bound",
        "bias": bias,
        "b": b,
        "alpha_fit": alpha_fit,
        "alpha_fit_se": alpha_fit_se,
        "b_ess": 0.5 * float(inner["cv2"].mean()),
        "budget": budget,
        "n_inner_opt": n_inner_opt,
        "n_outer_opt": n_outer_opt,
        "rmse_opt": math.sqrt(sigma**2 / n_outer_opt + (b / n_inner_opt) ** 2),
    }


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
    outer = sample_prior(n_outer)
    inner = [sample_prior(min(chunk_size, n_inner - s)) for s in range(0, n_inner, chunk_size)]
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


def spread_starts(designs, eigs, lower, n_starts):
    """Indices of ``n_starts`` well-separated designs of a scored pool to climb from.

    The best design comes first, wherever it lies. Each later pick is the one farthest (Euclidean,
    design units) from those already picked, among the better half of the interior designs: those
    above ``lower`` in every coordinate that varies over the pool. The top designs alone are often
    neighbours, which climb to the same local optimum and say nothing about whether there is
    another. A climb that starts on a lower bound can stay there at a local optimum: a coordinate
    near zero may gain nothing from a small step even when a large one would pay. From inside, it
    still reaches the bound when the optimum is there. If there are too few interior designs, the
    best of the others fill up the candidates.

    Args:
        designs: (D, k) pool.
        eigs: (D,) pool EIGs, in any unit.
        lower: (k,) lower bounds of the search region.
        n_starts: Number of starts, at most D.
    """
    at_lower = designs <= lower + 1e-6
    on_bound = at_lower[:, np.ptp(designs, axis=0) > 1e-6].any(1)
    order = np.lexsort((-eigs, on_bound))  # interior designs first, each group by EIG
    order = order[: max(n_starts, math.ceil((~on_bound).sum() / 2))]
    picks = [np.argmax(eigs)]
    while len(picks) < min(n_starts, len(designs)):
        gaps = np.linalg.norm(designs[order][:, None] - designs[picks][None], axis=-1).min(1)
        gaps[np.isin(order, picks)] = -1.0
        picks.append(order[np.argmax(gaps)])
    return np.array(picks)


# Steps per average in optimize_designs_stochastic's convergence test.
CONVERGENCE_WINDOW = 25


def optimize_designs_stochastic(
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
    max_steps=200,
    lr=0.02,
):
    """Maximize the PCE lower bound like ``optimize_designs``, but on fresh draws every step.

    Each step draws new theta and noise, takes the bound's gradient on them, keeps its feasible part
    (the direction a small projected step moves), and moves every start by projected Adam
    (per-coordinate step about ``lr`` design units, decaying as 1 / sqrt(1 + step / 10)). No step is
    accepted or rejected, since fresh draws make the bound noisy.

    A start has converged once its mean position over the last ``CONVERGENCE_WINDOW`` steps is
    within lr / 4 of its mean over the window before, in every coordinate. The climb stops one
    window after the last start converges, or at ``max_steps``, and returns each start's average
    over the last two windows (Polyak-Ruppert), which averages out the draws rather than fitting
    one sample of them.

    Args:
        likelihood, sample_prior, starts, lower, upper, sum_lower, sum_upper, n_outer, n_inner,
        chunk_size: as for ``optimize_designs``; n_outer and n_inner are drawn anew every step.
        max_steps: Maximum gradient evaluations per start.
        lr: Initial per-coordinate step, in design units.

    Returns:
        designs (D, k), the averaged iterates; their mean PCE bound (D,) in nats over the averaged
        steps' fresh draws, evaluated at the iterates rather than at the average; and the number of
        steps after which each start converged (a list, None for a start that never did).
    """
    x = project_designs(starts, lower, upper, sum_lower, sum_upper)
    m, v = torch.zeros_like(x), torch.zeros_like(x)
    # beta2 is far below Adam's usual 0.999: a start near a bound can have a huge first gradient,
    # and a long memory of it keeps every later step tiny.
    beta1, beta2 = 0.9, 0.9
    iterates, bounds = [], []
    converged_at = [None] * len(x)
    window = CONVERGENCE_WINDOW
    for i in range(max_steps):
        outer = sample_prior(n_outer)
        inner = [sample_prior(min(chunk_size, n_inner - s)) for s in range(0, n_inner, chunk_size)]
        noise_seed = int(torch.randint(2**62, ()))
        x_g = x.detach().requires_grad_(True)
        bound = _nmc_bounds(likelihood, outer, inner, noise_seed, x_g)[0].mean(0)
        (grad,) = torch.autograd.grad(bound.sum(), x_g)
        # Adam's per-coordinate scaling would turn a gradient that raises every coordinate
        # (more of everything is better) into a move the sum bound projects away entirely, so it
        # works on the gradient's feasible part: the projected step's direction.
        grad = project_designs(x + 1e-3 * grad, lower, upper, sum_lower, sum_upper) - x
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad**2
        m_hat, v_hat = m / (1 - beta1 ** (i + 1)), v / (1 - beta2 ** (i + 1))
        step = lr / math.sqrt(1 + i / 10) * m_hat / (v_hat.sqrt() + 1e-12)
        iterates.append(x)
        bounds.append(bound.detach())
        n_steps = i + 1
        if n_steps >= 2 * window:
            last = torch.stack(iterates[-window:]).mean(0)
            previous = torch.stack(iterates[-2 * window : -window]).mean(0)
            settled = ((last - previous).abs() < lr / 4).all(-1).tolist()
            converged_at = [
                n_steps if at is None and ok else at for at, ok in zip(converged_at, settled)
            ]
        n_converged = sum(at is not None for at in converged_at)
        print(
            f"step {i}: mean PCE {bound.detach().mean() / math.log(2):.4f} bits (fresh draws), "
            f"max move {step.norm(dim=-1).max():.2e}, converged {n_converged}/{len(x)}",
            flush=True,
        )
        if n_converged == len(x) and n_steps >= max(converged_at) + window:
            break
        x = project_designs(x + step, lower, upper, sum_lower, sum_upper)
    # The region is convex, so the average of projected iterates is already inside it.
    designs = torch.stack(iterates[-2 * window :]).mean(0)
    return designs, torch.stack(bounds[-2 * window :]).mean(0), converged_at


# The swap check at the end of ``--optimize-design``: the transfers it tries, as fractions of the design's
# sum; the gain in bits that sends the climb back up, if it is also 3 standard errors; the gain in bits
# that the check must rule out, at 3 standard errors, to pass; and how often the climb restarts.
SWAP_SIZES = (0.02, 0.05, 0.1, 0.2, 0.4)
SWAP_MIN_GAIN = 1e-3
SWAP_MAX_HIDDEN_GAIN = 1e-2
SWAP_MAX_RESTARTS = 5


def swap_designs(design, lower, upper):
    """The designs one transfer away from ``design`` (k,): for every ordered pair of coordinates,
    each of ``SWAP_SIZES`` moved from one to the other, or as much as the bounds allow. Pairs with
    less room than the smallest size are left to the gradient. The sum does not change. Returns
    (n, k); n is 0 when nothing can move."""
    sizes = torch.tensor(SWAP_SIZES, dtype=design.dtype, device=design.device) * design.sum()
    swaps = []
    for i, j in itertools.permutations(range(len(design)), 2):
        room = torch.minimum(design[i] - lower[i], upper[j] - design[j])
        if room < sizes.min():
            continue
        for amount in torch.unique(sizes.clamp(max=room)):
            swap = design.clone()
            swap[i] -= amount
            swap[j] += amount
            swaps.append(swap)
    return torch.stack(swaps) if swaps else design.new_empty((0, len(design)))


def swap_check(likelihood, sample_prior, design, lower, upper, n_outer, n_inner, chunk_size):
    """Whether moving a finite amount between two coordinates of ``design`` (k,) raises its EIG
    (its lower bound, which the climb follows too).

    A climb follows the gradient, so it cannot see a gain that only a large enough move pays for.
    The design and its ``swap_designs`` are scored on the same fresh draws. A swap counts as better
    if its paired gain is above ``SWAP_MIN_GAIN`` and 3 standard errors. If none is, but the noise
    leaves room for a gain above ``SWAP_MAX_HIDDEN_GAIN`` (gain plus 3 standard errors), the check is
    inconclusive.

    Returns:
        dict: ``design``, ``n_swaps``, ``passed`` (no swap is better, and the noise hides none),
        ``inconclusive``, and one swap's design, paired gain and standard error in bits:
        ``best_swap``, ``gain``, ``gain_std`` (None without any swap). It is the largest gain among
        the better swaps, or among all when the check passed, or the swap that could be hiding the
        most when it is inconclusive.
    """
    swaps = swap_designs(design, lower, upper)
    check = {
        "design": design.tolist(),
        "n_swaps": len(swaps),
        "passed": True,
        "inconclusive": False,
    }
    if len(swaps) == 0:
        return {**check, "best_swap": None, "gain": None, "gain_std": None}
    with torch.no_grad():
        eig, _, _ = nmc_eig(
            likelihood, sample_prior, torch.cat([design[None], swaps]), n_outer, n_inner, chunk_size
        )
    diff = (eig[:, 1:] - eig[:, :1]) / math.log(2)
    gain, gain_std = diff.mean(0), diff.std(0) / math.sqrt(n_outer)
    better = (gain > SWAP_MIN_GAIN) & (gain > 3 * gain_std)
    highest = gain + 3 * gain_std
    found = bool(better.any())
    passed = not found and bool((highest <= SWAP_MAX_HIDDEN_GAIN).all())  # a NaN does not pass
    rank = gain.where(better, -torch.inf) if found else gain if passed else highest
    best = int(rank.argmax())
    return {
        **check,
        "passed": passed,
        "inconclusive": not found and not passed,
        "best_swap": swaps[best].tolist(),
        "gain": float(gain[best]),
        "gain_std": float(gain_std[best]),
    }


def design_region(design_args, device, provenance_path=None):
    """The region a design is optimized over: (lower, upper, sum_lower, sum_upper) from design_args.

    ``--optimize-design`` searches it, in ``nmc`` and in ``train``.

    ``lower`` and ``upper`` are per-dimension lists or one float for every dimension; a null sum
    bound is unbounded. ``nmc`` passes the pool's provenance, which records the bounds it was
    drawn from: optimizing over other bounds would compare the optimum against a pool from
    another region, so the two must agree.
    """
    missing = [
        k for k in ("labels", "lower", "upper", "sum_lower", "sum_upper") if k not in design_args
    ]
    if missing or design_args["upper"] is None:
        raise ValueError(
            f"Optimizing the design needs labels, lower, upper, sum_lower and sum_upper in design_args "
            f"(missing {missing or ['a value for upper']})"
        )
    k = len(design_args["labels"])
    lower, upper = (
        torch.as_tensor(design_args[b], dtype=torch.float64, device=device).expand(k).clone()
        for b in ("lower", "upper")
    )
    sum_lower = -math.inf if design_args["sum_lower"] is None else float(design_args["sum_lower"])
    sum_upper = math.inf if design_args["sum_upper"] is None else float(design_args["sum_upper"])
    if provenance_path is not None and os.path.exists(provenance_path):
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


PILOT_FRACTION = 0.1
PILOT_N_OUTER = 2000


def choose_n_outer_n_inner(likelihood, sample_prior, designs, budget, chunk_size):
    """Split ``budget`` = n_outer x n_inner draws by a pilot run on ``PILOT_FRACTION`` of it.

    The pilot draws ``PILOT_N_OUTER`` outer samples (fewer if the budget is small) and as many
    inner draws as its share allows, in at least 8 chunks, so the bias is measured from its
    nested subsets. ``nmc_allocation`` then splits the remaining budget: n_inner is its M*, kept
    at or above an eighth of the pilot's (below it the bias is extrapolated past what was
    measured), and n_outer gets the rest. The chunk size is capped at n_inner / 8 so the main run
    measures its own bias the same way.

    Returns:
        Dict with ``n_outer``, ``n_inner``, ``chunk_size``, ``pilot_n_outer``, ``pilot_n_inner``
        and ``pilot`` (the pilot's ``nmc_allocation``, in nats).
    """
    pilot_n_outer = min(PILOT_N_OUTER, int(math.sqrt(PILOT_FRACTION * budget / 8)))
    pilot_n_inner = int(PILOT_FRACTION * budget) // pilot_n_outer
    if pilot_n_inner < 8:
        raise ValueError(f"budget={budget:g} is too small for a pilot run")
    lower, upper, inner = nmc_eig(
        likelihood,
        sample_prior,
        designs,
        pilot_n_outer,
        pilot_n_inner,
        min(chunk_size, math.ceil(pilot_n_inner / 8)),
    )
    remaining = budget - pilot_n_outer * pilot_n_inner
    pilot = nmc_allocation(lower, upper, inner, remaining)
    n_inner = max(round(pilot["n_inner_opt"]), pilot_n_inner // 8)
    return {
        "n_outer": max(1, int(remaining // n_inner)),
        "n_inner": n_inner,
        "chunk_size": min(chunk_size, math.ceil(n_inner / 8)),
        "pilot_n_outer": pilot_n_outer,
        "pilot_n_inner": pilot_n_inner,
        "pilot": pilot,
    }


def _allocation_in_bits(allocation):
    """``nmc_allocation``'s output with its EIG-scale entries converted from nats to bits."""
    keys = ("sigma", "step", "step_se", "b_ess", "bias", "b", "rmse_opt")
    lists = ("drop_to_full", "drop_to_full_se")
    out = {k: v / math.log(2) if k in keys else v for k, v in allocation.items()}
    out.update({k: [v / math.log(2) for v in allocation[k]] for k in lists})
    return out


def _eig_columns(lower, upper):
    """eig_data's per-design entries from the bounds' per-draw terms (n_outer, D), in bits.

    ``eigs_avg`` and ``eigs_std`` are the names every experiment's eig_data and plots use for the EIG
    and its standard error: here the lower bound's.
    """
    root_n = math.sqrt(len(lower))
    return {
        "eigs_avg": lower.mean(0).tolist(),
        "eigs_std": (lower.std(0) / root_n).tolist(),
        "eigs_lower": lower.mean(0).tolist(),
        "eigs_upper": upper.mean(0).tolist(),
        "eigs_upper_std": (upper.std(0) / root_n).tolist(),
    }


def _design_eig(name, eigs, i):
    """``<name>_eig*`` entries: design ``i`` of ``_eig_columns``' output."""
    return {
        f"{name}_eig": eigs["eigs_avg"][i],
        f"{name}_eig_std": eigs["eigs_std"][i],
        f"{name}_eig_upper": eigs["eigs_upper"][i],
        f"{name}_eig_upper_std": eigs["eigs_upper_std"][i],
    }


def _bounds_text(name, entries):
    """``_design_eig``'s entries for the job log."""
    eig, std, upper, upper_std = (
        entries[f"{name}_eig{suffix}"] for suffix in ("", "_std", "_upper", "_upper_std")
    )
    return f"lower bound {eig:.4f} +/- {std:.4f}, upper bound {upper:.4f} +/- {upper_std:.4f} bits"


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
    parser.add_argument("--n-outer", type=int, default=None, help="Outer draws (default 2000)")
    parser.add_argument(
        "--n-inner",
        type=int,
        default=None,
        help=f"Inner draws (default 1000000, or {PROPOSAL_N_INNER} with --proposal-run)",
    )
    parser.add_argument(
        "--proposal-run",
        type=str,
        default=None,
        help="Training run whose flow q(theta | y, d) proposes the inner draws, weighted by "
        "prior / q (variational NMC), in place of prior draws",
    )
    parser.add_argument(
        "--proposal-step",
        type=str,
        default="last",
        help="Checkpoint of --proposal-run: a step (the nearest saved one is used) or 'last'",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Total draws n_outer x n_inner, in place of --n-outer/--n-inner: a pilot run on "
        f"{PILOT_FRACTION:.0%} of it measures the outer noise and inner bias, and the rest goes to "
        "the split that minimises the pool-mean EIG's error",
    )
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument(
        "--exclude-nominal",
        action="store_true",
        help="Leave the nominal design out of the pool (by default it is added, as in eval)",
    )
    parser.add_argument(
        "--optimize-design",
        action="store_true",
        help="Screen the pool, climb the PCE bound from its best design and well-separated good "
        "designs off the lower bounds, over design_args' lower/upper/sum bounds, and score the "
        "optimum and its starts on fresh draws with --n-inner; restart if moving a finite amount "
        "between two coordinates of the optimum is better",
    )
    parser.add_argument(
        "--optimize-starts",
        type=int,
        default=5,
        help="Starting designs: the pool's best, then the most widely separated of its better half",
    )
    parser.add_argument(
        "--optimize-n-inner",
        type=int,
        default=None,
        help="Inner draws for the pool screen and while optimizing (the final scoring uses "
        "--n-inner). Default: 25000 per climb step (with --optimize-method fixed, the screen's), "
        "and 100000 for the screen, or the chosen n_inner with --budget",
    )
    parser.add_argument(
        "--optimize-steps",
        type=int,
        default=None,
        help="Maximum ascent steps per start (default 200; 100 with --optimize-method fixed)",
    )
    parser.add_argument(
        "--optimize-method",
        choices=["fixed", "stochastic"],
        default="stochastic",
        help="stochastic: fresh draws every step, projected Adam until every start converges, "
        "and the last iterates averaged; fixed: one draw of theta and noise for the whole climb, with a line search "
        "(fewer steps, but the optimum carries that draw's error)",
    )
    parser.add_argument(
        "--optimize-n-outer",
        type=int,
        default=None,
        help="Outer draws per climb step (default 2000; n_outer with --optimize-method fixed, "
        "whose one draw sets the optimum's error)",
    )
    parser.add_argument(
        "--optimize-lr",
        type=float,
        default=0.02,
        help="Initial per-coordinate step, in design units, for --optimize-method stochastic",
    )
    args, _ = parser.parse_known_args()
    config = load_train_config(args.cosmo_exp, args.cosmo_model)
    add_config_args(parser, config, skip_keys={a.dest for a in parser._actions})
    args, unknown = parser.parse_known_args()
    if args.budget is not None and (args.n_outer is not None or args.n_inner is not None):
        raise ValueError("--budget chooses n_outer and n_inner; drop --n-outer/--n-inner")
    if args.proposal_run is not None and (args.budget is not None or args.optimize_design):
        raise ValueError(
            "--proposal-run scores the pool at --n-outer x --n-inner only; drop --budget and --optimize-design"
        )
    if args.optimize_steps is None:
        args.optimize_steps = 200 if args.optimize_method == "stochastic" else 100
    if args.budget is None:
        args.n_outer = 2000 if args.n_outer is None else args.n_outer
        if args.n_inner is None:
            args.n_inner = 1_000_000 if args.proposal_run is None else PROPOSAL_N_INNER
    run_args = finalize_train_run_args(vars(args), config, unknown_argv=unknown)
    # NMC scores the likelihood directly, so the flow's input transform (and the 1e7 prior
    # draws that build it) is never used, whatever train_args.yaml sets.
    run_args["transform_input"] = False
    device = run_args["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"--device {device} but torch sees no CUDA device (CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); pass --device cpu to run on CPU"
        )

    eig_method = "nmc" if args.proposal_run is None else "vnmc"
    mlflow.set_tracking_uri(os.environ["SCRATCH"] + f"/bedcosmo/{args.cosmo_exp}/mlruns")
    mlflow.set_experiment(run_args["mlflow_exp"])
    with mlflow.start_run(run_id=args.attach_run_id) as run:
        mlflow.set_tag("submit_status", "running")
        mlflow.set_tag("eig_method", eig_method)
        for key, value in run_args.items():
            mlflow.log_param(key, value)
        artifacts_dir = run.info.artifact_uri.removeprefix("file://")

        experiment = init_experiment(run, run_args, device=device)
        save_design_array(artifacts_dir, experiment.designs, run_args["design_args"])
        n_configured = len(experiment.designs)
        nominal_index = None if args.exclude_nominal else experiment.add_nominal_to_designs()
        # Every draw must be fresh: the prior-flow cache reshuffles and reuses 1e5 rows. Reused
        # rows put theta_0 itself among the inner draws, which caps the EIG at log2(rows) and
        # closes the bracket below the truth.
        experiment.prior_flow_use_cache = False
        if args.proposal_run is not None:
            step = args.proposal_step
            proposal, proposal_step = load_flow_proposal(
                args.proposal_run, int(step) if step.isdigit() else step, experiment
            )

        # With --optimize-design the pool only ranks the starts, and the starts are scored again on
        # fresh draws beside the optimum, so a full-precision pass over the pool is wasted.
        seed = run_args["pyro_seed"]
        if args.proposal_run is not None:
            # Training seeds with pyro_seed + rank, and submit.sh vnmc passes both jobs the same one.
            # The lower bound needs theta_0 that the flow was not trained on.
            seed += PROPOSAL_SEED_OFFSET
        torch.manual_seed(seed)
        pyro.set_rng_seed(seed)
        budget = None
        if args.budget is not None:
            budget = choose_n_outer_n_inner(
                experiment.likelihood,
                lambda n: _sample_prior(experiment, n),
                experiment.designs.to(torch.float64),
                args.budget,
                args.chunk_size,
            )
            args.n_outer, args.n_inner = budget["n_outer"], budget["n_inner"]
            args.chunk_size = budget["chunk_size"]
            budget["pilot"] = _allocation_in_bits(budget["pilot"])
            mlflow.log_params({"chosen_n_outer": args.n_outer, "chosen_n_inner": args.n_inner})
            p = budget["pilot"]
            print(
                f"Pilot ({budget['pilot_n_outer']} x {budget['pilot_n_inner']}): sigma "
                f"{p['sigma']:.3f} bits, inner bias {p['bias']:.5f} bits at "
                f"{budget['pilot_n_inner']} inner ({p['status']}). Chosen n_outer={args.n_outer}, "
                f"n_inner={args.n_inner}; predicted error {p['rmse_opt']:.4f} bits.",
                flush=True,
            )
        pool_n_inner = args.n_inner
        if args.optimize_design:
            if args.optimize_n_inner is not None:
                pool_n_inner = args.optimize_n_inner
            elif args.budget is None:
                pool_n_inner = 100_000
        print(
            f"{eig_method.upper()} EIG: {len(experiment.designs)} designs, n_outer={args.n_outer}, "
            f"n_inner={pool_n_inner}, device={device}",
            flush=True,
        )
        sampler = (experiment.likelihood, lambda n: _sample_prior(experiment, n))
        sizes = (args.n_outer, pool_n_inner, args.chunk_size)
        designs = experiment.designs.to(torch.float64)
        t0 = time.time()
        if args.proposal_run is None:
            with torch.no_grad():
                lower, upper, inner = nmc_eig(*sampler, designs, *sizes)
        else:
            lower, upper, inner = vnmc_eig(
                *sampler, experiment.prior_log_prob, proposal, designs, *sizes
            )
        runtime = time.time() - t0
        prediction_stats = experiment.prediction_stats()
        # Nested subsets of the inner sample exist only with two or more chunks.
        allocation = None
        if len(inner["upper_by_n_inner"]) >= 2:
            allocation = _allocation_in_bits(
                nmc_allocation(lower, upper, inner, args.n_outer * pool_n_inner)
            )

        proposal_stats = None
        if args.proposal_run is not None:
            ess = pool_n_inner / (1.0 + inner["cv2"])
            proposal_stats = {
                "run_id": args.proposal_run,
                "step": proposal_step,
                "ess_median": float(ess.median()),
                "frac_unresolved": float((ess < MIN_ESS).double().mean()),
            }

        # eig_data's EIGs are in bits, like the flow evaluator's.
        lower, upper = (t.cpu().numpy() / math.log(2) for t in (lower, upper))
        eigs = _eig_columns(lower, upper)
        best = int(np.argmax(eigs["eigs_avg"]))
        designs = experiment.designs.cpu().numpy()
        summary = {
            **_design_eig("optimal", eigs, best),
            "optimal_design": designs[best].tolist(),
        }
        optimized = None
        if args.optimize_design:
            region = design_region(
                run_args["design_args"], device, f"{artifacts_dir}/{DESIGN_PROVENANCE_ARTIFACT}"
            )
            picks = spread_starts(
                designs, lower.mean(0), region[0].cpu().numpy(), args.optimize_starts
            )
            starts = experiment.designs[torch.as_tensor(picks)].to(torch.float64)
            n_pool_starts = len(starts)

            def sample_prior(n):
                return _sample_prior(experiment, n)

            fixed = args.optimize_method == "fixed"
            if args.optimize_n_outer is None:
                args.optimize_n_outer = args.n_outer if fixed else 2000
            if args.optimize_n_inner is None:
                args.optimize_n_inner = pool_n_inner if fixed else 25_000
            print(
                f"Optimizing ({args.optimize_method}) from {len(starts)} pool designs over "
                f"{region}, {args.optimize_n_outer} x {args.optimize_n_inner} draws",
                flush=True,
            )

            def climb(starts):
                climb_args = (
                    experiment.likelihood,
                    sample_prior,
                    starts,
                    *region,
                    args.optimize_n_outer,
                    args.optimize_n_inner,
                    args.chunk_size,
                )
                if fixed:
                    found, _ = optimize_designs(*climb_args, max_steps=args.optimize_steps)
                    return found, []
                found, _, converged_at = optimize_designs_stochastic(
                    *climb_args, max_steps=args.optimize_steps, lr=args.optimize_lr
                )
                return found, converged_at

            t0 = time.time()
            found, converged_at = climb(starts)
            swap_checks = []
            while True:
                # Score the optimized designs and their starts on fresh draws: the optimization's
                # own draws flatter the optimum, and shared fresh draws pair the comparison.
                with torch.no_grad():
                    opt_lower, opt_upper, _ = nmc_eig(
                        experiment.likelihood,
                        sample_prior,
                        torch.cat([found, starts]),
                        args.n_outer,
                        args.n_inner,
                        args.chunk_size,
                    )
                i_found = int(opt_lower[:, : len(found)].mean(0).argmax())
                check = swap_check(
                    experiment.likelihood,
                    sample_prior,
                    found[i_found],
                    region[0],
                    region[1],
                    args.n_outer,
                    pool_n_inner,
                    args.chunk_size,
                )
                swap_checks.append(check)
                if check["passed"]:
                    print(f"Swap check passed: none of {check['n_swaps']} is better", flush=True)
                    break
                swap = (
                    f"{check['best_swap']}, {check['gain']:+.4f} +/- {check['gain_std']:.4f} bits"
                )
                if check["inconclusive"]:
                    print(
                        f"WARNING: swap check inconclusive: none of {check['n_swaps']} is measurably "
                        f"better, but the noise could hide a gain above {SWAP_MAX_HIDDEN_GAIN} bits: {swap}",
                        flush=True,
                    )
                    break
                if len(swap_checks) > SWAP_MAX_RESTARTS:
                    print(
                        f"WARNING: after {SWAP_MAX_RESTARTS} restarts a swap is still better than the "
                        f"optimized design: {swap}",
                        flush=True,
                    )
                    break
                print(f"Swap check found a better design, climbing from it: {swap}", flush=True)
                start = torch.tensor([check["best_swap"]], dtype=starts.dtype, device=starts.device)
                end, end_converged_at = climb(start)
                starts, found = torch.cat([starts, start]), torch.cat([found, end])
                converged_at += end_converged_at
            opt_runtime = time.time() - t0
            unconverged = [k for k, at in enumerate(converged_at) if at is None]
            if unconverged:
                print(
                    f"WARNING: starts {unconverged} had not converged after "
                    f"{args.optimize_steps} steps; raise --optimize-steps",
                    flush=True,
                )
            opt_lower, opt_upper = (t.cpu().numpy() / math.log(2) for t in (opt_lower, opt_upper))
            opt_eigs = _eig_columns(opt_lower, opt_upper)
            n_found = len(found)
            pool_starts = opt_lower[:, n_found : n_found + n_pool_starts]
            i_start = n_found + int(np.argmax(pool_starts.mean(0)))
            gain = opt_lower[:, i_found] - opt_lower[:, i_start]
            endpoint_spread = float((found.max(0).values - found.min(0).values).max())
            if endpoint_spread > 0.02:
                print(
                    f"WARNING: the starts ended up to {endpoint_spread:.3f} apart in a design "
                    "coordinate: a local optimum, a flat direction or an unfinished climb. Compare "
                    "eig_data's optimized designs and their EIGs",
                    flush=True,
                )
            optimized = {
                # The pool's starts, then the swaps the climb restarted from; designs[i] is where
                # starts[i] ended.
                "starts": starts.cpu().numpy().tolist(),
                "n_pool_starts": n_pool_starts,
                "designs": found.cpu().numpy().tolist(),
                # Fresh-draw scores of designs then starts, in bits.
                **opt_eigs,
                "optimal_design": found[i_found].cpu().numpy().tolist(),
                **_design_eig("optimal", opt_eigs, i_found),
                # Paired with the best pool start on the same draws.
                "gain_over_pool": float(gain.mean()),
                "gain_over_pool_std": float(gain.std() / math.sqrt(args.n_outer)),
                "lower": region[0].cpu().numpy().tolist(),
                "upper": region[1].cpu().numpy().tolist(),
                "sum_lower": region[2],
                "sum_upper": region[3],
                "method": args.optimize_method,
                "steps": args.optimize_steps,
                # Steps after which each start converged, None if it never did (stochastic only).
                "converged_at": None if fixed else converged_at,
                # One per scoring of the designs: the last one is on optimal_design.
                "swap_checks": swap_checks,
                # Largest difference between the starts' endpoints in any coordinate.
                "endpoint_spread": endpoint_spread,
                "n_outer": args.optimize_n_outer,
                "n_inner": args.optimize_n_inner,
                "score_n_inner": args.n_inner,
                "runtime_s": opt_runtime,
            }

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        eig_data = {
            "status": "complete",
            "eig_method": eig_method,
            "seed": seed,
            "n_outer": args.n_outer,
            "n_inner": pool_n_inner,
            "runtime_s": runtime,
            # Outer noise, inner bias and the MSE-optimal sizes at this run's budget (bits).
            "allocation": allocation,
            # With --proposal-run: the flow, its median effective number of inner draws, and the
            # fraction of (outer draw, design) pairs with fewer than MIN_ESS.
            "proposal": proposal_stats,
            # With --budget: the pilot's estimates and the n_outer, n_inner they chose.
            "budget": budget,
            # The experiment's checks on its own predictions, over the scoring of the pool.
            "prediction_stats": prediction_stats,
            "input_designs": designs.tolist(),
            "nominal_index": nominal_index,
            "nominal_added": len(designs) > n_configured,
            "eval_step": 0,
            # No training step: step_0 keeps the eig_data layout the comparison plots read.
            "step_0": {"variable": {**eigs, **summary}},
            **summary,
        }
        if nominal_index is not None:
            eig_data["nominal_design"] = designs[nominal_index].tolist()
            eig_data.update(_design_eig("nominal", eigs, nominal_index))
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
        if allocation is not None:
            fig = plot_nmc_allocation(allocation, args.n_outer, pool_n_inner, budget)
            fig.savefig(f"{artifacts_dir}/nmc_allocation_{stamp}.png", dpi=150)
            plt.close(fig)

        bracket = float(np.max(upper.mean(0) - lower.mean(0)))
        mlflow.log_metric("optimal_eig", summary["optimal_eig"])
        mlflow.log_metric("optimal_eig_upper", summary["optimal_eig_upper"])
        mlflow.log_metric("max_bracket_width", bracket)
        if prediction_stats:
            mlflow.log_metrics(prediction_stats)
        if nominal_index is not None:
            mlflow.log_metric("nominal_eig", eig_data["nominal_eig"])
            mlflow.log_metric("nominal_eig_upper", eig_data["nominal_eig_upper"])
        if proposal_stats is not None:
            mlflow.log_metric("frac_unresolved", proposal_stats["frac_unresolved"])
        print(f"Wrote {eig_path}")
        print(
            f"Runtime {runtime:.0f}s. Max PCE-NMC bracket {bracket:.4f} bits "
            f"(shrink it with --n-inner if it rivals the differences between designs)."
        )
        print(
            f"Optimal design by the lower bound {summary['optimal_design']}: "
            f"{_bounds_text('optimal', summary)}"
        )
        if nominal_index is not None:
            print(f"Nominal: {_bounds_text('nominal', eig_data)}")
        if optimized is not None:
            mlflow.log_metric("optimized_eig", optimized["optimal_eig"])
            mlflow.log_metric("optimized_eig_upper", optimized["optimal_eig_upper"])
            mlflow.log_metric("optimized_gain", optimized["gain_over_pool"])
            print(
                f"Optimized design {optimized['optimal_design']}: "
                f"{_bounds_text('optimal', optimized)}; "
                f"{optimized['gain_over_pool']:+.4f} +/- {optimized['gain_over_pool_std']:.4f} "
                f"over the best start (lower bounds, paired, fresh draws)"
            )
        a = allocation
        if a is None:
            print(
                "No inner-bias estimate: n_inner fits in one chunk, so there is no nested subset."
            )
        else:
            bias = (
                f"inner bias {a['bias']:.5f} bits"
                if a["status"] == "resolved"
                else f"inner bias below {a['bias']:.5f} bits (not resolved)"
            )
            fit = (
                ""
                if a["alpha_fit"] is None
                else f" Local rate from the last two drops: M^-{a['alpha_fit']:.2f} (noisy; "
                "well below 1 means the bias falls slower than 1/M and M* reads low)."
            )
            print(
                f"Pool-mean EIG: outer se {a['sigma'] / math.sqrt(args.n_outer):.4f} bits, {bias} "
                f"at n_inner={pool_n_inner}. For {a['budget']:.3g} draws the MSE-optimal split is "
                f"n_inner ~ {a['n_inner_opt']:.3g}, n_outer ~ {a['n_outer_opt']:.3g} (error "
                f"~{a['rmse_opt']:.4f} bits).{fit}"
            )
            mlflow.log_metric("n_inner_opt", a["n_inner_opt"])
        if proposal_stats is not None:
            print(
                f"Flow proposal ({args.proposal_run}, step {proposal_step}): median "
                f"{proposal_stats['ess_median']:.0f} effective draws of {pool_n_inner}; "
                f"{proposal_stats['frac_unresolved']:.1%} of (observation, design) pairs have fewer "
                f"than {MIN_ESS}, where the bounds rest on a few draws."
            )
        print("NMC EIG completed.")


if __name__ == "__main__":
    main()
