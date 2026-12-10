"""Split the EIG that the cosmology-dependent emulator covariance adds into error volume and theta-dependence.

``emulator_covariance: cosmology`` gives each design more EIG than ``fiducial``. Two things differ
between the two covariances: the average size of the errors over the prior, and the covariance's
variation with theta, which the likelihood then counts as information (Carron 2013). A volume
offset per design separates them,

    Delta(d) = E_theta[1/2 log det C_cos(theta, d)] - 1/2 log det C_fid(d)   (n data rows),

and two more covariances with that volume swapped in:

    matched  C_fid(d) * exp(2 Delta(d) / n)      fixed in theta, the cosmology covariance's mean volume
    scaled   C_cos(theta, d) * exp(-2 Delta(d) / n)   theta-dependent, the fiducial volume

All four NMC/PCE runs share the outer draws, the noise and the inner draws (``bedcosmo.nmc``), so
per-design differences carry little Monte Carlo noise. The gain EIG_cos - EIG_fid splits two ways,
which should roughly agree:

    volume first:  (matched - fiducial) + (cosmology - matched)
    theta first:   (scaled - fiducial) + (cosmology - scaled)

Delta is estimated on the outer draws, so the matched covariance's volume equals the cosmology
covariance's mean volume over exactly those draws.

Example::

    python -m bedcosmo.num_tracers.covariance_split <run_id> \\
        $SCRATCH/bedcosmo/num_tracers/offline/<name>/covariance_split.npz --exclude-nominal
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pyro
import torch

from bedcosmo.nmc import _log_det, _sample_prior, nmc_eig
from bedcosmo.util import get_run, init_experiment

RUNS = ("fiducial", "matched", "cosmology", "scaled")


def volume_offset(fiducial, cosmology, parameters, designs):
    """Delta(d) in nats, (D,): the cosmology covariance's mean half log det over the parameter
    draws {name: (M, 1)} minus the fiducial covariance's. ``designs`` is (D, n_design_dims)."""
    halves = []
    for likelihood in (fiducial, cosmology):
        _, cov = likelihood(
            {k: v.unsqueeze(1) for k, v in parameters.items()}, designs.unsqueeze(0)
        )
        cov = cov.reshape((1,) * (4 - cov.dim()) + cov.shape)  # (1 or M, D, n, n)
        halves.append(_log_det(torch.linalg.cholesky(cov)).mean(0))
    return halves[1] - halves[0]


def scale_covariance(likelihood, log_scale):
    """``likelihood`` with design d's covariance multiplied by exp(log_scale[d])."""

    def scaled(parameters, designs):
        mean, cov = likelihood(parameters, designs)
        return mean, cov * log_scale.exp().view(-1, 1, 1)

    return scaled


def covariance_split(
    fiducial, cosmology, sample_prior, designs, n_outer, n_inner, chunk_size, seed, runs=RUNS
):
    """Paired NMC/PCE EIG of the runs in ``runs`` (a subset of RUNS).

    Args:
        fiducial, cosmology: ``likelihood(parameters, designs) -> (mean, covariance)`` with the
            theta-independent and theta-dependent covariance; the same mean.
        sample_prior: ``sample_prior(n) -> {name: (n, 1)}``.
        designs: (D, n_design_dims) design pool.
        n_outer, n_inner, chunk_size: as in ``bedcosmo.nmc.nmc_eig``.
        seed: Reset before every run, so all runs see the same draws.

    Returns:
        ``{"offset": Delta (D,) nats, run: (lower, upper)}``, each bound (n_outer, D) in nats.
    """
    unknown = sorted(set(runs) - set(RUNS))
    if unknown:
        raise ValueError(f"Unknown runs {unknown}; choose from {list(RUNS)}")

    def reseed():
        torch.manual_seed(seed)
        pyro.set_rng_seed(seed)

    reseed()
    # nmc_eig draws its outer parameters first, so these are the draws every run sees.
    outer = sample_prior(n_outer)
    offset = volume_offset(fiducial, cosmology, outer, designs)
    n_data = fiducial({k: v[:1] for k, v in outer.items()}, designs[:1])[0].shape[-1]
    likelihoods = {
        "fiducial": fiducial,
        "matched": scale_covariance(fiducial, 2 * offset / n_data),
        "cosmology": cosmology,
        "scaled": scale_covariance(cosmology, -2 * offset / n_data),
    }
    out = {"offset": offset}
    for name in runs:
        reseed()
        out[name] = nmc_eig(likelihoods[name], sample_prior, designs, n_outer, n_inner, chunk_size)[
            :2
        ]
        print(
            f"{name}: pool-mean EIG {0.5 * (out[name][0] + out[name][1]).mean() / math.log(2):.3f} bits",
            flush=True,
        )
    return out


def summarize(eig):
    """Pool means of the runs in ``eig`` ({run: (D,) per-design EIG, bits}) and of the gain's pieces."""
    lines = [f"{name:>9}: {eig[name].mean():.3f} bits" for name in RUNS if name in eig]

    def gain(a, b):
        return (eig[b] - eig[a]).mean()

    if {"fiducial", "cosmology"} <= set(eig):
        lines.append(f"cosmology - fiducial: {gain('fiducial', 'cosmology'):+.3f} bits")
    if {"fiducial", "matched", "cosmology"} <= set(eig):
        lines.append(
            f"volume first: volume {gain('fiducial', 'matched'):+.3f}, "
            f"theta-dependence {gain('matched', 'cosmology'):+.3f} bits"
        )
    if {"fiducial", "scaled", "cosmology"} <= set(eig):
        lines.append(
            f"theta first: theta-dependence {gain('fiducial', 'scaled'):+.3f}, "
            f"volume {gain('scaled', 'cosmology'):+.3f} bits"
        )
    return "\n".join(lines)


def main():
    torch.set_default_dtype(torch.float64)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id", help="num_tracers run whose arguments define the experiment")
    parser.add_argument("out", type=Path, help="Output .npz")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--n-outer", type=int, default=2000)
    parser.add_argument("--n-inner", type=int, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude-nominal", action="store_true", help="Leave the nominal design out of the pool"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"--device {args.device} but torch sees no CUDA device (CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); pass --device cpu to run on CPU"
        )

    run_obj, run_args, _ = get_run(args.run_id, "num_tracers")
    if run_args.get("likelihood_mode") != "emulator":
        raise ValueError(
            f"Run {args.run_id} has likelihood_mode={run_args.get('likelihood_mode')!r}; "
            "the covariance split needs the emulator likelihood"
        )
    experiments = {}
    for cov in ("fiducial", "cosmology"):
        experiment = init_experiment(
            run_obj, {**run_args, "emulator_covariance": cov}, device=args.device
        )
        experiment.prior_flow_use_cache = False  # every inner draw fresh, as in bedcosmo.nmc
        nominal_index = None if args.exclude_nominal else experiment.add_nominal_to_designs()
        experiments[cov] = experiment
    designs = experiments["fiducial"].designs.to(torch.float64)
    if not torch.equal(designs, experiments["cosmology"].designs.to(torch.float64)):
        raise RuntimeError("The fiducial and cosmology experiments built different design pools")

    with torch.no_grad():
        out = covariance_split(
            experiments["fiducial"].likelihood,
            experiments["cosmology"].likelihood,
            lambda n: _sample_prior(experiments["fiducial"], n),
            designs,
            args.n_outer,
            args.n_inner,
            args.chunk_size,
            args.seed,
            args.runs,
        )

    bits = math.log(2)
    arrays = {
        "designs": designs.cpu().numpy(),
        "offset_bits": out["offset"].cpu().numpy() / bits,
        "nominal_index": -1 if nominal_index is None else nominal_index,
    }
    eig = {}
    for name in args.runs:
        lower, upper = (t.cpu().numpy() / bits for t in out[name])
        arrays[f"{name}_lower"], arrays[f"{name}_upper"] = lower, upper
        eig[name] = 0.5 * (lower + upper).mean(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"Wrote {args.out}. Volume offset {arrays['offset_bits'].mean():.3f} bits on average.")
    print(summarize(eig))


if __name__ == "__main__":
    main()
