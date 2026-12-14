"""Generate explicit num_visits design points with a fixed total-visit budget.

Every grid point within the per-band bounds and on the nominal visit budget
is included. If no step is specified, try successively finer whole-visit steps
until the grid meets the requested minimum size. Use ``--exact-target`` to
subsample the grid to the target size.

``--bands`` picks the filters (default all six). The budget is the nominal total
of those bands, and every band uses the same fractional range relative to its
LSST nominal visit count, so all filters appear on comparable footing in
ratio-to-nominal plots.

Example::

    python -m bedcosmo.num_visits.design --bands gri --n-target 100

Output is a design directory ``$SCRATCH/bedcosmo/num_visits/designs/<name>/``
(``--designs-dir``) holding ``designs.npz`` (visits + band labels), its plot
``designs.png`` and ``provenance.json`` (command, args, git commit, bounds,
checksum). Point a design_args YAML's ``input_path`` at the directory, or pass
``--design-input-path <dir>`` at submission; embedded labels set the experiment
bands, so a separate ``--design-labels`` is not required.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from datetime import datetime
from functools import partial
from typing import Iterator, Sequence

import numpy as np

from bedcosmo.artifacts import DESIGN_PLOT_FILENAME
from bedcosmo.design_cli import print_design_arguments, write_design_pool
from bedcosmo.num_visits.experiment import fiducial_nvisits

BANDS = list(fiducial_nvisits)
UNIT = 10
DEFAULT_N_TARGET = 100


def _round_to_unit(value: float) -> int:
    return int(max(UNIT, round(value / UNIT) * UNIT))


def nominal_visits(bands: Sequence[str]) -> np.ndarray:
    """LSST nominal visit counts for ``bands``, in the given order."""
    unknown = [b for b in bands if b not in fiducial_nvisits]
    if unknown:
        raise ValueError(f"Unknown bands {unknown}; choose from {BANDS}")
    if len(set(bands)) != len(bands):
        raise ValueError(f"Duplicate bands in {list(bands)}")
    if not bands:
        raise ValueError("At least one band is required")
    return np.array([fiducial_nvisits[b] for b in bands], dtype=np.int64)


def ratio_bounds(
    nominal: np.ndarray, ratio_min: float, ratio_max: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band visit floors and caps from uniform ratio limits."""
    lower = np.array([_round_to_unit(n * ratio_min) for n in nominal], dtype=np.int64)
    upper = np.array([_round_to_unit(n * ratio_max) for n in nominal], dtype=np.int64)
    return lower, upper


def _enumerate_grid(
    nominal: np.ndarray, lower: np.ndarray, upper: np.ndarray, step: int
) -> np.ndarray:
    # Offset each axis from nominal so the nominal allocation belongs to every grid.
    min_units = [-((int(n) - int(lo)) // step) for n, lo in zip(nominal, lower)]
    max_units = [(int(hi) - int(n)) // step for n, hi in zip(nominal, upper)]
    min_remaining = [sum(min_units[i:]) for i in range(len(nominal) + 1)]
    max_remaining = [sum(max_units[i:]) for i in range(len(nominal) + 1)]

    def allocations(column: int, remaining: int) -> Iterator[tuple[int, ...]]:
        if column == len(nominal) - 1:
            yield (remaining,)
            return

        # Every integer between the remaining bands' minimum and maximum is reachable.
        first = max(min_units[column], remaining - max_remaining[column + 1])
        last = min(max_units[column], remaining - min_remaining[column + 1])
        for units in range(first, last + 1):
            for tail in allocations(column + 1, remaining - units):
                yield (units, *tail)

    offsets = np.array(list(allocations(0, 0)), dtype=np.int64)
    return (nominal + step * offsets).astype(np.float64)


def _generate_grid(
    nominal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_target: int | None,
    design_step: int | None,
    exact_target: bool,
    seed: int,
) -> tuple[np.ndarray, int]:
    if np.any(lower > nominal) or np.any(upper < nominal):
        raise ValueError("The rounded ratio bounds must include the nominal visits in every band.")
    if n_target is not None and n_target < 1:
        raise ValueError("n_target must be a positive integer.")
    if design_step is not None and design_step < 1:
        raise ValueError("design_step must be a positive whole number of visits.")
    if exact_target and n_target is None:
        raise ValueError("--exact-target requires --n-target.")
    if n_target is None and design_step is None:
        n_target = DEFAULT_N_TARGET

    steps = (design_step,) if design_step is not None else range(UNIT, 0, -1)
    for step in steps:
        visits = _enumerate_grid(nominal, lower, upper, step)
        if n_target is None or len(visits) >= n_target:
            break
    else:
        raise ValueError(
            f"The {step}-visit grid has only {len(visits)} feasible designs (target {n_target}). "
            "Widen the ratio bounds or lower the target."
        )

    if exact_target and n_target is not None and len(visits) > n_target:
        nominal_row = np.flatnonzero(np.all(visits == nominal, axis=1))[0]
        other_rows = np.delete(np.arange(len(visits)), nominal_row)
        picked = np.random.default_rng(seed).choice(other_rows, size=n_target - 1, replace=False)
        visits = visits[np.sort(np.append(picked, nominal_row))]
    return visits, step


def generate_designs(
    bands: Sequence[str] = BANDS,
    n_target: int | None = None,
    ratio_min: float = 0.75,
    ratio_max: float = 1.25,
    seed: int = 0,
    *,
    design_step: int | None = None,
    exact_target: bool = False,
) -> np.ndarray:
    """Build fixed-budget designs on a whole-visit grid that includes nominal."""
    nominal = nominal_visits(bands)
    lower, upper = ratio_bounds(nominal, ratio_min, ratio_max)
    visits, _ = _generate_grid(nominal, lower, upper, n_target, design_step, exact_target, seed)
    return visits


def plot_designs(
    visits: np.ndarray,
    bands: Sequence[str],
    out_path: str,
    ratio_min: float = 0.75,
    ratio_max: float = 1.25,
    cmap: str = "viridis",
    color_dim: int = 0,
) -> None:
    """Parallel-coordinates view of the design space."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    n_designs, n_dims = visits.shape
    x = np.arange(n_dims)
    nominal = nominal_visits(bands)
    cap = ratio_bounds(nominal, ratio_min, ratio_max)[1].astype(float)

    fig, ax = plt.subplots(figsize=(10, 6))
    norm = visits / cap[None, :]

    color_vals = visits[:, color_dim]
    cmin, cmax = color_vals.min(), color_vals.max()
    colormap = plt.get_cmap(cmap)
    colors = colormap((color_vals - cmin) / (cmax - cmin + 1e-10))

    lines = np.stack([np.broadcast_to(x, norm.shape), norm], axis=-1)
    ax.add_collection(LineCollection(lines, colors=colors, alpha=0.45, linewidths=0.8, zorder=1))
    ax.set_xlim(-0.05 * n_dims, n_dims - 1 + 0.05 * n_dims)

    ax.plot(x, nominal / cap, color="black", linewidth=2.5, marker="o", label="Nominal", zorder=3)
    ax.plot(x, np.ones(n_dims), color="0.6", linewidth=1.0, linestyle="--", label=f"{ratio_max:.2f}x nominal", zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([f"${b}$" for b in bands], fontsize=13)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel(f"visits / ({ratio_max:.2f}x nominal)", fontsize=12)
    for xi in range(n_dims):
        ax.axvline(xi, color="0.85", linewidth=0.8, zorder=0)

    ax.set_title(
        f"NumVisits design space: {n_designs} designs, all summing to {int(nominal.sum())} visits",
        fontsize=13,
    )
    ax.legend(loc="upper right", fontsize=10)

    sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=cmin, vmax=cmax))
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label(f"${bands[color_dim]}$ visits", fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _designs_dir() -> str:
    scratch = os.environ.get("SCRATCH", os.path.join(os.path.expanduser("~"), "scratch"))
    return os.path.join(scratch, "bedcosmo", "num_visits", "designs")


def main(argv: list[str] | None = None) -> np.ndarray:
    parser = argparse.ArgumentParser(description="Generate num_visits design arrays.")
    parser.add_argument(
        "--bands", default="".join(BANDS),
        help=f"Filters to vary, in design-column order (default: {''.join(BANDS)}; e.g. gri)",
    )
    parser.add_argument(
        "--name", default=None,
        help="Names the design dir <name>/ (default: <bands>_<n>_<YYYYMMDD_HHMMSS>); "
             "asks before replacing an existing design dir",
    )
    parser.add_argument(
        "--designs-dir", default=None,
        help="Parent dir for the <name>/ design dir (default: $SCRATCH/bedcosmo/num_visits/designs)",
    )
    parser.add_argument(
        "--n-target", type=int,
        help=f"Minimum number of designs (default: {DEFAULT_N_TARGET} when --design-step is omitted)",
    )
    parser.add_argument(
        "--design-step", type=int,
        help="Fixed whole-visit grid step (default: try steps from 10 down to 1)",
    )
    parser.add_argument(
        "--exact-target", action="store_true",
        help="Keep exactly --n-target designs, including nominal",
    )
    parser.add_argument("--ratio-min", type=float, default=0.75, help="Lower ratio limit (all bands)")
    parser.add_argument("--ratio-max", type=float, default=1.25, help="Upper ratio limit (all bands)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for --exact-target")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)

    designs_dir = args.designs_dir or _designs_dir()
    target = args.n_target
    if target is None and args.design_step is None and not args.exact_target:
        target = DEFAULT_N_TARGET
    settings = {
        **vars(args),
        "name": args.name or "automatic (<bands>_<n>_<YYYYMMDD_HHMMSS>)",
        "designs_dir": designs_dir,
        "n_target": target if target is not None else "none",
        "design_step": (
            args.design_step if args.design_step is not None else f"automatic ({UNIT} down to 1)"
        ),
    }
    print_design_arguments(settings)

    bands = list(args.bands)
    nominal = nominal_visits(bands)
    budget = int(nominal.sum())

    lower, upper = ratio_bounds(nominal, args.ratio_min, args.ratio_max)
    print(f"bands: {bands}  nominal: {nominal.tolist()}")
    configured_bounds = ", ".join(
        f"{band} {floor}–{cap}" for band, floor, cap in zip(bands, lower, upper)
    )
    print(f"Configured per-band bounds: {configured_bounds}", flush=True)
    try:
        visits, step = _generate_grid(
            nominal, lower, upper, target, args.design_step, args.exact_target, args.seed
        )
    except ValueError as error:
        parser.error(str(error))

    name = args.name or (
        f"{''.join(bands)}_{visits.shape[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    provenance = {
        "generator": "bedcosmo.num_visits.design",
        "command": f"python -m bedcosmo.num_visits.design {shlex.join(argv)}".rstrip(),
        "args": vars(args),
        "labels": bands,
        "nominal": nominal.tolist(),
        "budget": budget,
        "design_step": step,
        "lower": lower.tolist(),
        "upper": upper.tolist(),
    }

    design_dir = write_design_pool(
        parser, designs_dir, name, visits, provenance,
        plot=partial(plot_designs, visits, bands, ratio_min=args.ratio_min, ratio_max=args.ratio_max),
    )
    if design_dir is None:
        parser.exit()

    print(f"wrote {visits.shape[0]} designs on a {step}-visit grid -> {design_dir}")
    print(f"all sum to {budget}: {bool(np.all(visits.sum(1) == budget))}")
    observed_min = visits.min(axis=0).astype(int)
    observed_max = visits.max(axis=0).astype(int)
    observed_ranges = ", ".join(
        f"{band} {minimum}–{maximum}" for band, minimum, maximum in zip(bands, observed_min, observed_max)
    )
    print(f"Observed per-band ranges: {observed_ranges}")
    print("nominal present:", any(np.all(visits == nominal, axis=1)))

    print(f"wrote design-space plot -> {design_dir / DESIGN_PLOT_FILENAME}")
    print(f"\ntrain with: --design-input-path {design_dir}")
    return visits


if __name__ == "__main__":
    main()
