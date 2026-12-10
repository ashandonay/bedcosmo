"""Fixed-budget NMC error budget from a sweep of nmc runs over n_inner (see plot_nmc_sweep).

    python scripts/plot_nmc_sweep.py --budget 2e9 --out rmse_vs_M.png \
        --group base RUN_DIR [RUN_DIR ...] --group base_omegak_w_wa RUN_DIR [...]

RUN_DIR is an nmc run's MLflow run directory or its artifacts directory.
"""

import argparse

from bedcosmo.plotting import plot_nmc_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=float, required=True, help="T = n_outer x n_inner")
    parser.add_argument(
        "--group",
        nargs="+",
        action="append",
        required=True,
        metavar=("LABEL", "RUN_DIR"),
        help="a label, then its run directories",
    )
    parser.add_argument("--out", required=True, help="output image path")
    args = parser.parse_args()
    groups = {}
    for label, *paths in args.group:
        if not paths:
            parser.error(f"--group {label} has no run directories")
        groups[label] = paths
    plot_nmc_sweep(groups, args.budget).savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
