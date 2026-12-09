"""Visualize exact DESI activation-pattern probabilities before KDE smoothing."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def mask_statistics(fractions):
    """Count complete masks, active counts, and joint activation probabilities."""
    fractions = np.asarray(fractions)
    if (
        fractions.ndim != 2
        or not fractions.shape[0]
        or not fractions.shape[1]
        or not np.all(np.isfinite(fractions))
        or np.any(fractions < 0)
        or np.any(fractions.sum(axis=1) <= 0)
    ):
        raise ValueError("Expected finite nonnegative fraction rows with positive sums")
    active = fractions > 0
    masks, counts = np.unique(active, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    indicators = active.astype(float)
    return {
        "masks": masks[order],
        "counts": counts[order],
        "probabilities": counts[order] / len(active),
        "active_counts": np.bincount(active.sum(axis=1), minlength=active.shape[1] + 1)[1:],
        "coactivation": indicators.T @ indicators / len(active),
    }


def plot_distribution(fit_path, output_dir, top=20):
    if top < 1:
        raise ValueError("top must be positive")
    with np.load(fit_path) as saved:
        fractions = saved["training_rows"][:, :-2]
    stats = mask_statistics(fractions)
    masks, counts, probabilities = (stats[key] for key in ("masks", "counts", "probabilities"))
    n, k = fractions.shape
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"a{i + 1}" for i in range(k)]
    shown = min(top, len(masks))
    cmap = ListedColormap(["#e7ebef", "#177c80"])

    fig = plt.figure(figsize=(15, 10), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.8, 1], width_ratios=[1.1, 1.1, 1.25])
    mask_ax = fig.add_subplot(grid[0, 0])
    bar_ax = fig.add_subplot(grid[0, 1])
    cumulative_ax = fig.add_subplot(grid[0, 2])
    count_ax = fig.add_subplot(grid[1, 0])
    marginal_ax = fig.add_subplot(grid[1, 1])
    pair_ax = fig.add_subplot(grid[1, 2])

    mask_ax.imshow(masks[:shown], cmap=cmap, vmin=0, vmax=1, aspect="auto")
    mask_ax.set(
        xticks=range(k),
        xticklabels=labels,
        yticks=range(shown),
        yticklabels=np.arange(1, shown + 1),
        ylabel="Mask rank (most frequent first)",
        title="Most common masks\nTeal = active; gray = exactly zero",
    )
    mask_ax.tick_params(axis="both", length=0)
    bar_ax.barh(np.arange(shown), 100 * probabilities[:shown], color="#177c80")
    bar_ax.set(
        ylim=(shown - 0.5, -0.5),
        yticks=[],
        xlabel="Fraction of all DESI galaxies (%)",
        title=f"Top {shown}: {100 * probabilities[:shown].sum():.1f}% of galaxies",
    )
    bar_ax.set_xlim(0, probabilities[0] * 125)
    for row, (p, count) in enumerate(zip(probabilities[:shown], counts[:shown])):
        bar_ax.text(100 * p + 0.15, row, f"{100 * p:.2f}% ({count:,})", va="center", fontsize=8)

    ranks = np.arange(1, len(masks) + 1)
    cumulative_ax.plot(ranks, 100 * np.cumsum(probabilities), color="#177c80", lw=2)
    cumulative_ax.axvline(shown, color="0.6", ls=":")
    cumulative_ax.set(
        xlabel="Number of most frequent masks included",
        ylabel="Cumulative fraction of galaxies (%)",
        ylim=(0, 102),
        title=f"All {len(masks)} observed masks are retained",
    )
    cumulative_ax.grid(alpha=0.2)

    active_probability = stats["active_counts"] / n
    count_ax.bar(np.arange(1, k + 1), 100 * active_probability, color="#466b9e")
    count_ax.set(
        xticks=range(1, k + 1),
        xlabel="Number of active templates, m",
        ylabel="Galaxies (%)",
        title="How many templates are used?",
    )
    count_ax.set_ylim(0, max(active_probability) * 120)
    for m, p in enumerate(active_probability, 1):
        count_ax.text(m, 100 * p + 0.4, f"{100 * p:.1f}", ha="center", fontsize=8)

    marginals = np.diag(stats["coactivation"])
    marginal_ax.bar(labels, 100 * marginals, color="#177c80", label="Active")
    marginal_ax.bar(
        labels, 100 * (1 - marginals), bottom=100 * marginals, color="#e7ebef", label="Exactly zero"
    )
    marginal_ax.set(ylim=(0, 100), ylabel="Galaxies (%)", title="Activation of each template")
    marginal_ax.legend(loc="lower left", fontsize=8)
    im = pair_ax.imshow(100 * stats["coactivation"], vmin=0, vmax=100, cmap="YlGnBu")
    pair_ax.set(
        xticks=range(k),
        yticks=range(k),
        xticklabels=labels,
        yticklabels=labels,
        title="Both templates active: P(Mj=1, Mk=1)",
    )
    fig.colorbar(im, ax=pair_ax, label="Galaxies (%)", shrink=0.85)
    fig.suptitle(
        f"DESI empirical mask distribution | {n:,} galaxies | {k} templates\n"
        "Exact fitted-row counts before KDE or NF smoothing",
        fontsize=16,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"mask_distribution.{suffix}", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, max(8, len(masks) * 0.14)), layout="constrained")
    ax.imshow(masks, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set(
        xticks=range(k),
        xticklabels=labels,
        yticks=range(len(masks)),
        yticklabels=[
            f"{i+1}: {count:,} ({100*p:.3f}%)"
            for i, (count, p) in enumerate(zip(counts, probabilities))
        ],
        title="All observed masks, ranked by empirical probability\nTeal = active; gray = zero",
    )
    ax.tick_params(axis="y", labelsize=6, length=0)
    fig.savefig(output_dir / "all_masks.png", dpi=180)
    plt.close(fig)
    with (output_dir / "mask_probabilities.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", *labels, "active_count", "galaxies", "probability"])
        for rank, (mask, count, probability) in enumerate(zip(masks, counts, probabilities), 1):
            writer.writerow([rank, *mask.astype(int), mask.sum(), count, probability])
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True, help="Saved joint_kde_fit.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    plot_distribution(args.fit, args.output_dir, args.top)
