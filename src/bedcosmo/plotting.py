import sys
import os
import io
import contextlib
from collections.abc import Mapping

import torch
import pyro
import mlflow
from mlflow.tracking import MlflowClient
import getdist
import numpy as np
from getdist import plots
from bedcosmo.util import (
    get_runs_data, init_experiment, load_model, auto_seed, convert_color,
    load_nominal_samples, get_contour_area, parse_mlflow_params, sort_key_for_group_tuple,
    GETDIST_SETTINGS, restrict_mcsamples, sample_nf, ReferenceChain, GETDIST_CHAIN_SETTINGS,
    getdist_settings_for,
    nf_posterior_entries, validate_display, NF_SERIES_COLORS, NF_SERIES_LABELS,
    NF_SERIES_LINE_STYLES,
)
from bedcosmo.artifacts import (
    load_designs_array,
    load_eig_data_file,
    load_posterior_samples_file,
    resolve_eig_step,
    parse_eig_for_posterior,
    read_design_pool_labels,
    resolve_design_input_path,
    nominal_grid_eig,
    nominal_value,
    added_nominal_row,
    _eig_data_has_variable_eigs,
    _eig_data_has_marginal_eigs,
)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import Patch, Rectangle
from scipy.spatial import ConvexHull
from scipy.interpolate import griddata
import matplotlib.colors
import matplotlib.tri
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import warnings
from datetime import datetime
from bedcosmo.pyro_oed_src import posterior_loss
import json
import yaml
from IPython.display import display
import glob as glob_module
import traceback


home_dir = os.environ["HOME"]
try:
    from desi_y1_plotting import KP7StylePaper
    style = KP7StylePaper()
except ImportError:
    KP7StylePaper = None
    style = None

# Disable LaTeX rendering globally to avoid "latex could not be found" errors
# This overrides any LaTeX settings that might be set by the style object
plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'Times', 'serif']

# Contour alpha for prior overlays in posterior triangle plots.
PRIOR_CONTOUR_ALPHA = 0.4


def getdist_view_ranges(samples):
    """``{param: (lo, hi)}``: GetDist's default axis range, unioned over ``samples``.

    GetDist sets each range from the 0.1%/99.9% quantiles plus a smoothing pad,
    so isolated outliers do not stretch it. ``samples`` share param names.
    """
    if not samples:
        return {}
    ranges = {}
    for p in samples[0].paramNames.list():
        bounds = [s.get1DDensity(p).bounds() for s in samples]
        ranges[p] = (min(b[0] for b in bounds), max(b[1] for b in bounds))
    return ranges


def _window_log_scale(lo, hi):
    """``(forward, inverse)`` for a matplotlib ``"function"`` scale around a window.

    Coordinates are in window half-widths from its centre: linear inside
    ``[lo, hi]`` (mapped to [-1, 1]) and ``1 + ln|u|`` beyond, so far outliers
    stay on-axis without squashing the window. The natural log matches the
    linear part's slope at the window edge, so bins even on this scale do not
    jump in width there; they widen smoothly (in proportion to |u|) outside.
    """
    centre, half = (lo + hi) / 2, (hi - lo) / 2

    def forward(x):
        u = (np.asarray(x, dtype=float) - centre) / half
        a = np.abs(u)
        return np.where(a <= 1, u, np.sign(u) * (1 + np.log(np.maximum(a, 1))))

    def inverse(y):
        y = np.asarray(y, dtype=float)
        a = np.abs(y)
        return centre + half * np.where(a <= 1, y, np.sign(y) * np.exp(np.maximum(a, 1) - 1))

    return forward, inverse


def _window_log_ticks(lo, hi, vmin, vmax, min_gap):
    """Ticks for ``_window_log_scale(lo, hi)`` within ``[vmin, vmax]``.

    Round values inside the window, then about one per decade outside (1
    significant figure), dropping any closer than ``min_gap`` (fraction of the
    axis) to a kept tick so labels never overlap.
    """
    forward, _ = _window_log_scale(lo, hi)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    min_gap = min_gap * (forward(vmax) - forward(vmin))
    candidates = [t for t in MaxNLocator(nbins=3).tick_values(lo, hi) if lo <= t <= hi]
    for k in range(1, 12):
        candidates += [float(f"{centre + sign * half * 10**k:.1g}") for sign in (-1, 1)]
    ticks = []
    for t in candidates:
        if vmin <= t <= vmax and all(abs(forward(t) - forward(u)) >= min_gap for u in ticks):
            ticks.append(t)
    return sorted(ticks)


def split_param_pair(pair_name, names):
    """``(p1, p2)`` with ``f"{p1}_{p2}" == pair_name``, both in ``names``.

    Area metrics are logged as ``nominal_area_avg_{p1}_{p2}``, and names like
    ``omega_cdm`` contain underscores, so the pair can only be recovered against the
    known parameter names.
    """
    matches = [(a, b) for a in names for b in names if f"{a}_{b}" == pair_name]
    if len(matches) != 1:
        raise ValueError(f"Cannot split {pair_name!r} into two of {list(names)}: matches {matches}")
    return matches[0]


def triangle_font_sizes(width_inch, n_params):
    """``(axis, title, legend)`` font sizes for an ``n_params`` triangle ``width_inch`` wide."""
    axis = max(9, min(22, width_inch * (0.3 + 0.5 * np.sqrt(n_params))))
    base = max(6, min(18, width_inch * (0.2 + 0.42 * np.sqrt(n_params))))
    if n_params == 1:
        base = max(base, 12)
    legend = base * 0.65
    if n_params == 1:
        legend = max(legend, 10)
    elif n_params == 2:
        legend = max(legend * 1.25, 12)
    return axis, base * 1.15, legend


def _in_window_levels(levels, in_window, label):
    """Contour levels as fractions of the in-window samples, so each contour
    encloses ``levels`` of *all* samples.

    Contours are smoothed from in-window samples only; every masked sample lies
    outside the window and so outside every contour, so enclosing ``L / f`` of the
    in-window mass (``f`` = in-window fraction) encloses exactly ``L`` of the total.
    """
    frac = float(np.mean(in_window))
    adjusted = [float(level) / frac for level in levels]
    if max(adjusted) >= 1:
        raise ValueError(
            f"Cannot draw a {max(levels):.0%} contour of all samples of {label!r}: only "
            f"{frac:.2%} of them lie inside the plot window."
        )
    return adjusted


def _fmt_sample_count(n):
    """Compact count for legends, e.g. 500000 -> 5e5, 30544 -> 3.1e4."""
    if n < 1000:
        return str(n)
    exp = int(np.floor(np.log10(n)))
    mant = n / 10**exp
    return f"{mant:.0f}e{exp}" if mant == round(mant) else f"{mant:.1f}e{exp}"


def _subset_mcsamples(sample, mask):
    """Copy of ``sample`` keeping only the rows in ``mask`` (same names, labels, legend label)."""
    if not mask.any():
        raise ValueError(
            f"No samples of {sample.label!r} fall inside the plot ranges; widen ``ranges``."
        )
    with contextlib.redirect_stdout(io.StringIO()):
        subset = type(sample)(
            samples=np.asarray(sample.samples)[mask],
            names=sample.paramNames.list(),
            labels=[p.label for p in sample.paramNames.names],
            settings=getdist_settings_for(sample),
        )
    subset.label = sample.label
    return subset


def nf_entries_from_posterior_bundle(
    bundle,
    experiment,
    *,
    data_index: int = 0,
):
    """
    Convert a saved posterior-sample NPZ bundle into plot ``nf_entries``.

    Uses ``theta[series, data_index]`` (central-context eval uses ``data_index=0``).
    Series labels / colors come from ``meta['series']`` when recorded there.
    """
    theta = np.asarray(bundle["theta"])
    design = np.asarray(bundle["design"])
    series_names = [str(n) for n in bundle["series_names"]]
    param_names = [str(n) for n in bundle["param_names"]]
    series_meta = {s["name"]: s for s in bundle["meta"].get("series", [])}
    labels = [experiment.latex_labels[experiment.cosmo_params.index(p)] for p in param_names]

    if theta.ndim != 4:
        raise ValueError(f"bundle theta must be 4-D, got {theta.shape}")
    if not (0 <= data_index < theta.shape[1]):
        raise ValueError(
            f"data_index={data_index} out of range for theta shape {theta.shape}"
        )

    entries = []
    for i, name in enumerate(series_names):
        with contextlib.redirect_stdout(io.StringIO()):
            gd = getdist.MCSamples(
                samples=np.asarray(theta[i, data_index], dtype=np.float64),
                names=param_names,
                labels=labels,
                settings=GETDIST_SETTINGS,
            )
        meta = series_meta.get(name, {})
        color = meta.get("color", NF_SERIES_COLORS[name])
        label = meta.get("label", NF_SERIES_LABELS[name])
        entries.append({
            "samples": gd,
            "name": name,
            "design": np.asarray(design[i], dtype=np.float64).reshape(-1),
            "label": label,
            "color": color,
            "line_style": "-",
            "alpha": 1.0,
        })
    return entries


def _normalize_marginal_subset_id(subset):
    """Normalize a marginal subset spec to the ``+``-joined subset_id used in eig_data."""
    if subset is None:
        raise ValueError("subset is required when eig_kind='marginal'")
    if isinstance(subset, str):
        if "+" in subset:
            return subset
        if "," in subset:
            return "+".join(part.strip() for part in subset.split(",") if part.strip())
        return subset.strip()
    return "+".join(str(part) for part in subset)


def _extract_eig_values(eig_data, step_str, eig_kind, subset=None):
    """Extract designs and per-design EIG averages/std from an eig_data step.

    Args:
        eig_data (dict): Loaded eig_data JSON.
        step_str (str): Step key, e.g. ``'step_50000'``.
        eig_kind (str): ``'variable'`` (joint) or ``'marginal'``.
        subset (str or list, optional): Marginal parameter subset; required for marginal.

    Returns:
        tuple: ``(designs, eigs_avg, eigs_std, nominal_eig, label)`` with designs shape
        ``(n, d)``; ``nominal_eig`` is the nominal design's EIG (joint or the subset's
        marginal), or None when the eig_data has none. The row eval added for nominal,
        if any, is left out so the pool matches the configured one.
    """
    if eig_kind not in ("variable", "marginal"):
        raise ValueError(f"eig_kind must be 'variable' or 'marginal', got {eig_kind!r}")
    if step_str not in eig_data:
        raise ValueError(f"Step {step_str!r} not found in eig_data")

    step_payload = eig_data[step_str]
    designs = np.asarray(eig_data.get("input_designs", []), dtype=float)
    if designs.size == 0:
        raise ValueError("input_designs missing or empty in eig_data")
    if designs.ndim == 1:
        designs = designs.reshape(-1, 1)

    if eig_kind == "variable":
        block = step_payload.get("variable", {})
        eigs_raw = block.get("eigs_avg")
        if eigs_raw is None:
            raise ValueError(f"`eigs_avg` missing under {step_str}/variable")
        std_raw = block.get("eigs_std")
        legacy_nominal = step_payload.get("nominal")
        label = "variable"
    else:
        subset_id = _normalize_marginal_subset_id(subset)
        marginal_all = step_payload.get("marginal", {}) or {}
        if subset_id not in marginal_all:
            raise ValueError(
                f"Marginal EIG for subset {subset_id!r} not found in {step_str}. "
                f"Available: {list(marginal_all.keys())}"
            )
        block = marginal_all[subset_id]
        eigs_raw = block.get("eigs_avg")
        if eigs_raw is None:
            raise ValueError(f"`eigs_avg` missing under {step_str}/marginal/{subset_id}")
        std_raw = block.get("eigs_std")
        legacy_nominal = block.get("nominal")
        label = f"marginal({subset_id})"

    eigs_avg = np.asarray(eigs_raw, dtype=float).reshape(-1)
    if eigs_avg.shape[0] != designs.shape[0]:
        raise ValueError(
            f"EIG length {eigs_avg.shape[0]} does not match n_designs={designs.shape[0]}"
        )
    if std_raw is None:
        eigs_std = np.zeros_like(eigs_avg)
    else:
        eigs_std = np.asarray(std_raw, dtype=float).reshape(-1)
        if eigs_std.shape != eigs_avg.shape:
            raise ValueError("eigs_std shape does not match eigs_avg")

    nominal_eig = nominal_value(eig_data, block, legacy_nominal)
    # Line up with evals of the configured pool, which these comparisons pair by row.
    added = added_nominal_row(eig_data)
    if added is not None:
        designs, eigs_avg, eigs_std = (np.delete(a, added, axis=0) for a in (designs, eigs_avg, eigs_std))

    return designs, eigs_avg, eigs_std, nominal_eig, label


def _weighted_pearson(x, y, weights):
    """Weighted Pearson correlation of 1-D arrays ``x`` and ``y``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if mask.sum() < 2:
        return float("nan")
    x = x[mask]
    y = y[mask]
    weights = weights[mask]
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        return float("nan")
    mean_x = float(np.sum(weights * x) / weight_sum)
    mean_y = float(np.sum(weights * y) / weight_sum)
    dx = x - mean_x
    dy = y - mean_y
    cov = float(np.sum(weights * dx * dy) / weight_sum)
    std_x = float(np.sqrt(np.sum(weights * dx * dx) / weight_sum))
    std_y = float(np.sqrt(np.sum(weights * dy * dy) / weight_sum))
    if std_x == 0.0 or std_y == 0.0:
        return float("nan")
    return cov / (std_x * std_y)


def _directional_delta_correlations(
    designs,
    eigs_x,
    eigs_y,
    min_pair_weight=0.0,
    max_pairs=None,
    rng=None,
):
    """Per-dimension weighted Pearson of ΔEIG_x vs ΔEIG_y over design pairs.

    Pair weight onto axis ``j`` is ``|Δd_j| / ||Δd||``.
    """
    designs = np.asarray(designs, dtype=float)
    eigs_x = np.asarray(eigs_x, dtype=float).reshape(-1)
    eigs_y = np.asarray(eigs_y, dtype=float).reshape(-1)
    if designs.ndim != 2:
        raise ValueError(f"designs must be 2-D, got shape {designs.shape}")
    n_designs, n_dim = designs.shape
    if eigs_x.shape[0] != n_designs or eigs_y.shape[0] != n_designs:
        raise ValueError("EIG vectors must match the number of designs")
    if n_designs < 2:
        raise ValueError("Need at least 2 designs for directional correlation")

    i_idx, k_idx = np.triu_indices(n_designs, k=1)
    n_pairs = len(i_idx)
    if max_pairs is not None and n_pairs > int(max_pairs):
        rng = np.random.default_rng(rng)
        chosen = rng.choice(n_pairs, size=int(max_pairs), replace=False)
        i_idx = i_idx[chosen]
        k_idx = k_idx[chosen]

    delta_d = designs[k_idx] - designs[i_idx]
    norms = np.linalg.norm(delta_d, axis=1)
    valid = norms > 0
    if not np.any(valid):
        raise ValueError("All design pairs have zero separation")
    delta_d = delta_d[valid]
    norms = norms[valid]
    delta_ex = eigs_x[k_idx][valid] - eigs_x[i_idx][valid]
    delta_ey = eigs_y[k_idx][valid] - eigs_y[i_idx][valid]
    weights = np.abs(delta_d) / norms[:, None]

    per_dim = []
    for dim in range(n_dim):
        w = weights[:, dim]
        if min_pair_weight > 0:
            keep = w >= float(min_pair_weight)
            w_use = w[keep]
            dx_use = delta_ex[keep]
            dy_use = delta_ey[keep]
        else:
            w_use = w
            dx_use = delta_ex
            dy_use = delta_ey
        rho = _weighted_pearson(dx_use, dy_use, w_use)
        n_eff = float(np.sum(w_use)) if w_use.size else 0.0
        per_dim.append({"dim": dim, "rho": float(rho), "n_eff_pairs": n_eff})
    return per_dim


def _eig_correlation_stats(eigs_x, eigs_y):
    """Pearson / Spearman / offset / top-10 overlap for two per-design EIG vectors."""
    eigs_x = np.asarray(eigs_x, dtype=float).reshape(-1)
    eigs_y = np.asarray(eigs_y, dtype=float).reshape(-1)
    if eigs_x.shape != eigs_y.shape:
        raise ValueError("EIG vectors must have the same length")
    if eigs_x.size < 2:
        raise ValueError("Need at least 2 designs to compute EIG correlation")

    rank_x = np.argsort(np.argsort(-eigs_x)) + 1
    rank_y = np.argsort(np.argsort(-eigs_y)) + 1
    rho_pearson = float(np.corrcoef(eigs_x, eigs_y)[0, 1])
    rho_spearman = float(np.corrcoef(rank_x, rank_y)[0, 1])
    top_n = min(10, eigs_x.size)
    top10_overlap = int(
        len(set(np.argsort(-eigs_x)[:top_n]) & set(np.argsort(-eigs_y)[:top_n]))
    )
    return {
        "rho_pearson": rho_pearson,
        "rho_spearman": rho_spearman,
        "mean_offset": float(np.mean(eigs_y - eigs_x)),
        "top10_overlap": top10_overlap,
        "n_designs": int(eigs_x.size),
    }


# Nominal-design bars are gray, so they never take a run's color.
NOMINAL_BAR_COLOR = "0.55"


def _distinct_nominals(nominal_designs, run_ids):
    """``(designs, labels)`` for the nominal bars: one per distinct nominal design.

    Runs sharing a nominal design (the usual case for runs on one pool) get a single
    "Nominal" bar; when the runs' nominals differ, each distinct one is labelled with the
    first run it belongs to.
    """
    distinct, owners = [], []
    for nominal, run_id in zip(nominal_designs, run_ids):
        if nominal is None:
            continue
        nominal = np.asarray(nominal, dtype=float).reshape(-1)
        if not any(d.shape == nominal.shape and np.allclose(d, nominal) for d in distinct):
            distinct.append(nominal)
            owners.append(run_id)
    if len(distinct) == 1:
        return distinct, ["Nominal"]
    return distinct, [f"Nominal ({run_id[:8]})" for run_id in owners]


def _feasible_range(designs):
    """``(0, T)`` when every design sums to the same total ``T`` (a mixture), else None.

    In a mixture each dimension is a nonnegative share of ``T``, so no design can lie
    outside ``[0, T]`` along any one dimension. Other design spaces carry no such bound.
    """
    from bedcosmo.response_surface import is_mixture

    designs = np.asarray(designs, dtype=float)
    if designs.ndim != 2 or len(designs) == 0 or not is_mixture(designs):
        return None
    if np.any(designs < 0):
        return None
    return 0.0, float(designs.sum(axis=1).mean())


def _shade_outside(ax, lo, hi, color="0.88"):
    """Gray out the parts of ``ax``'s x range below ``lo`` and above ``hi``, keeping its limits.

    Call after everything else is drawn, so the limits already cover the data and lines.
    """
    x0, x1 = ax.get_xlim()
    pad = 0.03 * (x1 - x0)
    x0, x1 = min(x0, lo - pad), max(x1, hi + pad)
    ax.axvspan(x0, lo, color=color, lw=0, zorder=0, gid="infeasible")
    ax.axvspan(hi, x1, color=color, lw=0, zorder=0, gid="infeasible")
    ax.set_xlim(x0, x1)


# Statistics of the EIG over the designs that share a value (or a pair of values).
_EIG_STATS = {"mean": np.mean, "median": np.median, "max": np.max}


def _eig_trend(x, values, stat="median", min_per_group=2, n_bins=8):
    """``(x, stat of values)`` per group of designs along one design dimension.

    Designs sharing an x value (to 6 significant digits) form a group, kept when it has at
    least ``min_per_group`` designs. When fewer than 3 such groups exist (a continuous or
    random pool), the designs are split into ``n_bins`` equal-count quantile bins instead,
    each placed at its median x. Returns empty arrays when neither gives 2 points.
    """
    agg = _EIG_STATS[stat]
    x = np.asarray(x, dtype=float)
    values = np.asarray(values, dtype=float)
    keys = np.array([float(f"{v:.6g}") for v in x])
    levels, counts = np.unique(keys, return_counts=True)
    levels = levels[counts >= min_per_group]
    if len(levels) >= 3:
        return levels, np.array([agg(values[keys == lv]) for lv in levels])
    n_bins = min(n_bins, len(x) // max(min_per_group, 1))
    if n_bins < 2:
        return np.array([]), np.array([])
    order = np.argsort(x, kind="stable")
    groups = [g for g in np.array_split(order, n_bins) if len(g)]
    return (np.array([np.median(x[g]) for g in groups]),
            np.array([agg(values[g]) for g in groups]))


def _on_grid(designs):
    """Mask of the designs that lie on the pool's grid, or None for a pool without one.

    A design added to a grid pool (the nominal, an optimizer's result) has values no other
    design shares in two or more dimensions; a grid's own corner has at most one. When most
    designs are like that, the pool is not a grid.
    """
    alone = np.zeros(len(designs), dtype=int)
    for column in designs.T:
        _, inverse, counts = np.unique(
            [float(f"{v:.6g}") for v in column], return_inverse=True, return_counts=True)
        alone += counts[inverse] == 1
    mask = alone < 2
    return mask if mask.mean() > 0.5 else None


def _eig_by_pair(points, values, stat):
    """``(unique points, stat of values)`` over the designs sharing a pair of design values."""
    keys = np.array([[float(f"{v:.6g}") for v in row] for row in points])
    pairs, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    return pairs, np.array([_EIG_STATS[stat](values[inverse == g]) for g in range(len(pairs))])


def _drop_nmc_outliers(axis, max_gap):
    """``axis`` (from ``_resolve_eig_axis``) with its EIGs recomputed without the outer draws whose
    pool-mean NMC - PCE gap exceeds ``max_gap`` bits."""
    stamp = os.path.basename(axis["eig_data_path"])[len("eig_data_"):-len(".json")]
    path = os.path.join(axis["artifacts_dir"], f"nmc_samples_{stamp}.npz")
    if axis["eig_kind"] != "variable" or not os.path.exists(path):
        raise ValueError(f"{axis['label']}: max_gap needs the joint EIG of an nmc run ({path})")
    with np.load(path) as samples:
        lower, upper = samples["lower"], samples["upper"]  # (n_outer, D), bits
    keep = (upper - lower).mean(1) <= max_gap
    print(f"{axis['label']}: dropped {int((~keep).sum())} of {len(keep)} outer draws "
          f"(NMC - PCE gap > {max_gap:g} bits)")
    mid = 0.5 * (lower + upper)[keep]
    with open(axis["eig_data_path"]) as f:
        eig_data = json.load(f)
    nominal_index, added = eig_data["nominal_index"], added_nominal_row(eig_data)
    eigs, std = mid.mean(0), mid.std(0) / np.sqrt(len(mid))
    nominal_eig = None if nominal_index is None else float(eigs[nominal_index])
    if added is not None:  # the axis designs leave this row out
        eigs, std = np.delete(eigs, added), np.delete(std, added)
    return {**axis, "eigs": eigs, "eigs_std": std, "nominal_eig": nominal_eig}


# ============================================================================
# Base Plotter Class
# ============================================================================

class BasePlotter:
    """
    Base class for plotting functionality with common MLflow setup and utilities.
    Provides shared methods for MLflow client initialization, storage path management,
    run data fetching, and figure saving.
    """
    
    def __init__(self, cosmo_exp='num_tracers'):
        """
        Initialize the base plotter.
        
        Args:
            cosmo_exp (str): Cosmology experiment folder name.
        """
        self.cosmo_exp = cosmo_exp
        self.storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{cosmo_exp}"
        self._client = None
        self._mlflow_uri_set = False
    
    @property
    def client(self):
        """Lazy initialization of MLflow client."""
        if self._client is None or not self._mlflow_uri_set:
            mlflow.set_tracking_uri(self.storage_path + "/mlruns")
            self._client = MlflowClient()
            self._mlflow_uri_set = True
        return self._client
    
    def get_runs_data(self, mlflow_exp=None, run_ids=None, excluded_runs=None, 
                      filter_string=None, parse_params=True):
        """
        Fetch run data from MLflow.
        
        Args:
            mlflow_exp (str, optional): Name of the MLflow experiment.
            run_ids (str or list, optional): A single run ID or a list of run IDs.
            excluded_runs (list, optional): A list of run IDs to exclude.
            filter_string (str, optional): An MLflow filter string.
            parse_params (bool): Whether to parse MLflow parameters.
            
        Returns:
            tuple: (run_data_list, experiment_id, actual_mlflow_exp)
        """
        return get_runs_data(
            mlflow_exp=mlflow_exp,
            run_ids=run_ids,
            excluded_runs=excluded_runs or [],
            filter_string=filter_string,
            parse_params=parse_params,
            cosmo_exp=self.cosmo_exp
        )
    
    def get_save_dir(self, run_id=None, experiment_id=None, subdir="plots"):
        """
        Get the directory path for saving plots.
        
        Args:
            run_id (str, optional): Specific run ID for run-specific plots.
            experiment_id (str, optional): Experiment ID for experiment-level plots.
            subdir (str): Subdirectory name (default: "plots").
            
        Returns:
            str: Path to the save directory.
        """
        if run_id and experiment_id:
            return f"{self.storage_path}/mlruns/{experiment_id}/{run_id}/artifacts/{subdir}"
        elif experiment_id:
            return f"{self.storage_path}/mlruns/{experiment_id}/{subdir}"
        else:
            return f"{self.storage_path}/{subdir}"
    
    def save_figure(
        self, fig, filename=None, save_dir=None, dpi=400, 
        run_id=None, experiment_id=None, subdir="plots", 
        close_fig=True, display_fig=True
        ):
        """
        Save a figure to the appropriate directory.
        
        Args:
            fig: Matplotlib figure object.
            filename (str, optional): Filename for the saved figure.
            save_dir (str, optional): Directory to save the plot to.
            dpi (int, optional): DPI for saving the figure.
            run_id (str, optional): Specific run ID for run-specific plots.
            experiment_id (str, optional): Experiment ID for experiment-level plots.
            subdir (str, optional): Subdirectory name (default: "plots").
            close_fig (bool, optional): Whether to close the figure after saving.
            display_fig (bool, optional): Whether to display the figure.
            
        Returns:
            str: Path to the saved figure.
        """
        filename = self.generate_filename(filename)
        if save_dir is None:
            dir = self.get_save_dir(run_id=run_id, experiment_id=experiment_id, subdir=subdir)
        else:
            dir = save_dir
        os.makedirs(dir, exist_ok=True)

        save_path = os.path.join(dir, filename)
        
        # Save the figure
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved plot to {save_path}")
        
        # Display figure if requested and in interactive environment
        if display_fig and self._is_interactive_environment():
            self._display_figure(fig)
        
        # Close figure if requested
        if close_fig:
            plt.close(fig)
        
        return save_path
    
    def _is_interactive_environment(self):
        """Check if we're in an interactive environment (not TTY)."""
        try:
            return not os.isatty(sys.stdout.fileno())
        except (io.UnsupportedOperation, AttributeError):
            return True
    
    def _display_figure(self, fig):
        """Display a figure in an interactive environment."""
        try:
            display(fig)
        except Exception:
            plt.show()
    
    def generate_filename(self, prefix, suffix="png", timestamp=True):
        """
        Generate a filename with optional timestamp.
        
        Args:
            prefix (str): Filename prefix. A trailing ``.{suffix}`` is dropped, so
                ``"test.png"`` gives ``test_<timestamp>.png``, not ``test.png_<timestamp>.png``.
            suffix (str): File extension (default: "png").
            timestamp (bool): Whether to include timestamp.
            
        Returns:
            str: Generated filename.
        """
        if prefix is None:
            prefix = 'plot'
        # Only the matching extension: a general split would cut prefixes like "eig_z0.5".
        prefix = prefix.removesuffix(f".{suffix}")
        if timestamp:
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            return f"{prefix}_{timestamp_str}.{suffix}"
        else:
            return f"{prefix}.{suffix}"

    def eig_designs(
        self,
        eig_values,
        input_designs,
        design_labels,
        nominal_design,
        eig_std_values=None,
        eig_labels=None,
        nominal_eig=None,
        nominal_index=None,
        grid_eig_values=None,
        grid_eig_std_values=None,
        nominal_grid_eig=None,
        sort=True,
        include_nominal=True,
        scatter=False,
        title=None,
        color="tab:green",
        experiment_id=None,
        run_id=None,
        filename=None,
        save_dir=None,
        dpi=400
    ):
        """
        Plots sorted EIG values and corresponding designs.

        This core method accepts data directly, enabling reuse from both
        MLflow-based RunPlotter and standalone grid-based contexts.

        eig_values and eig_std_values can be a single array (one curve) or a
        list of arrays (multiple curves overlaid). When a list is provided,
        sorting and the optimal-design marker use the *last* entry. Use
        eig_labels to label each curve.

        Args:
            eig_values (np.ndarray or list[np.ndarray]): EIG values per design.
            input_designs (np.ndarray): Design array with shape (n_designs, n_design_dims).
            design_labels (list): Labels for each design dimension.
            nominal_design (np.ndarray or None): Nominal design values; None when the
                experiment has none (the design heatmap then shows raw values).
            eig_std_values (np.ndarray or list[np.ndarray], optional): EIG std per design.
            eig_labels (list[str], optional): Labels for each EIG curve. Required when
                eig_values is a list, ignored otherwise.
            nominal_eig (float, optional): Nominal EIG value.
            nominal_index (int, optional): Row of ``input_designs`` that is the nominal
                design; it is marked at its place in the ranking.
            grid_eig_values (np.ndarray, optional): Grid EIG values.
            grid_eig_std_values (np.ndarray, optional): Grid EIG std values.
            nominal_grid_eig (float, optional): Nominal grid EIG value.
            sort (bool): Whether to sort designs by EIG (default: True).
            include_nominal (bool): Whether to include the nominal EIG in the plot (default: True).
            scatter (bool): Draw each design as a marker with its std as an error bar
                instead of a line with a std band (default: False). Suits small pools,
                where a line implies a continuity between neighbouring designs that
                isn't there.
            title (str, optional): Custom title for the plot.
            color (str, optional): Color of the plot.

        Returns:
            tuple: (fig, (ax0, ax1)) matplotlib figure and axes objects. ax1 may be None for 1D designs without sorting.
        """
        print(f"Generating EIG designs plot...")

        # Normalise eig_values / eig_std_values into lists of arrays
        if isinstance(eig_values, list):
            eig_list = [np.asarray(v) for v in eig_values]
        else:
            eig_list = [np.asarray(eig_values)]

        if eig_std_values is None:
            std_list = [np.zeros_like(v) for v in eig_list]
        elif isinstance(eig_std_values, list):
            std_list = [np.asarray(s) for s in eig_std_values]
        else:
            std_list = [np.asarray(eig_std_values)]
        # Pad std_list to match eig_list length
        while len(std_list) < len(eig_list):
            std_list.append(np.zeros_like(eig_list[len(std_list)]))

        if eig_labels is None:
            if len(eig_list) == 1:
                eig_labels = ['EIG']
            else:
                eig_labels = [f'EIG {i}' for i in range(len(eig_list))]

        multi_curve = len(eig_list) > 1

        input_designs = np.asarray(input_designs)
        if nominal_design is not None:
            nominal_design = np.asarray(nominal_design)

        # Primary curve is always the last entry (used for sorting / optimal marker)
        primary_eigs = eig_list[-1]
        primary_std = std_list[-1]

        if primary_eigs.size == 0:
            raise ValueError("No EIG values provided")

        if len(input_designs) <= 1:
            print("Warning: Single or no designs available, skipping EIG designs plot.")
            return None

        if grid_eig_values is not None:
            grid_eig_values = np.asarray(grid_eig_values)
        if grid_eig_std_values is not None:
            grid_eig_std_values = np.asarray(grid_eig_std_values)

        # Sort designs if requested (by primary / last curve)
        if sort:
            sorted_idx = np.argsort(primary_eigs)[::-1]
        else:
            sorted_idx = np.arange(len(primary_eigs))

        sorted_designs = input_designs[sorted_idx]
        sorted_eigs = primary_eigs[sorted_idx]
        sorted_eigs_std = primary_std[sorted_idx]
        has_grid = (
            grid_eig_values is not None
            and grid_eig_values.size == primary_eigs.size
            and grid_eig_values.size > 0
        )
        if has_grid:
            sorted_grid_eigs = grid_eig_values[sorted_idx]
            if grid_eig_std_values is not None and grid_eig_std_values.size == primary_eigs.size:
                sorted_grid_eigs_std = grid_eig_std_values[sorted_idx]
            else:
                sorted_grid_eigs_std = np.zeros_like(sorted_grid_eigs)

        # Check if designs are 1D or multi-dimensional
        is_1d_design = (sorted_designs.shape[1] == 1)

        # Position of the nominal design in the (sorted) ranking
        nominal_sorted_pos = None
        if include_nominal and nominal_index is not None:
            nominal_sorted_pos = int(np.flatnonzero(sorted_idx == nominal_index)[0])

        # Create figure with subplots
        if is_1d_design and not sort:
            fig, ax0 = plt.subplots(figsize=(16, 6))
            ax1 = None
            x_vals = sorted_designs[:, 0]
        else:
            if is_1d_design and sort:
                height_ratios = [0.65, 0.15]
            else:
                height_ratios = [0.6, 0.2]
            fig = plt.figure(figsize=(16, 6))
            gs = gridspec.GridSpec(2, 1, height_ratios=height_ratios, hspace=0.0)
            ax0 = fig.add_subplot(gs[0, 0])
            ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
            fig.subplots_adjust(left=0.06, right=0.88)
            bbox0 = ax0.get_position()
            bbox1 = ax1.get_position()
            cbar_width = 0.02
            cbar_gap = 0.01
            cbar_left = bbox1.x1 + cbar_gap
            cbar_bottom = bbox1.y0
            cbar_height = bbox0.y1 - bbox1.y0
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
            plt.setp(ax0.get_xticklabels(), visible=False)
            ax0.tick_params(axis='x', which='both', length=0)
            x_vals = np.arange(len(sorted_eigs))

        from matplotlib.colors import to_rgba

        # Plot all EIG curves
        if multi_curve:
            curve_colors = plt.cm.viridis_r(np.linspace(0, 1, len(eig_list)))
        else:
            curve_colors = [color]

        for i, (ev, sv, lbl) in enumerate(zip(eig_list, std_list, eig_labels)):
            cc = curve_colors[i]
            s_eigs = ev[sorted_idx]
            s_std = sv[sorted_idx]
            is_primary = (i == len(eig_list) - 1)
            if scatter:
                ax0.errorbar(x_vals, s_eigs, yerr=s_std, fmt='o', color=cc, label=lbl,
                             markersize=4 if is_primary else 3, elinewidth=1, capsize=2,
                             alpha=1.0 if is_primary else 0.6, zorder=5 + i)
                continue
            lw = 2.5 if is_primary else 1.5
            ax0.fill_between(x_vals, s_eigs - s_std, s_eigs + s_std,
                             color=to_rgba(cc, alpha=0.2 if is_primary else 0.12),
                             zorder=1 + i)
            ax0.plot(x_vals, s_eigs, label=lbl, color=cc, linewidth=lw, zorder=5 + i)

        if has_grid and scatter:
            ax0.errorbar(x_vals, sorted_grid_eigs, yerr=sorted_grid_eigs_std, fmt='D',
                         color='tab:green', label='Grid-based EIG', markersize=4,
                         elinewidth=1, capsize=2, zorder=6)
        elif has_grid:
            ax0.fill_between(
                x_vals,
                sorted_grid_eigs - sorted_grid_eigs_std,
                sorted_grid_eigs + sorted_grid_eigs_std,
                color='tab:green',
                alpha=0.15,
                zorder=1,
            )
            ax0.plot(
                x_vals,
                sorted_grid_eigs,
                label='Grid-based EIG',
                color='tab:green',
                linewidth=2.0,
                zorder=6,
            )

        # Plot nominal EIG
        if include_nominal and nominal_eig is not None:
            ax0.axhline(y=nominal_eig, color='tab:blue', linestyle='--',
                       label='Nominal EIG', linewidth=2, zorder=10)
        if include_nominal and nominal_grid_eig is not None:
            ax0.axhline(
                y=nominal_grid_eig,
                color='tab:green',
                linestyle=':',
                label='Nominal Grid EIG',
                linewidth=2,
                zorder=10,
            )

        if nominal_sorted_pos is not None:
            ax0.plot(x_vals[nominal_sorted_pos], sorted_eigs[nominal_sorted_pos], 'o',
                     color='tab:blue', markersize=8, zorder=9, label='Nominal Design')

        # Plot optimal design
        optimal_idx = np.argmax(sorted_eigs)
        optimal_x = x_vals[optimal_idx]
        optimal_y = sorted_eigs[optimal_idx]
        ax0.axvline(optimal_x, color='tab:orange', linestyle=':', linewidth=2, zorder=8)
        ax0.plot(optimal_x, optimal_y, 'o', color='tab:orange', markersize=8, zorder=9,
                label='Optimal Design')

        # Set axis labels
        if is_1d_design and not sort:
            ax0.set_xlabel(f'${design_labels[0]}$', fontsize=12, weight='bold')
            ax0.set_xlim(x_vals.min(), x_vals.max())
        else:
            ax0.set_xlim(-0.5, len(sorted_eigs) - 0.5)

        ax0.set_ylabel("Expected Information Gain [bits]", fontsize=12, weight='bold')
        ax0.legend(loc='lower left', fontsize=9, framealpha=0.9)
        ax0.grid(True, alpha=0.3)

        # Plot design heatmap
        if ax1 is not None:
            if is_1d_design and sort:
                im = ax1.imshow(sorted_designs.T, aspect='auto', cmap='viridis')
                ax1.set_ylabel('')
                ax1.set_yticks([0])
                # Format label: use as-is if already has $, otherwise wrap with $
                label0 = design_labels[0] if design_labels[0].startswith('$') else f'${design_labels[0]}$'
                ax1.set_yticklabels([label0])
                ax1.tick_params(axis='y', length=0)
                if nominal_sorted_pos is not None:
                    ax1.axvline(nominal_sorted_pos, color='black', linestyle=':', linewidth=1.5)
                cbar = fig.colorbar(im, cax=cbar_ax)
                cbar.set_label('Design Value', labelpad=10, fontsize=12, weight='bold')
            else:
                # Multi-dimensional designs - use ratio to nominal
                if nominal_design is None or np.any(nominal_design == 0):
                    plot_data = sorted_designs.T
                    cmap = 'viridis'
                    im = ax1.imshow(plot_data, aspect='auto', cmap=cmap)
                else:
                    plot_data = (sorted_designs / nominal_design[np.newaxis, :]).T
                    cmap = 'RdBu'
                    from matplotlib.colors import TwoSlopeNorm
                    vmin = plot_data.min()
                    vmax = plot_data.max()
                    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
                    im = ax1.imshow(plot_data, aspect='auto', cmap=cmap, norm=norm)

                ax1.set_xlabel("Design Index (sorted by EIG)" if sort else "Design Index",
                              fontsize=12, weight='bold')
                ax1.set_yticks(np.arange(len(design_labels)))
                # Format labels: use as-is if already has $, otherwise wrap with $
                formatted_labels = [label if label.startswith('$') else f'${label}$' for label in design_labels]
                ax1.set_yticklabels(formatted_labels)
                ax1.set_xlim(-0.5, len(sorted_designs) - 0.5)
                ax1.set_ylabel('')
                cbar = fig.colorbar(im, cax=cbar_ax)
                cbar.set_label('Ratio to Nominal Design' if cmap == 'RdBu' else 'Design Value',
                              labelpad=15, fontsize=12, weight='bold')
            ax0.spines['bottom'].set_visible(False)
            ax1.spines['bottom'].set_visible(True)

        sort_title = "Sorted" if sort else ""
        if title is None:
            title = f'{sort_title} EIG per Design'
        fig.suptitle(title, fontsize=16, y=0.95, weight='bold')

        if filename is None:
            filename = 'eig_designs'
        self.save_figure(
            fig, filename=filename, save_dir=save_dir, dpi=dpi, 
            experiment_id=experiment_id, run_id=run_id, close_fig=False, display_fig=False)
 
        return fig, (ax0, ax1)

    @staticmethod
    def resolve_nf_transform_output(transform_output=None, param_space="physical"):
        """Match Evaluator nf_transform_output: physical plots use transformed NF samples."""
        if transform_output is not None:
            return transform_output
        if param_space == "physical":
            return True
        if param_space == "unconstrained":
            return False
        raise ValueError(f"Invalid parameter space: {param_space}")

    @staticmethod
    def _central_params_equal(central_params_a, central_params_b):
        """Return True when two central-param dicts match on keys and values."""
        if set(central_params_a) != set(central_params_b):
            return False
        return all(
            np.isclose(central_params_a[key], central_params_b[key])
            for key in central_params_a
        )

    @staticmethod
    def _format_contour_level(level):
        """Format a GetDist contour fraction as a percentage string."""
        pct = 100.0 * float(level)
        if np.isclose(pct, round(pct)):
            return f"{int(round(pct))}%"
        return f"{pct:.1f}%"

    @classmethod
    def _format_contour_levels_list(cls, levels):
        """Format contour levels as a bracketed list for plot titles."""
        if isinstance(levels, (int, float)):
            levels = [levels]
        parts = [cls._format_contour_level(level) for level in levels]
        return f"[{', '.join(parts)}]"

    @classmethod
    def _prior_args_equal(cls, prior_args_a, prior_args_b):
        """Return True when two prior_args configs match recursively."""
        return cls._nested_config_equal(prior_args_a or {}, prior_args_b or {})

    @staticmethod
    def _nested_config_equal(value_a, value_b):
        """Recursively compare nested config structures."""
        if isinstance(value_a, dict) and isinstance(value_b, dict):
            if set(value_a) != set(value_b):
                return False
            return all(
                BasePlotter._nested_config_equal(value_a[key], value_b[key])
                for key in value_a
            )
        if isinstance(value_a, (list, tuple)) and isinstance(value_b, (list, tuple)):
            if len(value_a) != len(value_b):
                return False
            return all(
                BasePlotter._nested_config_equal(item_a, item_b)
                for item_a, item_b in zip(value_a, value_b)
            )
        if isinstance(value_a, (int, float, np.floating)) and isinstance(
            value_b, (int, float, np.floating)
        ):
            return np.isclose(float(value_a), float(value_b))
        return value_a == value_b

    def _mark_central_parameter_values(
        self,
        g,
        experiment,
        transform_output=True,
        plotted_params=None,
        color='black',
    ):
        """Mark ``experiment.central_params`` on GetDist triangle-plot axes.

        ``plotted_params`` is the ordered list of parameter names that actually
        occupy the panels (``samples[0].paramNames``). It must be used instead of
        ``experiment.cosmo_params`` because focused-target or marginal-subset
        plots have fewer panels than the full parameter set, and panel index i no
        longer corresponds to ``cosmo_params[i]``.
        """
        central_params = getattr(experiment, "central_params", None)
        if not central_params:
            return

        marker_values = dict(central_params)
        if getattr(experiment, "transform_input", False) and not transform_output:
            # central_params are in reported units (multiplier applied); the
            # bijector works in sampling units.
            phys = torch.tensor(
                [
                    [
                        marker_values.get(p, experiment.get_central_param(p, 0.0))
                        / getattr(experiment, f"{p}_multiplier", 1.0)
                        for p in experiment.cosmo_params
                    ]
                ],
                device=experiment.device,
                dtype=torch.float64,
            )
            unconstrained = experiment.params_to_unconstrained(phys)
            marker_values = {
                p: float(unconstrained[0, i].item())
                for i, p in enumerate(experiment.cosmo_params)
                if p in central_params
            }

        line_kw = dict(color=color, linestyle='--', linewidth=1.0)
        params = list(plotted_params) if plotted_params is not None else list(experiment.cosmo_params)
        n = g.subplots.shape[0]

        for i, pi in enumerate(params):
            if pi not in marker_values or i >= n:
                continue
            g.subplots[i, i].axvline(marker_values[pi], **line_kw)
            for j in range(i):
                pj = params[j]
                if pj in marker_values:
                    g.subplots[i, j].axvline(marker_values[pj], **line_kw)
                g.subplots[i, j].axhline(marker_values[pi], **line_kw)

    @classmethod
    def _filter_nf_entries_by_display(cls, nf_entries, display):
        """Reorder/select NF entries to match ``display`` series names."""
        display = validate_display(display)
        by_name = {entry["name"]: entry for entry in nf_entries}
        missing = [name for name in display if name not in by_name]
        if missing:
            raise ValueError(
                f"display={display} requested series missing from nf_entries: {missing} "
                f"(available: {sorted(by_name)})"
            )
        return [by_name[name] for name in display]

    def _run_nf_entries(self, experiment, run_obj, run_args, artifacts_dir, *, display,
                        eval_step, step, guide_samples, transform_output, plot_prior,
                        device, seed, global_rank=0):
        """NF posterior entries for one run: its saved eval samples, else the flow's.

        Uses the newest ``Evaluator.run`` NPZ under ``artifacts_dir`` that holds the
        ``display`` series (at ``eval_step`` if given). Only rank 0's eval saves one, and
        only when there is none does this load the ``step`` checkpoint and draw
        ``guide_samples`` from the flow.

        Returns:
            (entries, step_label): entries ordered as ``display``; ``step_label`` is the
            saved samples' step, or ``step`` when the flow was sampled.
        """
        display = validate_display(display)
        if global_rank == 0:
            try:
                bundle = load_posterior_samples_file(
                    artifacts_dir, step=eval_step, require_series=display,
                    generated_by="Evaluator.run",
                )
            except FileNotFoundError as e:
                print(f"  {e}; sampling the {step!r} checkpoint instead.")
            else:
                if bundle["meta"]["transform_output"] != transform_output:
                    raise ValueError(
                        f"Saved samples at {bundle['path']} have transform_output="
                        f"{bundle['meta']['transform_output']}, requested {transform_output}.")
                print(f"  Loaded posterior samples from {bundle['path']}")
                entries = nf_entries_from_posterior_bundle(bundle, experiment)
                return self._filter_nf_entries_by_display(entries, display), bundle["meta"]["step"]

        posterior_flow, _ = load_model(
            experiment, step, run_obj, run_args, device, global_rank=global_rank)
        eig_data = None
        try:
            _, eig_data = self.load_eig_data_file(
                artifacts_dir, eval_step=eval_step, eig_kind='variable')
        except ValueError:
            # Nominal-only comparisons can go without EIG legend values.
            if 'optimal' in display:
                raise
        auto_seed(seed)
        entries = nf_posterior_entries(
            experiment, posterior_flow, eig_data, eval_step, display=display,
            guide_samples=guide_samples, transform_output=transform_output,
            plot_prior=plot_prior, device=device,
        )
        return entries, step

    def _prior_entropy_legend_suffix(self, prior_entropy=None):
        if prior_entropy is None:
            return ""
        return f", H_prior: {float(prior_entropy):.2f} bits"

    def _nominal_prior_entropy_for_run(self, run_data_item, eval_step=None):
        """Read nominal prior entropy from a run's joint eig_data, if available."""
        exp_id = run_data_item.get('exp_id')
        run_id = run_data_item.get('run_id')
        if exp_id is None or run_id is None:
            return None
        artifacts_dir = f"{self.storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
        try:
            _, eig_data = self.load_eig_data_file(
                artifacts_dir, eval_step=eval_step, eig_kind='variable'
            )
            _, step_str = resolve_eig_step(eig_data, eval_step)
            step_data = eig_data.get(step_str, {})
            return nominal_value(
                eig_data, step_data.get('variable'), step_data.get('nominal'), 'prior_entropy_avg'
            )
        except ValueError:
            return None

    def plot_posterior(
        self,
        experiment=None,
        nf_entries=None,
        *,
        display=("nominal", "optimal"),
        levels=(0.68, 0.95),
        guide_samples=1000,
        params=None,
        plot_prior=False,
        plot_mcmc=True,
        transform_output=True,
        plot_size_ratio=1.0,
        title=None,
        grid_samples=None,
        nominal_grid_eig=None,
        nominal_prior_entropy=None,
        experiment_id=None,
        run_id=None,
        filename=None,
        save_dir=None,
        dpi=400,
        seed=1,
        artifacts_dir=None,
        eval_step=None,
        posterior_samples_path=None,
        data_index=0,
        show_scatter=False,
        show_outliers=False,
        ranges=None,
    ):
        """
        Plot a posterior triangle from NF entries or a saved posterior NPZ.

        Does **not** sample from the flow.

        * ``nf_entries`` provided — plot those entries (filtered by ``display``).
        * ``nf_entries is None`` — load ``posterior_samples_path``, or the newest
          default-eval (``Evaluator.run``) NPZ under ``artifacts_dir`` that
          contains the requested ``display`` series, then plot those series.
        * ``nf_entries == []`` — no NF series (grid / prior / MCMC overlays only);
          ``display`` is ignored.

        ``display`` selects which named series to show (``'nominal'`` and/or
        ``'optimal'``). Order follows ``display``.

        ``plot_mcmc``: if True (default) and ``cosmo_exp == 'num_tracers'``, overlay
        the DESI/MCMC nominal reference. Set False for NF-only figures.

        ``ranges`` (``{param: (lo, hi)}``) overrides the displayed window, which is
        also the outlier fence (see ``plot_triangle``). By default GetDist picks the
        window from the posterior series; the prior overlay is not fenced.

        Raises if ``nf_entries is None`` and no matching artifact is found.
        """
        if isinstance(levels, (int, float)):
            levels = [levels]

        display = validate_display(display)
        if experiment is None:
            raise ValueError("experiment is required for plot_posterior")

        if nf_entries is None:
            if artifacts_dir is None and posterior_samples_path is None:
                raise ValueError(
                    "nf_entries not provided; pass artifacts_dir or "
                    "posterior_samples_path to load saved posterior samples, "
                    "or pass nf_entries=[] for overlay-only plots."
                )
            bundle = load_posterior_samples_file(
                artifacts_dir or "",
                step=eval_step,
                path=posterior_samples_path,
                require_series=display,
                generated_by="Evaluator.run",
            )
            nf_entries = nf_entries_from_posterior_bundle(
                bundle,
                experiment,
                data_index=data_index,
            )
            print(f"  Loaded posterior samples from {bundle['path']}")

        if nf_entries:
            nf_entries = self._filter_nf_entries_by_display(nf_entries, display)

        auto_seed(seed)

        all_samples = []
        all_colors = []
        all_alphas = []
        all_line_styles = []
        legend_labels = []
        # Prior overlays are drawn in full; every posterior series is fenced.
        all_fenced = []

        for entry in nf_entries:
            samples = entry['samples']
            if params is not None:
                samples = restrict_mcsamples(samples, params)
            all_samples.append(samples)
            all_colors.append(entry['color'])
            all_alphas.append(entry['alpha'])
            all_line_styles.append(entry['line_style'])
            legend_labels.append(entry['label'])
            all_fenced.append(True)

        if grid_samples is not None:
            grid_samples_np = np.asarray(grid_samples, dtype=np.float64)
            if grid_samples_np.ndim == 1:
                grid_samples_np = grid_samples_np.reshape(-1, 1)
            if grid_samples_np.ndim != 2:
                raise ValueError(
                    f"grid_samples must be 2D or 1D, got shape {grid_samples_np.shape}."
                )
            expected_dim = len(experiment.cosmo_params)
            if grid_samples_np.shape[1] != expected_dim:
                raise ValueError(
                    "grid_samples dimension does not match parameter count: "
                    f"{grid_samples_np.shape[1]} vs {expected_dim}."
                )

            grid_samples_tensor = torch.as_tensor(
                grid_samples_np, device=experiment.device, dtype=torch.float64
            )
            if not transform_output:
                grid_samples_tensor = experiment.params_to_unconstrained(grid_samples_tensor)
            grid_samples_np = grid_samples_tensor.detach().cpu().numpy()

            with contextlib.redirect_stdout(io.StringIO()):
                grid_samples_gd = getdist.MCSamples(
                    samples=grid_samples_np,
                    names=experiment.cosmo_params,
                    labels=experiment.latex_labels,
                    settings=GETDIST_SETTINGS,
                )

            grid_samples_gd = restrict_mcsamples(grid_samples_gd, params)
            all_samples.append(grid_samples_gd)
            all_colors.append('tab:green')
            all_alphas.append(1.0)
            all_line_styles.append('-')
            eig_str = (
                f", EIG: {nominal_grid_eig:.3f} bits"
                if nominal_grid_eig is not None
                else ""
            )
            legend_labels.append(f'Nominal Design (Grid){eig_str}')
            all_fenced.append(True)

        if plot_mcmc and self.cosmo_exp == 'num_tracers':
            try:
                nominal_samples_mcmc = experiment.get_nominal_samples(
                    transform_output=not transform_output
                )
                nominal_label = nominal_samples_mcmc.label
                nominal_samples_mcmc = restrict_mcsamples(nominal_samples_mcmc, params)
                all_samples.append(nominal_samples_mcmc)
                all_colors.append('black')
                all_alphas.append(1.0)
                all_line_styles.append('--')
                legend_labels.append(nominal_label)
                all_fenced.append(True)
            except NotImplementedError:
                print(
                    f"Warning: get_nominal_samples not implemented for {self.cosmo_exp}, "
                    "skipping MCMC reference."
                )

        if plot_prior and hasattr(experiment, 'get_prior_samples'):
            prior_samples_gd = experiment.get_prior_samples(num_samples=guide_samples)
            prior_samples_gd = restrict_mcsamples(prior_samples_gd, params)
            all_samples.append(prior_samples_gd)
            all_colors.append('black')
            all_alphas.append(PRIOR_CONTOUR_ALPHA)
            all_line_styles.append('-')
            legend_labels.append(
                f'Prior{self._prior_entropy_legend_suffix(nominal_prior_entropy)}'
            )
            all_fenced.append(False)

        if not all_samples:
            print("Warning: No samples to plot.")
            return None

        for sample, label in zip(all_samples, legend_labels):
            sample.label = label

        plotted_params = all_samples[0].paramNames.list()
        plot_width = 10
        n_params = len(plotted_params)
        _, title_fontsize, legend_fontsize = triangle_font_sizes(plot_width, n_params)

        g = self.plot_triangle(
            all_samples,
            all_colors,
            legend_labels=legend_labels,
            levels=levels,
            width_inch=plot_width,
            alpha=all_alphas,
            line_style=all_line_styles,
            plot_size_ratio=plot_size_ratio,
            show_scatter=show_scatter,
            ranges=ranges,
            fenced=all_fenced,
            legend_fontsize=legend_fontsize,
            show_outliers=show_outliers,
        )

        if getattr(experiment, "central_params", None):
            self._mark_central_parameter_values(
                g, experiment, transform_output=transform_output, plotted_params=plotted_params
            )

        if title is None:
            title = "Posterior Evaluation"
        if levels is not None:
            level_label = ", ".join(f"{level:.0%}" for level in levels)
            title = f"{title} ({level_label})"
        g.fig.suptitle(title, fontsize=title_fontsize, weight='bold')
        # Keep a small gap between panels while reserving room for the title.
        g.subplots[0][0].get_subplotspec().get_gridspec().update(
            left=0.09, right=0.985, bottom=0.06, top=0.95, wspace=0.12, hspace=0.12
        )

        if filename is None:
            filename = 'posterior'
        self.save_figure(
            g.fig,
            filename=filename,
            save_dir=save_dir,
            dpi=dpi,
            experiment_id=experiment_id,
            run_id=run_id,
            close_fig=False,
            display_fig=False,
        )

        return g


    def load_eig_data_file(self, artifacts_dir, eval_step=None, eig_kind='any'):
        """Load the most recent completed eig_data JSON file (see module-level ``load_eig_data_file``)."""
        return load_eig_data_file(artifacts_dir, eval_step=eval_step, eig_kind=eig_kind)

    def plot_triangle(
        self,
        samples, 
        colors, 
        legend_labels=None, 
        show_scatter=False, 
        line_style="-", 
        alpha=1.0, 
        levels=[0.68, 0.95], 
        width_inch=7, 
        plot_size_ratio=1.0,
        ranges=None,
        scatter_alpha=0.6,
        contour_alpha_factor=0.8,
        style=style,
        fenced=None,
        legend_fontsize=None,
        show_outliers=False,
    ):
        """
        Low-level GetDist triangle plot from MCSamples lists.
        Shared helper available to all plotter classes.

        Args:
            samples (list): List of GetDist MCSamples objects.
            colors (list): List of colors for each sample.
            legend_labels (list, optional): One legend label per sample; ``None`` skips
                that sample's legend entry.
            show_scatter (bool or list): If True, show scatter/histograms on the 1D/2D plots for all samples.
                If a list, specifies whether to show scatter for each sample individually.
            line_style (str or list): Line style for contours. Can be a single string or a list of strings corresponding to each sample.
            alpha (float or list): Alpha value for the contours. Can be a single float or a list of floats corresponding to each sample.
            levels (float or list, optional): Contour levels to use (e.g., 0.68 or [0.68, 0.95]).
                If a single float is provided, it is converted to a list.
                If None, the default GetDist settings are used. Each level is the
                fraction of *all* of a series' samples enclosed: contours are smoothed
                from in-window samples, with thresholds corrected for the masked ones.
                A series whose in-window fraction is below the highest level is drawn
                unfenced, from all its samples, with a warning.
            width_inch (float): Width of the plot in inches. Higher values increase resolution.
            ranges (dict, optional): ``{param: (min, max)}`` display window, which is
                also the outlier fence. Params not in ``ranges`` use GetDist's own
                view range over the fenced series. Fenced series are smoothed by
                GetDist from samples inside all parameter windows. Out-of-window
                samples are dropped from the smoothing but not drawn. Set
                ``show_outliers=True`` to mark them with ``x`` in 2D panels (only
                when either plotted parameter is outside its window) and count them
                per series in the legend and per parameter in the 1D panels'
                top-left corner.
            scatter_alpha (float): Alpha value for scatter points. Default 0.6 for better distinguishability.
            contour_alpha_factor (float): Factor to adjust contour alpha for distinguishability. Default 0.8.
            style (object, optional): Style object (like KP7StylePaper) to apply to the plotter settings.
            fenced (list of bool, optional): Per-sample flag for applying the fence;
                default all True. Pass False for prior overlays, which are drawn from
                all their samples and do not widen the automatic window.
            legend_fontsize (float, optional): Font size for the figure legend.
        Returns:
            g: GetDist plotter object with the generated triangle plot.
        """
        g = plots.get_single_plotter(width_inch=width_inch, ratio=plot_size_ratio, scaling=True)
        
        # Apply style settings if provided (like KP7StylePaper)
        if style is not None:
            g.settings.__dict__.update(style.settings.__dict__)
        
        # Calculate dynamic font sizes for axis labels based on plot width and number of parameters
        if isinstance(samples, list) and len(samples) > 0:
            n_params = len(samples[0].paramNames.names)
            axis_label_fontsize, _, _ = triangle_font_sizes(width_inch, n_params)
            g.settings.axes_fontsize = axis_label_fontsize
            g.settings.axes_labelsize = axis_label_fontsize
            g.settings.lab_fontsize = axis_label_fontsize

        if type(samples) != list:
            samples = [samples]
        if type(colors) != list:
            colors = [colors]
        if type(legend_labels) != list and legend_labels is not None:
            legend_labels = [legend_labels]

        colors = [convert_color(c) for c in colors]
        fenced = [True] * len(samples) if fenced is None else list(fenced)

        # The displayed window is the outlier fence: GetDist smooths only the
        # in-window samples, and the rest are marked and counted below. Per param
        # the window is ``ranges[p]`` if given, else GetDist's own view range
        # (0.1%/99.9% quantiles plus a smoothing pad, so outliers do not move it)
        # over the fenced series.
        for sample in samples:
            sample.updateSettings(getdist_settings_for(sample))
        fence = getdist_view_ranges([s for s, f in zip(samples, fenced) if f])
        names = samples[0].paramNames.list()
        fence.update({p: tuple(r) for p, r in (ranges or {}).items() if p in names})
        full_samples = samples
        in_window = []
        for sample, fence_sample in zip(full_samples, fenced):
            arr = np.asarray(sample.samples)
            names = sample.paramNames.list()
            mask = np.ones(len(arr), dtype=bool)
            if fence_sample:
                for p, (lo, hi) in fence.items():
                    col = arr[:, names.index(p)]
                    mask &= (col >= lo) & (col <= hi)
            in_window.append(mask)
        # A series with less of its mass in the window than the widest contour (an
        # untrained flow against a posterior-sized window) cannot be fenced: draw it
        # from all its samples, as an unfenced prior overlay is.
        if levels is not None:
            top = float(np.max(levels))
            for k, mask in enumerate(in_window):
                if fenced[k] and mask.mean() < top:
                    warnings.warn(
                        f"Only {mask.mean():.2%} of {full_samples[k].label!r} lies inside the "
                        f"plot window, less than its {top:.0%} contour; drawing it unfenced."
                    )
                    fenced[k] = False
                    in_window[k] = np.ones(len(mask), dtype=bool)
        samples = [
            sample if mask.all() else _subset_mcsamples(sample, mask)
            for sample, mask in zip(full_samples, in_window)
        ]

        # Create adjusted colors for contours and scatter points
        def adjust_color_brightness(color, factor):
            """Adjust color brightness by a factor (0-1 makes darker, >1 makes lighter)"""
            import matplotlib.colors as mcolors
            rgb = mcolors.to_rgb(color)
            # Make darker by multiplying by factor
            adjusted_rgb = tuple(min(1.0, c * factor) for c in rgb)
            return mcolors.to_hex(adjusted_rgb)
        
        # Create slightly darker colors for contours and lighter for scatter
        contour_colors = [adjust_color_brightness(c, 0.8) for c in colors]  # Darker contours
        scatter_colors = [adjust_color_brightness(c, 1.2) for c in colors]  # Lighter scatter

        def blend_with_white(color, blend_factor):
            """Lighten color by blending with white (0=no change, 1=white)."""
            import matplotlib.colors as mcolors
            rgb = np.array(mcolors.to_rgb(color))
            white = np.array([1.0, 1.0, 1.0])
            mixed = rgb * (1.0 - blend_factor) + white * blend_factor
            return mcolors.to_hex(np.clip(mixed, 0.0, 1.0))

        if isinstance(line_style, str):
            line_style = [line_style] * len(samples)
        elif isinstance(line_style, list):
            if len(line_style) < len(samples):
                # Extend the list by repeating the last element
                line_style = line_style + [line_style[-1]] * (len(samples) - len(line_style))
            elif len(line_style) > len(samples):
                # Truncate if too many elements
                line_style = line_style[:len(samples)]

        if isinstance(show_scatter, bool):
            show_scatter = [show_scatter] * len(samples)
        elif isinstance(show_scatter, list):
            if len(show_scatter) < len(samples):
                # Extend the list by repeating the last element
                show_scatter = show_scatter + [show_scatter[-1]] * (len(samples) - len(show_scatter))
            elif len(show_scatter) > len(samples):
                # Truncate if too many elements
                show_scatter = show_scatter[:len(samples)]

        # Set line styles in GetDist settings (each entry needs linestyle + color or legend gets color='')
        g.settings.line_styles = list(zip(line_style, colors))
        if isinstance(alpha, (int, float)):
            adjusted_alpha = alpha * contour_alpha_factor
            g.settings.plot_args = {'alpha': adjusted_alpha}
        else:
            adjusted_alpha = [a * contour_alpha_factor for a in alpha]

        g.settings.solid_contour_palefactor = 0.6
        g.settings.alpha_filled_add = 0.85
        g.settings.alpha_factor_contour_lines = 1.0
        g.settings.linewidth_contour = 1.5
        g.settings.linewidth_meanlikes = 1.5

        # Prepare contour_args with custom levels if provided
        # For GetDist, we don't pass line styles in contour_args when using multiple styles

        # Set contour levels if provided, corrected per series for masked samples
        # so each contour encloses ``levels`` of all its samples.
        if levels is not None:
            if isinstance(levels, float):
                levels = [levels]
            sample_levels = [
                _in_window_levels(levels, mask, sample.label)
                for sample, mask in zip(samples, in_window)
            ]
            for sample, sample_lev in zip(samples, sample_levels):
                sample.updateSettings({'contours': sample_lev})

        # Create triangle plot
        g.triangle_plot(
            samples,
            colors=contour_colors,
            legend_labels=None,
            filled=False,
            normalized=True,
            diag1d_kwargs={
                'colors': contour_colors,
                'normalized': True
            },
            show=False
        )
        
        # Keep color tied to the series; use a lighter fill for the outer contour.
        if levels is not None and len(levels) > 1:
            level_lighten = [0.0, 0.22]  # inner level keeps base color; outer is slightly lighter
            n_levels = len(levels)
            n_params = len(samples[0].paramNames.names)
            for i in range(1, n_params):
                for j in range(i):
                    ax = g.subplots[i, j]
                    if ax is None:
                        continue
                    collections = ax.collections
                    expected = len(samples) * n_levels
                    if len(collections) < expected:
                        continue
                    for sample_idx in range(len(samples)):
                        base_color = contour_colors[sample_idx]
                        for level_idx in range(n_levels):
                            coll_idx = sample_idx * n_levels + level_idx
                            if coll_idx >= len(collections):
                                continue
                            lighten = level_lighten[min(level_idx, len(level_lighten) - 1)]
                            collections[coll_idx].set_color(blend_with_white(base_color, lighten))
        
        # If alpha is a list, manually set alpha for each sample's lines and contours
        if isinstance(alpha, list):
            # Iterate through all subplots and set alpha for lines and collections
            n_params = len(samples[0].paramNames.names)
            for i in range(n_params):
                for j in range(i + 1):
                    ax = g.subplots[i, j]
                    if ax is not None:
                        if i == j:
                            lines = ax.get_lines()
                            n_lines_per_sample = len(lines) // len(samples) if len(samples) > 0 else 0
                            for sample_idx in range(len(samples)):
                                start_idx = sample_idx * n_lines_per_sample
                                end_idx = (sample_idx + 1) * n_lines_per_sample
                                for line in lines[start_idx:end_idx]:
                                    line.set_alpha(adjusted_alpha[sample_idx])
                        else:
                            collections = ax.collections
                            n_collections_per_sample = len(collections) // len(samples) if len(samples) > 0 else 0
                            for sample_idx in range(len(samples)):
                                start_idx = sample_idx * n_collections_per_sample
                                end_idx = (sample_idx + 1) * n_collections_per_sample
                                for collection in collections[start_idx:end_idx]:
                                    collection.set_alpha(adjusted_alpha[sample_idx])

        param_names = g.param_names_for_root(samples[0])
        param_name_list = [p.name for p in param_names.names]

        if levels is not None:
            fill_blends = np.linspace(0.56, 0.24, len(levels))
            for i in range(1, len(param_name_list)):
                for j in range(i):
                    ax = g.subplots[i, j]
                    px, py = param_name_list[j], param_name_list[i]
                    for sample_idx, sample in enumerate(samples):
                        density = sample.get2DDensityGridData(
                            px, py, num_plot_contours=len(levels), get_density=True
                        )
                        thresholds = sorted(density.getContourLevels(sample_levels[sample_idx]))
                        ax.contourf(
                            density.x,
                            density.y,
                            density.P,
                            [*thresholds, density.P.max() + 1],
                            colors=[
                                blend_with_white(colors[sample_idx], blend)
                                for blend in fill_blends
                            ],
                            alpha=0.3,
                            zorder=0.5,
                        )
        
        # Axes show exactly the fence window.
        for i, param in enumerate(param_name_list):
            if param not in fence:
                continue
            g.subplots[i, i].set_xlim(*fence[param])
            for j in range(i):
                if param_name_list[j] in fence:
                    g.subplots[i, j].set_xlim(*fence[param_name_list[j]])
                    g.subplots[i, j].set_ylim(*fence[param])

        if any(show_scatter):
            for i, param in enumerate(param_name_list):
                if i < len(g.subplots) and i < len(g.subplots[i]):
                    ax = g.subplots[i][i]
                    current_ylim = ax.get_ylim()
                    for k, sample in enumerate(samples):
                        if show_scatter[k]:  # Only show scatter for this sample if enabled
                            param_index = sample.paramNames.list().index(param)
                            if param_index is not None:
                                values = sample.samples[:, param_index]
                                ax.hist(values, bins=30, alpha=scatter_alpha, color=scatter_colors[k],
                                        density=True, histtype='stepfilled', zorder=1)
                    ax.set_ylim(current_ylim)

            param_combinations = [
                (param_name_list[i], param_name_list[j])
                for i in range(len(param_name_list))
                for j in range(i+1, len(param_name_list))
            ]

            for param_x, param_y in param_combinations:
                for i in range(len(g.subplots)):
                    for j in range(i):
                        if param_name_list[i] == param_y and param_name_list[j] == param_x:
                            ax = g.subplots[i][j]
                            for k, sample in enumerate(samples):
                                if show_scatter[k]:  # Only show scatter for this sample if enabled
                                    g.add_2d_scatter(
                                        sample,
                                        param_x,
                                        param_y,
                                        color=scatter_colors[k],
                                        ax=ax,
                                        scatter_size=4,
                                        alpha=scatter_alpha,
                                    )

        if show_outliers:
            # Out-of-window samples of fenced series, clamped onto the window edge.
            for i, py in enumerate(param_name_list):
                for j, px in enumerate(param_name_list[:i]):
                    if px not in fence or py not in fence:
                        continue
                    for k, sample in enumerate(full_samples):
                        if not fenced[k]:
                            continue
                        names = sample.paramNames.list()
                        arr = np.asarray(sample.samples)
                        x = arr[:, names.index(px)]
                        y = arr[:, names.index(py)]
                        out = (x < fence[px][0]) | (x > fence[px][1])
                        out |= (y < fence[py][0]) | (y > fence[py][1])
                        if not out.any():
                            continue
                        arr = arr[out]
                        g.subplots[i, j].scatter(
                            np.clip(arr[:, names.index(px)], *fence[px]),
                            np.clip(arr[:, names.index(py)], *fence[py]),
                            s=12, marker="x", color=colors[k], linewidths=1.2,
                            zorder=6, clip_on=False,
                        )
                if py in fence:
                    lo, hi = fence[py]
                    annotation_idx = 0
                    for k, (sample, fence_sample) in enumerate(zip(full_samples, fenced)):
                        if not fence_sample:
                            continue
                        values = np.asarray(sample.samples)[:, sample.paramNames.list().index(py)]
                        n_lo, n_hi = int((values < lo).sum()), int((values > hi).sum())
                        if not (n_lo or n_hi):
                            continue
                        label = legend_labels[k] if legend_labels else sample.label
                        label = (label or f"Series {k + 1}").split(",")[0]
                        label = label.replace(" Design (NF)", "")
                        # Inside the panel, not a title: titles make the layout open gaps.
                        g.subplots[i, i].text(
                            0.02, 0.97 - 0.075 * annotation_idx,
                            f"{label}: {n_lo} below / {n_hi} above", fontsize=8,
                            color=colors[k], transform=g.subplots[i, i].transAxes, va="top",
                        )
                        annotation_idx += 1

        if legend_labels is not None:
            alphas = alpha if isinstance(alpha, list) else [alpha] * len(samples)
            handles, labels, outlier_colors = [], [], []
            for k, label in enumerate(legend_labels):
                if label is None:
                    continue
                handles.append(Line2D([0], [0], color=colors[k], linestyle=line_style[k],
                                      linewidth=1.2, alpha=alphas[k]))
                labels.append(label)
                outlier_colors.append(None)
                n_out, n_tot = int((~in_window[k]).sum()), len(in_window[k])
                if show_outliers and n_out:
                    # Second, handle-less line under the series: its outside-window count.
                    handles.append(Line2D([0], [0], color="none"))
                    labels.append(
                        f"  {n_out}/{_fmt_sample_count(n_tot)} outside plot range "
                        f"({100 * n_out / n_tot:.2f}%)"
                    )
                    outlier_colors.append(colors[k])
            # Replace GetDist's auto legend (built from sample labels).
            for leg in list(g.fig.legends):
                leg.remove()
            leg = g.fig.legend(handles=handles, labels=labels, loc='upper right',
                               bbox_to_anchor=(0.99, 0.96), fontsize=legend_fontsize)
            leg.set_in_layout(False)
            for text, color in zip(leg.get_texts(), outlier_colors):
                if color is not None:
                    text.set_color(color)
                    text.set_fontsize(0.85 * text.get_fontsize())

        return g


# ============================================================================
# Run Plotter Class
# ============================================================================

class RunPlotter(BasePlotter):
    """
    Plotter class for generating plots about a specific MLflow run.
    Handles training plots, evaluation plots, and other run-specific visualizations.
    """
    
    def __init__(self, run_id, cosmo_exp='num_tracers', experiment_args=None):
        """
        Initialize the run plotter.

        Args:
            run_id (str): MLflow run ID to plot.
            cosmo_exp (str): Cosmology experiment folder name.
            experiment_args (dict): Optional kwargs to pass to init_experiment, overriding saved run params.
        """
        super().__init__(cosmo_exp=cosmo_exp)
        self.run_id = run_id
        self.experiment_args = experiment_args or {}
        self._run_data = None
        self._experiment_id = None
        self._experiment = None
    
    def _get_artifacts_dir(self):
        """
        Helper method to get the artifacts directory for this run.
        
        Returns:
            str: Path to the artifacts directory
        """
        if self._experiment_id is not None:
            artifacts_dir = f"{self.storage_path}/mlruns/{self._experiment_id}/{self.run_id}/artifacts"
            if os.path.exists(artifacts_dir):
                return artifacts_dir
        
        # Search for the run_id in the mlruns directory structure
        mlruns_dir = f"{self.storage_path}/mlruns"
        if not os.path.exists(mlruns_dir):
            raise ValueError(f"MLruns directory not found: {mlruns_dir}")
        
        # Search through all experiment directories for this run_id
        artifacts_dir = None
        for exp_dir in glob_module.glob(f"{mlruns_dir}/*"):
            if os.path.isdir(exp_dir):
                run_dir = os.path.join(exp_dir, self.run_id)
                if os.path.exists(run_dir):
                    artifacts_dir = os.path.join(run_dir, "artifacts")
                    # Cache the experiment_id for future use
                    self._experiment_id = os.path.basename(exp_dir)
                    break
        
        if artifacts_dir is None or not os.path.exists(artifacts_dir):
            raise ValueError(f"Could not find artifacts directory for run {self.run_id}")
        
        return artifacts_dir
    
    @property
    def run_data(self):
        """Lazy load run data."""
        if self._run_data is None:
            run_data_list, exp_id, _ = self.get_runs_data(run_ids=[self.run_id], parse_params=True)
            if not run_data_list:
                raise ValueError(f"Run {self.run_id} not found.")
            self._run_data = run_data_list[0]
            self._experiment_id = exp_id
        
        return self._run_data
    
    @property
    def experiment_id(self):
        """Get experiment ID for this run."""
        if self._experiment_id is None:
            _ = self.run_data  # Trigger lazy loading
        return self._experiment_id

    def get_experiment(self, device="cuda:0", design_args=None, **overrides):
        """
        Initialize (or return cached) experiment with experiment_args overrides applied.

        The cached experiment is only used when no per-call ``design_args`` or ``overrides``
        are supplied. When either is provided a fresh experiment is built and returned
        without touching the cache, so callers can safely sweep parameter values
        (e.g. ``central_params={'z': 0.5}``) without disturbing the default instance.

        Args:
            device (str): Torch device. Falls back to cpu if cuda unavailable.
            design_args (dict, optional): Forwarded to init_experiment.
            **overrides: run_args overrides merged with self.experiment_args
                (overrides take precedence) and forwarded to init_experiment.
        """
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"

        merged = {**self.experiment_args, **overrides}
        merged.setdefault('verbose', False)
        use_cache = design_args is None and not overrides

        if use_cache and self._experiment is not None:
            return self._experiment

        run_obj = self.run_data['run_obj']
        run_args = self.run_data['params'].copy()
        experiment = init_experiment(
            run_obj, run_args, device=device,
            design_args=design_args, global_rank=0,
            **merged
        )

        if use_cache:
            self._experiment = experiment
        return experiment
    
    def plot_training(
        self, var=None, log_scale=True, loss_step_freq=10, 
        start_step=0, area_step_freq=100, lr_step_freq=1,
        show_area=True, area_limits=[0.5, 2.0], show_lr=True,
        step_range=None, filename=None, save_dir=None, dpi=400
        ):
        """
        Plot training loss, learning rate, and posterior contour area evolution
        for this run using three vertically stacked subplots sharing the x-axis.
        
        Args:
            var (str or list): Parameter(s) from MLflow run params to include in the label.
            log_scale (bool): If True, use log scale for the y-axes.
            loss_step_freq (int): Sampling frequency for plotting loss points.
            start_step (int): Starting step offset for x-axis.
            area_step_freq (int): Sampling frequency for plotting nominal area points.
            lr_step_freq (int): Sampling frequency for plotting learning rate points.
            show_area (bool): If True, show the area subplot.
            area_limits (list): Y-axis limits for area plot.
            show_lr (bool): If True, show the learning rate subplot.
            step_range (tuple, optional): Tuple of (min_step, max_step) to limit the x-axis range.

            
        Returns:
            tuple: (fig, axes) matplotlib figure and axes objects.
        """
        run_params = self.run_data['params']
        
        # Check if we should show area plot
        if show_area:
            log_nominal_area = run_params.get('log_nominal_area', False)
            if isinstance(log_nominal_area, str):
                has_area_data = log_nominal_area.lower() == 'true'
            else:
                has_area_data = bool(log_nominal_area)
            if not has_area_data:
                print(f"Warning: Run {self.run_id} does not have area data (log_nominal_area=False). Area plot will not be shown.")
                show_area = False
        
        # Fetch metrics
        try:
            loss_hist_raw = self.client.get_metric_history(self.run_id, 'loss')
            lr_hist_raw = self.client.get_metric_history(self.run_id, 'lr')
            
            # Process and filter NaNs/Infs
            loss = [(m.step + start_step, m.value) for m in loss_hist_raw if np.isfinite(m.value)]
            lr = [(m.step + start_step, m.value) for m in lr_hist_raw if np.isfinite(m.value)]
            
            if not loss:
                print(f"Warning: No valid loss points found for run {self.run_id}.")
                return None, None
            
            # Apply step range filtering if specified
            if step_range is not None:
                min_step, max_step = step_range
                loss = [(step, value) for step, value in loss if min_step <= step <= max_step]
                lr = [(step, value) for step, value in lr if min_step <= step <= max_step]
                
                if not loss:
                    print(f"Warning: No loss points found in step range {step_range} for run {self.run_id}.")
                    return None, None
            
            # Get area data if needed
            nom_area = {}
            if show_area:
                all_metrics = self.client.get_run(self.run_id).data.metrics
                area_metrics = {k: v for k, v in all_metrics.items() if k.startswith('nominal_area_avg')}
                if area_metrics:
                    for metric_name in area_metrics.keys():
                        metric_hist = self.client.get_metric_history(self.run_id, metric_name)
                        area_data = [(m.step + start_step, m.value) for m in metric_hist if np.isfinite(m.value)]
                        
                        if step_range is not None:
                            min_step, max_step = step_range
                            area_data = [(step, value) for step, value in area_data if min_step <= step <= max_step]
                        
                        nom_area[metric_name] = area_data
                        
        except Exception as e:
            print(f"Error processing metrics for run {self.run_id}: {e}.")
            return None, None
        
        # Calculate number of subplots
        num_subplots = 1  # Always show loss
        if show_area and len(nom_area) > 0:
            num_subplots += 1
        if show_lr:
            num_subplots += 1
        
        fig_height = 4 * num_subplots
        fig, axes = plt.subplots(num_subplots, 1, figsize=(14, fig_height), sharex=True)
        
        if num_subplots == 1:
            axes = np.array([axes])
        
        # Assign axes
        current_ax = 0
        ax1 = axes[current_ax]  # Loss is always first
        current_ax += 1
        
        ax_area = None
        if show_area and len(nom_area) > 0:
            ax_area = axes[current_ax]
            current_ax += 1
        
        ax_lr = None
        if show_lr:
            ax_lr = axes[current_ax]
        
        # Create label from parameters
        label_parts = []
        if var:
            vars_list = var if isinstance(var, list) else [var]
            for v_key in vars_list:
                if v_key in run_params:
                    label_parts.append(f"{v_key}={run_params[v_key]}")
        base_label = ", ".join(label_parts) if label_parts else self.run_id[:8]
        
        # Plot Loss
        if loss:
            loss_steps, loss_values = zip(*loss)
            sampled_indices = np.arange(0, len(loss_steps), loss_step_freq)
            plot_loss_steps = np.array(loss_steps)[sampled_indices]
            plot_loss_values = np.array(loss_values)[sampled_indices]
            
            if log_scale:
                min_loss = np.min(plot_loss_values)
                ax1.plot(plot_loss_steps, plot_loss_values - min_loss, color='tab:gray', label=base_label)
            else:
                ax1.plot(plot_loss_steps, plot_loss_values, color='tab:gray', label=base_label)
        
        # Plot Nominal Area
        if show_area and len(nom_area) > 0:
            if area_step_freq % 100 != 0:
                print("Warning: area_step_freq should ideally be a multiple of 100 as nominal_area is logged every 100 steps.")
            sampling_rate = max(1, area_step_freq // 100)
            
            area_line_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
            
            for area_idx, (metric_name, area_data) in enumerate(nom_area.items()):
                if area_data:
                    pair_name = metric_name.replace('nominal_area_avg_', '')

                    area_steps, area_values = zip(*area_data)
                    sampled_indices = np.arange(0, len(area_steps), sampling_rate)
                    plot_area_steps = np.array(area_steps)[sampled_indices]
                    plot_area_values = np.array(area_values)[sampled_indices]
                    
                    line_color = area_line_colors[area_idx % len(area_line_colors)]
                    
                    try:
                        nominal_samples, target_labels, latex_labels = load_nominal_samples(
                            run_params['cosmo_exp'], run_params['cosmo_model'], dataset=run_params['dataset'],
                            analysis=run_params.get('analysis', 'bao'))
                        with contextlib.redirect_stdout(io.StringIO()):
                            nominal_samples_gd = ReferenceChain(samples=nominal_samples, names=target_labels, labels=latex_labels, settings=GETDIST_CHAIN_SETTINGS)
                        param1, param2 = split_param_pair(pair_name, target_labels)
                        nominal_area = get_contour_area([nominal_samples_gd], 0.68, param1, param2)[0]["nominal_area_"+pair_name]
                        ax_area.plot(plot_area_steps, plot_area_values/nominal_area, 
                                    color=line_color, label=f"{param1}, {param2}")
                        ax_area.axhline(1, color='black', linestyle='--', lw=1.5)
                    except NotImplementedError:
                        ax_area.plot(plot_area_steps, plot_area_values, 
                                    color=line_color, label=pair_name)
            
            ax_area.set_ylabel("Nominal Design Area Ratio to DESI")
            ax_area.set_ylim(area_limits)
            ax_area.tick_params(axis='y')
            ax_area.legend(loc='best', title="Parameter Pair")
            ax_area.grid(True, axis='y', linestyle='--', alpha=0.6)
        
        # Plot Learning Rate
        if show_lr and lr:
            lr_steps, lr_values = zip(*lr)
            sampled_indices = np.arange(0, len(lr_steps), lr_step_freq)
            plot_lr_steps = np.array(lr_steps)[sampled_indices]
            plot_lr_values = np.array(lr_values)[sampled_indices]
            
            ax_lr.plot(plot_lr_steps, plot_lr_values, color='tab:gray', label=base_label)
        
        # Final plot configuration
        ax1.set_ylabel("Loss")
        ax1.tick_params(axis='y')
        ax1.grid(True, axis='y', linestyle='--', alpha=0.6)
        
        if show_lr:
            ax_lr.set_xlabel("Training Step")
            ax_lr.set_ylabel("Learning Rate")
            ax_lr.tick_params(axis='y')
            ax_lr.grid(True, axis='y', linestyle='--', alpha=0.6)
        
        if log_scale:
            ax1.set_yscale('log')
        
        if step_range is not None:
            min_step, max_step = step_range
            ax1.set_xlim(min_step, max_step)
        
        fig.set_constrained_layout(True)
        fig.suptitle(f"Training History - Run: {self.run_id[:8]}", fontsize=16)
        
        if filename is None:
            filename = 'training'
        # Save figure
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi, run_id=self.run_id, experiment_id=self.experiment_id)
        
        return fig, axes
    
    def plot_posterior(
        self,
        experiment=None,
        nf_entries=None,
        *,
        eval_step=None,
        eig_data=None,
        device=None,
        title=None,
        artifacts_dir=None,
        posterior_samples_path=None,
        display=("nominal", "optimal"),
        step="loss_best",
        guide_samples=1000,
        seed=1,
        **kwargs,
    ):
        """
        Plot NF posterior for this run.

        Title, nominal grid EIG and prior entropy come from ``eig_data`` (loaded
        from the run's artifacts when omitted). ``experiment`` defaults to the
        run's experiment. If ``nf_entries`` is omitted, plot the newest
        default-eval NPZ under the run's artifacts that contains the requested
        ``display`` series (or ``posterior_samples_path``); if the run has none,
        sample ``guide_samples`` draws from its ``step`` checkpoint instead.
        ``guide_samples`` also sets the prior overlay's sample count. Pass
        ``nf_entries=[]`` for overlay-only figures.

        Extra keyword arguments are forwarded to ``BasePlotter.plot_posterior``
        (e.g. ``plot_mcmc=False``, ``ranges``). To see the out-of-window samples
        where they actually lie, use ``plot_posterior_full_range``. Outlier
        markers and counts are hidden by default; pass ``show_outliers=True`` to
        display them.
        """
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        levels = kwargs.get("levels", [0.68, 0.95])
        if isinstance(levels, (int, float)):
            kwargs["levels"] = [levels]

        if experiment is None:
            experiment = self.get_experiment(device=device)
        if eig_data is None:
            eig_data = self._get_eig_data(eval_step=eval_step)
        params = kwargs.get("params")
        _, _, _, entropy_info = parse_eig_for_posterior(eig_data, eval_step, params=params)
        kwargs.setdefault("nominal_prior_entropy", entropy_info["nominal_prior_entropy"])

        _, step_str = resolve_eig_step(eig_data, eval_step)
        step_data = eig_data[step_str]
        if title is None:
            marginal = None
            if params is not None:
                marginal = step_data.get("marginal", {}).get("+".join(params))
            if marginal is not None:
                param_labels = ", ".join(marginal.get("params", params))
                title = f"Marginal Posterior ({param_labels}) - Run: {self.run_id[:8]}"
            else:
                title = f"Posterior Evaluation - Run: {self.run_id[:8]}"

        kwargs.setdefault("nominal_grid_eig", nominal_grid_eig(eig_data, step_str))

        if nf_entries is None and posterior_samples_path is None:
            nf_entries, _ = self._run_nf_entries(
                experiment,
                self.run_data['run_obj'],
                self.run_data['params'],
                artifacts_dir or self._get_artifacts_dir(),
                display=display,
                eval_step=eval_step,
                step=step,
                guide_samples=guide_samples,
                transform_output=kwargs.get("transform_output", True),
                plot_prior=kwargs.get("plot_prior", False),
                device=device,
                seed=seed,
            )

        return super().plot_posterior(
            experiment=experiment,
            nf_entries=nf_entries,
            title=title,
            experiment_id=self.experiment_id,
            run_id=self.run_id,
            eval_step=eval_step,
            posterior_samples_path=posterior_samples_path,
            display=display,
            guide_samples=guide_samples,
            seed=seed,
            **kwargs,
        )

    def plot_posterior_full_range(
        self,
        *,
        eval_step=None,
        posterior_samples_path=None,
        display=("nominal", "optimal"),
        data_index=0,
        levels=(0.68, 0.95),
        window_bins=100,
        max_bins=20000,
        max_scatter=None,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """
        Posterior triangle over the full sample range, for seeing where outliers sit.

        Uses the standard plot's window (GetDist's default axis range over the
        displayed series, ``getdist_view_ranges``). 2D panels show filled
        ``levels`` contours (smoothed from in-window samples, each enclosing that
        fraction of *all* samples; see ``_in_window_levels``) over the samples as dots; axes
        span all samples. ``max_scatter`` caps the dots per series to a random
        subset (fixed seed) for readability; the 1D histograms, counts, contours
        and window always use every sample. 1D panels are log-count histograms over
        the full range with one fixed bin width (``window_bins`` bins across the
        window, window edges on bin edges), so counts per bin track the density
        everywhere; if that needs more than ``max_bins`` bins the width grows to fit
        and the axis label says so. Window edges are dashed. Every axis is linear inside the
        window and logarithmic beyond it (``_window_log_scale``), so the contour stays
        readable while far outliers stay on-axis; axes span the samples and
        prior bounds further out are clipped. Beyond 5 parameters the figure grows
        so that panels and their text keep their size. Reads the newest default-eval NPZ
        under the run's artifacts (or ``posterior_samples_path``) and needs no
        experiment/flow; labels and prior bounds come from the run's
        ``prior_args.yaml`` artifact. Dotted lines mark uniform prior bounds
        (times ``multiplier``, matching the saved physical-space samples). 1D
        panels annotate per-series counts outside the prior and the window.
        """
        display = validate_display(display)
        artifacts_dir = self._get_artifacts_dir()
        bundle = load_posterior_samples_file(
            artifacts_dir,
            step=eval_step,
            path=posterior_samples_path,
            require_series=display,
            generated_by=None if posterior_samples_path else "Evaluator.run",
        )
        print(f"  Loaded posterior samples from {bundle['path']}")
        if bundle["meta"]["param_space"] != "physical":
            raise ValueError(
                f"plot_posterior_full_range expects physical-space samples, got "
                f"param_space={bundle['meta']['param_space']!r} in {bundle['path']}"
            )
        # The released num_visits priors have no ``parameters`` block.
        with open(os.path.join(artifacts_dir, "prior_args.yaml")) as f:
            prior_params = yaml.safe_load(f).get("parameters", {})

        names = [str(p) for p in bundle["param_names"]]
        n = len(names)
        labels, prior_bounds = {}, {}
        for p in names:
            cfg = prior_params.get(p, {})
            labels[p] = f"${cfg['latex']}$" if "latex" in cfg else p
            mult = float(cfg.get("multiplier", 1.0))
            dist = cfg.get("distribution", {})
            if dist.get("type") == "uniform":
                prior_bounds[p] = (dist["lower"] * mult, dist["upper"] * mult)

        series_meta = {s["name"]: s for s in bundle["meta"].get("series", [])}
        series_idx = [list(bundle["series_names"]).index(name) for name in display]
        # (n_display, n_guide, n_params)
        theta = bundle["theta"][series_idx, data_index]
        colors = [series_meta.get(name, {}).get("color", NF_SERIES_COLORS[name]) for name in display]
        contour_colors = [
            matplotlib.colors.to_hex(0.6 * np.array(matplotlib.colors.to_rgb(c))) for c in colors
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            full = [
                getdist.MCSamples(samples=theta[k], names=names, settings=GETDIST_SETTINGS)
                for k in range(len(display))
            ]
        window = getdist_view_ranges(full)
        # Per series: indices of the samples drawn as 2D dots (all, or a random
        # max_scatter of them). Everything else below uses every sample.
        n_samples = theta.shape[1]
        n_shown = n_samples if max_scatter is None else min(max_scatter, n_samples)
        rng = np.random.default_rng(0)
        shown = [
            np.arange(n_samples) if n_shown == n_samples
            else np.sort(rng.choice(n_samples, n_shown, replace=False))
            for _ in display
        ]
        # (n_display, n_guide): sample lies outside the window in any parameter
        outside = np.zeros(theta.shape[:2], dtype=bool)
        for c, p in enumerate(names):
            outside |= (theta[..., c] < window[p][0]) | (theta[..., c] > window[p][1])
        # Same contours as plot_posterior: GetDist on the in-window samples.
        in_window = [_subset_mcsamples(s, ~out) for s, out in zip(full, outside)]
        # Levels corrected for the masked samples, so contours enclose ``levels`` of all.
        series_levels = [
            _in_window_levels(levels, ~out, name) for out, name in zip(outside, display)
        ]
        # Axes are linear inside the window and log beyond, spanning the samples
        # (5% pad in scaled units); wider prior-bound lines are clipped.
        scales, lims = {}, {}
        for c, p in enumerate(names):
            scales[p] = _window_log_scale(*window[p])
            forward, inverse = scales[p]
            lo, hi = forward([theta[..., c].min(), theta[..., c].max()])
            lims[p] = tuple(inverse([lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)]))

        # Same panel spacing as plot_posterior, with tick labels only on the
        # outer edges. Past 5 parameters the figure grows instead of the panels
        # shrinking, so the parameter names keep their 5-parameter size.
        fig_width = 10 * max(1, n / 5)
        _, title_fs, legend_fs = triangle_font_sizes(fig_width, n)
        axis_fs, _, _ = triangle_font_sizes(10, min(n, 5))
        fig, axes = plt.subplots(n, n, figsize=(fig_width, fig_width), squeeze=False,
                                 gridspec_kw=dict(wspace=0.12, hspace=0.12))
        # Margins match plot_posterior; extra right margin for the 1D counts.
        fig.subplots_adjust(left=0.09, right=0.91, bottom=0.06, top=0.95)
        # Text inside and around a panel is sized for its longest line, the note
        # header (22 characters, each about 0.6 em wide), to fit the panel.
        panel_width = fig_width * axes[0, 0].get_position().width  # inches
        panel_fs = min(axis_fs, 72 * panel_width / (0.6 * 22))
        line = 1.3 * panel_fs / (72 * panel_width)  # note line height, fraction of the panel
        # Room for a 5-character label between ticks.
        min_gap = 5 * 0.6 * panel_fs / (72 * panel_width)
        ticks = {p: _window_log_ticks(*window[p], *lims[p], min_gap) for p in names}
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                    continue
                if i == j:
                    p = names[i]
                    # One bin width over the full range (independent of the axis
                    # scale), aligned so the window edges fall on bin edges.
                    x_min, x_max = theta[..., i].min(), theta[..., i].max()
                    wl, wh = window[p]
                    width = (wh - wl) / window_bins
                    k0, k1 = np.floor((x_min - wl) / width), np.ceil((x_max - wl) / width)
                    capped = k1 - k0 > max_bins
                    if capped:
                        edges = np.linspace(x_min, x_max, max_bins + 1)
                        width = edges[1] - edges[0]
                    else:
                        edges = wl + width * np.arange(k0, k1 + 1)
                    # Guard the ends against float round-off dropping the min/max samples.
                    edges[0], edges[-1] = min(edges[0], x_min), max(edges[-1], x_max)
                    # Notes: a header, then one line per series with its counts.
                    if p in prior_bounds:
                        header, limits = "outside prior / window", [prior_bounds[p], window[p]]
                    else:
                        header, limits = "outside window", [window[p]]
                    notes = [(header, "0.3")]
                    peak = 0
                    for k, name in enumerate(display):
                        x = theta[k, :, i]
                        counts, _, _ = ax.hist(x, bins=edges, histtype="step", color=colors[k],
                                               lw=1.3, label=name)
                        peak = max(peak, counts.max())
                        n_out = [str(((x < lo) | (x > hi)).sum()) for lo, hi in limits]
                        notes.append((f"{name}: " + " / ".join(n_out), colors[k]))
                    for row, (note, color) in enumerate(notes):
                        ax.text(0.02, 0.98 - row * line, note, color=color, va="top",
                                transform=ax.transAxes, fontsize=panel_fs)
                    # The histograms and the lines at the bounds end below the notes.
                    data_top = 1 - line * (len(notes) + 0.5)
                    ax.set_yscale("log")
                    ax.set_ylim(0.5, 0.5 * (2 * peak) ** (1 / data_top))
                    if p in prior_bounds:
                        for v in prior_bounds[p]:
                            ax.axvline(v, ymax=data_top, color="k", ls=":", lw=0.8)
                    for v in window[p]:
                        ax.axvline(v, ymax=data_top, color="0.4", ls="--", lw=0.8)
                    # Counts on the right: the panel to the right is empty.
                    ax.yaxis.tick_right()
                    ax.yaxis.set_label_position("right")
                    ax.set_ylabel(
                        f"counts per {width:.2g}"
                        + (f"\n(capped at {max_bins} bins)" if capped else ""),
                        fontsize=panel_fs,
                    )
                    ax.set_xscale("function", functions=scales[p])
                    ax.set_xlim(lims[p])
                    ax.xaxis.set_major_locator(FixedLocator(ticks[p]))
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                else:
                    px, py = names[j], names[i]
                    # Every shown sample in one style, in and out of the window;
                    # the contours on top carry the structure inside the window.
                    for k in range(len(display)):
                        pts = theta[k, shown[k]]
                        ax.scatter(pts[:, j], pts[:, i], s=3, color=colors[k],
                                   alpha=0.4, lw=0, rasterized=True, zorder=1)
                    for k, sample in enumerate(in_window):
                        density = sample.get2DDensityGridData(
                            px, py, num_plot_contours=len(levels), get_density=True
                        )
                        thresholds = sorted(density.getContourLevels(series_levels[k]))
                        fill_colors = [
                            matplotlib.colors.to_hex(
                                (1 - blend) * np.array(matplotlib.colors.to_rgb(colors[k])) + blend
                            )
                            for blend in np.linspace(0.48, 0.18, len(levels))
                        ]
                        ax.contourf(
                            density.x,
                            density.y,
                            density.P,
                            [*thresholds, density.P.max() + 1],
                            colors=fill_colors,
                            alpha=0.38,
                            zorder=2,
                        )
                        ax.contour(
                            density.x,
                            density.y,
                            density.P,
                            thresholds,
                            colors=[contour_colors[k]],
                            linestyles="-",
                            linewidths=1.0,
                            zorder=3,
                        )
                    if px in prior_bounds and py in prior_bounds:
                        (xl, xh), (yl, yh) = prior_bounds[px], prior_bounds[py]
                        ax.add_patch(Rectangle((xl, yl), xh - xl, yh - yl, fill=False,
                                               ls=":", lw=0.8, color="k"))
                    (wxl, wxh), (wyl, wyh) = window[px], window[py]
                    ax.add_patch(Rectangle((wxl, wyl), wxh - wxl, wyh - wyl, fill=False,
                                           ls="--", lw=0.8, color="0.4"))
                    ax.set_xscale("function", functions=scales[px])
                    ax.set_yscale("function", functions=scales[py])
                    ax.set_xlim(lims[px])
                    ax.set_ylim(lims[py])
                    for axis, q in ((ax.xaxis, px), (ax.yaxis, py)):
                        axis.set_major_locator(FixedLocator(ticks[q]))
                        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                    ax.tick_params(top=True, right=True, labelleft=j == 0)
                    if j == 0:
                        ax.set_ylabel(labels[py], fontsize=axis_fs)
                ax.tick_params(which="both", direction="in", labelsize=panel_fs,
                               labelbottom=i == n - 1)
                if i == n - 1:
                    ax.set_xlabel(labels[names[j]], fontsize=axis_fs)

        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        handles += [Line2D([0], [0], ls="", marker="o", ms=3, color="0.4", alpha=0.5),
                    Line2D([0], [0], ls="--", lw=0.8, color="0.4")]
        sample_note = (
            f"{_fmt_sample_count(n_samples)}/series" if n_shown == n_samples
            else f"{_fmt_sample_count(n_shown)} of {_fmt_sample_count(n_samples)} shown/series"
        )
        legend_labels += [f"samples ({sample_note})",
                          "plot window (GetDist); axes log beyond it"]
        if prior_bounds:
            handles.append(Line2D([0], [0], ls=":", lw=0.8, color="k"))
            legend_labels.append("prior bounds")
        fig.legend(handles, legend_labels, loc="upper right", bbox_to_anchor=(0.99, 0.96),
                   fontsize=legend_fs)

        step = bundle["meta"].get("step")
        level_label = ", ".join(f"{level:.0%}" for level in levels)
        fig.suptitle(f"Posterior Evaluation (full sample range; {level_label}) - "
                     f"Run: {self.run_id[:8]}, step {step}", fontsize=title_fs, weight="bold")
        if filename is None:
            filename = f"posterior_full_range_step{step}"
        self.save_figure(
            fig,
            filename=filename,
            save_dir=save_dir,
            dpi=dpi,
            run_id=self.run_id,
            experiment_id=self.experiment_id,
            close_fig=False,
            display_fig=False,
        )
        return fig

    def plot_designs(
        self,
        design_args=None,
        designs_file=None,
        mode=None,
        figsize=(12, 6),
        alpha=0.6,
        linewidth=0.8,
        marker_size=60,
        cmap='viridis',
        color_dim=0,
        labels=None,
        title=None,
        filename=None,
        save_dir=None,
        dpi=400
    ):
        """
        Plot design space using either parallel coordinates or spatial plots.
        
        When mode=None (default), automatically selects:
        - "parallel" for designs with > 4 dimensions
        - "spatial" for designs with <= 4 dimensions
        
        Args:
            design_args (dict or str, optional): Design arguments dictionary or path to YAML file.
                If None and designs_file is None, will try to load from run artifacts.
            designs_file (str, optional): Path to a design .npz archive or its directory.
                If None, designs will be loaded/generated from design_args or run artifacts.
            mode (str, optional): Plotting mode. "parallel" for parallel coordinates, "spatial" for spatial plots.
                If None, auto-selects based on dimensionality (parallel if n_dims > 4, else spatial).
            figsize (tuple): Figure size (default: (12, 6) for parallel, (10, 8) for spatial).
            alpha (float): Transparency (default: 0.6 for parallel, 0.9 for spatial).
            linewidth (float): Width of lines for parallel coordinates (default: 0.8).
            marker_size (int/float): Size of markers for spatial plots (default: 60).
            cmap (str): Colormap for coloring (default: 'viridis').
            color_dim (int): Dimension index to use for coloring in parallel mode (default: 0).
            labels (list/tuple, optional): Custom labels for each dimension.
            title (str, optional): Figure title.
            filename (str, optional): Name of the file to save the plot to.
            save_dir (str, optional): Directory to save the plot to.
            dpi (int, optional): DPI for saving the figure.
            
        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        device = "cuda:0"
        experiment = None
        nominal_design = None
        optimal_design = None
        
        # Load designs
        if designs_file is not None:
            # Load from file
            resolved_path = resolve_design_input_path(designs_file)
            designs = load_designs_array(resolved_path)
            if designs.ndim == 1:
                designs = designs.reshape(1, -1)
            elif designs.ndim != 2:
                raise ValueError("Designs must be 1D or 2D (n_designs, n_dims).")
            
            # Get labels if not provided
            if labels is None:
                labels = read_design_pool_labels(resolved_path)
            if labels is None:
                n_dims = designs.shape[1]
                axes_labels = [f'Dim {i+1}' for i in range(n_dims)]
            else:
                if not isinstance(labels, (list, tuple)):
                    raise ValueError("labels must be a list or tuple")
                if len(labels) != designs.shape[1]:
                    raise ValueError(f"labels must contain {designs.shape[1]} entries, received {len(labels)}.")
                axes_labels = list(labels)
        else:
            # Load/generate from design_args or run artifacts
            run_obj = self.run_data['run_obj']
            run_args = self.run_data['params']
            
            # If design_args is None, try to load from artifacts
            if design_args is None:
                artifact_uri = run_obj.info.artifact_uri
                if artifact_uri.startswith("file://"):
                    artifact_path = artifact_uri[7:]
                else:
                    artifact_path = artifact_uri
                
                design_args_artifact_path = artifact_path + "/design_args.yaml"
                if os.path.exists(design_args_artifact_path):
                    print(f"Loading design_args from run artifacts: {design_args_artifact_path}")
                    with open(design_args_artifact_path, 'r') as f:
                        design_args = yaml.safe_load(f)
                else:
                    raise FileNotFoundError(f"design_args not found in run artifacts at {design_args_artifact_path} and design_args was not provided")
            
            # Load design_args from YAML file if it's a string path
            if isinstance(design_args, str):
                if not os.path.exists(design_args):
                    raise FileNotFoundError(f"Design args file not found: {design_args}")
                with open(design_args, 'r') as f:
                    design_args = yaml.safe_load(f)
            
            # Validate design_args
            if not isinstance(design_args, dict):
                raise ValueError("design_args must be a dictionary or path to a YAML file")
            
            # Initialize experiment to get designs
            experiment = init_experiment(
                run_obj, run_args, device=device,
                design_args=design_args, global_rank=0, verbose=False
            )
            
            designs = experiment.designs.cpu().numpy()
            nominal_design = experiment.nominal_design.cpu().numpy()
            exp_id = self.experiment_id
            optimal_design_path = f"{self.storage_path}/mlruns/{exp_id}/{self.run_id}/artifacts/optimal_design.npy"
            if os.path.exists(optimal_design_path):
                optimal_design = np.load(optimal_design_path)
            
            # Get labels
            if labels is not None:
                if not isinstance(labels, (tuple, list)) or len(labels) != designs.shape[1]:
                    raise ValueError(f"labels must be a tuple/list of length {designs.shape[1]}, got {labels}")
                axes_labels = list(labels)
            else:
                if hasattr(experiment, 'design_labels') and experiment.design_labels is not None:
                    axes_labels = [f'${label}$' if not label.startswith('$') else label for label in experiment.design_labels]
                elif 'labels' in design_args:
                    axes_labels = [f'${label}$' if not label.startswith('$') else label for label in design_args['labels']]
                else:
                    n_dims = designs.shape[1]
                    axes_labels = [f'$f_{i}$' for i in range(n_dims)]
        
        # Validate designs
        if designs.shape[0] == 0:
            raise ValueError("No designs found.")
        n_designs, n_dims = designs.shape
        
        # Auto-select mode if not specified
        if mode is None:
            mode = "parallel" if n_dims > 4 else "spatial"
        
        if mode not in ["parallel", "spatial"]:
            raise ValueError(f"mode must be 'parallel' or 'spatial', got '{mode}'")
        
        # Validate spatial mode dimensions
        if mode == "spatial" and (n_dims < 1 or n_dims > 4):
            raise ValueError(f"spatial mode only supports 1D to 4D designs. Found {n_dims} dimensions.")
        
        # Set figure title
        figure_title = title or "Design Space"
        
        if mode == "parallel":
            # Parallel coordinates mode
            # Validate color_dim
            if not isinstance(color_dim, int) or color_dim not in range(n_dims):
                raise ValueError(f"color_dim must be an integer 0-{n_dims-1}, got {color_dim}")
            
            # Extract dimensions
            dim_data = {i: designs[:, i] for i in range(n_dims)}
            color_values = dim_data[color_dim]
            
            # Create figure
            fig, ax = plt.subplots(figsize=figsize)
            
            # Parallel axes positions
            x_positions = np.arange(n_dims)
            
            # Color by specified dimension values
            color_min = color_values.min()
            color_max = color_values.max()
            
            # Get colormap
            colormap = plt.get_cmap(cmap)
            # Normalize color values to [0, 1] for colormap
            color_normalized = (color_values - color_min) / (color_max - color_min + 1e-10)
            colors = colormap(color_normalized)
            
            # Plot lines for each design
            for i in range(len(designs)):
                values = [dim_data[j][i] for j in range(n_dims)]
                ax.plot(x_positions, values, color=colors[i], alpha=alpha, linewidth=linewidth)
            
            if nominal_design is not None:
                ax.plot(x_positions, nominal_design, color='black', alpha=1.0, linewidth=2, label='Nominal Design', zorder=3)
            
            if optimal_design is not None:
                ax.plot(x_positions, optimal_design, color='red', alpha=1.0, linewidth=2, linestyle='--', label='Optimal Design', zorder=3)
            
            # Set axis properties
            ax.set_xticks(x_positions)
            ax.set_xticklabels(axes_labels, fontsize=12)
            ax.set_ylabel('Tracer Fraction', fontsize=12)
            ax.grid(True, alpha=0.3, linestyle='--')

            if nominal_design is not None or optimal_design is not None:
                ax.legend()
            
            # Set y-axis limits to show full range
            all_values = np.concatenate([dim_data[j] for j in range(n_dims)])
            y_min = all_values.min() * 0.5
            y_max = all_values.max() * 1.1
            ax.set_ylim(y_min, y_max)
            
            plt.tight_layout()
            
        else:
            # Spatial mode
            if n_dims == 1:
                fig, ax = plt.subplots(figsize=figsize)
                x = designs[:, 0]
                y = np.zeros_like(x)
                ax.axhline(0, color='black', linewidth=1.0, alpha=0.5)
                ax.scatter(x, y, color='black', s=marker_size)
                ax.set_xlabel(axes_labels[0])
                ax.set_yticks([])
                ax.set_ylim(-1, 1)
                ax.set_title(figure_title, fontsize=14, weight='bold')
                ax.grid(False)
            elif n_dims == 2:
                fig, ax = plt.subplots(figsize=figsize)
                ax.scatter(designs[:, 0], designs[:, 1], color='black', s=marker_size)
                ax.set_xlabel(axes_labels[0])
                ax.set_ylabel(axes_labels[1])
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_title(figure_title, fontsize=14, weight='bold')
            else:
                # 3D or 4D
                fig = plt.figure(figsize=figsize)
                ax = fig.add_subplot(111, projection='3d')
                if n_dims == 3:
                    ax.scatter(
                        designs[:, 0],
                        designs[:, 1],
                        designs[:, 2],
                        color='black',
                        s=marker_size,
                        alpha=alpha
                    )
                else:  # 4D
                    color_values = designs[:, 3]
                    scatter = ax.scatter(
                        designs[:, 0],
                        designs[:, 1],
                        designs[:, 2],
                        c=color_values,
                        cmap=cmap,
                        s=marker_size,
                        alpha=alpha
                    )
                    cbar = fig.colorbar(scatter, ax=ax, shrink=0.8, aspect=20, pad=0.1)
                    cbar.set_label(axes_labels[3], fontsize=12)
                ax.set_xlabel(axes_labels[0])
                ax.set_ylabel(axes_labels[1])
                ax.set_zlabel(axes_labels[2])
                ax.set_title(figure_title, fontsize=14, weight='bold', pad=10)
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()

        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi, close_fig=False, display_fig=False)
        
        return fig
    
    def _get_eig_data(self, eval_step=None, eig_data=None, eig_kind='variable'):
        """
        Helper method to load EIG data from artifacts directory.
        Finds the artifacts directory by searching for the run_id without needing experiment_id.

        Args:
            eval_step (str or int, optional): Step to load data for.
            eig_data (dict, optional): Pre-loaded eig_data to use instead of reading from disk.
            eig_kind (str): Passed to ``load_eig_data_file`` when reading from disk.

        Returns:
            tuple: (eig_data_dict, artifacts_dir)
        """
        if eig_data is not None:
            return eig_data
        # Prefer an explicitly-provided in-memory eig_data (set by the Evaluator to
        # its own live dict) over rediscovering the "newest complete file" on disk.
        # The disk scan is fragile when multiple evals share a run's artifacts dir
        # (it can pick another run's complete-but-incompatible file).
        override = getattr(self, "_eig_data_override", None)
        if override is not None:
            return override
        if self._experiment_id is not None:
            artifacts_dir = f"{self.storage_path}/mlruns/{self._experiment_id}/{self.run_id}/artifacts"
        else:
            # Search for the run_id in the mlruns directory structure
            mlruns_dir = f"{self.storage_path}/mlruns"
            if not os.path.exists(mlruns_dir):
                raise ValueError(f"MLruns directory not found: {mlruns_dir}")
            
            # Search through all experiment directories for this run_id
            artifacts_dir = None
            for exp_dir in glob_module.glob(f"{mlruns_dir}/*"):
                if os.path.isdir(exp_dir):
                    run_dir = os.path.join(exp_dir, self.run_id)
                    if os.path.exists(run_dir):
                        artifacts_dir = os.path.join(run_dir, "artifacts")
                        # Cache the experiment_id for future use
                        self._experiment_id = os.path.basename(exp_dir)
                        break
            
            if artifacts_dir is None or not os.path.exists(artifacts_dir):
                raise ValueError(f"Could not find artifacts directory for run {self.run_id}")
        
        json_path, eig_data = self.load_eig_data_file(
            artifacts_dir, eval_step=eval_step, eig_kind=eig_kind
        )
        return eig_data
    
    
    def design_comparison(self, eval_step=None, width=0.2, log_scale=True, use_fractional=False, filename=None, save_dir=None, dpi=400, **kwargs):
        """
        Plots a bar chart comparing the nominal and optimal design.
        
        Args:
            eval_step (str or int, optional): Step to evaluate. If None, uses most recent.
            width (float): Width of the bars in the bar chart (default: 0.2)
            log_scale (bool): Whether to use log scale for y-axis (default: True)
            use_fractional (bool): Whether to plot fractional values or absolute quantities (default: False)
            
        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        print(f"Generating design comparison plot...")
        
        # Load EIG data
        eig_data = self._get_eig_data(eval_step=eval_step)
        
        # Get step data
        if eval_step is None:
            # Find the most recent step
            step_keys = [k for k in eig_data.keys() if k.startswith('step_')]
            if not step_keys:
                raise ValueError("No step data found in EIG data file")
            eval_step = max(step_keys, key=lambda x: int(x.split('_')[1]))
        
        step_str = str(eval_step) if not isinstance(eval_step, str) or not eval_step.startswith('step_') else eval_step
        if not step_str.startswith('step_'):
            step_str = f"step_{step_str}"
        
        if step_str not in eig_data:
            raise ValueError(f"Step {eval_step} not found in EIG data")
        
        step_data = eig_data[step_str]
        variable_data = step_data.get('variable', {})
        
        # Get designs and EIGs
        input_designs = np.array(eig_data.get('input_designs', []))
        if input_designs.size == 0:
            raise ValueError("No input designs found in EIG data")
        
        eig_values = np.array(variable_data.get('eigs_avg', []))
        if eig_values.size == 0:
            raise ValueError("No EIG values found in EIG data")
        
        # Get optimal design
        optimal_idx = np.argmax(eig_values)
        optimal_design = input_designs[optimal_idx]
        optimal_eig = float(eig_values[optimal_idx])
        
        nominal_eig = nominal_value(eig_data, variable_data, step_data.get('nominal'))
        
        # Initialize experiment to get design labels and nominal design
        experiment = self.get_experiment()
        nominal_design = experiment.nominal_design.cpu().numpy()
        nominal_total_obs = experiment.nominal_total_obs
        design_labels = experiment.design_labels
        
        # Determine whether to use fractional or absolute values
        if use_fractional:
            nominal_design_plot = nominal_design
            design_plot = optimal_design
            max_tracers = np.array([experiment.num_targets[target] for target in design_labels])
            max_tracers = max_tracers / nominal_total_obs
            ylabel = 'Fraction of Total Tracers'
        else:
            nominal_design_plot = nominal_design * nominal_total_obs
            design_plot = optimal_design * nominal_total_obs
            max_tracers = np.array([experiment.num_targets[target] for target in design_labels])
            ylabel = 'Number of Tracers'
        
        # Set the positions for the bars
        x = np.arange(len(design_labels))
        
        fig, ax = plt.subplots(figsize=(14, 7))
        for i, max_val in enumerate(max_tracers):
            rect = Rectangle((x[i] - width, 0), width*2, max_val,
                           facecolor='gray', alpha=0.3, edgecolor='none')
            ax.add_patch(rect)
            x_left = x[i] - width
            x_right = x[i] + width
            y_top = max_val
            ax.plot([x_left, x_right], [y_top, y_top], 'k:', linewidth=1.5, alpha=0.7)
            ax.plot([x_left, x_left], [0, y_top], 'k:', linewidth=1.5, alpha=0.7)
            ax.plot([x_right, x_right], [0, y_top], 'k:', linewidth=1.5, alpha=0.7)
        
        # Create labels with EIG values
        nominal_label = 'Nominal Design'
        if nominal_eig is not None:
            nominal_label += f', EIG: {nominal_eig:.3f} bits'
        optimal_label = 'Optimal Design'
        if optimal_eig is not None:
            optimal_label += f', EIG: {optimal_eig:.3f} bits'
        
        bars1 = ax.bar(x - width/2, nominal_design_plot, width, label=nominal_label, color='tab:blue')
        bars2 = ax.bar(x + width/2, design_plot, width, label=optimal_label, color='tab:orange')
        
        max_label = 'Max Possible Tracers' if not use_fractional else 'Max Possible Fraction'
        ax.plot([], [], 'k:', linewidth=1.5, alpha=0.7, label=max_label)
        
        ax.set_xlabel('Tracer Class', fontsize=12, weight='bold')
        ax.set_ylabel(ylabel, fontsize=12, weight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(design_labels)
        ax.legend(fontsize=14)
        if log_scale:
            ax.set_yscale('log')

        title = f"Design Comparison - Run: {self.run_id[:8]}"
        plt.suptitle(title, fontsize=16, weight='bold')
        plt.tight_layout()
        
        # Save figure automatically
        self.save_figure(
            fig, filename=filename, save_dir=save_dir, dpi=dpi, 
            run_id=self.run_id, experiment_id=self.experiment_id, close_fig=False, display_fig=False
            )
        
        return fig
    
    def posterior_steps(
        self, 
        steps, 
        levels=[0.68], 
        filename=None, 
        save_dir=None, 
        dpi=400, 
        guide_samples=1000,
        transform_output=None,
        **kwargs
    ):
        """
        Plots posterior distributions at different training steps for a single run.
        
        Args:
            steps (list): List of steps to plot. Can include 'last' or 'loss_best' as special values.
            levels (float or list): Contour level(s) to plot (default: [0.68]).
            transform_output (bool, optional): Transform NF samples to physical space when
                transform_input is enabled. Defaults to True for param_space=physical (same as
                plot_posterior / Evaluator nf_transform_output).
            eval_step (str or int, optional): If provided, used to load EIG data for reference.
            
        Returns:
            GetDist plotter object.
        """
        # Normalize levels to always be a list
        if isinstance(levels, (int, float)):
            levels = [levels]
        
        print(f"Running posterior steps evaluation...")
        colors = plt.cm.viridis_r(np.linspace(0, 1, len(steps)))
        
        all_samples = []
        all_colors = []
        custom_legend = []
        
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        run_obj = self.run_data['run_obj']
        run_args = self.run_data['params']
        transform_output = self.resolve_nf_transform_output(
            transform_output, run_args.get("param_space", "physical")
        )

        # Initialize experiment once (experiment_args overrides flow through get_experiment)
        experiment = self.get_experiment(device=device)
        
        for i, step in enumerate(steps):
            # Load model for this step
            posterior_flow, _ = load_model(experiment, step, run_obj, run_args, device, global_rank=0)
            auto_seed(1)  # Use consistent seed
            
            # Use experiment.get_guide_samples directly (returns MCSamples object)
            nominal_context = experiment.nominal_context
            samples_gd = experiment.get_guide_samples(
                posterior_flow, nominal_context, 
                num_samples=guide_samples,
                transform_output=transform_output,
            )
            
            all_samples.append(samples_gd)
            color_hex = matplotlib.colors.to_hex(colors[i % len(colors)])
            all_colors.append(color_hex)
            
            if step == 'last':
                step_label = run_args.get("total_steps", "Last")
            elif step == 'loss_best':
                step_label = 'Best Loss'
            else:
                step_label = step
            custom_legend.append(
                Line2D([0], [0], color=color_hex, 
                        label=f'Step {step_label}', linewidth=1.2)
            )
        
        # Get nominal samples using reference experiment (already initialized above)
        nominal_added = False
        try:
            nominal_samples_gd = experiment.get_nominal_samples(
                transform_output=not transform_output
            )
            all_samples.append(nominal_samples_gd)
            all_colors.append('black')
            nominal_added = True
        except NotImplementedError:
            print(
                f"Warning: get_nominal_samples not implemented for {self.cosmo_exp}, "
                "plotting NF step posteriors only."
            )
        
        plot_width = 12
        g = self.plot_triangle(all_samples, all_colors, levels=levels, width_inch=plot_width)
        
        if getattr(experiment, "central_params", None):
            plotted_params = all_samples[0].paramNames.list()
            self._mark_central_parameter_values(
                g, experiment, transform_output=transform_output, plotted_params=plotted_params
            )

        # Calculate dynamic font sizes
        n_params = len(all_samples[0].paramNames.names)
        _, title_fontsize, legend_fontsize = triangle_font_sizes(plot_width, n_params)

        if g.fig.legends:
            for legend in g.fig.legends:
                legend.remove()

        if nominal_added:
            nominal_label = 'DESI' if self.cosmo_exp == 'num_tracers' else 'Nominal Design'
            custom_legend.append(
                Line2D([0], [0], color='black', label=nominal_label, linewidth=1.2)
            )
        g.fig.set_constrained_layout(True)
        leg = g.fig.legend(handles=custom_legend, loc='upper right', bbox_to_anchor=(0.99, 0.96), fontsize=legend_fontsize)
        leg.set_in_layout(False)
        title = f"Posterior Steps - Run: {self.run_id[:8]}"
        g.fig.suptitle(title, fontsize=title_fontsize, weight='bold')
        
        if filename is None:
            filename = 'posterior_steps'
        # Save figure automatically
        self.save_figure(
            g.fig, filename=filename, save_dir=save_dir, dpi=dpi, 
            run_id=self.run_id, experiment_id=self.experiment_id, close_fig=False, display_fig=False
            )
        
        return g
    
    def _extract_run_eig_data(self, eval_step=None, include_nominal=True, eig_data=None):
        """
        Extract EIG plotting data from run's MLflow artifacts into a kwargs dict for eig_designs().
        Accepts: eval_step, include_nominal, and any future options.
        """
        if eig_data is None:
            eig_data = self._get_eig_data(eval_step=eval_step)
        eval_step, step_str = resolve_eig_step(eig_data, eval_step)

        step_data = eig_data[step_str]
        variable_data = step_data.get('variable', {})

        input_designs = np.array(eig_data.get('input_designs', []))
        if input_designs.size == 0:
            raise ValueError("No input designs found in EIG data")

        eig_values = np.array(variable_data.get('eigs_avg', []))
        eig_std_values = np.array(variable_data.get('eigs_std', [])) if 'eigs_std' in variable_data else np.zeros_like(eig_values)
        grid_data = variable_data.get('grid', {})
        grid_eig_values = np.array(grid_data.get('eigs_avg', [])) if grid_data else None
        grid_eig_std_values = np.array(grid_data.get('eigs_std', [])) if grid_data else None

        nominal_eig = None
        nominal_grid = None
        if include_nominal:
            nominal_eig = nominal_value(eig_data, variable_data, step_data.get('nominal'))
            nominal_grid = nominal_grid_eig(eig_data, step_str)

        experiment = self.get_experiment()

        sort_title = "Sorted"
        title = f'{sort_title} EIG per Design - Run: {self.run_id[:8]}'

        data_dict = dict(
            eig_values=eig_values,
            input_designs=input_designs,
            design_labels=experiment.design_labels,
            nominal_design=eig_data.get('nominal_design'),
            eig_std_values=eig_std_values,
            nominal_eig=nominal_eig,
            nominal_index=eig_data.get('nominal_index'),
            grid_eig_values=grid_eig_values,
            grid_eig_std_values=grid_eig_std_values,
            nominal_grid_eig=nominal_grid,
            include_nominal=include_nominal,
            title=title
        )

        return data_dict, eval_step, eig_data

    def eig_designs(self, **kwargs):
        """
        Loads EIG data from MLflow artifacts and calls BasePlotter.eig_designs().

        Accepts: eval_step, sort, sort_step, include_nominal, passes extra kwargs to plotting method.

        eval_step can be a single step or a list of steps. When a list is provided, each step's
        EIG curve is overlaid; the last step is used for sorting and the optimal-design marker.
        """
        # Use the last step as primary for _extract_eig_data (grid, nominal, etc.)
        eval_step = kwargs.get('eval_step', None)
        include_nominal = kwargs.get('include_nominal', True)
        eig_data_override = kwargs.pop('eig_data', None)
        primary_step = eval_step[-1] if isinstance(eval_step, list) else eval_step
        data, _, eig_data = self._extract_run_eig_data(
            eval_step=primary_step, include_nominal=include_nominal, eig_data=eig_data_override,
        )

        if isinstance(eval_step, list) and len(eval_step) > 1:
            eig_values_list = []
            eig_std_list = []
            eig_labels_list = []
            for s in eval_step:
                try:
                    _, sk = resolve_eig_step(eig_data, s)
                except ValueError as e:
                    print(f"Warning: skipping step {s}: {e}")
                    continue
                variable_data = eig_data[sk].get('variable', {})
                eig_vals = variable_data.get('eigs_avg')
                if eig_vals is None:
                    continue
                eig_values_list.append(np.asarray(eig_vals, dtype=float))
                eig_std_list.append(np.asarray(variable_data.get('eigs_std', np.zeros_like(eig_values_list[-1])), dtype=float))
                eig_labels_list.append(f'Step {sk.split("_")[1]}')

            data['eig_values'] = eig_values_list
            data['eig_std_values'] = eig_std_list
            data['eig_labels'] = eig_labels_list

        # Remove arguments that are only for this wrapper, not for BasePlotter
        for skip in ['eval_step']:
            if skip in kwargs:
                kwargs.pop(skip)

        kwargs.update(**data)

        return super().eig_designs(experiment_id=self.experiment_id, run_id=self.run_id, **kwargs)

    def eig_designs_marginal(self, subset, eval_step=None, sort=True, include_nominal=False,
                             eig_data=None, **kwargs):
        """Plot marginal EIG-vs-design for a parameter subset.

        Reads the ``marginal`` block written by Evaluator.get_marginal_eig
        (``eig_data[step_N]["marginal"][subset_id]``) and reuses
        BasePlotter.eig_designs for rendering, restricted to the subset.

        Args:
            subset (list[str]): Parameter names defining the marginal subset.
            eval_step: Step to plot (defaults to latest available).
            sort (bool): Sort designs by EIG.
            include_nominal (bool): Overlay the nominal-design marginal EIG.
        """
        if eig_data is None:
            eig_data = self._get_eig_data(eval_step=eval_step, eig_kind='marginal')
        eval_step, step_str = resolve_eig_step(eig_data, eval_step)

        subset_id = "+".join(subset)
        marginal_all = eig_data[step_str].get('marginal', {})
        if subset_id not in marginal_all:
            raise ValueError(
                f"Marginal EIG for subset '{subset_id}' not found in {step_str}. "
                f"Available: {list(marginal_all.keys())}"
            )
        marginal = marginal_all[subset_id]

        input_designs = np.array(eig_data.get('input_designs', []))
        if input_designs.size == 0:
            raise ValueError("No input designs found in EIG data")

        nominal_eig = None
        if include_nominal:
            nominal_eig = nominal_value(eig_data, marginal, marginal.get('nominal'))

        experiment = self.get_experiment()
        labels = ", ".join(marginal.get('params', subset))
        title = f'Sorted Marginal EIG ({labels}) - Run: {self.run_id[:8]}'

        data = dict(
            eig_values=np.array(marginal.get('eigs_avg', []), dtype=float),
            eig_std_values=np.array(marginal.get('eigs_std', []), dtype=float),
            input_designs=input_designs,
            design_labels=experiment.design_labels,
            nominal_design=eig_data.get('nominal_design'),
            nominal_eig=nominal_eig,
            nominal_index=eig_data.get('nominal_index'),
            include_nominal=include_nominal,
            sort=sort,
            title=title,
            filename=f"eig_designs_marginal_{subset_id}",
        )
        data.update(**kwargs)
        return super().eig_designs(experiment_id=self.experiment_id, run_id=self.run_id, **data)


# ============================================================================
# Comparison Plotter Class
# ============================================================================

class ComparisonPlotter(BasePlotter):
    """
    Plotter class for generating comparison plots across multiple MLflow runs.
    Handles posterior comparisons, training comparisons, EIG comparisons, etc.
    """
    
    def __init__(self, cosmo_exp='num_tracers', mlflow_exp=None, run_ids=None, 
                 excluded_runs=None, filter_string=None, run_labels=None, var=None,
                 colors=None):
        """
        Initialize the comparison plotter.
        
        Args:
            cosmo_exp (str): Cosmology experiment folder name.
            mlflow_exp (str, optional): Name of the MLflow experiment. If provided, all runs in this experiment will be used.
            run_ids (list, optional): List of specific run IDs to compare. If provided, mlflow_exp is ignored.
            excluded_runs (list, optional): List of run IDs to exclude. Especially useful when mlflow_exp is passed to skip specific runs across all comparison methods.
            filter_string (str, optional): MLflow filter string.
            run_labels (list, optional): Labels for each run (same order as run_ids / run_data_list). Used by compare_optimal_designs and compare_eigs.
            var (str or list, optional): Default MLflow param(s) used to differentiate runs in labels/grouping.
                Individual compare_* methods can override this by passing their own ``var``.
            colors (list, optional): Colors for each run in ``run_ids`` order. When set, the same
                run always receives the same color across comparison plots regardless of sorting
                or ``sort_reference``. Method-level ``colors`` overrides this for a single call.
        """
        super().__init__(cosmo_exp=cosmo_exp)
        
        if mlflow_exp is None and run_ids is None:
            raise ValueError("Either mlflow_exp or run_ids must be provided")
        if mlflow_exp is not None and run_ids is not None:
            raise ValueError("Cannot provide both mlflow_exp and run_ids. Use run_ids to override mlflow_exp.")
        
        self.mlflow_exp = mlflow_exp
        self.run_ids = run_ids if isinstance(run_ids, list) else [run_ids] if run_ids is not None else None
        self.excluded_runs = excluded_runs or []
        self.filter_string = filter_string
        self.run_labels = run_labels
        self.var = var
        self.colors = [convert_color(c) for c in colors] if colors is not None else None
        
        # Cache for run data (will be populated on first use)
        self._run_data_cache = {}

    def _resolve_var(self, var):
        """Return method-level ``var`` if provided, otherwise the class default."""
        return self.var if var is None else var

    def _var_group_sort_key(self, group_key):
        """
        Sort key for var groups: numeric values descending, strings alphabetical.
        Matches the ordering used by compare_training / compare_posterior.
        """
        base_sort_key = sort_key_for_group_tuple(group_key)
        if isinstance(base_sort_key, tuple):
            return tuple(-val if isinstance(val, (int, float)) else val for val in base_sort_key)
        if isinstance(base_sort_key, (int, float)):
            return -base_sort_key
        return base_sort_key

    def _sort_run_ids_by_var(self, run_data_list, run_ids, var):
        """
        Reorder run_ids by ``var`` values (same order as compare_training).

        Runs missing the requested var(s) are appended at the end in their
        original relative order. If ``var`` is None, returns run_ids unchanged.
        """
        if var is None:
            return list(run_ids)

        vars_list = var if isinstance(var, list) else [var]
        rid_to_params = {r['run_id']: r.get('params', {}) for r in run_data_list}

        keyed = []
        missing = []
        for run_id in run_ids:
            params = rid_to_params.get(run_id, {})
            group_vals = []
            ok = True
            for v_key in vars_list:
                if v_key in params:
                    group_vals.append(params[v_key])
                else:
                    ok = False
                    break
            if ok:
                keyed.append((self._var_group_sort_key(tuple(group_vals)), run_id))
            else:
                missing.append(run_id)

        keyed.sort(key=lambda item: item[0])
        return [run_id for _, run_id in keyed] + missing

    def _canonical_run_id_order(self, run_data_list, run_ids):
        """
        Stable run ordering for color assignment.

        When ``self.run_ids`` is set, colors follow that list's order. Otherwise
        use ``var`` sorting (if configured) or the caller's ``run_ids`` order.
        """
        if not isinstance(run_ids, list):
            run_ids = [run_ids]
        run_id_set = set(run_ids)
        if self.run_ids:
            ordered = [rid for rid in self.run_ids if rid in run_id_set]
            ordered += [rid for rid in run_ids if rid not in set(ordered)]
            return ordered

        var = self._resolve_var(None)
        if var is not None:
            return self._sort_run_ids_by_var(run_data_list, list(run_ids))
        return list(run_ids)

    def _resolve_run_color_map(self, run_data_list, run_ids, colors=None):
        """
        Map each run_id to a color, locked to canonical run order.

        ``colors`` (or ``self.colors``) is indexed by ``self.run_ids`` when that
        list is provided; otherwise by ``_canonical_run_id_order``.
        """
        if not isinstance(run_ids, list):
            run_ids = [run_ids]

        palette_source = colors if colors is not None else self.colors
        assign_ids = self.run_ids if self.run_ids else self._canonical_run_id_order(
            run_data_list, run_ids
        )

        if palette_source is not None:
            if len(palette_source) != len(assign_ids):
                raise ValueError(
                    "colors must match the number of runs in run_ids "
                    f"({len(assign_ids)}), got {len(palette_source)}."
                )
            palette = [convert_color(c) for c in palette_source]
        else:
            prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
            palette = [convert_color(c) for c in prop_cycle]

        color_map = {
            run_id: palette[i % len(palette)]
            for i, run_id in enumerate(assign_ids)
        }
        return {run_id: color_map[run_id] for run_id in run_ids if run_id in color_map}
    
    def _get_run_data_list(self, parse_params=True, filter_string=None):
        """
        Get run data list, using cached values if available.
        
        Args:
            parse_params (bool): Whether to parse MLflow parameters.
            filter_string (str, optional): Override filter_string from __init__.
            
        Returns:
            tuple: (run_data_list, experiment_id, actual_mlflow_exp)
        """
        filter_str = filter_string if filter_string is not None else self.filter_string
        excluded = self.excluded_runs
        cache_key = (parse_params, tuple(excluded) if excluded else (), filter_str)
        
        if cache_key not in self._run_data_cache:
            run_data_list, experiment_id, actual_mlflow_exp = self.get_runs_data(
                mlflow_exp=self.mlflow_exp,
                run_ids=self.run_ids,
                excluded_runs=excluded,
                filter_string=filter_str,
                parse_params=parse_params
            )
            self._run_data_cache[cache_key] = (run_data_list, experiment_id, actual_mlflow_exp)
        
        return self._run_data_cache[cache_key]
    
    def _get_run_id_to_exp_id(self, run_data_list):
        """
        Build a mapping from run_id to exp_id from run_data_list.
        
        Args:
            run_data_list (list): List of run data dictionaries.
            
        Returns:
            dict: Mapping from run_id to exp_id.
        """
        return {run_data['run_id']: run_data['exp_id'] for run_data in run_data_list}
    
    def _resolve_run_labels(self, run_data_list, run_ids, var=None):
        """
        Resolve run labels using self.run_labels, var parameters, or run_id.
        
        Priority: self.run_labels (if available) + var parameters (if specified) > var parameters > run_id[:8]
        When var is specified, it is appended to the base label (from self.run_labels or run_id).
        
        Args:
            run_data_list (list): List of run data dictionaries (full list from _get_run_data_list).
            run_ids (list): List of run IDs to resolve labels for (may be a subset of run_data_list).
            var (str or list, optional): Parameter(s) from MLflow run params to include in the label.
        
        Returns:
            list: List of labels corresponding to run_ids.
        """
        # Convert run_ids to list if it's a single value
        if not isinstance(run_ids, list):
            run_ids = [run_ids]
        
        # Get base labels from self.run_labels if available, otherwise use run_id[:8]
        if self.run_labels is not None and len(self.run_labels) == len(run_data_list):
            rid2lab = {r['run_id']: self.run_labels[i] for i, r in enumerate(run_data_list)}
            base_labels = [rid2lab.get(rid, rid[:8]) for rid in run_ids]
        else:
            base_labels = [rid[:8] for rid in run_ids]
        
        # If var is specified, append var parameters to base labels
        if var is not None:
            vars_list = var if isinstance(var, list) else [var]
            run_labels = []
            for run_id, base_label in zip(run_ids, base_labels):
                run_data_item = next((r for r in run_data_list if r['run_id'] == run_id), None)
                if run_data_item and 'params' in run_data_item:
                    run_params = run_data_item['params']
                    var_parts = [f"{v_key}={run_params[v_key]}" for v_key in vars_list if v_key in run_params]
                    if var_parts:
                        # Append var parameters to base label
                        run_labels.append(f"{base_label}, {', '.join(var_parts)}")
                    else:
                        run_labels.append(base_label)
                else:
                    run_labels.append(base_label)
            return run_labels
        else:
            return base_labels
    
    def _set_legend(self, ax, num_runs, title=None, loc='best', framealpha=0.9, 
                    handles=None, labels=None, fontsize=None):
        """
        Set legend for a plot with appropriate font size based on number of runs.
        
        Args:
            ax: Matplotlib axis object.
            num_runs (int): Number of runs/entries in the legend.
            title (str, optional): Legend title.
            loc (str): Legend location. Default 'best'.
            framealpha (float): Legend frame alpha. Default 0.9.
            handles (list, optional): Explicit legend handles. If None, uses existing handles from ax.
            labels (list, optional): Explicit legend labels. Must be provided if handles is provided.
            fontsize (str or int, optional): Explicit font size. If None, determined automatically based on num_runs.
        
        Returns:
            Legend object.
        """
        # Determine font size if not explicitly provided
        if fontsize is None:
            if num_runs > 10:
                fontsize = 'xx-small'
            elif num_runs > 6:
                fontsize = 'x-small'
            elif num_runs > 4:
                fontsize = 'small'
            else:
                fontsize = 'medium'
        
        # Build legend kwargs
        legend_kwargs = {
            'loc': loc,
            'fontsize': fontsize,
            'framealpha': framealpha
        }
        
        if title is not None:
            legend_kwargs['title'] = title
        
        # Use explicit handles/labels if provided, otherwise let matplotlib auto-detect
        if handles is not None and labels is not None:
            return ax.legend(handles, labels, **legend_kwargs)
        else:
            return ax.legend(**legend_kwargs)

    def _comparison_group_label(self, group_key, group_runs, vars_list, var, run_id_to_label):
        """Build the legend label for a comparison-plot group."""
        label_parts = []
        if run_id_to_label:
            group_run_labels = [
                run_id_to_label.get(run_data_item['run_id'])
                for run_data_item in group_runs
            ]
            group_run_labels = [label for label in group_run_labels if label is not None]
            if group_run_labels:
                label_parts.append(group_run_labels[0])
        if var:
            var_label = ', '.join([f'{vars_list[j]}={val}' for j, val in enumerate(group_key)])
            label_parts.append(var_label)
        if label_parts:
            return ', '.join(label_parts)
        return group_key[:8] if isinstance(group_key, str) else str(group_key)[:8]

    def compare_posterior(self, var=None, guide_samples=10000, show_scatter=False,
                         step='loss_best', seed=1, device="cuda:0",
                         global_rank=0, levels=[0.68], width_inch=10,
                         colors=None, filter_string=None, filename=None, save_dir=None,
                         dpi=400, transform_output=True, display=('nominal', 'optimal'),
                         eval_step=None, plot_prior=True, **kwargs):
        """
        Compare posterior distributions across multiple runs in a triangle plot.

        For each run, plots the ``display`` designs' posteriors from the samples its eval
        saved, sampling the run's flow only when it has none (see ``_run_nf_entries``).
        For num_tracers the DESI MCMC reference is drawn behind the runs.

        Args:
            var (str or list, optional): Parameter(s) to group runs by.
                Defaults to ``self.var`` from ``__init__`` when omitted.
            guide_samples (int): Number of samples to draw from the prior overlay, and
                from a run's flow when it has no saved samples.
            show_scatter (bool): Whether to show scatter points.
            step (str or int): Checkpoint to sample when a run has no saved samples.
            seed (int): Random seed.
            device (str): Device to use.
            global_rank (int or list): Global rank(s) to evaluate. Only rank 0 has saved
                samples; other ranks are sampled from their flows.
            levels (list): List of contour levels to plot.
            width_inch (float): Width of the triangle plot in inches.
            colors (list, optional): List of colors to use for each group.
            filter_string (str, optional): Override filter_string from __init__.
            transform_output (bool): Transform NF samples to physical space (default True).
            display (tuple or str): 'nominal' and/or 'optimal' (default both). With both,
                each run's contours share its color and the series differ by line style
                (``NF_SERIES_LINE_STYLES``: optimal solid, nominal dashed). The DESI
                reference, the measured result at the nominal survey, is dashed black.
            eval_step (str or int, optional): EIG eval step for optimal design; latest if None.
            plot_prior (bool): If True, overlay each group's prior as a faint contour
                (alpha=0.4). Uses black when all groups share the same prior_args,
                otherwise matches group colors.

        Returns:
            GetDist plotter object.
        """
        var = self._resolve_var(var)
        global_ranks = global_rank if isinstance(global_rank, list) else [global_rank]
        plotted_steps = set()

        display = validate_display(display)

        if not isinstance(levels, list):
            levels = [levels]
        
        run_data_list, experiment_id_for_save_path, actual_mlflow_exp_for_title = self._get_run_data_list(
            parse_params=True,
            filter_string=filter_string
        )
        if not run_data_list:
            return None
        
        # Create groups based on var parameter
        vars_list = var if isinstance(var, list) else [var] if var is not None else []
        
        grouped_runs = {}
        for run_data_item in run_data_list:
            if var:
                current_params = run_data_item['params']
                group_values = []
                is_valid_for_grouping = True
                for v_key in vars_list:
                    if v_key in current_params:
                        group_values.append(current_params[v_key])
                    else:
                        is_valid_for_grouping = False
                        break
                
                if is_valid_for_grouping:
                    group_key = tuple(group_values)
                else:
                    continue
            else:
                group_key = run_data_item['run_id']
            
            if group_key not in grouped_runs:
                grouped_runs[group_key] = []
            grouped_runs[group_key].append(run_data_item)
        
        if not grouped_runs:
            print("No valid groups found. Cannot plot.")
            return None
        
        # Create run_id to label mapping if self.run_labels is available
        run_id_to_label = {}
        if self.run_labels is not None and len(self.run_labels) == len(run_data_list):
            run_id_to_label = {r['run_id']: self.run_labels[i] for i, r in enumerate(run_data_list)}
        
        # Sort groups
        if var:
            sorted_group_keys = sorted(grouped_runs.keys(), key=self._var_group_sort_key)
        else:
            sorted_group_keys = self._canonical_run_id_order(
                run_data_list, list(grouped_runs.keys())
            )
        
        all_run_ids = [
            run_data_item['run_id']
            for group_runs in grouped_runs.values()
            for run_data_item in group_runs
        ]
        run_color_map = self._resolve_run_color_map(run_data_list, all_run_ids, colors=colors)

        # Collect samples
        all_samples = []
        all_colors = []
        all_alphas = []
        all_line_styles = []
        # One label per sample; None for extra runs/ranks of a group (no legend entry).
        legend_labels = []
        # Prior overlays are drawn in full; every posterior series is fenced.
        all_fenced = []
        plotted_group_keys = []
        group_labels = {}
        group_prior_entropy = {}
        
        if var is not None:
            if colors is not None:
                if len(colors) < len(sorted_group_keys):
                    print(f"Warning: Only {len(colors)} colors provided for {len(sorted_group_keys)} groups. Repeating colors.")
                group_colors = {group_key: colors[i % len(colors)] for i, group_key in enumerate(sorted_group_keys)}
            else:
                prop_cycle_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
                group_colors = {
                    group_key: prop_cycle_colors[i % len(prop_cycle_colors)]
                    for i, group_key in enumerate(sorted_group_keys)
                }
        else:
            group_colors = {
                group_key: run_color_map[group_key]
                for group_key in grouped_runs
            }
        
        for group_key in sorted_group_keys:
            group_runs = grouped_runs[group_key]
            group_color = group_colors[group_key]
            group_label = self._comparison_group_label(
                group_key, group_runs, vars_list, var, run_id_to_label
            )
            group_labels[group_key] = group_label
            group_prior_entropy[group_key] = self._nominal_prior_entropy_for_run(
                group_runs[0], eval_step=eval_step
            )
            group_has_samples = False
            
            for run_idx, run_data_item in enumerate(group_runs):
                exp_id = run_data_item.get('exp_id')
                if exp_id is None:
                    print(f"Warning: No experiment id for run {run_data_item['run_id']}, skipping.")
                    continue
                for rank_idx, rank in enumerate(global_ranks):
                    try:
                        use_device = device
                        if str(use_device).startswith("cuda") and not torch.cuda.is_available():
                            use_device = "cpu"
                        experiment = init_experiment(
                            run_data_item['run_obj'],
                            run_data_item['params'],
                            device=use_device,
                            global_rank=rank,
                            verbose=False,
                        )
                        artifacts_dir = (
                            f"{self.storage_path}/mlruns/{exp_id}/"
                            f"{run_data_item['run_obj'].info.run_id}/artifacts"
                        )
                        nf_entries, step_label = self._run_nf_entries(
                            experiment,
                            run_data_item['run_obj'],
                            run_data_item['params'],
                            artifacts_dir,
                            display=display,
                            eval_step=eval_step,
                            step=step,
                            guide_samples=guide_samples,
                            transform_output=transform_output,
                            plot_prior=plot_prior,
                            device=use_device,
                            seed=seed,
                            global_rank=rank,
                        )
                        plotted_steps.add(str(step_label))
                    except Exception as e:
                        print(
                            f"Warning: Could not get guide samples for run "
                            f"{run_data_item['run_id']} (rank {rank}): {e}"
                        )
                        continue
                    for entry in nf_entries:
                        all_samples.append(entry['samples'])
                        all_colors.append(group_color)
                        all_alphas.append(entry.get('alpha', 1.0))
                        # Every series of a run shares the run's color, so with more than
                        # one series the line style is what tells them apart.
                        all_line_styles.append(
                            NF_SERIES_LINE_STYLES.get(entry.get('name'), '-')
                            if len(display) > 1 else entry.get('line_style', '-'))
                        all_fenced.append(True)
                        if run_idx == 0 and rank_idx == 0:
                            label = entry.get('label', group_label)
                            if len(sorted_group_keys) > 1:
                                label = f"{group_label}: {label}"
                            legend_labels.append(label)
                        else:
                            legend_labels.append(None)
                    group_has_samples = group_has_samples or bool(nf_entries)
            
            if not group_has_samples:
                print(f"Warning: No valid samples for group {group_key}. Skipping.")
                continue
            
            plotted_group_keys.append(group_key)
        
        if not all_samples:
            print("No samples generated for any group. Cannot plot.")
            return None

        if self.cosmo_exp == 'num_tracers':
            cosmo_model_for_desi = run_data_list[0]['params'].get('cosmo_model')
            try:
                ref_run = run_data_list[0]
                ref_experiment = init_experiment(
                    ref_run['run_obj'],
                    ref_run['params'].copy(),
                    device=device,
                    global_rank=0,
                    verbose=False,
                )
                nominal_samples_gd = ref_experiment.get_nominal_samples(
                    transform_output=not transform_output
                )
                nominal_label = (
                    f'{nominal_samples_gd.label} ({cosmo_model_for_desi})'
                    if cosmo_model_for_desi
                    else nominal_samples_gd.label
                )
                # First in the list, so it is drawn behind the runs' contours.
                all_samples.insert(0, nominal_samples_gd)
                all_colors.insert(0, 'black')
                all_alphas.insert(0, 1.0)
                all_line_styles.insert(0, '--')
                legend_labels.insert(0, nominal_label)
                all_fenced.insert(0, True)
            except (NotImplementedError, FileNotFoundError, OSError) as e:
                print(f"Warning: Could not load MCMC reference samples: {e}")

        group_experiments = {}
        for group_key in plotted_group_keys:
            run_data_item = grouped_runs[group_key][0]
            try:
                group_experiments[group_key] = init_experiment(
                    run_data_item['run_obj'],
                    run_data_item['params'].copy(),
                    device=device,
                    global_rank=0,
                    verbose=False,
                )
            except Exception as e:
                print(
                    f"Warning: Could not initialize experiment for group {group_key}: {e}"
                )

        prior_entries = []
        if plot_prior and group_experiments:
            auto_seed(seed)
            for group_key, experiment in group_experiments.items():
                if not hasattr(experiment, 'get_prior_samples'):
                    continue
                try:
                    prior_samples_gd = experiment.get_prior_samples(num_samples=guide_samples)
                except Exception as e:
                    print(
                        f"Warning: Could not get prior samples for group {group_key}: {e}"
                    )
                    continue
                prior_args = getattr(experiment, 'prior_args', None) or {}
                prior_entries.append(
                    (prior_samples_gd, group_colors[group_key], prior_args, group_key)
                )

            if prior_entries:
                reference_prior_args = prior_entries[0][2]
                all_priors_identical = all(
                    self._prior_args_equal(reference_prior_args, prior_args)
                    for _, _, prior_args, _ in prior_entries[1:]
                )
                if all_priors_identical:
                    all_samples.append(prior_entries[0][0])
                    all_colors.append('black')
                    all_alphas.append(PRIOR_CONTOUR_ALPHA)
                    all_line_styles.append('-')
                    all_fenced.append(False)
                    prior_h = group_prior_entropy.get(prior_entries[0][3])
                    legend_labels.append(
                        f"Prior{self._prior_entropy_legend_suffix(prior_h)}"
                    )
                else:
                    for prior_samples_gd, color, _, group_key in prior_entries:
                        all_samples.append(prior_samples_gd)
                        all_colors.append(color)
                        all_alphas.append(PRIOR_CONTOUR_ALPHA)
                        all_line_styles.append('-')
                        all_fenced.append(False)
                        prior_h = group_prior_entropy.get(group_key)
                        legend_labels.append(
                            f"Prior ({group_labels[group_key]})"
                            f"{self._prior_entropy_legend_suffix(prior_h)}"
                        )
        
        g = self.plot_triangle(
            all_samples,
            all_colors,
            legend_labels=legend_labels,
            show_scatter=show_scatter,
            levels=levels,
            width_inch=width_inch,
            alpha=all_alphas,
            line_style=all_line_styles,
            fenced=all_fenced,
        )

        plotted_params = all_samples[0].paramNames.list()
        marker_entries = []
        for group_key, experiment in group_experiments.items():
            central_params = getattr(experiment, "central_params", None)
            if isinstance(central_params, Mapping) and central_params:
                marker_entries.append((experiment, group_colors[group_key]))

        if marker_entries:
            reference_central_params = dict(marker_entries[0][0].central_params)
            all_identical = all(
                self._central_params_equal(reference_central_params, dict(experiment.central_params))
                for experiment, _ in marker_entries[1:]
            )
            if all_identical:
                self._mark_central_parameter_values(
                    g,
                    marker_entries[0][0],
                    transform_output=transform_output,
                    plotted_params=plotted_params,
                    color='black',
                )
            else:
                for experiment, color in marker_entries:
                    self._mark_central_parameter_values(
                        g,
                        experiment,
                        transform_output=transform_output,
                        plotted_params=plotted_params,
                        color=color,
                    )

        title_step = ", ".join(sorted(plotted_steps))
        title = (
            f'Posterior Comparison ({", ".join(display)}), Step: {title_step}, '
            f'Levels: {self._format_contour_levels_list(levels)}'
        )
        filter_str = filter_string if filter_string is not None else self.filter_string
        if filter_str:
            title += f' (filter: {filter_str})'
        
        g.fig.set_constrained_layout(True)
        g.fig.suptitle(title)
        
        # Save figure
        filename_prefix = "posterior_comp"
        single_run_id_for_path = None
        if not self.mlflow_exp and self.run_ids and len(run_data_list) == 1 and experiment_id_for_save_path:
            single_run_id_for_path = run_data_list[0]['run_id']
            filename_prefix = f"posterior_step_{title_step}"

        if filename is None:
            filename = filename_prefix
        self.save_figure(
            g.fig, filename=filename, save_dir=save_dir, dpi=dpi, 
            run_id=single_run_id_for_path, experiment_id=experiment_id_for_save_path
            )
 
        
        if hasattr(g, 'fig') and g.fig in plt.get_fignums():
            plt.close(g.fig)
        
        return g
    
    def compare_eigs(
        self,
        var=None,
        eval_step=None,
        figsize=(14, 8),
        colors=None,
        x_lim=None,
        y_lim=None,
        show_optimal=False,
        show_nominal=False,
        title=None,
        sort=True,
        sort_reference=None,
        normalize=False,
        show_errorbars=True,
        scatter=True,
        design_labels=None,
        show_ratio_to_nominal=True,
        filename=None,
        save_dir=None,
        dpi=400
    ):
        """
        Compare EIG values across multiple runs.

        Args:
            var (str or list, optional): Parameter(s) from MLflow run params to include in the label.
                                        Defaults to ``self.var`` from ``__init__`` when omitted.
                                        If provided and self.run_labels is None, labels will be generated from these parameters. Otherwise run ID (first 8 chars).
            eval_step (str or int, optional): Step identifier (if omitted the most recent step is used).
            figsize (tuple): Matplotlib figure size.
            colors (list, optional): Explicit colors for each run. Must match ``run_ids`` passed
                to ``ComparisonPlotter`` (not the number of runs that successfully loaded).
                When omitted, uses ``self.colors`` from ``__init__`` if set, otherwise the
                default matplotlib cycle. Colors are locked to each run_id regardless of
                ``sort_reference`` or internal reordering.
            x_lim (tuple, optional): X-axis limits.
            y_lim (tuple, optional): Y-axis limits.
            show_optimal (bool): If True, highlight each run's optimal EIG point when available.
            show_nominal (bool): If True, draw horizontal lines for nominal EIGs when available.
            title (str, optional): Custom figure title.
            sort (bool): Whether to reorder designs by descending EIG. Default True sorts by the
                mean EIG across runs (symmetric). Pass ``sort_reference`` to sort by one run instead.
            sort_reference (str, optional): Run ID or label whose EIG defines the sort order.
                When omitted and ``sort=True``, designs are sorted by the cross-run mean EIG.
            normalize (False, "percent" or "bits"): Plot each run's EIG relative to its
                nominal EIG, as ``100 * (EIG - EIG_nominal) / EIG_nominal`` ("percent") or
                ``EIG - EIG_nominal`` ("bits"). "bits" keeps runs with different nominal EIGs
                (e.g. different priors) on the same scale of gain over nominal.
            show_errorbars (bool): If True, draw each run's eval std (bands, or error bars
                                    with ``scatter``).
            scatter (bool): Draw each run as markers, offset side by side at each design
                (default). False draws each run as a line with a filled std band.
            design_labels (list, optional): Custom labels for each design dimension. Must be the same length as the number of design dimensions.
                                    If omitted, tries eig_data metadata, then the sort-reference (or first) run's
                                    ``design_args.yaml`` / ``experiment.design_labels``.
            show_ratio_to_nominal (bool): If True, display designs as ratio to nominal design (like eig_designs). Default True.
            filename (str, optional): Filename for the plot.
            save_dir (str, optional): Directory to save the plot.
            dpi (int, optional): DPI for the plot.
        
        Returns:
            tuple: (fig, (ax_line, ax_heat)) matplotlib figure and axes objects.
        """
        var = self._resolve_var(var)
        storage_path = self.storage_path

        # Parse params if we need them for var labels/sorting,
        # or experiment init (design_labels / nominal_design fallback).
        need_params = (
            var is not None
            or design_labels is None
            or show_ratio_to_nominal
        )
        run_data_list, experiment_id_for_save_path, actual_mlflow_exp_for_title = self._get_run_data_list(
            parse_params=need_params
        )
        if not run_data_list:
            raise ValueError(f"No runs found in experiment {self.cosmo_exp}")

        run_ids = [run_data['run_id'] for run_data in run_data_list]
        run_id_to_exp_id = self._get_run_id_to_exp_id(run_data_list)

        all_data = []
        found_run_ids = []

        for run_id in run_ids:
            exp_id = run_id_to_exp_id.get(run_id)
            if exp_id is None:
                print(f"Warning: Run {run_id} not found in experiment {self.cosmo_exp}, skipping...")
                continue

            artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
            
            try:
                json_path, data = self.load_eig_data_file(
                    artifacts_dir, eval_step=eval_step, eig_kind='variable'
                )
                if data is None:
                    print(f"Warning: No completed eig_data file found for run {run_id}, skipping...")
                    continue
            except ValueError as e:
                print(f"Warning: {e}, skipping run {run_id}...")
                continue

            all_data.append(data)
            found_run_ids.append(run_id)

        if not all_data:
            raise ValueError("No valid EIG data files found to compare")

        # Keep color/label order consistent with compare_training when var is set
        if var is not None:
            sorted_ids = self._sort_run_ids_by_var(run_data_list, found_run_ids, var)
            id_to_idx = {rid: i for i, rid in enumerate(found_run_ids)}
            order = [id_to_idx[rid] for rid in sorted_ids]
            found_run_ids = [found_run_ids[i] for i in order]
            all_data = [all_data[i] for i in order]

        # Resolve run_labels using centralized method
        run_labels = self._resolve_run_labels(run_data_list, found_run_ids, var=var)
        if len(run_labels) != len(found_run_ids):
            raise ValueError("run_labels must match the number of discovered runs")

        step_numbers = []
        for data, run_label in zip(all_data, run_labels):
            if eval_step is not None:
                selected_step = int(eval_step) if isinstance(eval_step, str) else eval_step
            else:
                step_keys = [k for k in data.keys() if k.startswith('step_')]
                if not step_keys:
                    raise ValueError(f"No step_* entries found in eig_data for {run_label}")
                step_numbers_in_file = []
                for key in step_keys:
                    try:
                        step_num = int(key.split('_')[1])
                        step_numbers_in_file.append((step_num, key))
                    except (ValueError, IndexError):
                        continue
                if step_numbers_in_file:
                    selected_step = max(step_numbers_in_file, key=lambda x: x[0])[0]
                else:
                    selected_step = int(step_keys[0].split('_')[1])
            step_numbers.append(selected_step)

        run_color_map = self._resolve_run_color_map(run_data_list, found_run_ids, colors=colors)

        design_shape = None
        run_records = []

        for data, run_id, run_label, step_num in zip(all_data, found_run_ids, run_labels, step_numbers):
            color = run_color_map[run_id]
            step_key_name = f"step_{int(step_num)}"
            if step_key_name not in data:
                print(f"Warning: Step {step_num} not found for run {run_id}, skipping...")
                continue
            step_payload = data[step_key_name]
            
            variable_data = step_payload.get('variable', {})

            # Get designs from top-level input_designs
            designs_root = data.get('input_designs')
            if designs_root is None:
                raise ValueError(f"`input_designs` missing in eig_data for run {run_id}")

            # input_designs is now always an array, not a dict with sorted/unsorted keys
            designs_arr = np.array(designs_root)
            # Runs are paired design by design, so drop the row eval added for nominal
            # (nominal still shows as its EIG line) to line up with configured pools.
            added = added_nominal_row(data)
            if added is not None:
                designs_arr = np.delete(designs_arr, added, axis=0)

            if designs_arr.ndim == 1:
                designs_arr = designs_arr.reshape(-1, 1)
            if design_shape is None:
                design_shape = designs_arr.shape
            elif designs_arr.shape != design_shape:
                raise ValueError("Design arrays must have identical shapes across runs to enable comparison.")

            if design_labels is None:
                # Prefer labels written into eig_data metadata when present.
                metadata = data.get('metadata', {}) or {}
                meta_labels = metadata.get('design_labels')
                if meta_labels is not None and len(meta_labels) == designs_arr.shape[1]:
                    design_labels = list(meta_labels)
            elif isinstance(design_labels, str):
                design_labels = [design_labels]

            eig_values_raw = variable_data.get('eigs_avg')
            if eig_values_raw is None:
                raise ValueError(f"`eigs_avg` missing in eig_data for run {run_id}")

            eig_values = np.array(eig_values_raw, dtype=float)
            eig_std_raw = variable_data.get('eigs_std')
            eig_std_values = np.array(eig_std_raw, dtype=float) if eig_std_raw is not None else np.zeros_like(eig_values)

            if eig_values.size == 0:
                print(f"Warning: No EIG data found for {run_id}, skipping...")
                continue

            nominal_eig = nominal_value(data, variable_data, step_payload.get('nominal'))
            if added is not None:
                eig_values = np.delete(eig_values, added)
                eig_std_values = np.delete(eig_std_values, added)
            optimal_eig = variable_data.get('optimal_eig')
            optimal_design = variable_data.get('optimal_design')

            run_records.append({
                'run_id': run_id,
                'run_label': run_label,
                'color': color,
                'designs': designs_arr,
                'eigs_avg': eig_values,
                'eigs_std': eig_std_values if eig_std_values.shape == eig_values.shape else np.zeros_like(eig_values),
                'nominal_eig': nominal_eig,
                'optimal_eig': optimal_eig,
                'optimal_design': np.array(optimal_design) if optimal_design is not None else None,
            })

        if not run_records:
            raise ValueError("No runs with valid design/eig data to plot.")

        num_designs, num_dims = design_shape

        # Check if designs are 1D or multi-dimensional
        is_1d_design = (num_dims == 1)

        # Per-run plot values (normalized or raw) for the average line and optional mean sort.
        if normalize not in (False, "percent", "bits"):
            raise ValueError(f"normalize must be False, 'percent' or 'bits', got {normalize!r}")
        plot_eigs_per_run = []
        for record in run_records:
            if normalize:
                nominal_eig = record['nominal_eig']
                if nominal_eig is None:
                    raise ValueError(f"normalize={normalize!r} requires nominal_eig for run {record['run_id']}")
                if normalize == "bits":
                    plot_eigs_per_run.append(record['eigs_avg'] - nominal_eig)
                    continue
                if nominal_eig == 0:
                    raise ValueError(
                        f"normalize='percent' cannot divide by nominal_eig=0 for run {record['run_id']}"
                    )
                plot_eigs_per_run.append(
                    100.0 * (record['eigs_avg'] - nominal_eig) / nominal_eig
                )
            else:
                plot_eigs_per_run.append(np.asarray(record['eigs_avg'], dtype=float))
        mean_eigs_plot = np.mean(np.stack(plot_eigs_per_run, axis=0), axis=0)

        reference_record = None
        global_sort_idx = None

        if sort:
            if sort_reference is not None:
                reference_record = next(
                    (rec for rec in run_records if rec['run_id'] == sort_reference or rec['run_label'] == sort_reference),
                    None
                )
                if reference_record is None:
                    raise ValueError(f"sort_reference '{sort_reference}' not found among provided run_ids or labels.")
                # Sort by the same units shown on the y-axis for that reference run.
                ref_idx = next(
                    i for i, rec in enumerate(run_records) if rec is reference_record
                )
                global_sort_idx = np.argsort(plot_eigs_per_run[ref_idx])[::-1]
            else:
                # Symmetric default: order designs by cross-run mean EIG (highest first).
                global_sort_idx = np.argsort(mean_eigs_plot)[::-1]
        else:
            global_sort_idx = np.arange(num_designs)

        if reference_record is not None:
            sorted_designs = reference_record['designs'][global_sort_idx]
            run_for_nominal = reference_record
        else:
            sorted_designs = run_records[0]['designs'][global_sort_idx]
            run_for_nominal = run_records[0]
        
        # Resolve design_labels / nominal_design via experiment when needed
        # (same pattern as compare_optimal_designs / eig_designs). Prefer the
        # sort_reference run when available.
        need_nominal = show_ratio_to_nominal and not is_1d_design
        nominal_design = None
        ref_run_id = run_for_nominal['run_id']
        ref_exp_id = run_id_to_exp_id.get(ref_run_id)
        ref_artifacts = (
            f"{storage_path}/mlruns/{ref_exp_id}/{ref_run_id}/artifacts"
            if ref_exp_id is not None else None
        )

        # Prefer nominal_design stored in eig_data when present (avoids init).
        if need_nominal:
            for data, rid in zip(all_data, found_run_ids):
                if rid != ref_run_id:
                    continue
                stored_nominal = data.get('nominal_design')
                if stored_nominal is not None:
                    candidate = np.asarray(stored_nominal, dtype=float)
                    if candidate.ndim == 1 and candidate.shape[0] == num_dims:
                        nominal_design = candidate
                    else:
                        print(
                            f"Warning: eig_data nominal_design shape {candidate.shape} "
                            f"doesn't match design dimensions {num_dims}, ignoring."
                        )
                break

        design_labels = self._resolve_design_labels(
            num_dims,
            design_labels=design_labels,
            metadata_label_sources=[
                (data.get("metadata") or {}).get("design_labels") for data in all_data
            ],
            artifacts_dirs=[ref_artifacts],
            run_ids=[ref_run_id],
            run_data_list=run_data_list,
        )

        if need_nominal and nominal_design is None:
            try:
                device = "cuda:0"
                run_data_item = next(
                    (r for r in run_data_list if r['run_id'] == ref_run_id),
                    None,
                )
                if run_data_item and run_data_item.get('run_obj') is not None:
                    run_params = run_data_item['params'].copy()
                    experiment = init_experiment(
                        run_data_item['run_obj'],
                        run_params,
                        device=device,
                        design_args=None,
                        global_rank=0,
                        verbose=False,
                    )
                    if hasattr(experiment, 'nominal_design'):
                        candidate = experiment.nominal_design.cpu().numpy()
                        if candidate.ndim == 1 and candidate.shape[0] == num_dims:
                            nominal_design = candidate
                        else:
                            print(
                                f"Warning: nominal_design shape {candidate.shape} doesn't match "
                                f"design dimensions {num_dims}, disabling ratio display."
                            )
            except Exception as e:
                print(f"Warning: Could not initialize experiment to get nominal_design: {e}")
                print("Will display designs as absolute values instead of ratios.")

        if is_1d_design and not sort:
            fig, ax_line = plt.subplots(figsize=figsize)
            ax_heat = None
            cbar_ax = None
            x_vals = sorted_designs[:, 0]
            x_label = design_labels[0]
        else:
            # For sorted 1D or multi-dimensional designs, align heatmap beneath line plot and add a vertical colorbar
            if is_1d_design and sort:
                height_ratios = [0.65, 0.15]
            else:
                height_ratios = [0.6, 0.2]
            fig = plt.figure(figsize=figsize)
            gs = gridspec.GridSpec(
                2, 1,
                height_ratios=height_ratios,
                hspace=0.0
            )
            ax_line = fig.add_subplot(gs[0, 0])  # Top plot for EIG
            ax_heat = fig.add_subplot(gs[1, 0], sharex=ax_line)  # Bottom plot for heatmap shares x-axis
            # Reserve a dedicated colorbar axis on the right that spans both subplots
            fig.subplots_adjust(left=0.06, right=0.88)
            bbox0 = ax_line.get_position()
            bbox1 = ax_heat.get_position()
            cbar_width = 0.02
            cbar_gap = 0.01
            cbar_left = bbox1.x1 + cbar_gap
            cbar_bottom = bbox1.y0
            cbar_height = bbox0.y1 - bbox1.y0
            cbar_ax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
            plt.setp(ax_line.get_xticklabels(), visible=False)
            ax_line.tick_params(axis='x', which='both', length=0)
            
            # Set x_vals and x_label for sorted/multi-dimensional case
            x_vals = np.arange(num_designs)
            if sort_reference is not None:
                x_label_suffix = f" (sorted by {reference_record['run_label']})"
            elif sort:
                x_label_suffix = " (sorted by mean EIG)"
            else:
                x_label_suffix = ""
            x_label = f"Design Index{x_label_suffix}"

        nominal_line_drawn = False

        ax_line.margins(x=0)

        handles_for_legend = []
        nominal_handle = None
        average_handle = None

        # Cross-run average as a neutral gray line (symmetric reference for all runs).
        mean_eigs_sorted = mean_eigs_plot[global_sort_idx]
        if len(run_records) > 1:
            if len(mean_eigs_sorted) == 1:
                average_handle = ax_line.scatter(
                    x_vals, mean_eigs_sorted, color='gray', zorder=3, label='Average'
                )
            else:
                average_handle = ax_line.plot(
                    x_vals, mean_eigs_sorted, color='gray', linewidth=2.5,
                    label='Average', zorder=3,
                )[0]

        # Side-by-side offsets (in design-index units) for scatter mode.
        index_axis = not (is_1d_design and not sort)
        dodge = min(0.25, 0.8 / len(run_records)) if scatter and index_axis else 0.0

        for i_run, (record, plot_eigs) in enumerate(zip(run_records, plot_eigs_per_run)):
            sort_idx = global_sort_idx

            eig_std_vals = record['eigs_std'][sort_idx]
            color = record['color']
            eig_vals_plot = plot_eigs[sort_idx]
            run_x = x_vals + dodge * (i_run - (len(run_records) - 1) / 2)

            if normalize == "percent":
                nominal_eig = record['nominal_eig']
                eig_std_vals_plot = 100.0 * eig_std_vals / abs(nominal_eig)
            else:
                eig_std_vals_plot = eig_std_vals

            # Determine if single point or line
            num_points = len(eig_vals_plot)
            if scatter and num_points > 1:
                yerr = eig_std_vals_plot if show_errorbars and np.any(eig_std_vals_plot > 0) else None
                line = ax_line.errorbar(
                    run_x, eig_vals_plot, yerr=yerr, fmt='o', ms=4, color=color,
                    elinewidth=1, zorder=4, label=record['run_label'],
                )
            elif num_points == 1:
                line = ax_line.scatter(x_vals, eig_vals_plot, color=color, zorder=5, label=record['run_label'])
            else:
                line = ax_line.plot(x_vals, eig_vals_plot, color=color, linewidth=2, label=record['run_label'])[0]
                
            handles_for_legend.append(line)
            if not scatter and show_errorbars and np.any(eig_std_vals_plot > 0):
                if num_points == 1:
                    ax_line.errorbar(x_vals, eig_vals_plot, yerr=eig_std_vals_plot, color=color, zorder=5, fmt='o', capsize=5, label=record['run_label'])
                else:
                    ax_line.fill_between(
                        x_vals,
                        eig_vals_plot - eig_std_vals_plot,
                        eig_vals_plot + eig_std_vals_plot,
                        color=color,
                        alpha=0.2
                    )

            if normalize:
                # Always show horizontal line at y=0 when normalized (represents nominal baseline)
                if not nominal_line_drawn:
                    nominal_handle = ax_line.axhline(0, linestyle='--', color='black', linewidth=1.2, label='Nominal (all runs)')
                    nominal_line_drawn = True
            elif show_nominal:
                # When not normalized, show nominal lines per run if requested
                if record['nominal_eig'] is not None:
                    ax_line.axhline(record['nominal_eig'], linestyle='--', color=color, alpha=0.6, linewidth=1.2)

            if ax_heat is not None and show_optimal:
                point_y = None
                point_x = None
                is_reference_run = bool(sort_reference) and reference_record and record['run_id'] == reference_record['run_id']

                if record['optimal_design'] is not None and record['optimal_eig'] is not None and not is_reference_run:
                    optimal_idx = None
                    for idx, design_row in enumerate(record['designs']):
                        if np.allclose(design_row, record['optimal_design'], rtol=1e-5, atol=1e-8):
                            optimal_idx = idx
                            break
                    if optimal_idx is not None:
                        sorted_pos = np.where(sort_idx == optimal_idx)[0][0]
                        point_x = run_x[sorted_pos]
                        point_y = eig_vals_plot[sorted_pos]

                if (point_x is None or point_y is None) and is_reference_run:
                    extremum_idx = np.argmax(eig_vals_plot)
                    point_x = run_x[extremum_idx]
                    point_y = eig_vals_plot[extremum_idx]

                if point_x is not None and point_y is not None:
                    ax_line.scatter(
                        point_x,
                        point_y,
                        color=color,
                        edgecolor='black',
                        zorder=5,
                        s=60
                    )

        y_label = 'Expected Information Gain [bits]'
        if normalize == "percent":
            y_label = r'EIG Difference from Nominal [%]'
        elif normalize == "bits":
            y_label = r'EIG $-$ EIG(nominal) [bits]'
        ax_line.set_ylabel(y_label, fontsize=12, weight='bold')
        ax_line.grid(True, alpha=0.3)
        legend_handles = []
        legend_labels = []
        if average_handle is not None:
            legend_handles.append(average_handle)
            legend_labels.append(average_handle.get_label())
        if nominal_handle is not None:
            legend_handles.append(nominal_handle)
            legend_labels.append(nominal_handle.get_label())
        legend_handles.extend(handles_for_legend)
        legend_labels.extend([h.get_label() for h in handles_for_legend])
        self._set_legend(ax_line, len(legend_labels), handles=legend_handles, labels=legend_labels)
        
        # Plot sorted designs (heatmap) if ax_heat exists
        if ax_heat is not None:
            if is_1d_design and not sort:
                extent = [x_vals.min(), x_vals.max(), -0.5, 0.5]
                im = ax_heat.imshow(
                    sorted_designs.T,
                    aspect='auto',
                    cmap='viridis',
                    origin='lower',
                    extent=extent
                )
                ax_heat.set_xlim(x_vals.min(), x_vals.max())
                ax_line.set_xlim(x_vals.min(), x_vals.max())
                ax_heat.set_yticks([0])
                # Format label: use as-is if already has $, otherwise wrap with $
                label0 = design_labels[0] if design_labels[0].startswith('$') else f'${design_labels[0]}$'
                ax_heat.set_yticklabels([label0])
            else:
                # Multi-dimensional designs - use ratio to nominal
                if nominal_design is None or np.any(nominal_design == 0):
                    plot_data = sorted_designs.T
                    cmap = 'viridis'
                    im = ax_heat.imshow(plot_data, aspect='auto', cmap=cmap, origin='upper')
                else:
                    plot_data = (sorted_designs / nominal_design[np.newaxis, :]).T
                    cmap = 'RdBu'
                    from matplotlib.colors import TwoSlopeNorm
                    vmin = plot_data.min()
                    vmax = plot_data.max()
                    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
                    im = ax_heat.imshow(plot_data, aspect='auto', cmap=cmap, norm=norm, origin='upper')
                
                ax_heat.set_xlim(-0.5, num_designs - 0.5)
                ax_line.set_xlim(-0.5, num_designs - 0.5)
                ax_heat.set_yticks(np.arange(num_dims))
                # Format labels: use as-is if already has $, otherwise wrap with $
                formatted_labels = [label if label.startswith('$') else f'${label}$' for label in design_labels]
                ax_heat.set_yticklabels(formatted_labels)

            ax_heat.set_xlabel(x_label, fontsize=12, weight='bold')
            ax_heat.set_ylabel('')
            ax_heat.tick_params(axis='x', which='both', labelsize=10)
            ax_heat.margins(x=0)

            cbar = fig.colorbar(im, cax=cbar_ax)
            if is_1d_design and not sort:
                cbar.set_label('Design Value', labelpad=15, fontsize=12, weight='bold')
            else:
                cbar.set_label('Ratio to Nominal Design' if cmap == 'RdBu' else 'Design Value', 
                              labelpad=15, fontsize=12, weight='bold')
            ax_line.spines['bottom'].set_visible(False)
            ax_heat.spines['bottom'].set_visible(True)
        else:
            # Single plot case: show x-label on ax_line
            ax_line.set_xlabel(x_label, fontsize=12, weight='bold')
            if x_lim is not None:
                ax_line.set_xlim(x_lim)
            elif is_1d_design and not sort:
                ax_line.set_xlim(x_vals.min(), x_vals.max())
            else:
                ax_line.set_xlim(-0.5, num_designs - 0.5)

        if y_lim is not None:
            ax_line.set_ylim(y_lim)

        if title is None:
            if self.mlflow_exp and actual_mlflow_exp_for_title:
                title = f'EIG per Design - {actual_mlflow_exp_for_title}'
            elif self.mlflow_exp:
                title = f'EIG per Design - {self.mlflow_exp}'
            else:
                title = 'EIG per Design Comparison'
        fig.suptitle(title, fontsize=16, y=0.95, weight='bold')

        if filename is None:
            filename = 'compare_eigs'
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
   
        return fig, (ax_line, ax_heat)

    def compare_priors(
        self,
        num_samples=200_000,
        show_reference=True,
        param_limits=None,
        bins=80,
        colors=None,
        figsize=None,
        title=None,
        filename=None,
        save_dir=None,
        dpi=200,
    ):
        """
        Triangle plot of the priors the runs trained on, one color per run.

        Each run's experiment is rebuilt from its MLflow run and sampled with
        ``get_prior_samples``, so the plot shows exactly the prior it trained on
        (box and constraints, or flow), in physical units. Diagonal panels are
        normalized marginal densities on a log scale, so a uniform prior is a step
        whose height compares directly with peaked priors. Off-diagonal panels draw
        a uniform prior as its filled support (credible contours of a flat density
        are noise) and any other prior as 68/95% contours smoothed by getdist with
        the posterior plots' settings (``GETDIST_SETTINGS``; ``GETDIST_CHAIN_SETTINGS``
        for the reference chain).

        Args:
            num_samples (int): Prior draws per run.
            show_reference (bool): Overlay the experiment's reference posterior
                (``load_nominal_samples``, e.g. DESI DR1 BAO for num_tracers) in black.
            param_limits (dict, optional): ``{param: (lo, hi)}`` axis ranges. Defaults
                to the union of every prior's (and the reference's) 0.1-99.9% range.
            bins (int): Histogram bins per axis.
            colors (list, optional): One color per run, as in :meth:`compare_eigs`.
            figsize (tuple, optional): Figure size; default scales with the number of
                parameters.
            title (str, optional): Figure title.
            filename (str, optional): Filename for the plot (default ``compare_priors``).
            save_dir (str, optional): Directory to save the plot.
            dpi (int, optional): DPI for the plot.

        Returns:
            tuple: ``(fig, axes)`` with ``axes`` the (D, D) array; the upper triangle is hidden.
        """
        run_data_list, _, _ = self._get_run_data_list(parse_params=True)
        if not run_data_list:
            raise ValueError(f"No runs found in experiment {self.cosmo_exp}")
        run_ids = [run["run_id"] for run in run_data_list]
        run_labels = self._resolve_run_labels(run_data_list, run_ids)
        color_map = self._resolve_run_color_map(run_data_list, run_ids, colors=colors)

        priors = []
        for run, label in zip(run_data_list, run_labels):
            experiment = init_experiment(
                run["run_obj"], run["params"].copy(), device="cpu",
                design_args=None, global_rank=0, verbose=False,
            )
            samples_gd = experiment.get_prior_samples(num_samples=num_samples)
            uniform = experiment.prior_flow is None and all(
                isinstance(d, torch.distributions.Uniform) for d in experiment.prior.values()
            )
            priors.append({
                "label": label, "color": color_map[run["run_id"]], "uniform": uniform,
                "names": list(experiment.cosmo_params), "latex": list(experiment.latex_labels),
                "x": np.asarray(samples_gd.samples, dtype=float),
            })
        names, latex = priors[0]["names"], priors[0]["latex"]
        for prior in priors[1:]:
            if prior["names"] != names:
                raise ValueError(f"Runs sample different parameters: {names} vs {prior['names']}")

        reference = None
        if show_reference:
            params = run_data_list[0]["params"]
            ref_samples, ref_names, _ = load_nominal_samples(
                params["cosmo_exp"], params["cosmo_model"], dataset=params["dataset"],
                analysis=params.get("analysis", "bao"),
            )
            if list(ref_names) != names:
                raise ValueError(f"Reference samples have {list(ref_names)}, the runs {names}")
            reference = np.asarray(ref_samples, dtype=float)

        dim = len(names)
        # (samples, color, uniform, getdist samples for smoothed contours or None)
        sets = []
        with contextlib.redirect_stdout(io.StringIO()):
            for p in priors:
                gd = None if p["uniform"] else getdist.MCSamples(
                    samples=p["x"], names=names, labels=latex, settings=GETDIST_SETTINGS)
                sets.append((p["x"], p["color"], p["uniform"], gd))
            if reference is not None:
                sets.append((reference, "black", False, ReferenceChain(
                    samples=reference, names=names, labels=latex, settings=GETDIST_CHAIN_SETTINGS)))
        limits = dict(param_limits or {})
        for i, name in enumerate(names):
            if name not in limits:
                lo = min(np.quantile(x[:, i], 0.001) for x, *_ in sets)
                hi = max(np.quantile(x[:, i], 0.999) for x, *_ in sets)
                limits[name] = (lo, hi)
        edges = [np.linspace(*limits[n], bins + 1) for n in names]

        fig, axes = plt.subplots(dim, dim, figsize=figsize or (3.2 * dim + 1, 3.2 * dim + 1), squeeze=False)
        for i in range(dim):
            for j in range(dim):
                ax = axes[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue
                if i == j:
                    width = edges[i][1] - edges[i][0]
                    for x, color, *_ in sets:
                        counts, _ = np.histogram(x[:, i], bins=edges[i])
                        # Normalized to all draws, so a zoomed range keeps true densities.
                        density = counts / (len(x) * width)
                        ax.stairs(np.where(density > 0, density, np.nan), edges[i], color=color, lw=1.8)
                    ax.set_yscale("log")
                    ax.set_ylabel("density" if i == 0 else "")
                else:
                    for x, color, uniform, gd in sets:
                        if uniform:
                            # Support on bins spanning the prior's own range (a zoomed window would
                            # leave most bins empty), padded by one empty cell so the 0.5 contour
                            # falls on the support's edge.
                            own = [np.linspace(x[:, k].min(), x[:, k].max(), bins + 1) for k in (j, i)]
                            counts, _, _ = np.histogram2d(x[:, j], x[:, i], bins=own)
                            centers = []
                            for e in own:
                                w = e[1] - e[0]
                                c = 0.5 * (e[1:] + e[:-1])
                                centers.append(np.concatenate([[c[0] - w], c, [c[-1] + w]]))
                            support = np.pad((counts > 0).T.astype(float), 1)
                            ax.contourf(*centers, support, levels=[0.5, 1.5], colors=[color], alpha=0.2)
                            ax.contour(*centers, support, levels=[0.5], colors=[color], linewidths=1.2)
                            continue
                        with contextlib.redirect_stdout(io.StringIO()):
                            density = gd.get2DDensityGridData(names[j], names[i], num_plot_contours=2)
                        levels = np.sort(density.contours)  # 95%, 68%
                        if color != "black":
                            ax.contourf(density.x, density.y, density.P, levels=[levels[0], density.P.max() + 1],
                                        colors=[color], alpha=0.2)
                        ax.contour(density.x, density.y, density.P, levels=levels, colors=[color],
                                   linewidths=[1.0, 1.8], linestyles="solid")
                    ax.set_ylim(*limits[names[i]])
                ax.set_xlim(*limits[names[j]])
                ax.set_xlabel(f"${latex[j]}$" if i == dim - 1 else "")
                if j == 0 and i > 0:
                    ax.set_ylabel(f"${latex[i]}$")
                if i < dim - 1:
                    ax.tick_params(labelbottom=False)
                if 0 < j < i:
                    ax.tick_params(labelleft=False)

        handles = [Patch(fc=p["color"], alpha=0.35, ec=p["color"], lw=1.5,
                         label=p["label"] + (" (uniform)" if p["uniform"] else ""))
                   for p in priors]
        if reference is not None:
            handles.append(Line2D([], [], color="black", lw=2, label="reference posterior"))
        fig.suptitle(title or "Prior comparison", fontsize=15, weight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        if dim > 1:
            # The hidden upper-right panel holds the legend.
            corner = axes[0, dim - 1]
            corner.set_visible(True)
            corner.axis("off")
            corner.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=9, framealpha=0.9)
        else:
            axes[0, 0].legend(handles=handles, fontsize=10)
        self.save_figure(fig, filename=filename or "compare_priors", save_dir=save_dir, dpi=dpi)
        return fig, axes

    def _default_eig_axis_run_ids(self):
        """Return ``(run_id_x, run_id_y)`` defaults when exactly two run_ids are set."""
        if self.run_ids is not None and len(self.run_ids) == 2:
            return self.run_ids[0], self.run_ids[1]
        return None, None

    def _resolve_eig_axis(self, spec, default_run_id=None, axis_name="x"):
        """Load designs/EIGs for one correlation axis from a run or pinned JSON path.

        Args:
            spec (dict): Axis specification with ``eig_kind``, optional ``subset``,
                ``run_id``, ``eig_data_path``, ``eval_step``, and ``label``.
            default_run_id (str, optional): Fallback run when ``run_id`` omitted.
            axis_name (str): Label used in error messages (``'x'`` or ``'y'``).

        Returns:
            dict: ``designs``, ``eigs``, ``eigs_std``, ``nominal_eig``, ``label``,
            ``run_id``, ``design_labels``, ``step_str``, ``eig_data_path``.
        """
        if not isinstance(spec, dict):
            raise ValueError(f"{axis_name} must be a dict of axis options, got {type(spec)!r}")

        eig_kind = spec.get("eig_kind")
        if eig_kind not in ("variable", "marginal"):
            raise ValueError(
                f"{axis_name}: eig_kind must be 'variable' or 'marginal', got {eig_kind!r}"
            )
        subset = spec.get("subset")
        eval_step = spec.get("eval_step")
        eig_data_path = spec.get("eig_data_path")
        run_id = spec.get("run_id", default_run_id)
        label_override = spec.get("label")
        loaded_path = None

        if eig_data_path is not None:
            path = os.path.expandvars(os.path.expanduser(str(eig_data_path)))
            if not os.path.isfile(path):
                raise ValueError(f"{axis_name}: eig_data_path not found: {path}")
            with open(path, "r") as f:
                eig_data = json.load(f)
            if eig_data.get("status") != "complete":
                raise ValueError(
                    f"{axis_name}: eig_data at {path} is not complete "
                    f"(status={eig_data.get('status')!r})"
                )
            if eig_kind == "variable" and not _eig_data_has_variable_eigs(eig_data, eval_step):
                raise ValueError(f"{axis_name}: no variable EIG data in {path}")
            if eig_kind == "marginal" and not _eig_data_has_marginal_eigs(eig_data, eval_step):
                raise ValueError(f"{axis_name}: no marginal EIG data in {path}")
            loaded_path = path
        else:
            if run_id is None:
                raise ValueError(
                    f"{axis_name}: run_id is required when eig_data_path is not set "
                    "(provide run_id on the axis, or construct ComparisonPlotter with "
                    "exactly two run_ids)"
                )
            run_data_list, _, _ = self._get_run_data_list(parse_params=False)
            if not run_data_list:
                raise ValueError(f"No runs found in experiment {self.cosmo_exp}")
            rid_to_exp = self._get_run_id_to_exp_id(run_data_list)
            exp_id = rid_to_exp.get(run_id)
            if exp_id is None:
                raise ValueError(
                    f"{axis_name}: run {run_id} not found in experiment {self.cosmo_exp}"
                )
            artifacts_dir = f"{self.storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
            loaded_path, eig_data = self.load_eig_data_file(
                artifacts_dir, eval_step=eval_step, eig_kind=eig_kind
            )

        _, step_str = resolve_eig_step(eig_data, eval_step)

        designs, eigs, eigs_std, nominal_eig, auto_label = _extract_eig_values(
            eig_data, step_str, eig_kind, subset=subset
        )
        meta_labels = (eig_data.get("metadata") or {}).get("design_labels")
        if label_override is not None:
            label = label_override
        elif run_id is not None:
            label = f"{auto_label} [{run_id[:8]}]"
        else:
            label = auto_label

        artifacts_dir = None
        if loaded_path is not None:
            artifacts_dir = os.path.dirname(os.path.abspath(loaded_path))

        return {
            "designs": designs,
            "eigs": eigs,
            "eigs_std": eigs_std,
            "nominal_eig": nominal_eig,
            "label": label,
            "run_id": run_id,
            "design_labels": list(meta_labels) if meta_labels is not None else None,
            "step_str": step_str,
            "eig_data_path": loaded_path,
            "eig_kind": eig_kind,
            "artifacts_dir": artifacts_dir,
        }

    @staticmethod
    def _eig_axis_n_params(axis, spec):
        """Number of inferred parameters behind one EIG axis, for per-parameter scaling.

        The axis spec's ``n_params`` wins; a marginal axis counts its subset; otherwise
        the ``target_params`` of the run's checkpoint at the evaluated step (the
        parameters the guide learned the posterior of).
        """
        if spec.get("n_params") is not None:
            return int(spec["n_params"])
        if axis["eig_kind"] == "marginal":
            return len(_normalize_marginal_subset_id(spec.get("subset")).split("+"))
        step = axis["step_str"].split("_", 1)[-1]
        ckpt = None
        if axis.get("artifacts_dir") is not None:
            ckpt = os.path.join(axis["artifacts_dir"], "checkpoints", f"checkpoint_rank_0_{step}.pt")
        if ckpt is None or not os.path.isfile(ckpt):
            raise ValueError(
                f"{axis['label']}: normalize='bits_per_param' needs n_params on the axis "
                f"(no checkpoint found at {ckpt})")
        targets = torch.load(ckpt, map_location="cpu", weights_only=False).get("target_params")
        if not targets:
            raise ValueError(
                f"{axis['label']}: checkpoint {ckpt} records no target_params; pass n_params on the axis")
        return len(targets)

    @staticmethod
    def _default_eig_axis_spec():
        """Default axis dict: joint/variable EIG (no subset)."""
        return {"eig_kind": "variable"}

    def _resolve_design_labels(
        self,
        n_dim,
        design_labels=None,
        *,
        metadata_label_sources=None,
        artifacts_dirs=None,
        run_ids=None,
        run_data_list=None,
    ):
        """Resolve design-dimension names for comparison plots.

        Lookup order:
          1. explicit ``design_labels``
          2. eig_data metadata sources (first length match)
          3. ``design_args.yaml`` ``labels`` under each artifacts dir
          4. ``experiment.design_labels`` via ``init_experiment`` for each run_id
          5. ``$d_i$`` fallback
        """
        n_dim = int(n_dim)
        if design_labels is not None:
            if isinstance(design_labels, str):
                design_labels = [design_labels]
            if len(design_labels) != n_dim:
                raise ValueError(
                    f"design_labels length {len(design_labels)} != n_dim={n_dim}"
                )
            return list(design_labels)

        if metadata_label_sources:
            for meta_labels in metadata_label_sources:
                if meta_labels is not None and len(meta_labels) == n_dim:
                    return list(meta_labels)

        if artifacts_dirs:
            for artifacts_dir in artifacts_dirs:
                if not artifacts_dir:
                    continue
                design_args_path = os.path.join(artifacts_dir, "design_args.yaml")
                if not os.path.exists(design_args_path):
                    continue
                try:
                    with open(design_args_path, "r") as f:
                        design_args = yaml.safe_load(f) or {}
                    labels = design_args.get("labels")
                    if labels is not None and len(labels) == n_dim:
                        return list(labels)
                except Exception as e:
                    print(f"Warning: Could not load design_labels from {design_args_path}: {e}")

        if run_ids:
            if run_data_list is None:
                try:
                    run_data_list, _, _ = self._get_run_data_list(parse_params=True)
                except Exception:
                    run_data_list = []
            for run_id in run_ids:
                if run_id is None:
                    continue
                try:
                    run_data_item = next(
                        (r for r in run_data_list if r["run_id"] == run_id),
                        None,
                    )
                    if run_data_item is None or run_data_item.get("run_obj") is None:
                        continue
                    experiment = init_experiment(
                        run_data_item["run_obj"],
                        run_data_item["params"].copy(),
                        device="cuda:0",
                        design_args=None,
                        global_rank=0,
                        verbose=False,
                    )
                    if hasattr(experiment, "design_labels") and experiment.design_labels is not None:
                        exp_labels = list(experiment.design_labels)
                        if len(exp_labels) == n_dim:
                            return exp_labels
                        print(
                            f"Warning: experiment.design_labels length ({len(exp_labels)}) "
                            f"doesn't match design dimensions ({n_dim})."
                        )
                except Exception as e:
                    print(f"Warning: Could not initialize experiment to get design_labels: {e}")

        return [f"$d_{i}$" for i in range(n_dim)]

    def _load_eig_correlation_axes(self, x, y):
        """Resolve both axes and require matching ``input_designs``."""
        if x is None:
            x = self._default_eig_axis_spec()
        if y is None:
            y = self._default_eig_axis_spec()
        default_x, default_y = self._default_eig_axis_run_ids()
        axis_x = self._resolve_eig_axis(x, default_run_id=default_x, axis_name="x")
        axis_y = self._resolve_eig_axis(y, default_run_id=default_y, axis_name="y")
        if not np.allclose(axis_x["designs"], axis_y["designs"]):
            raise ValueError("input_designs differ between the two EIG axes")
        return axis_x, axis_y

    def compare_eig_correlation(
        self,
        x=None,
        y=None,
        normalize="bits",
        colors=None,
        figsize=(7.2, 7.2),
        title=None,
        xlabel=None,
        show_errorbars=False,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """Scatter per-design EIG of one or more runs (``y``) against a reference (``x``).

        Each axis is a dict selecting a source (default: ``{"eig_kind": "variable"}`` —
        joint EIG, no subset):

        - ``eig_kind``: ``'variable'`` or ``'marginal'``
        - ``subset``: required for marginal (str or list of param names)
        - ``run_id``: optional; ``x`` defaults to ``run_ids[0]`` and the k-th ``y`` to
          ``run_ids[k + 1]``. With ``y`` omitted, every other run is plotted against ``x``.
        - ``eig_data_path``: optional pinned ``eig_data_*.json`` (skips latest-file lookup)
        - ``eval_step`` / ``label``: optional overrides
        - ``n_params``: optional, for ``normalize="bits_per_param"`` (see below)

        ``y`` is one axis dict or a list of them, all drawn on one panel against the 1:1
        line, each labelled with its Pearson r against ``x``.

        Args:
            normalize (False, "bits", "bits_per_param" or "percent"): The plotted scale.
                ``"bits"`` (default) is each run's ``EIG - EIG_nominal``: log2 of how much
                smaller the design's posterior volume is than the nominal design's, in the
                same units for any model, so the 1:1 line means "same information gained
                over nominal". ``"bits_per_param"`` divides that by the number of inferred
                parameters (the average per-axis shrinkage), for comparing models with
                different parameter counts; the count is the axis's ``n_params``, else the
                marginal subset's size, else the ``target_params`` of the run's checkpoint
                at the evaluated step. ``"percent"`` is ``100 * (EIG - EIG_nominal) /
                EIG_nominal`` as in :meth:`compare_eigs`; the nominal EIG depends on the
                prior's width and dimension, so it is only comparable within one model.
                ``False`` plots raw EIG. Every scale but ``False`` needs each axis's nominal
                EIG (joint, or the subset's marginal) in its eig_data.
            colors (list, optional): One color per ``y`` axis (default: matplotlib cycle).
            show_errorbars (bool): Draw each design's eval std as error bars.

        Returns:
            tuple: ``(fig, ax, stats)``; ``stats`` has one dict per ``y`` with
            ``rho_pearson``, ``rho_spearman``, ``mean_offset`` (in the plotted units),
            ``top10_overlap``, ``n_designs``, ``label_x`` and ``label_y``.
        """
        run_ids = self.run_ids or []
        if x is None:
            x = self._default_eig_axis_spec()
        if y is None:
            y = [self._default_eig_axis_spec() for _ in run_ids[1:]]
            if not y:
                raise ValueError("y is required unless the plotter has at least two run_ids")
        elif isinstance(y, dict):
            y = [y]
        axis_x = self._resolve_eig_axis(
            x, default_run_id=run_ids[0] if run_ids else None, axis_name="x")
        axes_y = [
            self._resolve_eig_axis(
                spec, default_run_id=run_ids[k + 1] if len(run_ids) > k + 1 else None,
                axis_name=f"y[{k}]")
            for k, spec in enumerate(y)
        ]
        for axis in axes_y:
            if not np.allclose(axis_x["designs"], axis["designs"]):
                raise ValueError(f"input_designs differ between x and {axis['label']}")
        if colors is not None and len(colors) != len(axes_y):
            raise ValueError(f"colors has {len(colors)} entries for {len(axes_y)} y axes")

        if normalize not in (False, "bits", "bits_per_param", "percent"):
            raise ValueError(
                f"normalize must be False, 'bits', 'bits_per_param' or 'percent', got {normalize!r}")
        if normalize == "bits_per_param":
            for axis, spec in zip([axis_x, *axes_y], [x, *y]):
                axis["n_params"] = self._eig_axis_n_params(axis, spec)
                axis["label"] = f"{axis['label']} ({axis['n_params']} params)"

        def plotted(axis):
            """(values, std) on the plotted scale."""
            if not normalize:
                return axis["eigs"], axis["eigs_std"]
            nominal = axis["nominal_eig"]
            if nominal is None or (normalize == "percent" and nominal == 0):
                raise ValueError(
                    f"{axis['label']}: normalize={normalize!r} needs a nonzero nominal EIG in its "
                    f"eig_data (got {nominal!r}); pass normalize=False to plot raw EIG")
            if normalize == "percent":
                return 100.0 * (axis["eigs"] - nominal) / nominal, 100.0 * axis["eigs_std"] / abs(nominal)
            scale = axis["n_params"] if normalize == "bits_per_param" else 1
            return (axis["eigs"] - nominal) / scale, axis["eigs_std"] / scale

        vals_x, std_x = plotted(axis_x)
        series = [(axis, *plotted(axis)) for axis in axes_y]
        unit = {False: "EIG [bits]", "bits": "EIG \u2212 nominal [bits]",
                "bits_per_param": "(EIG \u2212 nominal) / parameters [bits]",
                "percent": "EIG vs nominal [%]"}[normalize]
        x_label = xlabel if xlabel is not None else axis_x["label"]

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        markers = ["o", "^", "s", "D", "v"]
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        stats = []
        for k, (axis, vals_y, std_y) in enumerate(series):
            stat = _eig_correlation_stats(vals_x, vals_y)
            color = colors[k] if colors is not None else cycle[k % len(cycle)]
            label = f"{axis['label']}, r = {stat['rho_pearson']:.3f}"
            if show_errorbars:
                ax.errorbar(vals_x, vals_y, xerr=std_x, yerr=std_y, fmt=markers[k % len(markers)],
                            ms=4, alpha=0.65, capsize=1.5, color=color, label=label, zorder=2)
            else:
                ax.scatter(vals_x, vals_y, s=20, marker=markers[k % len(markers)], color=color,
                           alpha=0.65, edgecolor="none", label=label, zorder=2)
            stats.append({**stat, "label_x": x_label, "label_y": axis["label"]})

        lo = float(min([vals_x.min()] + [v.min() for _, v, _ in series]))
        hi = float(max([vals_x.max()] + [v.max() for _, v, _ in series]))
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, color="0.5", ls="--", lw=1, zorder=1)
        if normalize:
            ax.axhline(0, color="0.88", lw=0.8, zorder=0)
            ax.axvline(0, color="0.88", lw=0.8, zorder=0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{x_label}\n{unit}")
        ax.set_ylabel(unit)
        ax.grid(color="0.93")
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        if title is None:
            title = (f"Per-design EIG relative to each run's nominal ({len(vals_x)} designs)" if normalize
                     else f"Per-design EIG ({len(vals_x)} designs)")
            if normalize == "bits_per_param":
                title = f"Per-design EIG over nominal, per parameter ({len(vals_x)} designs)"
        ax.set_title(title, fontsize=11)

        if filename is None:
            filename = "compare_eig_correlation"
        _, experiment_id, _ = self._get_run_data_list(parse_params=False)
        if save_dir is None and experiment_id is not None:
            save_dir = self.get_save_dir(experiment_id=experiment_id, subdir="plots")
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
        return fig, ax, stats

    def compare_eig_directional_correlation(
        self,
        x=None,
        y=None,
        design_labels=None,
        min_pair_weight=0.0,
        max_pairs=None,
        rng=None,
        figsize=(8.0, 5.0),
        title=None,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """Bar chart of per-design-dimension ΔEIG agreement between two EIG maps.

        For design pairs, weights ``|Δd_j| / ||Δd||`` soft-assign the pair to
        axis ``j``; reports weighted Pearson of ``ΔEIG_x`` vs ``ΔEIG_y`` per dim.

        ``x`` / ``y`` use the same axis dicts as :meth:`compare_eig_correlation`
        (default ``{"eig_kind": "variable"}``). Design dimension names come from
        :meth:`_resolve_design_labels`.

        Returns:
            tuple: ``(fig, ax, stats)`` where ``stats['per_dim']`` is sorted by ρ.
        """
        axis_x, axis_y = self._load_eig_correlation_axes(x, y)
        designs = axis_x["designs"]
        n_dim = designs.shape[1]

        design_labels = self._resolve_design_labels(
            n_dim,
            design_labels=design_labels,
            metadata_label_sources=[
                axis_x.get("design_labels"),
                axis_y.get("design_labels"),
            ],
            artifacts_dirs=[
                axis_x.get("artifacts_dir"),
                axis_y.get("artifacts_dir"),
            ],
            run_ids=[axis_x.get("run_id"), axis_y.get("run_id")],
        )

        per_dim = _directional_delta_correlations(
            designs,
            axis_x["eigs"],
            axis_y["eigs"],
            min_pair_weight=min_pair_weight,
            max_pairs=max_pairs,
            rng=rng,
        )
        for entry, label in zip(per_dim, design_labels):
            entry["label"] = label

        ordered = sorted(
            per_dim,
            key=lambda item: (-item["rho"] if np.isfinite(item["rho"]) else float("inf"), item["dim"]),
        )
        best = ordered[0] if ordered else None

        labels_plot = [item["label"] for item in ordered]
        rhos_plot = [item["rho"] for item in ordered]
        y_pos = np.arange(len(ordered))

        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(y_pos, rhos_plot, align="center")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_plot)
        ax.invert_yaxis()
        ax.axvline(0.0, color="k", lw=0.8, alpha=0.5)
        ax.set_xlabel(r"weighted Pearson $\rho$ of $\Delta$EIG")
        ax.set_ylabel("design dimension")
        if title is None:
            title = (
                f"Directional EIG agreement\n"
                f"{axis_x['label']} vs {axis_y['label']}"
            )
        ax.set_title(title)
        fig.tight_layout()

        if filename is None:
            filename = "compare_eig_directional_correlation"
        _, experiment_id, _ = self._get_run_data_list(parse_params=False)
        if save_dir is None and experiment_id is not None:
            save_dir = self.get_save_dir(experiment_id=experiment_id, subdir="plots")
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)

        stats = {
            "per_dim": ordered,
            "best_dim": best["label"] if best is not None else None,
            "best_rho": best["rho"] if best is not None else None,
            "n_designs": int(designs.shape[0]),
            "n_dim": int(n_dim),
            "label_x": axis_x["label"],
            "label_y": axis_y["label"],
        }
        return fig, ax, stats

    def compare_eig_by_design_dim(
        self,
        runs=None,
        x="relative",
        y="difference",
        triangle=False,
        design_labels=None,
        colors=None,
        show_errorbars=True,
        alpha=0.85,
        show_nominal=True,
        show_target_limits=True,
        dataset=None,
        trend=None,
        max_gap=None,
        shade_infeasible=True,
        cmap=None,
        color_limits=None,
        contour_step=0,
        ncols=4,
        figsize=None,
        title=None,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """Per-design EIG against each design dimension, one panel per dimension, or
        (``triangle=True``) against every pair of dimensions too.

        The triangle shows one run; pass two ``runs`` to compare them side by side on one
        color scale. Its diagonal is the one-dimension plot; the panel below it at row i, column j is colored by
        the ``trend`` statistic of the EIG over the designs sharing that pair of values,
        interpolated linearly between the pairs (dots). It needs a grid pool: in a random one
        hardly any designs share a pair, so the color is that of single designs. Designs
        off the grid (the nominal, an optimum added to the pool) are marked but not averaged in.

        Unlike :meth:`compare_eig_correlation`, the runs need not share a design pool:
        each run's designs are scattered at their own coordinates, so pools of different
        extent show where each one sits along every dimension and where its best design
        is (★).

        Args:
            runs (list, optional): Axis dicts as in :meth:`compare_eig_correlation`
                (``eig_kind``, ``subset``, ``run_id``, ``eig_data_path``, ``eval_step``,
                ``label``). Default: the joint EIG of every run in ``run_ids``, or with
                ``triangle=True`` of the first one (the first two for ``y="paired"``).
            x (str): ``"relative"`` plots each design dimension divided by the run's own
                ``nominal_design`` (for num_tracers, fibers relative to the nominal
                survey), which stays comparable across runs whose fractions divide
                different budgets. ``"fraction"`` plots the design values as stored.
            y (str): ``"difference"`` plots ``EIG - EIG_nominal`` in bits, ``"percent"``
                plots ``100 * (EIG - EIG_nominal) / EIG_nominal``, both against each run's
                own nominal EIG; ``"best"`` plots ``EIG - max(EIG)`` against each run's own best
                design; ``"raw"`` plots EIG. ``"paired"`` plots, for every run after
                the first, ``EIG - EIG_ref`` in bits on each design, where ``EIG_ref`` is the
                first run's EIG at the same design (the first run is the reference and is
                not drawn itself); every such run's designs must be in the reference's pool.
                Error bars add the two runs' stds in quadrature. With ``triangle=True`` the
                reference's best design is marked too (gray ★).
            triangle (bool): Add the panels for every pair of dimensions. Draws one run, or at
                most two.
            design_labels (list, optional): One name per design dimension, used as the
                panel titles. Default: resolved from the runs (eig_data metadata, then
                ``design_args.yaml`` ``labels``).
            show_nominal (bool): Dotted line at the nominal design (1 when
                ``x="relative"``, else the first run's ``nominal_design``); in a triangle, a
                white diamond at each run's own.
            show_target_limits (bool): Dashed line where every target of a class is
                observed: per class, summed ``targets`` over summed ``comp * targets`` in the
                dataset's ``desi_tracers.csv``. Panels whose label is not a class there get
                none. Skipped with a warning when the dataset's table can't be found.
            dataset (str, optional): The DESI dataset for ``show_target_limits``. Default:
                the first run's ``dataset`` parameter.
            alpha (float): Opacity of the design markers (and their error bars).
            trend (str or None): ``"mean"``, ``"median"`` or ``"max"`` (the best design) draws a
                line per run through that statistic of the designs at each value of the
                dimension, and colors a triangle's pair panels by it; ``None`` (default)
                draws no line and colors the pair panels by the mean. Designs sharing a value
                (a grid pool) are grouped by it; a pool with too few repeated values is
                grouped into quantile bins instead (:func:`_eig_trend`). Each point covers
                whatever the other dimensions do at that value, so it mixes their effects; for
                one dimension's own effect see :meth:`compare_eig_response_traces`.
            shade_infeasible (bool): Gray out x values no design can take. Only for
                mixture pools (every design sums to the same total T), where each
                dimension lies in [0, T], or [0, T / nominal] for ``x="relative"``
                (:func:`_feasible_range`). Ignored with ``triangle=True``, whose axes span
                the designs.
            max_gap (float, optional): For nmc runs, drop the outer draws whose pool-mean
                NMC - PCE gap exceeds this many bits and recompute the EIGs from the rest: a
                single draw where the likelihood breaks down can dominate every average.
            colors (list, optional): One color per drawn run (with ``y="paired"``, the
                runs after the reference).
            cmap (str, optional): Triangle colormap. Default ``"viridis"``, or ``"RdBu_r"``
                centered on 0 when the colors take both signs.
            color_limits (tuple, optional): Triangle ``(min, max)`` color, in y units. Default:
                the pair panels' range, rounded out to whole contour steps. Values outside
                given limits take the end color, and the color bar gets an arrow there.
            contour_step (float, optional): Spacing of the triangle's white contours, in y
                units. Default 0: no contours. None picks a round number giving at most 8.
            ncols (int): Panels per row with ``triangle=False``.

        Returns:
            tuple: ``(fig, axes, best)``; ``axes`` is (rows, ncols), or with ``triangle=True``
            (drawn runs, n_dim, n_dim); ``best`` has one dict per drawn run with
            ``label``, ``design`` (as stored) and ``value`` (on the plotted y scale) of its
            highest-EIG design.
        """
        if x not in ("relative", "fraction"):
            raise ValueError(f"x must be 'relative' or 'fraction'; got {x!r}")
        if y not in ("difference", "percent", "best", "raw", "paired"):
            raise ValueError("y must be 'difference', 'percent', 'best', 'raw' or 'paired'; "
                             f"got {y!r}")
        if trend is not None and trend not in _EIG_STATS:
            raise ValueError(f"trend must be one of {list(_EIG_STATS)} or None; got {trend!r}")
        run_ids = self.run_ids or []
        if runs is None:
            if not run_ids:
                raise ValueError("runs is required unless the plotter has run_ids")
            if triangle:
                run_ids = run_ids[:2 if y == "paired" else 1]
            runs = [{**self._default_eig_axis_spec(), "run_id": rid} for rid in run_ids]
        elif isinstance(runs, dict):
            runs = [runs]
        axes_data = [self._resolve_eig_axis(spec, axis_name=f"runs[{k}]")
                     for k, spec in enumerate(runs)]
        if max_gap is not None:
            axes_data = [_drop_nmc_outliers(axis, max_gap) for axis in axes_data]
        n_dims = {a["designs"].shape[1] for a in axes_data}
        if len(n_dims) != 1:
            raise ValueError(f"runs have different design dimensions: {sorted(n_dims)}")
        n_dim = n_dims.pop()
        if y == "paired":
            if len(axes_data) < 2:
                raise ValueError("y='paired' needs a reference run and at least one more")
            reference, drawn = axes_data[0], axes_data[1:]
        else:
            reference, drawn = None, axes_data
        if triangle and len(drawn) > 2:
            raise ValueError(f"triangle=True compares at most two runs, got {len(drawn)}")
        if colors is not None and len(colors) != len(drawn):
            raise ValueError(f"colors has {len(colors)} entries for {len(drawn)} drawn runs")
        labels = self._resolve_design_labels(
            n_dim, design_labels,
            metadata_label_sources=[a["design_labels"] for a in axes_data],
            artifacts_dirs=[a["artifacts_dir"] for a in axes_data],
        )

        def nominal_design_of(axis):
            return self._axis_nominal_design(axis, n_dim)

        def x_values(axis):
            if x == "fraction":
                return axis["designs"]
            nominal = nominal_design_of(axis)
            if nominal is None or np.any(nominal <= 0):
                raise ValueError(
                    f"{axis['label']}: x='relative' needs a positive nominal_design in its "
                    f"eig_data (got {None if nominal is None else nominal.tolist()}); pass "
                    "x='fraction' to plot the stored design values")
            return axis["designs"] / nominal

        def y_values(axis):
            if y == "raw":
                return axis["eigs"], axis["eigs_std"]
            if y == "best":
                return axis["eigs"] - axis["eigs"].max(), axis["eigs_std"]
            if y == "paired":
                # (n_designs, n_ref_designs) match matrix -> reference index of each design
                same = np.all(np.isclose(axis["designs"][:, None, :],
                                         reference["designs"][None, :, :]), axis=-1)
                missing = ~same.any(axis=1)
                if missing.any():
                    raise ValueError(
                        f"{axis['label']}: {int(missing.sum())} designs are not in the "
                        f"reference pool of {reference['label']}, e.g. "
                        f"{axis['designs'][missing][0].tolist()}")
                idx = same.argmax(axis=1)
                return (axis["eigs"] - reference["eigs"][idx],
                        np.hypot(axis["eigs_std"], reference["eigs_std"][idx]))
            nominal = axis["nominal_eig"]
            if nominal is None or (y == "percent" and nominal == 0):
                raise ValueError(
                    f"{axis['label']}: y={y!r} needs a nominal EIG in its eig_data (got "
                    f"{nominal!r}); pass y='raw' to plot EIG itself")
            if y == "difference":
                return axis["eigs"] - nominal, axis["eigs_std"]
            return 100.0 * (axis["eigs"] - nominal) / nominal, 100.0 * axis["eigs_std"] / abs(nominal)

        def nominal_y(axis):
            """The nominal design's own value on the y scale, or None without a nominal EIG."""
            if axis["nominal_eig"] is None or (y == "paired" and reference["nominal_eig"] is None):
                return None
            return axis["nominal_eig"] - {"raw": 0.0, "best": axis["eigs"].max(),
                                          "paired": reference and reference["nominal_eig"],
                                          }.get(y, axis["nominal_eig"])

        first_nominal = next(
            (d for d in (nominal_design_of(a) for a in axes_data) if d is not None), None)
        limits = self._target_limits(labels, axes_data, dataset) if show_target_limits else None
        if limits is not None and x == "fraction":
            limits = None if first_nominal is None else limits * first_nominal
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        series = []
        for k, axis in enumerate(drawn):
            vals, std = y_values(axis)
            color = colors[k] if colors is not None else cycle[k % len(cycle)]
            series.append((axis, x_values(axis), vals, std, color, int(np.argmax(axis["eigs"]))))
        y_label = {"difference": "EIG − nominal EIG [bits]", "percent": "EIG vs nominal [%]",
                   "best": "EIG − best EIG [bits]", "raw": "EIG [bits]",
                   "paired": reference and f"EIG − EIG ({reference['label']}) [bits]"}[y]

        if triangle:
            fig, axs = self._plot_eig_triangle(
                series, labels, y_label, trend, reference,
                [(nominal_design_of(a), nominal_y(a)) for a in drawn] if show_nominal else None,
                limits, x, show_errorbars, alpha, cmap, color_limits, contour_step,
                figsize)
        else:
            fig, axs = self._plot_eig_panels(
                series, labels, y_label, trend,
                (np.ones(n_dim) if x == "relative" else first_nominal) if show_nominal else None,
                limits, x, show_errorbars, alpha, y != "raw",
                _feasible_range(axes_data[0]["designs"]) if shade_infeasible else None,
                first_nominal, ncols, figsize)
        if title is not None:
            fig.suptitle(title, fontsize=11)

        if filename is None:
            filename = "compare_eig_by_design_dim"
        _, experiment_id, _ = self._get_run_data_list(parse_params=False)
        if save_dir is None and experiment_id is not None:
            save_dir = self.get_save_dir(experiment_id=experiment_id, subdir="plots")
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
        best = [{"label": axis["label"], "design": axis["designs"][b].tolist(),
                 "value": float(vals[b])} for axis, _, vals, _, _, b in series]
        return fig, axs, best

    @staticmethod
    def _plot_eig_panels(series, labels, y_label, trend, nominal, limits, x, show_errorbars,
                         alpha, zero_line, feasible, first_nominal, ncols, figsize):
        """``compare_eig_by_design_dim`` with one panel per dimension and every run in each."""
        n_dim = len(labels)
        ncols = min(ncols, n_dim)
        nrows = int(np.ceil(n_dim / ncols))
        if figsize is None:
            figsize = (4.2 * ncols, 3.6 * nrows + 0.6)
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, sharey=True,
                                layout="constrained")
        for j, ax in enumerate(axs.flat):
            if j >= n_dim:
                ax.set_visible(False)
                continue
            for axis, xs, vals, std, color, b in series:
                if show_errorbars:
                    ax.errorbar(xs[:, j], vals, yerr=std, fmt="o", ms=4.5, lw=0.8, color=color,
                                alpha=alpha, mec="white", mew=0.5, label=axis["label"], zorder=2)
                else:
                    ax.scatter(xs[:, j], vals, s=24, color=color, alpha=alpha, edgecolor="white",
                               linewidth=0.5, label=axis["label"], zorder=2)
                ax.plot(xs[b, j], vals[b], marker="*", ms=15, color=color, mec="black", mew=0.7,
                        ls="", zorder=4)
                if trend is not None:
                    tx, ty = _eig_trend(xs[:, j], vals, trend)
                    if len(tx) >= 2:
                        ax.plot(tx, ty, ls="-", lw=2.0, color=color, zorder=3, gid="trend")
            if nominal is not None:
                ax.axvline(nominal[j], color="0.2", ls=":", lw=1.1, zorder=1, label="nominal")
            if limits is not None and np.isfinite(limits[j]):
                ax.axvline(limits[j], color="tab:red", ls="--", lw=1.1, zorder=1,
                           label="all targets observed")
            if zero_line:
                ax.axhline(0, color="0.75", lw=0.8, zorder=0)
            if feasible is not None:
                scale = 1.0 if x == "fraction" else (
                    None if first_nominal is None or first_nominal[j] <= 0 else 1.0 / first_nominal[j])
                if scale is not None:
                    _shade_outside(ax, feasible[0] * scale, feasible[1] * scale)
            ax.set_title(labels[j])
            ax.set_xlabel("design / nominal" if x == "relative" else "design fraction")
            if j % ncols == 0:
                ax.set_ylabel(y_label)
            ax.grid(color="0.93")
            ax.set_axisbelow(True)

        handles, legend_labels = [], []
        for ax in axs.flat[:n_dim]:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in legend_labels:
                    handles.append(h)
                    legend_labels.append(l)
        handles.append(Line2D([], [], marker="*", ls="", ms=12, color="0.75", mec="black"))
        legend_labels.append("best design in each run")
        if trend is not None:
            handles.append(Line2D([], [], ls="-", lw=2.0, color="0.45"))
            legend_labels.append(f"{trend} over designs at each value")
        fig.legend(handles, legend_labels, loc="outside lower center",
                   ncol=min(len(handles), 6), fontsize=9, frameon=False)
        return fig, axs

    @staticmethod
    def _plot_eig_triangle(series, labels, y_label, trend, reference, nominals, limits, x,
                           show_errorbars, alpha, cmap, color_limits, contour_step, figsize):
        """``compare_eig_by_design_dim(triangle=True)``: one triangle of panels per run, side by side."""
        n_dim, n_runs = len(labels), len(series)
        if n_dim < 2:
            raise ValueError("triangle=True needs at least two design dimensions")
        stat = trend or "mean"
        star = dict(marker="*", ls="", ms=13, mec="white", mew=0.5, zorder=6, clip_on=False)
        diamond = dict(marker="D", ls="", ms=6, mfc="white", mec="black", mew=1.0, zorder=5)
        limit_line = dict(color="black", ls="--", lw=1.0, zorder=4)

        # Pair statistics first: every panel shares one color scale.
        grids, pairs = [], {}
        for r, (axis, xs, vals, *_) in enumerate(series):
            mask = _on_grid(axis["designs"])
            grids.append(mask)
            on = np.ones(len(vals), dtype=bool) if mask is None else mask
            for i in range(n_dim):
                for j in range(i):
                    pairs[r, i, j] = _eig_by_pair(xs[on][:, [j, i]], vals[on], stat)
        lo = min(v.min() for _, v in pairs.values())
        hi = max(v.max() for _, v in pairs.values())
        extend = "neither"
        if color_limits is not None:
            below, above = lo < color_limits[0], hi > color_limits[1]
            extend = {(0, 0): "neither", (1, 0): "min", (0, 1): "max", (1, 1): "both"}[below, above]
            lo, hi = color_limits
        if not contour_step:
            ticks = MaxNLocator(8, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
            step = ticks[1] - ticks[0]
        else:
            step = contour_step
        if color_limits is None:
            lo, hi = step * np.floor(lo / step + 1e-9), step * np.ceil(hi / step - 1e-9)
            if lo == hi:
                hi = lo + step
        signed = lo < 0 < hi
        norm = (matplotlib.colors.TwoSlopeNorm(0, -max(-lo, hi), max(-lo, hi)) if signed
                else matplotlib.colors.Normalize(lo, hi))
        cmap = cmap or ("RdBu_r" if signed else "viridis")
        levels = np.linspace(lo, hi, 33)
        ticks = step * np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1)

        shown = np.concatenate([v for _, _, v, *_ in series]
                               + [[v] for _, v in nominals or [] if v is not None])
        y_lo, y_hi = shown.min(), shown.max()
        y_pad = 0.07 * max(y_hi - y_lo, 1e-9)
        if figsize is None:
            side = 2.1 * n_dim
            figsize = (side * n_runs + 0.4, side + 0.8)
        fig = plt.figure(figsize=figsize, layout="constrained")
        subfigs = fig.subfigures(1, n_runs, squeeze=False, wspace=0.03)[0]
        axs = np.empty((n_runs, n_dim, n_dim), dtype=object)
        for r, (sub, (axis, xs, vals, std, color, b)) in enumerate(zip(subfigs, series)):
            mask = grids[r]
            on = np.ones(len(vals), dtype=bool) if mask is None else mask
            stars = [(b, color)]
            if reference is not None:
                best_ref = reference["designs"][np.argmax(reference["eigs"])]
                (at,) = np.nonzero(np.isclose(axis["designs"], best_ref).all(1))
                stars = [(i, "0.45") for i in at] + stars
            nominal = None
            if nominals is not None and nominals[r][0] is not None:
                nominal, nominal_val = nominals[r]
                if x == "relative":
                    nominal = np.ones(n_dim)
            span = xs if nominal is None else np.vstack([xs, nominal])
            pad = 0.07 * np.maximum(np.ptp(span, axis=0), 1e-9)
            x_lo, x_hi = span.min(0) - pad, span.max(0) + pad

            axs[r] = sub.subplots(n_dim, n_dim, sharex="col")
            for i in range(n_dim):
                for j in range(n_dim):
                    ax = axs[r, i, j]
                    if j > i:
                        ax.set_visible(False)
                        continue
                    if i == j:
                        if show_errorbars:
                            ax.errorbar(xs[:, i], vals, yerr=std, fmt="o", ms=3.5, lw=0.6,
                                        color="0.6", alpha=alpha, mew=0, zorder=2)
                        else:
                            ax.plot(xs[:, i], vals, "o", ms=3.5, color="0.6", alpha=alpha, mew=0)
                        if trend is not None:
                            # On a grid every value counts, even one that a single design takes.
                            tx, ty = _eig_trend(xs[on, i], vals[on], trend,
                                                min_per_group=2 if mask is None else 1)
                            ax.plot(tx, ty, "-o", color="0.15", ms=3.5, lw=1.5, zorder=3,
                                    gid="trend")
                        for s, c in stars:
                            ax.plot(xs[s, i], vals[s], color=c, **star)
                        if nominal is not None and nominal_val is not None:
                            ax.plot(nominal[i], nominal_val, **diamond)
                        ax.set(title=labels[i], ylim=(y_lo - y_pad, y_hi + y_pad))
                        ax.yaxis.tick_right()
                        ax.tick_params(axis="y", labelsize=8)
                        ax.grid(color="0.93")
                        ax.set_axisbelow(True)
                    else:
                        points, value = pairs[r, i, j]
                        value = np.clip(value, lo, hi)
                        unit = (points - points.min(0)) / np.maximum(np.ptp(points, axis=0), 1e-12)
                        # A filled map needs points that span the panel; two dimensions that
                        # sum to a constant fall on a line.
                        if np.linalg.matrix_rank(unit - unit.mean(0), tol=1e-6) == 2:
                            triangles = matplotlib.tri.Triangulation(
                                points[:, 0], points[:, 1],
                                matplotlib.tri.Triangulation(*unit.T).triangles)
                            ax.tricontourf(triangles, value, levels=levels, cmap=cmap, norm=norm)
                            inner = ticks[(ticks > lo) & (ticks < hi)]
                            if contour_step != 0 and len(inner) and np.ptp(value) > 0:
                                with warnings.catch_warnings():
                                    # A panel may not reach any of the shared levels.
                                    warnings.filterwarnings("ignore", "No contour levels")
                                    ax.tricontour(triangles, value, levels=inner,
                                                  colors="0.35" if signed else "white",
                                                  linewidths=0.9, linestyles="-")
                            ax.plot(*points.T, "o", ms=2.4, color="black", alpha=0.55, mew=0)
                        else:
                            ax.scatter(*points.T, c=value, cmap=cmap, norm=norm, s=24)
                        if limits is not None and np.isfinite(limits[i]):
                            ax.axhline(limits[i], **limit_line)
                        for s, c in stars:
                            ax.plot(xs[s, j], xs[s, i], color=c, **star)
                        if nominal is not None:
                            ax.plot(nominal[j], nominal[i], **diamond)
                        ax.set_ylim(x_lo[i], x_hi[i])
                        if j > 0:
                            ax.set_yticklabels([])
                        else:
                            ax.set_ylabel(labels[i])
                    if limits is not None and np.isfinite(limits[j]):
                        ax.axvline(limits[j], **limit_line)
                    ax.set_xlim(x_lo[j], x_hi[j])
                    if i == n_dim - 1:
                        ax.set_xlabel(labels[j] + (" / nominal" if x == "relative" else ""))
            sub.suptitle(axis["label"], fontsize=11)
        # One color bar for all, in the first triangle's empty upper-right corner.
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=subfigs[0].add_axes([0.8, 0.56, 0.025, 0.33]), ticks=ticks,
                           boundaries=levels, extend=extend, label=f"{stat} {y_label}")
        bar.ax.tick_params(labelsize=9)

        handles = [Line2D([], [], color=color, label=f"best design, {axis['label']}", **star)
                   for axis, _, _, _, color, _ in series]
        if reference is not None:
            handles.append(Line2D([], [], color="0.45", label=f"best design, {reference['label']}",
                                  **star))
        if nominals is not None:
            handles.append(Line2D([], [], label="nominal", **diamond))
        if limits is not None:
            handles.append(Line2D([], [], label="all targets observed", **limit_line))
        handles.append(Line2D([], [], ls="", marker="o", ms=4, color="0.6", label="design"))
        if trend is not None:
            handles.append(Line2D([], [], color="0.15", marker="o", ms=4, lw=1.5,
                                  label=f"{trend} over designs at each value"))
        if contour_step != 0:
            handles.append(Line2D([], [], color="0.7", lw=1.4, label=f"contours every {step:g}"))
        fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4 * n_runs),
                   fontsize=9, frameon=False)
        return fig, axs

    @staticmethod
    def _axis_nominal_design(axis, n_dim):
        """The ``nominal_design`` recorded in an axis's eig_data file, or None."""
        if axis["eig_data_path"] is None:
            return None
        with open(axis["eig_data_path"], "r") as f:
            design = json.load(f).get("nominal_design")
        if design is None or len(design) != n_dim:
            return None
        return np.asarray(design, dtype=float)

    def compare_eig_bounds(
        self,
        runs=None,
        design_labels=None,
        colors=None,
        figsize=(16, 10.5),
        title=None,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """NMC/PCE EIG over a shared design pool in three tiers, designs ranked by the first run.

        Top: EIG (bound midpoint) with its ±1σ outer-sample error and the PCE lower to NMC
        upper band. Middle: the bound gap ``upper − lower`` on a log scale, the inner-sample
        bias left in each design's estimate. Bottom: the design values, one row per design
        dimension. Only ``nmc`` eig_data records the bounds (``eigs_lower`` / ``eigs_upper``).
        The nominal row the job adds to the pool is left out, as in the other comparisons.

        Args:
            runs (list, optional): Axis dicts as in :meth:`compare_eig_correlation`
                (``run_id`` or ``eig_data_path``, ``eval_step``, ``label``); ``eig_kind``
                defaults to ``"variable"``. Every run must evaluate the first run's pool, in
                any order. Default: every run in ``run_ids``.
            design_labels (list, optional): One name per design dimension for the bottom
                tier. Default: resolved from the runs as in :meth:`compare_eig_by_design_dim`.
            colors (list, optional): One color per run.

        Returns:
            tuple: ``(fig, axes, best)``; ``axes`` are the three tiers top to bottom and
            ``best`` has one dict per run with ``label``, ``design`` and ``eig`` of its
            highest-EIG design.
        """
        if runs is None:
            if not self.run_ids:
                raise ValueError("runs is required unless the plotter has run_ids")
            runs = [{"run_id": rid} for rid in self.run_ids]
        runs = [{**self._default_eig_axis_spec(), **spec} for spec in runs]
        axes_data = [self._resolve_eig_axis(spec, axis_name=f"runs[{k}]")
                     for k, spec in enumerate(runs)]
        if colors is not None and len(colors) != len(axes_data):
            raise ValueError(f"colors has {len(colors)} entries for {len(axes_data)} runs")
        reference = axes_data[0]
        n_designs, n_dim = reference["designs"].shape

        series = []
        for k, axis in enumerate(axes_data):
            with open(axis["eig_data_path"]) as f:
                eig_data = json.load(f)
            block = eig_data[axis["step_str"]]["variable"]
            if "eigs_lower" not in block or "eigs_upper" not in block:
                raise ValueError(
                    f"{axis['label']}: {axis['eig_data_path']} has no eigs_lower/eigs_upper; "
                    "only NMC eig_data records the bounds")
            lower, upper = (np.asarray(block[key], dtype=float) for key in ("eigs_lower", "eigs_upper"))
            added = added_nominal_row(eig_data)
            if added is not None:
                lower, upper = np.delete(lower, added), np.delete(upper, added)
            # (n_designs, n_ref_designs) match matrix -> this run's row for each reference design
            same = np.all(np.isclose(reference["designs"][:, None, :],
                                     axis["designs"][None, :, :]), axis=-1)
            if axis["designs"].shape != (n_designs, n_dim) or not same.any(axis=1).all():
                raise ValueError(
                    f"{axis['label']}: its {len(axis['designs'])} designs are not the pool of "
                    f"{reference['label']} ({n_designs} designs)")
            idx = same.argmax(axis=1)
            series.append({"axis": axis, "eig": axis["eigs"][idx], "std": axis["eigs_std"][idx],
                           "lower": lower[idx], "upper": upper[idx],
                           "color": colors[k] if colors is not None else f"C{k}"})

        order = np.argsort(-reference["eigs"])
        ranks = np.arange(n_designs)
        fig, (ax, ax_gap, ax_design) = plt.subplots(
            3, 1, figsize=figsize, sharex=True,
            gridspec_kw={"height_ratios": [3, 1.2, 1.3], "hspace": 0.08})
        best = []
        for s in series:
            label = s["axis"]["label"]
            ax.fill_between(ranks, s["lower"][order], s["upper"][order], color=s["color"],
                            alpha=0.3, lw=0)
            ax.errorbar(ranks, s["eig"][order], yerr=s["std"][order], color=s["color"], lw=1.4,
                        capsize=1.5, elinewidth=0.7, label=f"{label}, ±1σ")
            ax_gap.plot(ranks, (s["upper"] - s["lower"])[order], color=s["color"], lw=1.4,
                        marker="o", ms=2.5, label=label)
            b = int(np.argmax(s["eig"][order]))
            ax.plot(b, s["eig"][order][b], "*", ms=16, color=s["color"], mec="black", mew=0.7,
                    zorder=5)
            best.append({"label": label, "design": reference["designs"][order[b]].tolist(),
                         "eig": float(s["eig"][order][b])})
        ax.fill_between([], [], [], color="0.6", alpha=0.3, lw=0, label="PCE lower to NMC upper")
        ax.plot([], [], "*", ms=12, color="0.75", mec="black", label="best design")
        ax.set_ylabel("EIG [bits]")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=10)
        ax_gap.set_yscale("log")
        ax_gap.set_ylabel("NMC upper −\nPCE lower [bits]")
        ax_gap.grid(alpha=0.3, which="both")
        ax_gap.legend(loc="lower left", fontsize=9, ncol=min(len(series), 4), framealpha=0.9)

        labels = self._resolve_design_labels(
            n_dim, design_labels,
            metadata_label_sources=[a["design_labels"] for a in axes_data],
            artifacts_dirs=[a["artifacts_dir"] for a in axes_data],
        )
        vmax = float(reference["designs"].max())
        ax_design.imshow(reference["designs"][order].T, aspect="auto", cmap="Blues", vmin=0,
                         vmax=vmax, extent=(-0.5, n_designs - 0.5, n_dim - 0.5, -0.5),
                         interpolation="nearest")
        ax_design.set_yticks(range(n_dim))
        ax_design.set_yticklabels(labels)
        step = max(1, n_designs // 24)
        ax_design.set_xticks(ranks[::step])
        ax_design.set_xticklabels([str(r + 1) for r in ranks[::step]], fontsize=8)
        ax_design.set_xlabel(f"rank by EIG of {reference['label']}")
        ax_design.set_title(f"design value: white 0 → dark blue {vmax:.3g}", fontsize=9,
                            loc="right", color="#555")
        if title is not None:
            fig.suptitle(title, fontsize=11, y=0.93)

        if filename is None:
            filename = "compare_eig_bounds"
        _, experiment_id, _ = self._get_run_data_list(parse_params=False)
        if save_dir is None and experiment_id is not None:
            save_dir = self.get_save_dir(experiment_id=experiment_id, subdir="plots")
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
        return fig, (ax, ax_gap, ax_design), best

    def compare_eig_response_traces(
        self,
        runs=None,
        order="quadratic",
        reference="nominal",
        y="difference",
        design_labels=None,
        colors=None,
        band=0,
        n_peak_draws=1000,
        show_nominal=True,
        show_target_limits=True,
        dataset=None,
        shade_infeasible=True,
        ncols=4,
        figsize=None,
        title=None,
        filename=None,
        save_dir=None,
        dpi=400,
    ):
        """How EIG responds to each design dimension alone, from a surface fit per run.

        Each run's (design, EIG) pool is fit with a polynomial response surface
        (:class:`bedcosmo.response_surface.ResponseSurface`), and each panel evaluates it
        along one dimension's effect path through ``reference``. Pools whose designs sum
        to a constant (fractions of a fixed budget) get a Scheffe mixture fit and a Cox
        path: the dimension moves while the others keep their reference proportions to
        each other. Other design spaces get an ordinary polynomial and the others held at
        the reference. Paths span each dimension's pooled range.

        Where :meth:`compare_eig_by_design_dim` plots the designs themselves (each value
        of a dimension mixes whatever the others do there), this isolates one dimension
        at a time, at the cost of being a model of the pool, not the pool itself; check
        each run's fit quality (``r2``, ``loo_rmse``) in the returned ``fits``.

        Args:
            runs (list, optional): Axis dicts as in :meth:`compare_eig_by_design_dim`.
            order (str): ``"linear"``, ``"quadratic"`` (default) or ``"cubic"``.
            reference (str or array): ``"nominal"`` (each run's ``nominal_design``),
                ``"best"`` (its highest-EIG design), ``"mean"`` (the pool's mean design),
                or an explicit design.
            y (str): ``"difference"`` plots the fit minus its value at the reference
                (every trace passes 0 there); ``"raw"`` plots the fitted EIG.
            band (float): Two-sided percentage of the least-squares confidence band
                shaded around each path (:meth:`ResponseSurface.confidence_band`), relative
                to the reference with ``y="difference"``; 0 (default) for none. The band
                assumes the residuals are independent noise; for an EIG pool they are
                mostly the polynomial's misfit, so read it as fit precision, not as
                uncertainty on the response. ``fits[k]["loo_rmse"]`` is the fit's honest typical error.
            n_peak_draws (int): With a ``band``, coefficient sets drawn from the fit's
                covariance to place each peak's range bar (the central ``band`` percent of
                where the path's maximum falls); 0 for no bars. Same caveat as ``band``.
            show_nominal, show_target_limits, dataset, shade_infeasible: As in
                :meth:`compare_eig_by_design_dim`, in stored design units.

        Returns:
            tuple: ``(fig, axes, fits)``; one dict per run with ``label``, ``mixture``,
            ``order``, ``r2``, ``rmse``, ``loo_rmse``, ``reference`` and ``peaks`` (per
            dimension, the path's ``x`` and ``value`` at its maximum, and ``x_lo``/``x_hi``
            of the peak's range when there are peak draws).
        """
        from bedcosmo.response_surface import ResponseSurface

        if y not in ("difference", "raw"):
            raise ValueError(f"y must be 'difference' or 'raw'; got {y!r}")
        run_ids = self.run_ids or []
        if runs is None:
            if not run_ids:
                raise ValueError("runs is required unless the plotter has run_ids")
            runs = [{**self._default_eig_axis_spec(), "run_id": rid} for rid in run_ids]
        elif isinstance(runs, dict):
            runs = [runs]
        axes_data = [self._resolve_eig_axis(spec, axis_name=f"runs[{k}]")
                     for k, spec in enumerate(runs)]
        n_dims = {a["designs"].shape[1] for a in axes_data}
        if len(n_dims) != 1:
            raise ValueError(f"runs have different design dimensions: {sorted(n_dims)}")
        n_dim = n_dims.pop()
        if colors is not None and len(colors) != len(axes_data):
            raise ValueError(f"colors has {len(colors)} entries for {len(axes_data)} runs")
        labels = self._resolve_design_labels(
            n_dim, design_labels,
            metadata_label_sources=[a["design_labels"] for a in axes_data],
            artifacts_dirs=[a["artifacts_dir"] for a in axes_data],
        )

        def reference_of(axis):
            designs = np.asarray(axis["designs"], dtype=float)
            if isinstance(reference, str):
                if reference == "nominal":
                    ref = self._axis_nominal_design(axis, n_dim)
                    if ref is None:
                        raise ValueError(
                            f"{axis['label']}: reference='nominal' needs a nominal_design "
                            "in its eig_data; pass reference='best', 'mean' or a design")
                    return ref
                if reference == "best":
                    return designs[int(np.argmax(axis["eigs"]))]
                if reference == "mean":
                    return designs.mean(axis=0)
                raise ValueError(
                    f"reference must be 'nominal', 'best', 'mean' or a design; got {reference!r}")
            ref = np.asarray(reference, dtype=float)
            if ref.shape != (n_dim,):
                raise ValueError(f"reference has shape {ref.shape}; expected ({n_dim},)")
            return ref

        first_nominal = next(
            (d for d in (self._axis_nominal_design(a, n_dim) for a in axes_data) if d is not None),
            None)
        limits = self._target_limits(labels, axes_data, dataset) if show_target_limits else None
        if limits is not None:
            limits = None if first_nominal is None else limits * first_nominal

        ncols = min(ncols, n_dim)
        nrows = int(np.ceil(n_dim / ncols))
        if figsize is None:
            figsize = (4.2 * ncols, 3.6 * nrows + 0.6)
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, sharey=True,
                                layout="constrained")
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        lo_q, hi_q = 50 - band / 2, 50 + band / 2

        fits = []
        for k, axis in enumerate(axes_data):
            color = colors[k] if colors is not None else cycle[k % len(cycle)]
            surface = ResponseSurface(axis["designs"], axis["eigs"], order=order)
            ref = reference_of(axis)
            draws = surface.sample_coefs(n_peak_draws) if n_peak_draws and band else None
            name = f"{axis['label']} ({order} fit)"
            peaks = []
            for j, ax in enumerate(axs.flat[:n_dim]):
                t, path = surface.trace(j, ref)
                vals, half = surface.confidence_band(
                    path, level=band or 68, reference=ref if y == "difference" else None)
                m = int(np.argmax(vals))
                peak = {"x": float(t[m]), "value": float(vals[m])}
                if band:
                    ax.fill_between(t, vals - half, vals + half, color=color, alpha=0.25, lw=0,
                                    zorder=1)
                if draws is not None:
                    A = surface._basis(path)
                    if y == "difference":
                        A = A - surface._basis(ref[None])
                    x_lo, x_hi = np.percentile(t[np.argmax(draws @ A.T, axis=1)], [lo_q, hi_q])
                    peak.update(x_lo=float(min(x_lo, peak["x"])), x_hi=float(max(x_hi, peak["x"])))
                    ax.errorbar(peak["x"], peak["value"],
                                xerr=[[peak["x"] - peak["x_lo"]], [peak["x_hi"] - peak["x"]]],
                                fmt="none", ecolor=color, elinewidth=1.6, capsize=4, capthick=1.6,
                                zorder=4, gid="peak_range")
                ax.plot(t, vals, color=color, lw=2.0, label=name, zorder=3)
                ax.plot(t[m], vals[m], marker="o", ms=7, color=color, mec="black", mew=0.7,
                        ls="", zorder=5)
                peaks.append(peak)
            fits.append({"label": axis["label"], "mixture": surface.mixture, "order": order,
                         "r2": surface.r2, "rmse": surface.rmse, "loo_rmse": surface.loo_rmse,
                         "reference": ref.tolist(), "peaks": peaks})

        path_note = ("others in reference proportions" if fits and fits[0]["mixture"]
                     else "others at the reference")
        feasible = _feasible_range(axes_data[0]["designs"]) if shade_infeasible else None
        for j, ax in enumerate(axs.flat):
            if j >= n_dim:
                ax.set_visible(False)
                continue
            if show_nominal and first_nominal is not None:
                ax.axvline(first_nominal[j], color="0.2", ls=":", lw=1.1, zorder=1, label="nominal")
            if limits is not None and np.isfinite(limits[j]):
                ax.axvline(limits[j], color="tab:red", ls="--", lw=1.1, zorder=1,
                           label="all targets observed")
            if y == "difference":
                ax.axhline(0, color="0.75", lw=0.8, zorder=0)
            if feasible is not None:
                _shade_outside(ax, *feasible)
            ax.set_title(labels[j])
            ax.set_xlabel(f"{labels[j]} ({path_note})")
            if j % ncols == 0:
                ax.set_ylabel("fitted EIG − reference [bits]" if y == "difference"
                              else "fitted EIG [bits]")
            ax.grid(color="0.93")
            ax.set_axisbelow(True)

        handles, legend_labels = [], []
        for ax in axs.flat[:n_dim]:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in legend_labels:
                    handles.append(h)
                    legend_labels.append(l)
        handles.append(Line2D([], [], marker="o", ls="", ms=7, color="0.75", mec="black"))
        legend_labels.append("peak of each path")
        if band:
            handles.append(Patch(color="0.6", alpha=0.35, lw=0))
            legend_labels.append(f"{band:g}% confidence band of the fit")
            if n_peak_draws:
                handles.append(Line2D([], [], color="0.4", lw=1.6, marker="|", ms=8, mew=1.6))
                legend_labels.append(f"{band:g}% range of the peak")
        fig.legend(handles, legend_labels, loc="outside upper center",
                   ncol=min(len(handles), 6), fontsize=9, frameon=False)
        if title is not None:
            fig.suptitle(title, fontsize=11)

        if filename is None:
            filename = "compare_eig_response_traces"
        _, experiment_id, _ = self._get_run_data_list(parse_params=False)
        if save_dir is None and experiment_id is not None:
            save_dir = self.get_save_dir(experiment_id=experiment_id, subdir="plots")
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
        return fig, axs, fits

    @staticmethod
    def _target_limits(labels, axes_data, dataset=None):
        """Per-label ``targets / observed`` ratio from ``desi_tracers.csv``, or None.

        Each class's summed ``targets`` over its summed ``comp * targets`` (observed =
        completeness x targets), i.e. how far above nominal a class can go before every
        target has a fiber. NaN for labels that aren't a class in the table.
        """
        import pandas as pd

        if dataset is None:
            for axis in axes_data:
                if axis["artifacts_dir"] is None:
                    continue
                param = os.path.join(os.path.dirname(axis["artifacts_dir"].rstrip("/")),
                                     "params", "dataset")
                if os.path.exists(param):
                    with open(param, "r") as f:
                        dataset = f.read().strip()
                    break
        if dataset is None:
            warnings.warn("show_target_limits: no dataset given or recorded by the runs; "
                          "skipping the target limits")
            return None
        csv = os.path.join(home_dir, "data", "desi", f"bao_{dataset}", "desi_tracers.csv")
        if not os.path.exists(csv):
            warnings.warn(f"show_target_limits: {csv} not found; skipping the target limits")
            return None
        table = pd.read_csv(csv)
        table["observed_count"] = table["comp"] * table["targets"]
        by_class = table.groupby("class")[["targets", "observed_count"]].sum()
        return np.array([
            by_class.loc[label, "targets"] / by_class.loc[label, "observed_count"]
            if label in by_class.index else np.nan
            for label in labels
        ])

    def compare_optimal_designs(
        self,
        eval_step=None,
        top_n=1,
        figsize=(14, 8),
        colors=None,
        title=None,
        log_scale=True,
        display_mode='absolute',
        include_nominal=False,
        cmap='viridis',
        nominal_design=None,
        var=None,
        show_eigs=True,
        heatmap_color="ratio",
        filename=None,
        save_dir=None,
        dpi=400
    ):
        """
        Compare optimal designs (or top N best designs) across multiple runs.
        
        When top_n=1 (default), displays optimal designs as bar charts (1D) or grouped bar charts (multi-dimensional).
        When top_n>1, displays each run's own top N designs as a heatmap (cells labelled with the
        design values), with visual separation between runs, under a panel of their EIGs ± std
        (``show_eigs``). Runs need not share a design pool.
        
        Args:
            eval_step (str or int, optional): Which step to use. If None, finds most recent eig_data file
            top_n (int): Number of designs to plot from each run (default: 1). When top_n=1, uses bar chart. When top_n>1, uses heatmap.
            figsize (tuple): Figure size (width, height)
            dpi (int): Resolution for saved figure
            colors (list, optional): Colors for each run (bars for top_n=1, EIG points for top_n>1). If None, uses default color cycle
            title (str, optional): Custom title for the plot. If None, generates default title
            log_scale (bool): Whether to use log scale for y-axis (default: True, only used for top_n=1)
            display_mode (str): How to display design values for top_n=1. Options: 'absolute', 'fractional', or 'ratio' (default: 'absolute')
            include_nominal (bool): Whether to include nominal design bars on the left (default: False, only used for top_n=1)
            cmap (str): Colormap to use for the heatmap when top_n>1 (default: 'viridis'). If nominal_design is provided, a diverging colormap will be used.
            nominal_design (list, optional): Nominal design as a list of floats for top_n>1. If provided, colors will be plotted as ratios relative to this nominal design.
            var (str or list, optional): Parameter(s) from MLflow run params to include in the label.
                Defaults to ``self.var`` from ``__init__`` when omitted.
            show_eigs (bool): For top_n>1, draw each top design's EIG ± std in a panel above the
                heatmap (default: True).
            heatmap_color (str): For top_n>1, what the cell colors encode: ``"ratio"`` (default)
                the design value over the nominal design on a diverging map centered at 1,
                when a nominal is available; ``"value"`` the design value itself on ``cmap``,
                from 0 when every value is nonnegative (fractions). Ratios stop reading
                well on wide pools, where a class goes from far below nominal to many
                times it; values stay comparable across classes.
        
        Returns:
            fig, ax: Matplotlib figure and axes objects
        """
        var = self._resolve_var(var)
        storage_path = self.storage_path

        # Get run data
        run_data_list, experiment_id_for_save_path, actual_mlflow_exp_for_title = self._get_run_data_list(
            parse_params=True
        )
        if not run_data_list:
            raise ValueError(f"No runs found in experiment {self.cosmo_exp}")
        
        # Extract run_ids from run_data_list
        run_ids = [run_data['run_id'] for run_data in run_data_list]
        
        # Build a map from run_id to exp_id
        run_id_to_exp_id = self._get_run_id_to_exp_id(run_data_list)
        
        # Branch based on top_n
        if top_n == 1:
            # ===================================================================
            # BAR CHART MODE (original compare_optimal_design logic)
            # ===================================================================
            
            # Validate display_mode
            valid_modes = ['absolute', 'fractional', 'ratio']
            if display_mode not in valid_modes:
                raise ValueError(f"display_mode must be one of {valid_modes}, got '{display_mode}'")
            
            # Find and load JSON files for each run
            optimal_designs = []
            optimal_eigs = []
            found_run_ids = []
            design_labels = None
            
            for run_id in run_ids:
                if run_id not in run_id_to_exp_id:
                    print(f"Warning: Run {run_id} not found in experiment {self.cosmo_exp}, skipping...")
                    continue
                
                exp_id = run_id_to_exp_id[run_id]
                artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
                
                # Load completed eig_data file
                try:
                    json_path, data = self.load_eig_data_file(
                        artifacts_dir, eval_step=None, eig_kind='variable'
                    )
                    if data is None:
                        print(f"Warning: No completed eig_data file found for run {run_id}, skipping...")
                        continue
                except ValueError as e:
                    print(f"Warning: {e}, skipping run {run_id}...")
                    continue
                
                try:
                    # Determine which step to use
                    if eval_step is not None:
                        step_str = f"step_{eval_step}"
                    else:
                        # Find the highest available step key
                        step_keys = [k for k in data.keys() if k.startswith('step_')]
                        if step_keys:
                            step_numbers = []
                            for k in step_keys:
                                try:
                                    step_num = int(k.split('_')[1])
                                    step_numbers.append((step_num, k))
                                except (ValueError, IndexError):
                                    continue
                            if step_numbers:
                                step_str = max(step_numbers, key=lambda x: x[0])[1]
                            else:
                                step_str = step_keys[0]
                        else:
                            print(f"Warning: No step data found in {json_path}, skipping...")
                            continue
                    
                    if step_str not in data:
                        print(f"Warning: Step {step_str} not found in {json_path}, skipping...")
                        continue
                    
                    step_data = data[step_str]
                    variable_data = step_data.get('variable', {})
                    
                    # Extract optimal design and EIG from variable subdict
                    if 'optimal_design' in variable_data and 'optimal_eig' in variable_data:
                        optimal_design = np.array(variable_data['optimal_design'])
                        optimal_eig_value = variable_data.get('optimal_eig', None)
                        optimal_designs.append(optimal_design)
                        optimal_eigs.append(optimal_eig_value)
                        found_run_ids.append(run_id)
                    else:
                        print(f"Warning: No optimal_design data found in {json_path} for {step_str}, skipping...")
                        continue
                        
                except Exception as e:
                    print(f"Warning: Error loading {json_path}: {e}, skipping...")
                    continue
            
            if len(optimal_designs) == 0:
                raise ValueError("No valid optimal design data found to compare")

            # Keep color/label order consistent with compare_training when var is set
            if var is not None:
                sorted_ids = self._sort_run_ids_by_var(run_data_list, found_run_ids, var)
                id_to_idx = {rid: i for i, rid in enumerate(found_run_ids)}
                order = [id_to_idx[rid] for rid in sorted_ids]
                found_run_ids = [found_run_ids[i] for i in order]
                optimal_designs = [optimal_designs[i] for i in order]
                optimal_eigs = [optimal_eigs[i] for i in order]
            
            # Resolve run labels using centralized method
            labels = self._resolve_run_labels(run_data_list, found_run_ids, var=var)
            if len(labels) != len(optimal_designs):
                labels = labels[:len(optimal_designs)]
            
            run_color_map = self._resolve_run_color_map(run_data_list, found_run_ids, colors=colors)
            colors = [run_color_map[run_id] for run_id in found_run_ids]
            
            # Initialize experiments for each run to get per-run nominal designs and other metadata
            nominal_total_obs_list = []
            nominal_designs = []
            design_labels = None
            needs_experiment = (display_mode in ['absolute', 'ratio'] or design_labels is None or include_nominal)
            
            if needs_experiment:
                device = "cuda:0"
                run_id_to_run_data = {run_data['run_id']: run_data for run_data in run_data_list}
                
                for run_id in found_run_ids:
                    if run_id not in run_id_to_run_data:
                        print(f"Warning: Run {run_id} not found in run_data_list, skipping experiment initialization...")
                        nominal_total_obs_list.append(None)
                        nominal_designs.append(None)
                        continue
                    
                    run_data = run_id_to_run_data[run_id]
                    try:
                        run_params = run_data['params'].copy()  # Make a copy to avoid modifying original
                        
                        # init_experiment will automatically load prior_args from artifacts
                        experiment = init_experiment(
                            run_data['run_obj'],
                            run_params,
                            device=device,
                            global_rank=0,
                            verbose=False,
                        )
                        
                        if display_mode == 'absolute' or display_mode == 'ratio':
                            nominal_total_obs_list.append(experiment.nominal_total_obs)
                        else:
                            nominal_total_obs_list.append(None)
                        
                        if (display_mode == 'ratio' or include_nominal) and hasattr(experiment, 'nominal_design'):
                            nominal_designs.append(experiment.nominal_design.cpu().numpy())
                        else:
                            nominal_designs.append(None)
                        
                        if design_labels is None and hasattr(experiment, 'design_labels'):
                            design_labels = experiment.design_labels
                            
                    except Exception as e:
                        traceback.print_exc()
                        nominal_total_obs_list.append(None)
                        nominal_designs.append(None)
                
                if display_mode == 'absolute' and all(nto is None for nto in nominal_total_obs_list):
                    print(f"Warning: Could not get nominal_total_obs for any run. Cannot convert to absolute quantities.")
                if display_mode == 'ratio' and all(nd is None for nd in nominal_designs):
                    print(f"Warning: Could not get nominal_design for any run. Cannot compute ratios.")
                if include_nominal and all(nd is None for nd in nominal_designs):
                    print(f"Warning: Could not get nominal designs. Skipping nominal design bars.")
            
            # Use generic labels if design_labels not found
            if design_labels is None:
                if len(optimal_designs) > 0:
                    n_dims = len(optimal_designs[0])
                    design_labels = [f'$f_{i}$' for i in range(n_dims)]
                else:
                    design_labels = []
            
            # Check if designs are 1D or multi-dimensional
            if len(optimal_designs) > 0:
                n_dims = len(optimal_designs[0])
                is_1d = (n_dims == 1)
            else:
                is_1d = False
            
            # Convert design values based on display_mode
            if display_mode == 'absolute':
                converted_designs = []
                for i, design in enumerate(optimal_designs):
                    if i < len(nominal_total_obs_list) and nominal_total_obs_list[i] is not None:
                        converted_designs.append(design * nominal_total_obs_list[i])
                    else:
                        print(f"Warning: nominal_total_obs not available for run {found_run_ids[i]}, keeping fractional values.")
                        converted_designs.append(design)
                optimal_designs = converted_designs
                
                if include_nominal:
                    for i, nominal_design in enumerate(nominal_designs):
                        if nominal_design is not None and i < len(nominal_total_obs_list) and nominal_total_obs_list[i] is not None:
                            nominal_designs[i] = nominal_design * nominal_total_obs_list[i]
                            
            elif display_mode == 'ratio':
                converted_designs = []
                for i, design in enumerate(optimal_designs):
                    if i < len(nominal_designs) and nominal_designs[i] is not None:
                        nominal_design_safe = np.where(nominal_designs[i] == 0, np.nan, nominal_designs[i])
                        converted_designs.append(design / nominal_design_safe)
                    else:
                        print(f"Warning: nominal_design not available for run {found_run_ids[i]}, cannot compute ratio. Keeping fractional values.")
                        converted_designs.append(design)
                optimal_designs = converted_designs
                
                if include_nominal:
                    for i, nominal_design in enumerate(nominal_designs):
                        if nominal_design is not None:
                            nominal_designs[i] = np.ones_like(nominal_design)
            
            # Determine y-axis label
            if is_1d:
                ylabel = design_labels[0] if design_labels else 'Design Value'
            else:
                if display_mode == 'absolute':
                    ylabel = 'Number of Tracers'
                elif display_mode == 'fractional':
                    ylabel = 'Fraction of Total Tracers'
                elif display_mode == 'ratio':
                    ylabel = 'Ratio to Nominal Design'
                else:
                    ylabel = 'Design Value'
            
            # Create figure
            if is_1d:
                fig, ax = plt.subplots(figsize=figsize)
                
                design_values = [design[0] for design in optimal_designs]
                plot_labels = list(labels) if labels else [run_id[:8] for run_id in found_run_ids]
                plot_colors = list(colors) if colors else [plt.rcParams['axes.prop_cycle'].by_key()['color'][i % len(plt.rcParams['axes.prop_cycle'].by_key()['color'])] for i in range(len(optimal_designs))]
                
                if include_nominal:
                    nominal_plot_designs, nominal_labels = _distinct_nominals(
                        nominal_designs, found_run_ids)
                    if nominal_plot_designs:
                        design_values = [d[0] for d in nominal_plot_designs] + design_values
                        plot_labels = nominal_labels + plot_labels
                        plot_colors = [NOMINAL_BAR_COLOR] * len(nominal_plot_designs) + plot_colors
                
                x_pos = np.arange(len(design_values))
                bars = ax.bar(x_pos, design_values, color=plot_colors, alpha=0.7, linewidth=1.5)
                
                ax.set_xlabel('Run', fontsize=12, weight='bold')
                ax.set_ylabel(ylabel, fontsize=12, weight='bold')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(plot_labels, rotation=45, ha='right')
                ax.grid(True, alpha=0.3, axis='y')
                if log_scale:
                    ax.set_yscale('log')
                
            else:
                # For multi-dimensional designs, use grouped bar chart
                fig, ax = plt.subplots(figsize=figsize)
                
                x = np.arange(len(design_labels))
                
                plot_designs = list(optimal_designs)
                plot_labels = list(labels) if labels else [run_id[:8] for run_id in found_run_ids]
                plot_colors = list(colors) if colors else [plt.rcParams['axes.prop_cycle'].by_key()['color'][i % len(plt.rcParams['axes.prop_cycle'].by_key()['color'])] for i in range(len(optimal_designs))]
                
                if include_nominal:
                    nominal_plot_designs, nominal_plot_labels = _distinct_nominals(
                        nominal_designs, found_run_ids)
                    if nominal_plot_designs:
                        plot_designs = nominal_plot_designs + plot_designs
                        plot_labels = nominal_plot_labels + plot_labels
                        plot_colors = [NOMINAL_BAR_COLOR] * len(nominal_plot_designs) + plot_colors
                
                n_designs_to_plot = len(plot_designs)
                width = 0.8 / n_designs_to_plot
                
                for i, (design, label, color) in enumerate(zip(plot_designs, plot_labels, plot_colors)):
                    offset = (i - n_designs_to_plot/2 + 0.5) * width
                    bars = ax.bar(x + offset, design, width, label=label, color=color, alpha=0.7, linewidth=1.5, zorder=2)
                
                ax.set_xlabel('Tracer Class', fontsize=12, weight='bold')
                ax.set_ylabel(ylabel, fontsize=12, weight='bold')
                ax.set_xticks(x)
                ax.set_xticklabels(design_labels, fontsize=11)
                self._set_legend(ax, len(plot_labels), fontsize=16)
                ax.grid(True, alpha=0.3, axis='y')
                if log_scale:
                    ax.set_yscale('log')
            
            # Set title
            if title is None:
                if self.mlflow_exp and actual_mlflow_exp_for_title:
                    title = f'Optimal Design Comparison - {actual_mlflow_exp_for_title}'
                elif self.mlflow_exp:
                    title = f'Optimal Design Comparison - {self.mlflow_exp}'
                else:
                    title = f'Optimal Design Comparison Across Runs'
            ax.set_title(title, fontsize=14, weight='bold', pad=20)
            
        else:
            # ===================================================================
            # HEATMAP MODE (original compare_best_designs logic)
            # ===================================================================
            
            # Find and load JSON files for each run
            all_run_top_designs = []
            all_run_top_eigs = []
            all_run_top_eig_stds = []
            found_run_ids = []
            run_boundaries = []
            
            for run_id in run_ids:
                if run_id not in run_id_to_exp_id:
                    print(f"Warning: Run {run_id} not found in experiment {self.cosmo_exp}, skipping...")
                    continue
                
                exp_id = run_id_to_exp_id[run_id]
                artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
                
                try:
                    json_path, data = self.load_eig_data_file(
                        artifacts_dir, eval_step=None, eig_kind='variable'
                    )
                    if data is None:
                        print(f"Warning: No completed eig_data file found for run {run_id}, skipping...")
                        continue
                except ValueError as e:
                    print(f"Warning: {e}, skipping run {run_id}...")
                    continue
                
                try:
                    # Determine which step to use
                    if eval_step is not None:
                        step_str = f"step_{eval_step}"
                    else:
                        step_keys = [k for k in data.keys() if k.startswith('step_')]
                        if step_keys:
                            step_numbers = []
                            for k in step_keys:
                                try:
                                    step_num = int(k.split('_')[1])
                                    step_numbers.append((step_num, k))
                                except (ValueError, IndexError):
                                    continue
                            if step_numbers:
                                step_str = max(step_numbers, key=lambda x: x[0])[1]
                            else:
                                step_str = step_keys[0]
                        else:
                            print(f"Warning: No step data found in {json_path}, skipping...")
                            continue
                    
                    if step_str not in data:
                        print(f"Warning: Step {step_str} not found in {json_path}, skipping...")
                        continue
                    
                    step_data = data[step_str]
                    variable_data = step_data.get('variable', {})
                    
                    if 'input_designs' not in data:
                        print(f"Warning: No input_designs found in {json_path}, skipping...")
                        continue
                    
                    if 'eigs_avg' not in variable_data:
                        print(f"Warning: No eigs_avg data found in {json_path} for {step_str}, skipping...")
                        continue
                    
                    designs = np.array(data['input_designs'])
                    eigs = np.array(variable_data['eigs_avg'])
                    eig_stds = np.array(variable_data.get('eigs_std', np.full(len(eigs), np.nan)))
                    
                    if len(designs) != len(eigs):
                        print(f"Warning: Mismatch - {len(designs)} designs but {len(eigs)} EIG values for run {run_id}")
                    
                    # Sort designs by EIG (descending) and take top N
                    sorted_indices = np.argsort(eigs)[::-1]
                    top_n_indices = sorted_indices[:min(top_n, len(designs))]
                    top_designs = designs[top_n_indices]
                    
                    if top_designs.ndim == 1:
                        top_designs = top_designs.reshape(1, -1)
                    
                    all_run_top_designs.append(top_designs)
                    all_run_top_eigs.append(eigs[top_n_indices])
                    all_run_top_eig_stds.append(eig_stds[top_n_indices])
                    found_run_ids.append(run_id)
                        
                except Exception as e:
                    print(f"Warning: Error loading {json_path}: {e}, skipping...")
                    continue
            
            if len(all_run_top_designs) == 0:
                raise ValueError("No valid design data found to compare")

            # Keep color/label order consistent with compare_training when var is set
            if var is not None:
                sorted_ids = self._sort_run_ids_by_var(run_data_list, found_run_ids, var)
                id_to_idx = {rid: i for i, rid in enumerate(found_run_ids)}
                order = [id_to_idx[rid] for rid in sorted_ids]
                found_run_ids = [found_run_ids[i] for i in order]
                all_run_top_designs = [all_run_top_designs[i] for i in order]
                all_run_top_eigs = [all_run_top_eigs[i] for i in order]
                all_run_top_eig_stds = [all_run_top_eig_stds[i] for i in order]
            run_color_map = self._resolve_run_color_map(run_data_list, found_run_ids, colors=colors)
            
            # Combine all designs into a single array
            combined_designs = np.concatenate(all_run_top_designs, axis=0)
            
            # Calculate run boundaries for visual separation
            current_idx = 0
            for i, run_designs in enumerate(all_run_top_designs):
                run_boundaries.append((current_idx, current_idx + len(run_designs)))
                current_idx += len(run_designs)
            
            # Resolve run labels using centralized method
            labels = self._resolve_run_labels(run_data_list, found_run_ids, var=var)
            if len(labels) != len(all_run_top_designs):
                labels = labels[:len(all_run_top_designs)]
            
            # Determine design labels and nominal design from first run's experiment
            design_labels = None
            experiment_nominal_design = None
            try:
                first_run_data = run_data_list[0]
                device = "cuda:0"
                run_params = first_run_data['params'].copy()  # Make a copy to avoid modifying original

                # init_experiment will automatically load prior_args from artifacts
                experiment = init_experiment(
                    first_run_data['run_obj'],
                    run_params,
                    device=device,
                    global_rank=0,
                    verbose=False,
                )
                if hasattr(experiment, 'design_labels'):
                    design_labels = experiment.design_labels
                if hasattr(experiment, 'nominal_design'):
                    experiment_nominal_design = experiment.nominal_design.cpu().numpy()
            except Exception as e:
                print(f"Warning: Could not initialize experiment to get design labels/nominal: {e}")
            
            # Use generic labels if still None
            if design_labels is None:
                n_dims = combined_designs.shape[1]
                design_labels = [f'$f_{i}$' for i in range(n_dims)]
            
            if len(design_labels) != combined_designs.shape[1]:
                raise ValueError(f"design_labels length ({len(design_labels)}) must match number of design dimensions ({combined_designs.shape[1]})")
            
            # Resolve nominal design: use parameter if provided, else fall back to experiment's nominal
            if nominal_design is not None:
                nominal_design = np.array(nominal_design)
            elif experiment_nominal_design is not None:
                nominal_design = experiment_nominal_design

            if heatmap_color not in ("ratio", "value"):
                raise ValueError(f"heatmap_color must be 'ratio' or 'value'; got {heatmap_color!r}")
            # Compute ratios relative to nominal if available (and asked for)
            plot_data = combined_designs.copy()
            use_relative_colors = False
            if nominal_design is not None and heatmap_color == "ratio":
                if len(nominal_design) != combined_designs.shape[1]:
                    raise ValueError(f"nominal_design length ({len(nominal_design)}) must match number of design dimensions ({combined_designs.shape[1]})")

                if np.any(nominal_design == 0):
                    raise ValueError("nominal_design cannot contain zero values (division by zero)")

                plot_data = combined_designs / nominal_design[np.newaxis, :]
                use_relative_colors = True
                cmap = 'RdBu'
            
            # The colorbar gets its own column beside the heatmap only. With show_eigs, an EIG
            # panel sits above the heatmap, sharing its columns, over an empty colorbar slot.
            fig = plt.figure(figsize=figsize)
            if show_eigs:
                grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.2], width_ratios=[1, 0.025],
                                        hspace=0.06, wspace=0.03)
                ax_eig = fig.add_subplot(grid[0, 0])
                ax = fig.add_subplot(grid[1, 0], sharex=ax_eig)
                cax = fig.add_subplot(grid[1, 1])
                ax_eig.tick_params(labelbottom=False)
                for k, (start_idx, end_idx) in enumerate(run_boundaries):
                    x = np.arange(start_idx, end_idx)
                    eig, std = all_run_top_eigs[k], all_run_top_eig_stds[k]
                    ax_eig.errorbar(x, eig, yerr=std, color=run_color_map[found_run_ids[k]], marker='o',
                                    markersize=7, linestyle='none', capsize=3)
                    for xi, yi, si in zip(x, eig, std):
                        ax_eig.annotate(f'{yi:.3f}', (xi, yi + (si if np.isfinite(si) else 0)),
                                        textcoords='offset points', xytext=(0, 4), ha='center', fontsize=9)
                    if start_idx > 0:
                        ax_eig.axvline(start_idx - 0.5, color='gray', linewidth=1, alpha=0.5)
                ax_eig.set_ylabel('EIG [bits]', fontsize=12, weight='bold')
                ax_eig.grid(True, axis='y', alpha=0.3)
                ax_eig.margins(y=0.25)
            else:
                grid = fig.add_gridspec(1, 2, width_ratios=[1, 0.025], wspace=0.03)
                ax = fig.add_subplot(grid[0, 0])
                cax = fig.add_subplot(grid[0, 1])
            
            # Plot heatmap using imshow
            if use_relative_colors:
                from matplotlib.colors import TwoSlopeNorm
                vmin = plot_data.min()
                vmax = plot_data.max()
                norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
                im = ax.imshow(plot_data.T, aspect='auto', cmap=cmap, norm=norm)
            else:
                vmin = 0.0 if np.all(plot_data >= 0) else None
                im = ax.imshow(plot_data.T, aspect='auto', cmap=cmap, vmin=vmin)
            
            # Each cell shows its design value; dark cells get light text
            for col, design in enumerate(combined_designs):
                for row, value in enumerate(design):
                    shade = im.norm(plot_data[col, row])
                    # Diverging maps are dark at both ends; sequential ones (viridis) at the low end.
                    dark = abs(shade - 0.5) > 0.3 if use_relative_colors else shade < 0.45
                    ax.text(col, row, f'{value:.3g}', ha='center', va='center', fontsize=9,
                            color='white' if dark else 'black')
            
            # Add vertical lines to separate runs
            for start_idx, end_idx in run_boundaries:
                if start_idx > 0:
                    ax.axvline(start_idx - 0.5, color='white', linewidth=2, linestyle='-', alpha=0.8)
            
            # Set y-axis labels
            ax.set_yticks(np.arange(len(design_labels)))
            ax.set_yticklabels(design_labels, fontsize=14)
            ax.set_ylabel('Design Dimension', fontsize=12, weight='bold')
            
            # Set x-axis ticks and labels for run groups
            x_tick_positions = []
            x_tick_labels = []
            for i, (start_idx, end_idx) in enumerate(run_boundaries):
                tick_pos = (start_idx + end_idx - 1) / 2
                x_tick_positions.append(tick_pos)
                x_tick_labels.append(labels[i] if i < len(labels) else found_run_ids[i][:8])
            
            ax.set_xticks(x_tick_positions)
            ax.set_xticklabels(x_tick_labels)
            ax.set_xlim(-0.5, len(combined_designs) - 0.5)
            
            cbar = fig.colorbar(im, cax=cax)
            if use_relative_colors:
                cbar.set_label('Ratio to Nominal Design', labelpad=10, fontsize=12, weight='bold')
            else:
                cbar.set_label('Design Value', labelpad=10, fontsize=12, weight='bold')
            
            # Configure axis appearance
            ax.tick_params(axis='y', length=0)
            ax.margins(x=0)
            
            # Set title
            if title is None:
                if self.mlflow_exp and actual_mlflow_exp_for_title:
                    title = f'Top {top_n} Designs Comparison - {actual_mlflow_exp_for_title}'
                elif self.mlflow_exp:
                    title = f'Top {top_n} Designs Comparison - {self.mlflow_exp}'
                else:
                    title = f'Top {top_n} Designs Comparison Across Runs'
            (ax_eig if show_eigs else ax).set_title(title, fontsize=14, weight='bold', pad=20)
        
        if top_n == 1:
            plt.tight_layout()
        
        # Save figure depending on filename/save_dir in kwargs
        if filename is None:
            filename = 'optimal_designs_comparison'
        self.save_figure(
            fig, filename=filename, save_dir=save_dir, 
            dpi=dpi, close_fig=False, display_fig=False
            )
     
        return fig, ax
    
    def compare_training(
        self,
        var=None,
        log_scale=False,
        loss_step_freq=10,
        start_step=0,
        area_step_freq=100,
        lr_step_freq=1,
        loss_limits=None,
        show_area=True,
        param_pair=None,
        area_limits=None,
        show_lr=True,
        colors=None,
        step_range=None,
        filename=None,
        save_dir=None,
        dpi=400
        ):
        """
        Compares training loss, learning rate, and posterior contour area evolution
        for multiple MLflow runs using three vertically stacked subplots sharing the x-axis.
        Top plot: Loss (using plot_training).
        Middle plot: Learning Rate (using plot_training).
        Bottom plot: Parameter pair area comparison (if param_pair is specified).

        Args:
            var (str or list): Parameter(s) from MLflow run params to include in the label.
                Defaults to ``self.var`` from ``__init__`` when omitted.
            log_scale (bool): If True, use log scale for the y-axes (Loss, LR, Area). Loss values <= 0 will be omitted in log scale.
            loss_step_freq (int): Sampling frequency for plotting loss points.
            start_step (int or list): Starting step offset for x-axis. If list, must be same length as run_id.
            area_step_freq (int): Sampling frequency for plotting nominal area points (must be multiple of 100).
            lr_step_freq (int): Sampling frequency for plotting learning rate points.
            show_area (bool): If True, show the area subplot. Default is True.
            show_lr (bool): If True, show the learning rate subplot. Default is True.
            param_pair (str, optional): Parameter pair to compare in format "param1,param2" (e.g., "Om,hrdrag").
            dpi (int): DPI for saving the figure.
            colors (list, optional): List of colors to use for each group. If None, uses default matplotlib colors.
            step_range (tuple, optional): Tuple of (min_step, max_step) to limit the x-axis range. If None, plots all available steps.
        """
        var = self._resolve_var(var)
        # Set MLflow tracking URI before creating client
        storage_path = self.storage_path
        mlflow.set_tracking_uri(storage_path + "/mlruns")
        client = MlflowClient()

        run_data_list, experiment_id_for_save_path, _ = self._get_run_data_list(
            parse_params=True
        )
        if not run_data_list:
            return

        # Convert start_step to list if it's a single value
        if isinstance(start_step, (int, float)):
            start_step_list = [start_step] * len(run_data_list)
        elif isinstance(start_step, list):
            if len(start_step) != len(run_data_list):
                raise ValueError(f"start_step list length ({len(start_step)}) must match number of runs ({len(run_data_list)})")
            start_step_list = start_step
        else:
            raise ValueError("start_step must be an int, float, or list")

        # Convert var to list if it's a single variable for sorting
        vars_list = var if isinstance(var, list) else [var] if var is not None else []
        
        # Group runs by their variable values to assign colors
        grouped_runs = {}
        for run_data_item in run_data_list:
            current_params = run_data_item['params']
            group_key = []
            is_valid_for_grouping = True
            
            # If var is None, treat each run as its own group using run_id
            if not vars_list:
                group_key_tuple = (run_data_item['run_id'],)
                if group_key_tuple not in grouped_runs:
                    grouped_runs[group_key_tuple] = []
                grouped_runs[group_key_tuple].append(run_data_item)
            else:
                # Original logic for when var is specified
                for v_key in vars_list:
                    if v_key in current_params:
                        value = current_params[v_key]
                        group_key.append(value)
                    else:
                        is_valid_for_grouping = False
                        break
                
                if is_valid_for_grouping:
                    group_key_tuple = tuple(group_key)
                    if group_key_tuple not in grouped_runs:
                        grouped_runs[group_key_tuple] = []
                    grouped_runs[group_key_tuple].append(run_data_item)

        # Sort groups for consistent ordering - descending for numerical, alphabetical for text
        if var:
            sorted_group_keys = sorted(grouped_runs.keys(), key=self._var_group_sort_key)
        else:
            canonical_ids = self._canonical_run_id_order(
                run_data_list, [run_id for (run_id,) in grouped_runs]
            )
            sorted_group_keys = [(run_id,) for run_id in canonical_ids]
        
        # Create a mapping of run_id to its group key for color assignment
        run_to_group = {}
        for run_data_item in run_data_list:
            run_id_iter = run_data_item['run_id']
            current_params = run_data_item['params']
            group_key = []
            is_valid_for_grouping = True
            
            # If var is None, each run is its own group
            if not vars_list:
                run_to_group[run_id_iter] = (run_id_iter,)
            else:
                # Original logic for when var is specified
                for v_key in vars_list:
                    if v_key in current_params:
                        group_key.append(current_params[v_key])
                    else:
                        is_valid_for_grouping = False
                        break
                
                if is_valid_for_grouping:
                    run_to_group[run_id_iter] = tuple(group_key)
                else:
                    run_to_group[run_id_iter] = None

        # --- Data Fetching (Metrics) ---
        all_metrics_for_runs = {}  # Keyed by run_id
        min_loss_overall = float('inf')
        max_loss_overall = float('-inf')
        min_lr_overall = float('inf')
        max_lr_overall = float('-inf')
        min_area_overall = float('inf')
        max_area_overall = float('-inf')

        valid_runs_processed_for_metrics = []

        for i, run_data_item in enumerate(run_data_list):
            run_id_iter = run_data_item['run_id']
            run_params = run_data_item['params']
            current_start_step = start_step_list[i]

            try:
                # Fetch metrics
                loss_hist_raw = client.get_metric_history(run_id_iter, 'loss')
                lr_hist_raw = client.get_metric_history(run_id_iter, 'lr')
                
                # Process and filter NaNs/Infs
                loss = [(m.step + current_start_step, m.value) for m in loss_hist_raw if np.isfinite(m.value)]
                lr = [(m.step + current_start_step, m.value) for m in lr_hist_raw if np.isfinite(m.value)]

                if not loss:
                    print(f"Warning: No valid loss points found for run {run_id_iter}. Skipping.")
                    continue

                # Apply step range filtering if specified
                if step_range is not None:
                    min_step, max_step = step_range
                    loss = [(step, value) for step, value in loss if min_step <= step <= max_step]
                    lr = [(step, value) for step, value in lr if min_step <= step <= max_step]
                    
                    if not loss:
                        print(f"Warning: No loss points found in step range {step_range} for run {run_id_iter}. Skipping.")
                        continue

                all_metrics_for_runs[run_id_iter] = {
                    'loss': loss,
                    'lr': lr,
                    'params': run_params
                }
                valid_runs_processed_for_metrics.append(run_data_item)

                # Update overall min/max for axis scaling
                run_losses = [v for s, v in loss]
                run_lrs = [v for s, v in lr]

                if run_losses:
                    min_loss_overall = min(min_loss_overall, np.min(run_losses))
                    max_loss_overall = max(max_loss_overall, np.max(run_losses))
                if run_lrs:
                    min_lr_overall = min(min_lr_overall, np.min(run_lrs))
                    max_lr_overall = max(max_lr_overall, np.max(run_lrs))

            except Exception as e:
                print(f"Error processing metrics for run {run_id_iter}: {e}. Skipping.")
                continue

        if not valid_runs_processed_for_metrics:
            print("No runs with valid data to plot.")
            return

        valid_run_ids = [r['run_id'] for r in valid_runs_processed_for_metrics]
        run_color_map = self._resolve_run_color_map(
            run_data_list, valid_run_ids, colors=colors
        )

        # --- Plotting Setup ---
        # Calculate number of subplots based on what we want to show
        num_subplots = 1  # Always show loss
        if show_area and param_pair:
            num_subplots += 1
        if show_lr:
            num_subplots += 1
        
        # Dynamic sizing based on number of subplots
        if num_subplots == 1:
            fig_width, fig_height = 12, 8
        elif num_subplots == 2:
            fig_width, fig_height = 14, 10
        else:  # 3 subplots
            fig_width, fig_height = 16, 14
        
        fig, axes = plt.subplots(num_subplots, 1, figsize=(fig_width, fig_height), sharex=True)
        
        # If only one subplot, axes won't be an array
        if num_subplots == 1:
            axes = np.array([axes])
        
        # Assign axes based on what we're showing
        current_ax = 0
        ax1 = axes[current_ax]  # Loss is always first
        current_ax += 1
        
        ax_area = None
        if show_area and param_pair:
            ax_area = axes[current_ax]
            current_ax += 1
        
        ax_lr = None
        if show_lr:
            ax_lr = axes[current_ax]

        # Use provided colors or default matplotlib colors (var grouping only).
        group_colors = {}
        if var is not None:
            if colors is not None:
                if len(colors) < len(sorted_group_keys):
                    print(f"Warning: Only {len(colors)} colors provided for {len(sorted_group_keys)} groups. Repeating colors.")
                group_colors = {group_key: colors[i % len(colors)] for i, group_key in enumerate(sorted_group_keys)}
            else:
                default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
                group_colors = {
                    group_key: default_colors[i % len(default_colors)]
                    for i, group_key in enumerate(sorted_group_keys)
                }
        
        for run_id, group_key in run_to_group.items():
            if group_key is not None and var is not None:
                color = group_colors.get(group_key, 'gray')

        num_runs = len(valid_runs_processed_for_metrics)
        if num_runs <= 5:
            base_alpha = 0.8
        elif num_runs <= 10:
            base_alpha = 0.6
        elif num_runs <= 20:
            base_alpha = 0.4
        else:
            base_alpha = 0.3

        # --- Plotting Data ---
        # Track which groups we've already added to the legend
        legend_entries_added = set()

        # Process runs in sorted group order to ensure legend matches sorted order
        processed_runs = []
        for group_key in sorted_group_keys:
            # Find all runs that belong to this group
            group_runs = [run for run in valid_runs_processed_for_metrics 
                         if run_to_group.get(run['run_id']) == group_key]
            processed_runs.extend(group_runs)
        
        # Add any remaining runs that don't belong to any group
        remaining_runs = [run for run in valid_runs_processed_for_metrics 
                         if run_to_group.get(run['run_id']) is None]
        processed_runs.extend(remaining_runs)

        for i, run_data_item in enumerate(processed_runs):
            run_id_iter = run_data_item['run_id']
            run_params = run_data_item['params']
            metrics = all_metrics_for_runs[run_id_iter]
            
            # Find the original index for start_step_list
            original_index = valid_runs_processed_for_metrics.index(run_data_item)
            current_start_step = start_step_list[original_index]

            # Determine group key and color using the pre-computed mapping
            group_key_tuple = run_to_group.get(run_id_iter)
            is_valid_for_grouping = group_key_tuple is not None
            
            if var is None:
                color = run_color_map.get(run_id_iter, 'gray')
            elif is_valid_for_grouping:
                color = group_colors.get(group_key_tuple, 'gray')
            else:
                color = 'gray'

            # Resolve run_labels using centralized method
            resolved_labels = self._resolve_run_labels(run_data_list, [run_id_iter], var=var)
            base_label = resolved_labels[0]

            # Only add label if this group hasn't been added to legend yet
            should_add_label = group_key_tuple not in legend_entries_added if is_valid_for_grouping else run_id_iter not in legend_entries_added
            plot_label = base_label if should_add_label else None

            # --- Plot Loss (ax1) ---
            loss_data = metrics['loss']
            if loss_data:
                loss_steps, loss_values = zip(*loss_data)
                sampled_indices = np.arange(0, len(loss_steps), loss_step_freq)
                plot_loss_steps = np.array(loss_steps)[sampled_indices]
                plot_loss_values = np.array(loss_values)[sampled_indices]

                if log_scale:
                    ax1.plot(plot_loss_steps, plot_loss_values - min_loss_overall, alpha=base_alpha, color=color, label=plot_label)
                else:
                    ax1.plot(plot_loss_steps, plot_loss_values, alpha=base_alpha, color=color, label=plot_label)

            # --- Plot Parameter Pair Area (ax2) ---
            if show_area and param_pair:
                if area_step_freq % 100 != 0:
                    print("Warning: area_step_freq should ideally be a multiple of 100 as nominal_area is logged every 100 steps.")
                sampling_rate = max(1, area_step_freq // 100)

                # Parse parameter pair
                param1, param2 = param_pair.split(',')
                param1 = param1.strip()
                param2 = param2.strip()
                
                # Get area data for this specific parameter pair
                area_metric_name = f"nominal_area_avg_{param1}_{param2}"
                
                try:
                    area_hist_raw = client.get_metric_history(run_id_iter, area_metric_name)
                    area_data = [(m.step + current_start_step, m.value) for m in area_hist_raw if np.isfinite(m.value)]
                    
                    # Apply step range filtering if specified
                    if step_range is not None:
                        min_step, max_step = step_range
                        area_data = [(step, value) for step, value in area_data if min_step <= step <= max_step]
                    
                    if area_data:
                        area_steps, area_values = zip(*area_data)
                        sampled_indices = np.arange(0, len(area_steps), sampling_rate)
                        plot_area_steps = np.array(area_steps)[sampled_indices]
                        plot_area_values = np.array(area_values)[sampled_indices]

                        # Get nominal samples and area for comparison
                        try:
                            nominal_samples, target_labels, latex_labels = load_nominal_samples(run_params['cosmo_exp'], run_params['cosmo_model'], dataset=run_params['dataset'], analysis=run_params.get('analysis', 'bao'))
                            with contextlib.redirect_stdout(io.StringIO()):
                                nominal_samples_gd = ReferenceChain(samples=nominal_samples, names=target_labels, labels=latex_labels, settings=GETDIST_CHAIN_SETTINGS)
                            nominal_area = get_contour_area([nominal_samples_gd], 0.68, param1, param2)[0]["nominal_area_"+f"{param1}_{param2}"]
                            ax_area.plot(plot_area_steps, plot_area_values/nominal_area, 
                                        alpha=base_alpha, color=color, label=plot_label)
                            ax_area.axhline(1, color='black', linestyle='--', lw=1.5, alpha=0.7, label='Nominal Area')
                        except NotImplementedError:
                            ax_area.plot(plot_area_steps, plot_area_values, 
                                        alpha=base_alpha, color=color, label=plot_label)
                        
                except Exception as e:
                    print(f"Warning: Could not fetch area data for {area_metric_name} in run {run_id_iter}: {e}")

            # --- Plot Learning Rate (ax3) ---
            if show_lr:
                lr_data = metrics['lr']
                if lr_data:
                    lr_steps, lr_values = zip(*lr_data)
                    sampled_indices = np.arange(0, len(lr_steps), lr_step_freq)
                    plot_lr_steps = np.array(lr_steps)[sampled_indices]
                    plot_lr_values = np.array(lr_values)[sampled_indices]

                    if log_scale:
                        positive_mask = plot_lr_values > 0
                        plot_lr_steps_filtered = plot_lr_steps[positive_mask]
                        plot_lr_values_filtered = plot_lr_values[positive_mask]
                        ax_lr.plot(plot_lr_steps_filtered, plot_lr_values_filtered, alpha=base_alpha, color=color, label=plot_label)
                    else:
                        ax_lr.plot(plot_lr_steps, plot_lr_values, alpha=base_alpha, color=color, label=plot_label)

            # Add this group/run to the set of legend entries
            if is_valid_for_grouping:
                legend_entries_added.add(group_key_tuple)
            else:
                legend_entries_added.add(run_id_iter)

        # --- Final Plot Configuration ---
        num_runs = len(valid_runs_processed_for_metrics)

        # Configure ax1 (Loss)
        ax1.set_ylabel("Loss")
        ax1.tick_params(axis='y')
        ax1.grid(True, axis='y', linestyle='--', alpha=0.6)
        self._set_legend(ax1, num_runs)
        if loss_limits:
            ax1.set_ylim(loss_limits)

        if show_area and param_pair:
            
            # Configure ax2 (Parameter Pair Area)
            ax_area.set_ylabel(f"Nominal Design Area Ratio to DESI - {param_pair}")
            ax_area.tick_params(axis='y')
            ax_area.grid(True, axis='y', linestyle='--', alpha=0.6)
            ax_area.set_ylim(area_limits)

        # Configure ax3 (Learning Rate)
        if show_lr:
            ax_lr.set_xlabel("Training Step")
            ax_lr.set_ylabel("Learning Rate")
            ax_lr.tick_params(axis='y')
            ax_lr.grid(True, axis='y', linestyle='--', alpha=0.6)

        # Apply log scale if requested
        if log_scale:
            ax1.set_yscale('log')
        else:
            # Set linear scale limits with padding
            if max_loss_overall > min_loss_overall:
                loss_pad = (max_loss_overall - min_loss_overall) * 0.05
                ax1.set_ylim(min_loss_overall - loss_pad, max_loss_overall + loss_pad)
            elif np.isfinite(min_loss_overall):
                ax1.set_ylim(min_loss_overall - 0.5, min_loss_overall + 0.5)

            if show_lr:
                if max_lr_overall > min_lr_overall:
                    lr_pad = (max_lr_overall - min_lr_overall) * 0.05
                    ax_lr.set_ylim(min_lr_overall - lr_pad, max_lr_overall + lr_pad)
                elif np.isfinite(min_lr_overall):
                    ax_lr.set_ylim(min_lr_overall * 0.9, min_lr_overall * 1.1)

        # Set x-axis limits if step_range is specified
        if step_range is not None:
            min_step, max_step = step_range
            ax1.set_xlim(min_step, max_step)

        # Adjust layout
        title = f"Training History - {self.mlflow_exp}" if self.mlflow_exp else f"Training History - {len(run_data_list)} Run(s)"
        if param_pair:
            title += f" - Area: {param_pair}"
        fig.set_constrained_layout(True)
        fig.suptitle(title, fontsize=16)

        # Determine save path
        run_id_for_save = None
        experiment_id_for_save = experiment_id_for_save_path

        if filename is None:
            if self.mlflow_exp and experiment_id_for_save:
                filename = 'training_comparison'
            elif len(run_data_list) == 1:
                single_run_id = run_data_list[0]['run_id']
                run_id_for_save = single_run_id
                if not experiment_id_for_save:
                    try:
                        single_run_data_item = run_data_list[0]
                        if 'run_obj' in single_run_data_item and single_run_data_item['run_obj'] is not None:
                            experiment_id_for_save = single_run_data_item['run_obj'].info.experiment_id
                        else:
                            fallback_run_obj = client.get_run(single_run_id)
                            experiment_id_for_save = fallback_run_obj.info.experiment_id
                    except Exception as e:
                        print(f"COMPARE_TRAINING: Warning: Could not determine experiment ID for run {single_run_id}: {e}. Defaulting.")

                filename = 'training'
            else:
                filename = 'training_comparison'
 
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi, run_id=run_id_for_save, experiment_id=experiment_id_for_save)
     
        plt.close(fig)

    def plot_design_dim_by_eig(
        self,
        run_labels=None,
        eval_step=None,
        figsize=(16, 10),
        design_labels=None,
        title=None,
        nominal_design=None,
        colors=None,
        moving_avg_window=50,
        top_n=None,
        ratio=False,
        show_nominal=False,
        filename=None,
        save_dir=None,
        dpi=400
    ):
        """
        Plot eig values for each design dimension across multiple runs, sorted by EIG.
        Creates one subplot per dimension showing the eig values.
        
        Args:
            run_labels (list, optional): Labels for each run. If None, uses run IDs (first 8 chars)
            eval_step (str or int, optional): Which step to use. If None, finds most recent eig_data file
            save_path (str, optional): Path to save the plot. If None, doesn't save
            figsize (tuple): Figure size (width, height)
            dpi (int): Resolution for saved figure
            design_labels (list, optional): Labels for each design dimension. If None, tries to infer from experiment or uses generic labels
            title (str, optional): Custom title for the plot. If None, generates default title
            nominal_design (list, optional): Nominal design as a list of floats. Required if ratio=True.
            colors (list, optional): Colors for each run. If None, uses default color cycle
            moving_avg_window (int): Window size for moving average smoothing. If None or 0, no smoothing is applied. Default: 50
            top_n (int, optional): If specified, only plot the top N designs (by EIG) from each run. If None, plots all designs. Default: None
            ratio (bool): If True, plot ratios to nominal design. If False, plot actual design fractions. Default: False
            show_nominal (bool): If True, show a horizontal line at the nominal value (1.0 for ratios, or actual nominal value for fractions). Default: False
        
        Returns:
            fig, axes: Matplotlib figure and axes objects (one axis per tracer)
        """
        if ratio and nominal_design is None:
            raise ValueError("nominal_design is required when ratio=True")
        
        # Use instance storage_path
        storage_path = self.storage_path
        
        # Get run data using class method
        run_data_list, experiment_id_for_save_path, actual_mlflow_exp_for_title = self._get_run_data_list(
            parse_params=True
        )
        if not run_data_list:
            raise ValueError(f"No runs found in experiment {self.cosmo_exp}")
        
        # Extract run_ids from run_data_list
        run_ids = [run_data['run_id'] for run_data in run_data_list]
        
        # Build a map from run_id to exp_id
        run_id_to_exp_id = self._get_run_id_to_exp_id(run_data_list)
        
        # Find and load JSON files for each run
        all_run_data = []  # List of dicts: each dict contains designs, eigs, and run_id for that run
        found_run_ids = []
        
        for run_id in run_ids:
            if run_id not in run_id_to_exp_id:
                print(f"Warning: Run {run_id} not found in experiment {self.cosmo_exp}, skipping...")
                continue
            
            exp_id = run_id_to_exp_id[run_id]
            artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
            
            # Load completed eig_data file using class method
            try:
                json_path, data = self.load_eig_data_file(
                    artifacts_dir, eval_step=None, eig_kind='variable'
                )
                if data is None:
                    print(f"Warning: No completed eig_data file found for run {run_id}, skipping...")
                    continue
            except ValueError as e:
                print(f"Warning: {e}, skipping run {run_id}...")
                continue
            
            try:
                
                # Determine which step to use
                if eval_step is not None:
                    step_str = f"step_{eval_step}"
                else:
                    # Find the highest available step key
                    step_keys = [k for k in data.keys() if k.startswith('step_')]
                    if step_keys:
                        # Extract step numbers and find the highest
                        step_numbers = []
                        for k in step_keys:
                            try:
                                step_num = int(k.split('_')[1])
                                step_numbers.append((step_num, k))
                            except (ValueError, IndexError):
                                continue
                        if step_numbers:
                            step_str = max(step_numbers, key=lambda x: x[0])[1]
                        else:
                            step_str = step_keys[0]  # Fallback to first if parsing fails
                    else:
                        print(f"Warning: No step data found in {json_path}, skipping...")
                        continue
                
                if step_str not in data:
                    print(f"Warning: Step {step_str} not found in {json_path}, skipping...")
                    continue
                
                step_data = data[step_str]
                
                # Access nested structure
                variable_data = step_data.get('variable', {})
                
                # Extract designs from top-level input_designs and EIGs from variable subdict
                if 'input_designs' not in data:
                    print(f"Warning: No input_designs found in {json_path}, skipping...")
                    continue
                
                if 'eigs_avg' not in variable_data:
                    print(f"Warning: No eigs_avg data found in {json_path} for {step_str}, skipping...")
                    continue
                
                designs = np.array(data['input_designs'])
                eigs = np.array(variable_data['eigs_avg'])
                
                # Check if designs and eigs have matching lengths
                if len(designs) != len(eigs):
                    print(f"Warning: Mismatch - {len(designs)} designs but {len(eigs)} EIG values for run {run_id}")
                    continue
                
                # Ensure designs are 2D (n_designs, n_dims)
                if designs.ndim == 1:
                    designs = designs.reshape(-1, 1)
                
                all_run_data.append({
                    'run_id': run_id,
                    'designs': designs,
                    'eigs': eigs
                })
                found_run_ids.append(run_id)
                    
            except Exception as e:
                print(f"Warning: Error loading {json_path}: {e}, skipping...")
                continue
        
        if len(all_run_data) == 0:
            raise ValueError("No valid design data found to compare")
        
        # Determine design labels
        if design_labels is None:
            # Try to infer from first run's experiment
            try:
                first_run_data = run_data_list[0]
                device = "cuda:0"
                experiment = init_experiment(
                    first_run_data['run_obj'],
                    first_run_data['params'],
                    device=device,
                    design_args={},
                    global_rank=0,
                    verbose=False,
                )
                if hasattr(experiment, 'design_labels'):
                    design_labels = experiment.design_labels
            except Exception as e:
                print(f"Warning: Could not initialize experiment to get design labels: {e}")
        
        # Use generic labels if still None
        if design_labels is None:
            n_dims = all_run_data[0]['designs'].shape[1]
            design_labels = [f'$f_{i}$' for i in range(n_dims)]
        
        # Verify all runs have the same number of dimensions
        n_dims = all_run_data[0]['designs'].shape[1]
        for run_data in all_run_data:
            if run_data['designs'].shape[1] != n_dims:
                raise ValueError(f"Design dimension mismatch: run {run_data['run_id']} has {run_data['designs'].shape[1]} dimensions, expected {n_dims}")
        
        if len(design_labels) != n_dims:
            raise ValueError(f"design_labels length ({len(design_labels)}) must match number of design dimensions ({n_dims})")
        
        # Validate nominal_design if ratio is True
        if ratio:
            nominal_design = np.array(nominal_design)
            if len(nominal_design) != n_dims:
                raise ValueError(f"nominal_design length ({len(nominal_design)}) must match number of design dimensions ({n_dims})")
            
            if np.any(nominal_design == 0):
                raise ValueError("nominal_design cannot contain zero values (division by zero)")
        
        # Generate labels if not provided
        if run_labels is None:
            run_labels = [run_id[:8] for run_id in found_run_ids]
        
        if len(run_labels) != len(all_run_data):
            run_labels = run_labels[:len(all_run_data)]
        
        # Generate colors if not provided
        if colors is None:
            colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
            # Cycle colors if we have more runs than colors
            colors = [colors[i % len(colors)] for i in range(len(all_run_data))]
        elif len(colors) < len(all_run_data):
            colors = [colors[i % len(colors)] for i in range(len(all_run_data))]
        else:
            colors = colors[:len(all_run_data)]
        
        # Sort designs by EIG within each run and compute ratios
        sorted_run_data = []
        for run_data in all_run_data:
            designs = run_data['designs']
            eigs = run_data['eigs']
            
            # Sort by EIG (descending) within this run
            sorted_indices = np.argsort(eigs)[::-1]
            
            # If top_n is specified, only take top N designs
            if top_n is not None and top_n > 0:
                sorted_indices = sorted_indices[:min(top_n, len(sorted_indices))]
            
            sorted_designs = designs[sorted_indices]
            
            # Compute ratios or use actual design values
            if ratio:
                plot_values = sorted_designs / nominal_design[np.newaxis, :]
            else:
                plot_values = sorted_designs
            
            sorted_run_data.append({
                'plot_values': plot_values,
                'eigs': eigs[sorted_indices]
            })
        
        # Create figure with subplots - one per tracer/dimension
        n_cols = min(2, n_dims)  # 2 columns
        n_rows = (n_dims + n_cols - 1) // n_cols  # Ceiling division
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        axes = axes.flatten()
        
        # Plot each tracer/dimension
        for dim_idx in range(n_dims):
            ax = axes[dim_idx]
            
            # Plot each run as a line
            for run_idx, run_sorted_data in enumerate(sorted_run_data):
                plot_values = run_sorted_data['plot_values'][:, dim_idx]
                n_designs = len(plot_values)
                design_indices = np.arange(n_designs)
                
                # Apply moving average if window size is specified
                if moving_avg_window is not None and moving_avg_window > 0 and n_designs > moving_avg_window:
                    # Use manual moving average that handles edges properly
                    # At each point, use the available window (may be smaller at edges)
                    values_smoothed = np.zeros_like(plot_values)
                    half_window = moving_avg_window // 2
                    
                    for i in range(n_designs):
                        # Determine the actual window bounds for this point
                        start_idx = max(0, i - half_window)
                        end_idx = min(n_designs, i + half_window + 1)
                        # Compute average over the available window
                        values_smoothed[i] = np.mean(plot_values[start_idx:end_idx])
                else:
                    values_smoothed = plot_values
                
                ax.plot(
                    design_indices,
                    values_smoothed,
                    label=run_labels[run_idx],
                    color=colors[run_idx],
                    linewidth=2,
                    alpha=0.8
                )
            
            # Add horizontal line at ratio = 1.0 (nominal) or nominal value if ratio mode
            if show_nominal:
                if ratio:
                    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='Nominal' if dim_idx == 0 else '')
                elif nominal_design is not None:
                    nominal_value = np.array(nominal_design)[dim_idx]
                    ax.axhline(y=nominal_value, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='Nominal' if dim_idx == 0 else '')
            
            ax.set_xlabel('Design Index (sorted by EIG per run)', fontsize=12, weight='bold')
            if ratio:
                ax.set_ylabel(f'Ratio to Nominal', fontsize=12, weight='bold')
            else:
                ax.set_ylabel(f'Design Fraction', fontsize=12, weight='bold')
            ax.set_title(f'{design_labels[dim_idx]}', fontsize=14, weight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
        
        # Hide unused subplots
        for dim_idx in range(n_dims, len(axes)):
            axes[dim_idx].set_visible(False)
        
        plt.tight_layout()
        
        if filename is None:
            filename = 'design_dim_by_eig'
        self.save_figure(fig, filename=filename, save_dir=save_dir, dpi=dpi)
        
        return fig, axes
    

# ============================================================================
# Standalone Plotting Functions (for backward compatibility and utilities)
# ============================================================================

def _load_increasing_design_runs(mlflow_exp, run_ids, excluded_runs, cosmo_exp, storage_path,
                                 eval_step):
    """Optimal design and EIG per run, from each run's latest completed eig_data file.

    Returns a dict with ``run_data_list``, ``found_run_ids``, ``optimal_designs``,
    ``optimal_eigs``, ``optimal_eig_stds``, ``design_labels`` and the first run's
    ``nominal_eig`` / ``nominal_eig_std``.
    """
    # Get run data - can use either mlflow_exp or run_ids
    run_data_list, experiment_id_for_save_path, actual_mlflow_exp_for_title = get_runs_data(
        mlflow_exp=mlflow_exp,
        run_ids=run_ids,
        excluded_runs=excluded_runs,
        parse_params=True,
        cosmo_exp=cosmo_exp
    )
    if not run_data_list:
        raise ValueError(f"No runs found in experiment {cosmo_exp}")
    
    # Extract run_ids from run_data_list
    run_ids = [run_data['run_id'] for run_data in run_data_list]
    
    # Build a map from run_id to exp_id
    run_id_to_exp_id = {run_data['run_id']: run_data['exp_id'] for run_data in run_data_list}
    
    # Find and load JSON files for each run
    optimal_designs = []
    optimal_eigs = []
    optimal_eig_stds = []
    found_run_ids = []
    design_labels = None
    nominal_eig = None  # Store nominal_eig from first run's data (for scatter plot)
    nominal_eig_std = None
    
    for run_id in run_ids:
        if run_id not in run_id_to_exp_id:
            print(f"Warning: Run {run_id} not found in experiment {cosmo_exp}, skipping...")
            continue
        
        exp_id = run_id_to_exp_id[run_id]
        artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
        
        # Load completed eig_data file
        try:
            json_path, data = load_eig_data_file(
                artifacts_dir, eval_step=None, eig_kind='variable'
            )
            if data is None:
                print(f"Warning: No completed eig_data file found for run {run_id}, skipping...")
                continue
            print(f"Loaded EIG data from {json_path}")
        except ValueError as e:
            print(f"Warning: {e}, skipping run {run_id}...")
            continue
        
        try:
            
            # Determine which step to use
            if eval_step is not None:
                step_str = f"step_{eval_step}"
            else:
                # Find the highest available step key
                step_keys = [k for k in data.keys() if k.startswith('step_')]
                if step_keys:
                    # Extract step numbers and find the highest
                    step_numbers = []
                    for k in step_keys:
                        try:
                            step_num = int(k.split('_')[1])
                            step_numbers.append((step_num, k))
                        except (ValueError, IndexError):
                            continue
                    if step_numbers:
                        step_str = max(step_numbers, key=lambda x: x[0])[1]
                    else:
                        step_str = step_keys[0]  # Fallback to first if parsing fails
                else:
                    print(f"Warning: No step data found in {json_path}, skipping...")
                    continue
            
            if step_str not in data:
                print(f"Warning: Step {step_str} not found in {json_path}, skipping...")
                continue
            
            step_data = data[step_str]
            
            variable_data = step_data.get('variable', {})
            legacy_nominal = step_data.get('nominal')
                
            # Extract optimal design and EIG from variable subdict
            if 'optimal_design' in variable_data and 'optimal_eig' in variable_data:
                optimal_design = np.array(variable_data['optimal_design'])
                optimal_eig_value = variable_data.get('optimal_eig', None)
                optimal_eig_std_value = variable_data.get('optimal_eig_std', None)
                if not isinstance(optimal_eig_std_value, (int, float)):
                    optimal_eig_std_value = None
                optimal_designs.append(optimal_design)
                optimal_eigs.append(optimal_eig_value)
                optimal_eig_stds.append(optimal_eig_std_value)
                found_run_ids.append(run_id)
                
                # The first run's nominal-design EIG (a reference run is a single run).
                if nominal_eig is None:
                    nominal_eig = nominal_value(data, variable_data, legacy_nominal)
                    nominal_eig_std = nominal_value(data, variable_data, legacy_nominal, 'eigs_std')
            else:
                print(f"Warning: No optimal_design data found in {json_path} for {step_str}, skipping...")
                continue
                
        except Exception as e:
            print(f"Warning: Error loading {json_path}: {e}, skipping...")
            continue
    

    return {
        "run_data_list": run_data_list, "found_run_ids": found_run_ids,
        "optimal_designs": optimal_designs, "optimal_eigs": optimal_eigs,
        "optimal_eig_stds": optimal_eig_stds, "design_labels": design_labels,
        "nominal_eig": nominal_eig, "nominal_eig_std": nominal_eig_std,
    }


def _plot_increasing_design_groups(groups, refs, figsize, dpi, save_path):
    """EIG vs % increase in total observations, one line (plus dashed linear fit) per group.

    ``refs`` maps a group to its reference run's loaded data; that run's optimal EIG is a
    dotted line in the group's color, with the % increase where the group's fit reaches it.
    """
    group_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig2, ax2 = plt.subplots(figsize=figsize)
    for k, (group, loaded) in enumerate(groups.items()):
        if not loaded["optimal_eigs"]:
            raise ValueError(f"Group {group!r} has no runs with a completed eig_data file")
        color = group_colors[k % len(group_colors)]
        pct = np.array([(np.sum(d) - 1.0) * 100.0 for d in loaded["optimal_designs"]])
        eig = np.array(loaded["optimal_eigs"], dtype=float)
        std = np.array([s if isinstance(s, (int, float)) else np.nan for s in loaded["optimal_eig_stds"]])
        order = np.argsort(pct)
        pct, eig, std = pct[order], eig[order], std[order]
        ax2.errorbar(pct, eig, yerr=std, color=color, marker='o', markersize=8, linewidth=2,
                     capsize=4, label=group)
        slope = None
        if len(pct) >= 2:
            slope, intercept = np.polyfit(pct, eig, 1)
            ax2.plot(pct, slope * pct + intercept, '--', color=color, linewidth=1.2, alpha=0.7)
        if group in refs:
            if not refs[group]["optimal_eigs"]:
                raise ValueError(f"Reference run for {group!r} has no completed eig_data file")
            ref = refs[group]
            ref_eig = ref["optimal_eigs"][0]
            ref_pct = (np.sum(ref["optimal_designs"][0]) - 1.0) * 100.0
            ax2.axhline(y=ref_eig, color=color, linestyle=':', linewidth=1.5)
            # The reference flow's own nominal and optimal EIGs, as separate points.
            if ref["nominal_eig"] is not None:
                ax2.errorbar(ref_pct, ref["nominal_eig"], yerr=ref["nominal_eig_std"], color=color,
                             marker='s', markersize=10, markeredgecolor='black', markeredgewidth=1.2,
                             linestyle='none', capsize=4)
            ax2.errorbar(ref_pct, ref_eig, yerr=ref["optimal_eig_stds"][0], color=color,
                         marker='*', markersize=16, markeredgecolor='black', linestyle='none',
                         capsize=4)
            if slope:
                x_cross = (ref_eig - intercept) / slope
                ax2.axvline(x_cross, color=color, linestyle=':', linewidth=1.0, alpha=0.6)
                ax2.text(x_cross, ref_eig, f' {x_cross:+.1f}%', color=color, fontsize=13,
                         fontweight='bold', ha='right', va='bottom',
                         bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3))
    # Color names the group; marker shape, shown once, names the kind of flow. With one
    # group the color says nothing, so the key alone is the legend, in that group's color.
    handles, legend_labels = ax2.get_legend_handles_labels()
    if refs:
        key_color = group_colors[0] if len(groups) == 1 else 'gray'
        if len(groups) == 1:
            handles, legend_labels = [], []
        key = dict(color=key_color, linestyle='none', markeredgecolor='black')
        handles += [Line2D([], [], marker='o', markersize=8, **key),
                    Line2D([], [], marker='s', markersize=10, **key),
                    Line2D([], [], marker='*', markersize=16, **key)]
        legend_labels += ['Single Design-space', 'Full Design-space: nominal',
                          'Full Design-space: optimal']
    ax2.legend(handles, legend_labels, loc='best', fontsize=12, framealpha=0.9)
    ax2.set_xlabel('Percentage Increase in Total Observations', fontsize=12, weight='bold')
    ax2.set_ylabel('Expected Information Gain [bits]', fontsize=12, weight='bold')
    ax2.set_title('EIG of Uniformly Increasing Observations', fontsize=16, weight='bold', pad=20)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        scatter_save_path = save_path.replace('.png', '_scatter.png').replace('.pdf', '_scatter.pdf')
        if scatter_save_path == save_path:
            scatter_save_path = save_path + '_scatter'
        os.makedirs(os.path.dirname(scatter_save_path) or '.', exist_ok=True)
        fig2.savefig(scatter_save_path, dpi=dpi)
        print(f"Saved scatter plot to {scatter_save_path}")


def compare_increasing_design(
        mlflow_exp=None,
        run_ids=None,
        excluded_runs=[],
        cosmo_exp='num_tracers',
        labels=None,
        eval_step=None,
        save_path=None,
        figsize=(14, 8),
        dpi=400,
        colors=None,
        title=None,
        log_scale=True,
        use_fractional=False,
        include_nominal=False,
        ref_id=None,
        run_groups=None,
        ref_ids=None
    ):
    """
    Compare increasing quantities for fixed design.
    
    Args:
        mlflow_exp (str, optional): Name of the MLflow experiment. If provided, all runs in this experiment will be used.
        run_ids (list, optional): List of MLflow run IDs to compare. If provided, mlflow_exp is ignored.
        excluded_runs (list): List of run IDs to exclude.
        cosmo_exp (str): Cosmological experiment name (default: 'num_tracers')
        labels (list, optional): Labels for each run. If None, uses run IDs (first 8 chars)
        eval_step (str or int, optional): Which step to use. If None, finds most recent eig_data file
        save_path (str, optional): Path to save the comparison plot. If None, doesn't save
        figsize (tuple): Figure size (width, height)
        dpi (int): Resolution for saved figure
        colors (list, optional): Colors for each run's design bars. If None, uses a continuous colormap
        title (str, optional): Custom title for the plot. If None, generates default title
        log_scale (bool): Whether to use log scale for y-axis (default: True)
        use_fractional (bool): Whether to plot fractional values or absolute quantities (default: False)
        include_nominal (bool): Whether to include nominal design bars on the left (default: False)
        ref_id (str, optional): Reference run for ``mlflow_exp``/``run_ids`` (``ref_ids`` for groups):
            e.g. a flow trained over the full design space at budget 1.0. Its nominal-design EIG
            (square) and optimal-design EIG (star) are points, and its optimal EIG a dotted line
            marked with the % increase at which the fit reaches it.
        run_groups (dict, optional): ``{label: [run_id, ...]}``, e.g. one group per likelihood
            mode. Replaces ``mlflow_exp``/``run_ids``: the EIG figure draws each group as its own
            line with a linear fit (a single run set is one such group), and the design bars come
            from the first group.
        ref_ids (dict, optional): ``{label: run_id}`` with ``run_groups``: each group's reference
            run, drawn in the group's color as ``ref_id`` is.
    
    Returns:
        fig, ax: Matplotlib figure and axes objects
    """
    if run_groups is not None:
        if mlflow_exp is not None or run_ids is not None or ref_id is not None:
            raise ValueError("run_groups replaces mlflow_exp/run_ids and takes ref_ids, not ref_id")
        if ref_ids is not None and not set(ref_ids) <= set(run_groups):
            raise ValueError(f"ref_ids keys {sorted(set(ref_ids) - set(run_groups))} are not run_groups labels")
    elif ref_ids is not None:
        raise ValueError("ref_ids needs run_groups")

    # Set MLflow tracking URI
    storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{cosmo_exp}"
    
    if run_groups is None:
        group = mlflow_exp or 'Increasing design'
        groups = {group: _load_increasing_design_runs(
            mlflow_exp, run_ids, excluded_runs, cosmo_exp, storage_path, eval_step)}
        ref_ids = {group: ref_id} if ref_id is not None else {}
    else:
        groups = {
            group: _load_increasing_design_runs(
                None, ids, excluded_runs, cosmo_exp, storage_path, eval_step)
            for group, ids in run_groups.items()
        }
    refs = {
        group: _load_increasing_design_runs(None, [rid], excluded_runs, cosmo_exp, storage_path, eval_step)
        for group, rid in (ref_ids or {}).items()
    }
    # Designs (the bar chart) come from the first group; groups share the budget axis.
    loaded = next(iter(groups.values()))
    found_run_ids = loaded["found_run_ids"]
    optimal_designs = loaded["optimal_designs"]
    design_labels = loaded["design_labels"]

    if len(optimal_designs) == 0:
        raise ValueError("No valid optimal design data found to compare")
    
    # Generate labels if not provided
    if labels is None:
        labels = [run_id[:8] for run_id in found_run_ids]
    
    if len(labels) != len(optimal_designs):
        labels = labels[:len(optimal_designs)]
    
    # Generate colors if not provided
    # Use a continuous colormap for increasing designs (excluding nominal which will be tab:blue)
    if colors is None:
        n_designs = len(optimal_designs)
        if n_designs > 0:
            cmap = plt.get_cmap('viridis')
            # Normalize indices to [0.2, 0.9] range to avoid very dark/light ends
            color_indices = np.linspace(0.2, 0.9, n_designs)
            colors = [cmap(idx) for idx in color_indices]
        else:
            colors = []
    else:
        if len(colors) < len(optimal_designs):
            colors = [colors[i % len(colors)] for i in range(len(optimal_designs))]
        else:
            colors = colors[:len(optimal_designs)]
    
    # Initialize experiment from first run to get nominal_total_obs, nominal_design, and design labels if needed
    nominal_total_obs = None
    nominal_design = None
    experiment = None
    
    # Always initialize if use_fractional=False (need nominal_total_obs for conversion), design_labels missing, or include_nominal=True (and we don't have ref data)
    if not use_fractional or design_labels is None or (include_nominal and nominal_design is None):
        try:
            # The first reference run if any, otherwise the first run
            first_ref = next(iter(refs.values()), None)
            run_data_for_init = (first_ref or loaded)["run_data_list"][0]
            
            device = "cuda:0"
            # The run's own design_args snapshot: an empty dict builds a default grid,
            # which fails for num_tracers.
            experiment = init_experiment(
                run_data_for_init['run_obj'],
                run_data_for_init['params'],
                device=device,
                global_rank=0,
                verbose=False,
            )
            # Always get nominal_total_obs when use_fractional=False (needed for conversion)
            # Also get it if design_labels is missing or include_nominal=True (needed for nominal design conversion)
            if not use_fractional or design_labels is None or include_nominal:
                nominal_total_obs = experiment.nominal_total_obs
            # Get nominal_design if include_nominal is True and we don't have ref data
            if include_nominal and nominal_design is None and hasattr(experiment, 'nominal_design'):
                nominal_design = experiment.nominal_design.cpu().numpy()
            if design_labels is None and hasattr(experiment, 'design_labels'):
                design_labels = experiment.design_labels
        except Exception as e:
            print(f"Warning: Could not initialize experiment to get nominal_total_obs: {e}")
            if not use_fractional:
                print(f"Warning: Cannot convert to absolute quantities without nominal_total_obs. Designs will remain fractional.")
            if include_nominal:
                print(f"Warning: Cannot get nominal design. Skipping nominal design bars.")
    
    # Use generic labels if design_labels not found
    if design_labels is None:
        # Infer from first design's dimensionality
        if len(optimal_designs) > 0:
            n_dims = len(optimal_designs[0])
            design_labels = [f'$f_{i}$' for i in range(n_dims)]
        else:
            design_labels = []
    
    # Check if designs are 1D or multi-dimensional
    if len(optimal_designs) > 0:
        n_dims = len(optimal_designs[0])
        is_1d = (n_dims == 1)
    else:
        is_1d = False
    
    # Convert fractional values to absolute quantities if needed
    # Note: nominal_design is stored as fractional (like optimal_designs), so convert it too
    if not use_fractional and nominal_total_obs is not None:
        optimal_designs = np.array(optimal_designs) * nominal_total_obs
        if nominal_design is not None:
            nominal_design = nominal_design * nominal_total_obs
    
    # Determine y-axis label
    if is_1d:
        ylabel = design_labels[0] if design_labels else 'Design Value'
    else:
        if use_fractional:
            ylabel = 'Fraction of Total Tracers'
        else:
            ylabel = 'Number of Tracers'
    
    # Create figure
    if is_1d:
        # For 1D designs, use a simple bar plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Prepare data for plotting
        design_values = [design[0] for design in optimal_designs]
        plot_labels = list(labels) if labels else [run_id[:8] for run_id in found_run_ids]
        plot_colors = list(colors) if colors else [plt.rcParams['axes.prop_cycle'].by_key()['color'][i % len(plt.rcParams['axes.prop_cycle'].by_key()['color'])] for i in range(len(optimal_designs))]
        
        # Add nominal design if requested - prepend to lists
        if include_nominal and nominal_design is not None:
            design_values = [nominal_design[0]] + design_values
            plot_labels = ['Nominal'] + plot_labels
            plot_colors = ['tab:blue'] + plot_colors
        
        x_pos = np.arange(len(design_values))
        # Plot bars individually to conditionally apply edgecolor
        # Nominal (first bar if include_nominal) has no edge, increasing designs have black edge
        bars = []
        for i, (x, val, color) in enumerate(zip(x_pos, design_values, plot_colors)):
            is_nominal = (include_nominal and nominal_design is not None and i == 0)
            edgecolor = 'none' if is_nominal else 'black'
            bar = ax.bar(x, val, color=color, alpha=0.7, edgecolor=edgecolor, linewidth=1.5)
            bars.append(bar)
        
        ax.set_xlabel('Run', fontsize=12, weight='bold')
        ax.set_ylabel(ylabel, fontsize=12, weight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(plot_labels, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        if log_scale:
            ax.set_yscale('log')
        
    else:
        # For multi-dimensional designs, use grouped bar chart
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(design_labels))  # Design dimension positions
        
        # Prepare data for plotting - prepend nominal design if requested
        plot_designs = list(optimal_designs)
        plot_labels = list(labels) if labels else [run_id[:8] for run_id in found_run_ids]
        plot_colors = list(colors) if colors else [plt.rcParams['axes.prop_cycle'].by_key()['color'][i % len(plt.rcParams['axes.prop_cycle'].by_key()['color'])] for i in range(len(optimal_designs))]
        
        if include_nominal and nominal_design is not None:
            plot_designs = [nominal_design] + plot_designs
            plot_labels = ['Nominal'] + plot_labels
            plot_colors = ['tab:blue'] + plot_colors
        
        n_designs_to_plot = len(plot_designs)
        width = 0.8 / n_designs_to_plot  # Width of bars
        
        # Plot bars for each design
        # Nominal (first design if include_nominal) has no edge, increasing designs have black edge
        for i, (design, label, color) in enumerate(zip(plot_designs, plot_labels, plot_colors)):
            offset = (i - n_designs_to_plot/2 + 0.5) * width
            is_nominal = (include_nominal and nominal_design is not None and i == 0)
            edgecolor = 'none' if is_nominal else 'black'
            bars = ax.bar(x + offset, design, width, label=label, color=color, alpha=0.7, edgecolor=edgecolor, linewidth=1.5)
            
        
        ax.set_xlabel('Tracer Class', fontsize=12, weight='bold')
        ax.set_ylabel(ylabel, fontsize=12, weight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(design_labels, fontsize=11)
        ax.legend(loc='best', fontsize=16, framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y')
        if log_scale:
            ax.set_yscale('log')
    
    # Set title
    if title is None:
        title = f'Uniformly Increasing Tracer Observations'
    ax.set_title(title, fontsize=14, weight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save if requested
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi)
        print(f"Saved comparison plot to {save_path}")
    
    _plot_increasing_design_groups(groups, refs, figsize, dpi, save_path)
    return fig, ax
    
def compare_contours(
        run_ids,
        param1,
        param2,
        guide_samples=10000,
        seed=1,
        device="cuda:0",
        global_rank=0,
        steps='best',
        cosmo_exp='num_tracers',
        level=0.68,
        show_grid=False
        ):
    plotter = BasePlotter(cosmo_exp=cosmo_exp)
    mlflow.set_tracking_uri(plotter.storage_path + "/mlruns")
    client = plotter.client

    samples = []
    run_ids = [run_ids] if type(run_ids) != list else run_ids
    steps = [steps] if type(steps) != list else steps
    for run_id in run_ids:
        run_obj = client.get_run(run_id)
        run_args = parse_mlflow_params(run_obj.data.params)
        exp_id = run_obj.info.experiment_id
        for step in steps:
            use_device = device
            if str(use_device).startswith("cuda") and not torch.cuda.is_available():
                use_device = "cpu"
            experiment = init_experiment(
                run_obj, run_args, device=use_device, global_rank=global_rank, verbose=False
            )
            posterior_flow, _ = load_model(
                experiment, step, run_obj, run_args, use_device, global_rank=global_rank
            )
            auto_seed(seed)
            samples.append(
                sample_nf(
                    experiment,
                    posterior_flow,
                    experiment.nominal_design,
                    experiment.central_val,
                    num_samples=guide_samples,
                    device=use_device,
                )
            )
    
    areas_shoelace = []
    areas_grid = []
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # First pass: get parameter ranges
    all_x = []
    all_y = []
    for sample in samples:
        density = sample.get2DDensity(param1, param2)
        contour_level = density.getContourLevels([level])[0]
        cs = ax.contour(density.x, density.y, density.P, 
                       levels=[contour_level])
        paths = cs.collections[0].get_paths()
        for path in paths:
            vertices = path.vertices
            all_x.extend(vertices[:, 0])
            all_y.extend(vertices[:, 1])
    ax.clear()  # Clear the first pass
    
    # Calculate parameter ranges with some padding
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    x_padding = (x_max - x_min) * 0.1
    y_padding = (y_max - y_min) * 0.1
    x_min -= x_padding
    x_max += x_padding
    y_min -= y_padding
    y_max += y_padding
    
    # Create a fine grid for area verification in original space
    grid_size = 1000
    x_grid = np.linspace(x_min, x_max, grid_size)
    y_grid = np.linspace(y_min, y_max, grid_size)
    X, Y = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack((X.ravel(), Y.ravel()))
    cell_area = ((x_grid[1] - x_grid[0]) * (y_grid[1] - y_grid[0]))
    
    # Create custom legend
    legend_elements = []
    
    # Calculate areas and plot
    for i, sample in enumerate(samples):
        density = sample.get2DDensity(param1, param2)
        contour_level = density.getContourLevels([level])[0]
        
        # Get contour paths
        cs = ax.contour(density.x, density.y, density.P, 
                       levels=[contour_level], colors=colors[i])
        paths = cs.collections[0].get_paths()
        
        for path in paths:
            vertices = path.vertices
            x, y = vertices[:, 0], vertices[:, 1]
            
            # Calculate areas using Shoelace formula in original space
            area_shoelace = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            
            # Calculate area using grid points in original space
            path_orig = Path(np.column_stack((x, y)))
            inside_points = path_orig.contains_points(grid_points)
            grid_area = np.sum(inside_points) * cell_area
            
            # Store areas
            areas_shoelace.append(area_shoelace)
            areas_grid.append(grid_area)
            
            # Add to legend
            legend_elements.append(Line2D([0], [0], color=colors[i], 
                                       label=f'Contour {i}, Step {steps[i]}, Area: {area_shoelace:.3f}'))
            
            # Plot grid points if requested
            if show_grid:
                inside_points_reshaped = inside_points.reshape(grid_size, grid_size)
                # Create a custom colormap using the current color cycle
                custom_cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
                    f"custom_cmap_{i}", [(1, 1, 1, 0), colors[i]], N=2)
                ax.imshow(inside_points_reshaped, extent=[x_min, x_max, y_min, y_max], 
                          alpha=0.3, cmap=custom_cmap, origin='lower', aspect='auto')
    
    # Set labels and title
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(param1)
    ax.set_ylabel(param2)
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
def loss_area_plot(mlflow_exp, var_name, step_interval=1000, excluded_runs=[], cosmo_exp='num_tracers'):
    # Set MLflow tracking URI before creating client
    storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{cosmo_exp}"
    mlflow.set_tracking_uri(storage_path + "/mlruns")
    client = MlflowClient()
    exp_id = client.get_experiment_by_name(mlflow_exp).experiment_id
    run_ids = [run.info.run_id for run in client.search_runs(exp_id) if run.info.run_id not in excluded_runs]
    all_run_losses = []
    all_run_areas = []
    vars_values = [] # Renamed from vars to avoid conflict with built-in
    # Sort runs by the specified parameter value in descending order
    run_ids = sorted(run_ids, key=lambda x: -float(client.get_run(x).data.params[var_name]))
    print(f"Processing runs: {run_ids}")
    if step_interval % 100 != 0:
        raise ValueError("step_interval must be a multiple of 100")
    for run_id in run_ids:
        print(f"Fetching data for run: {run_id}")
        var_value = client.get_run(run_id).data.params[var_name]
        vars_values.append(var_value)

        # Fetch metric histories
        loss_history = client.get_metric_history(run_id, 'loss')
        nominal_area_history = client.get_metric_history(run_id, 'nominal_area')

        # Create a dictionary for quick loss lookup by step
        loss_dict = {metric.step: metric.value for metric in loss_history if np.isfinite(metric.value)}

        sampled_losses = []
        sampled_areas = []

        # Iterate through nominal area history and pair with loss at the same step
        for area_metric in nominal_area_history:
            step = area_metric.step
            area_value = area_metric.value

            # Check if step is multiple of 100 and area is valid
            if step % step_interval == 0 and np.isfinite(area_value):
                # Check if a loss exists for this exact step
                if step in loss_dict:
                    sampled_losses.append(loss_dict[step])
                    sampled_areas.append(area_value)
                else:
                    print(f"Warning: Loss not found for step {step} in run {run_id}. Skipping point.")

        if not sampled_losses:
             print(f"Warning: No valid paired loss/area points found for run {run_id} at {step_interval}-step intervals.")
             # Add empty lists to maintain alignment, or handle as needed
             all_run_losses.append([])
             all_run_areas.append([])
             continue

        all_run_losses.append(sampled_losses)
        all_run_areas.append(sampled_areas)

    plt.figure(figsize=(14, 8)) # Add figure creation
    ax = plt.gca() # Get current axes

    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']

    # Plot the results
    for i in range(len(run_ids)):
        if not all_run_losses[i]: # Skip if no data for this run
             continue

        losses = np.array(all_run_losses[i])
        areas = np.array(all_run_areas[i])

        # Find indices of minimum loss and minimum area
        min_loss_idx = np.argmin(losses)
        min_area_idx = np.argmin(areas)

        # Normalize loss for plotting
        losses_normalized = losses - np.min(losses) * 1.005

        # Get color for this run
        color = colors[i % len(colors)]

        # Plot all points for this run
        ax.scatter(losses_normalized, areas, label=f'{var_name}={vars_values[i]}', alpha=0.6, color=color, marker='o', s=30)

        # Highlight the minimum loss point
        ax.scatter(losses_normalized[min_loss_idx], areas[min_loss_idx],
                   marker='*', color=color, s=80, alpha=0.9, edgecolors='black', zorder=3) # No label here

        # Highlight the minimum area point
        ax.scatter(losses_normalized[min_area_idx], areas[min_area_idx],
                   marker='P', color=color, s=80, alpha=0.9, edgecolors='black', zorder=3) # No label here, 'P' is plus sign

    # Add DESI line
    ax.axhline(y=5.214, color='black', linestyle='--', label='DESI 68% Contour')

    # Configure plot
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel("Normalized Loss (Loss - Min Loss)")
    ax.set_ylabel("Nominal Area")
    ax.set_title(f"Loss vs. Nominal Area (Sampled every {step_interval} steps)")

    # Create custom legend
    handles, labels = ax.get_legend_handles_labels()

    # Add custom handles for the markers
    min_loss_legend = Line2D([0], [0], marker='*', color='w', label='Best Loss',
                             markerfacecolor='grey', markersize=12, markeredgecolor='black')
    min_area_legend = Line2D([0], [0], marker='P', color='w', label='Best Area',
                             markerfacecolor='grey', markersize=10, markeredgecolor='black') # 'P' marker

    handles.extend([min_loss_legend, min_area_legend])

    ax.legend(handles=handles)
    ax.grid(True, which="both", ls="--", alpha=0.5) # Add grid for log scale

    # Save the plot
    storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{cosmo_exp}"
    os.makedirs(f"{storage_path}/mlruns/{exp_id}/plots", exist_ok=True)
    save_path = f"{storage_path}/mlruns/{exp_id}/plots/loss_area_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.gcf().savefig(save_path, dpi=300)
    print(f"Saved plot to {save_path}")

def plot_lr_schedule(initial_lr, gamma, gamma_freq, steps=100000):
    steps = np.arange(0, steps, 1)
    lr = initial_lr * gamma ** (steps / gamma_freq)
    legend_label = f'initial_lr={initial_lr}, gamma={gamma}, gamma_freq={gamma_freq}'
    plt.plot(steps, lr, label=legend_label)

    return lr[-1]



def plot_2d_eig(
    run_id,
    eval_step=None,
    cosmo_exp='num_tracers',
    save_path=None,
    figsize=(10, 8),
    dpi=400,
    cmap='viridis',
    show_optimal=True,
    show_nominal=False,
    title=None
):
    """
    Plot 2D design space with EIG values as a colormap.
    
    Args:
        run_id (str): MLflow run ID
        eval_step (str or int, optional): Step key to filter eig_data files (e.g., 50000 or 'last').
                                        If None, uses most recent file.
        cosmo_exp (str): Cosmology experiment name. Default 'num_tracers'.
        save_path (str, optional): Path to save the figure. If None, doesn't save.
        figsize (tuple): Figure size. Default (10, 8).
        dpi (int): DPI for saved figure. Default 400.
        cmap (str): Colormap name. Default 'viridis'.
        show_optimal (bool): Whether to mark the optimal design. Default True.
        show_nominal (bool): Whether to mark the nominal design. Default False.
        title (str, optional): Custom title for the plot. If None, auto-generates.
    
    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    # Set storage path
    storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{cosmo_exp}"
    
    # Get run data to find exp_id
    run_data_list, experiment_id, _ = get_runs_data(
        run_ids=run_id,
        parse_params=False,
        cosmo_exp=cosmo_exp
    )
    
    if not run_data_list:
        raise ValueError(f"Run {run_id} not found in experiment {cosmo_exp}")
    
    run_data = run_data_list[0]
    exp_id = run_data['exp_id']
    
    # Find artifacts directory
    artifacts_dir = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts"
    
    # Load completed eig_data file
    json_path, eig_data = load_eig_data_file(
        artifacts_dir, eval_step=None, eig_kind='variable'
    )
    if eig_data is None:
        raise ValueError(f"No completed eig_data file found for run {run_id}")
    
    # Determine which step to use
    if eval_step is not None:
        step_str = f"step_{eval_step}"
    else:
        # Find the highest available step key
        step_keys = [k for k in eig_data.keys() if k.startswith('step_')]
        if len(step_keys) == 0:
            raise ValueError("No step data found in eig_data")
        # Extract step numbers and find the highest
        step_numbers = []
        for k in step_keys:
            try:
                step_num = int(k.split('_')[1])
                step_numbers.append((step_num, k))
            except (ValueError, IndexError):
                continue
        if step_numbers:
            step_str = max(step_numbers, key=lambda x: x[0])[1]
        else:
            step_str = step_keys[0]  # Fallback to first if parsing fails
    
    if step_str not in eig_data:
        raise ValueError(f"Step {step_str} not found in eig_data")
    
    step_data = eig_data[step_str]
    
    # Access nested structure
    variable_data = step_data.get('variable', {})
    
    # Extract designs from top-level input_designs and EIG values from variable subdict
    if 'input_designs' not in eig_data:
        raise ValueError(f"No input_designs found in eig_data")
    designs = np.array(eig_data['input_designs'])
    
    # Get EIG values
    if 'eigs_avg' not in variable_data:
        raise ValueError(f"No eigs_avg found in {step_str}")
    eigs = np.array(variable_data['eigs_avg'])
    
    # Validate that designs are 2D
    if designs.shape[1] != 2:
        raise ValueError(f"Expected 2D designs, but got {designs.shape[1]}D designs")
    
    # Extract design labels (try metadata first, then default)
    design_labels = ['z_1', 'z_2']  # Default
    if 'metadata' in eig_data and isinstance(eig_data.get('metadata'), dict):
        if 'design_labels' in eig_data['metadata']:
            design_labels = eig_data['metadata']['design_labels']
    if len(design_labels) < 2:
        design_labels = ['z_1', 'z_2']
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create regular grid for interpolation
    x_min, x_max = designs[:, 0].min(), designs[:, 0].max()
    y_min, y_max = designs[:, 1].min(), designs[:, 1].max()
    
    # Create grid (use reasonable resolution, e.g., 200x200)
    grid_resolution = 200
    xi = np.linspace(x_min, x_max, grid_resolution)
    yi = np.linspace(y_min, y_max, grid_resolution)
    xi_grid, yi_grid = np.meshgrid(xi, yi)
    
    # Interpolate EIG values onto the grid
    # Try cubic first, fallback to linear if not enough points
    try:
        zi = griddata(
            (designs[:, 0], designs[:, 1]),
            eigs,
            (xi_grid, yi_grid),
            method='cubic',
            fill_value=np.nan
        )
    except ValueError:
        # Fallback to linear interpolation if cubic fails (not enough points)
        zi = griddata(
            (designs[:, 0], designs[:, 1]),
            eigs,
            (xi_grid, yi_grid),
            method='linear',
            fill_value=np.nan
        )
    
    # Use imshow for continuous colormap
    # Note: imshow expects (y, x) ordering and origin='lower' for proper orientation
    extent = [x_min, x_max, y_min, y_max]
    im = ax.imshow(
        zi,
        extent=extent,
        origin='lower',
        cmap=cmap,
        aspect='auto',
        interpolation='bilinear'
    )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Expected Information Gain [bits]', fontsize=12, weight='bold')
    
    # Mark optimal design if available and requested
    if show_optimal:
        if 'optimal_design' in variable_data:
            optimal_design = np.array(variable_data['optimal_design'])
        else:
            optimal_design = None
        
        if optimal_design is not None and len(optimal_design) == 2:
            ax.scatter(
                optimal_design[0],
                optimal_design[1],
                marker='o',
                s=100,
                color='tab:orange',
                edgecolors='none',
                label='Optimal Design',
                zorder=5
            )
    
    # Mark nominal design if available and requested
    # Note: nominal_design is not stored in step_data, would need to get from experiment
    # For now, skip this if not available
    if show_nominal:
        # Try to get from experiment if needed, or skip
        pass
    
    # Set labels
    ax.set_xlabel(f'${design_labels[0]}$', fontsize=14)
    ax.set_ylabel(f'${design_labels[1]}$', fontsize=14)
    
    ax.grid(True, alpha=0.3)
    
    # Add legend on the plot if we have markers
    if (show_optimal and 'optimal_design' in variable_data):
        ax.legend(loc='upper right', fontsize=10, frameon=True)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        fig.savefig(save_path, dpi=dpi)
        print(f"Saved plot to {save_path}")
    
    return fig


def plot_input_transform(experiment, n_samples=200_000, seed=0):
    """Check a ``transform_input=True`` experiment's input transform on fresh prior draws.

    One row per cosmo param. Left: the marginal CDF table's segment slopes over
    its bulk, relative to their local running mean (flat at 1 for a clean
    table). Samples mapped back through the table get
    density proportional to these slopes, so scatter shows up as stripes in
    posterior samples and an empty segment (red tick) as a slice no sample can
    reach. Right: training-prior draws pushed through
    ``experiment.params_to_unconstrained`` against N(0, 1).

    Returns ``(fig, stats)`` with ``stats[name]`` holding ``y_mean``, ``y_std``
    and, for tabled params, :meth:`Bijector.table_diagnostics`.
    """
    bijector = experiment.param_bijector
    names = list(experiment.cosmo_params)
    stats = {name: {} for name in names}
    for name, table_stats in bijector.table_diagnostics().items():
        stats[name].update(table_stats)

    torch.manual_seed(seed)
    with pyro.plate("plate", n_samples):
        params = experiment.sample_parameters((n_samples,))
    theta = torch.stack([params[k].reshape(n_samples) for k in names], dim=-1)
    y = experiment.params_to_unconstrained(theta.to(torch.float64)).cpu().numpy()

    fig, axes = plt.subplots(len(names), 2, figsize=(12, 2.4 * len(names)), squeeze=False)
    z = np.linspace(-5, 5, 201)
    for i, name in enumerate(names):
        ax_table, ax_y = axes[i]
        if name in bijector.cdfs:
            x_mid, rel, empty = bijector.table_slope_noise(name)
            ax_table.plot(x_mid, 1.0 + rel, lw=0.5, color="C0")
            ax_table.plot(x_mid[empty], np.zeros(empty.sum()), "|", color="C3", ms=8)
            # Span at least 0.8-1.2 so an exact table (float noise ~1e-13) reads
            # as the flat line it is, not as autoscaled noise.
            lo = min(0.8, np.nanmin(1.0 + rel), 0.0 if empty.any() else 0.8)
            hi = max(1.2, np.nanmax(1.0 + rel))
            ax_table.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
            ax_table.ticklabel_format(axis="y", useOffset=False)
            ax_table.set_ylabel("CDF slope / local mean")
            ax_table.set_title(
                f"{name}: table slope scatter {stats[name]['slope_scatter']:.1%}, "
                f"empty segments {stats[name]['empty_frac']:.1%}",
                fontsize=9,
            )
        else:
            ax_table.axis("off")
            ax_table.text(0.5, 0.5, f"{name}: no CDF table", ha="center", va="center")

        stats[name]["y_mean"] = float(y[:, i].mean())
        stats[name]["y_std"] = float(y[:, i].std())
        ax_y.hist(y[:, i], bins=120, range=(-5, 5), density=True, histtype="step", color="C0")
        ax_y.plot(z, np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi), "k--", lw=0.8, label="N(0, 1)")
        ax_y.set_title(
            f"transformed prior: mean {stats[name]['y_mean']:+.3f}, "
            f"std {stats[name]['y_std']:.3f}",
            fontsize=9,
        )
        ax_y.legend(fontsize=7, loc="upper right")

    corr = np.corrcoef(y, rowvar=False)
    max_corr = float(np.max(np.abs(corr - np.eye(len(names))))) if len(names) > 1 else 0.0
    fig.suptitle(
        f"Input transform check; right panels: {_fmt_sample_count(n_samples)} prior draws "
        f"through the transform; max |corr| between transformed params {max_corr:.3f}",
        fontsize=11,
    )
    # Keep ~0.5 in at the top for the suptitle, whatever the number of rows.
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    return fig, stats


# Fixed series order for NMC error-budget plots; more groups than colors is an error, not a cycle.
NMC_COLORS = ("#2a6fdb", "#d9534f", "#2e9e5b", "#8e5bd6")


def _nmc_error_curves(ax, n_inner, sigma, bias, budget, color):
    """Outer noise sigma sqrt(M/T) (dashed), inner bias (dotted) and their RMSE (solid) against
    inner draws M at budget T = N x M, all in bits; marks the RMSE minimum. Returns (M*, RMSE*)."""
    outer = sigma * np.sqrt(n_inner / budget)
    rmse = np.hypot(outer, bias)
    i = int(np.argmin(rmse))
    ax.plot(n_inner, outer, "--", color=color, lw=1.3, alpha=0.8)
    ax.plot(n_inner, bias, ":", color=color, lw=1.3, alpha=0.8)
    ax.plot(n_inner, rmse, "-", color=color, lw=2.4)
    ax.plot(n_inner[i], rmse[i], "o", color=color, ms=10, mec="black", zorder=5)
    return n_inner[i], rmse[i]


def _sci(x):
    """x as mathtext a×10^b, two significant figures."""
    e = int(np.floor(np.log10(x)))
    a = float(f"{x / 10**e:.2g}")
    if a == 10:
        a, e = 1.0, e + 1
    return f"$10^{{{e}}}$" if a == 1 else f"${a:g}\\times10^{{{e}}}$"


def _nmc_error_axes(ax, budget, bias_label, extra_handles):
    """Log axes, title and the shared legend of the NMC error-budget plots."""
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="M (inner draws);  N = T / M",
        ylabel="error in pool-mean EIG [bits]",
        title=f"T = N × M = {_sci(budget)}",
    )
    ax.grid(True, which="major", color="#eeeeee", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    grey = "#555555"
    handles = [
        Line2D([], [], color=grey, lw=2.4, label="RMSE = √(outer² + bias²)"),
        Line2D([], [], color=grey, lw=1.3, ls="--", label="outer noise σ√(M/T)"),
        Line2D([], [], color=grey, lw=1.3, ls=":", marker="o", ms=4, label=bias_label),
        Line2D(
            [],
            [],
            color=grey,
            ls="",
            marker="o",
            ms=9,
            mec="black",
            label="minimum (M*, N* = T/M*)",
        ),
    ] + extra_handles
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=9,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.14),
    )


def plot_nmc_allocation(allocation, n_outer, n_inner, budget_split=None):
    """One NMC run's error budget against inner draws M, at its own budget T = N x M (bits).

    Outer noise is sigma sqrt(M/T) from the run's per-draw spread; inner bias is b/M from the
    nested-subset fit. The markers are the bias the run measured at each subset size m,
    U(m) - U(n_inner) + bias(n_inner), with the paired standard error of the drop: points off
    the b/M line mean the bias does not fall as 1/M. A star marks this run's (M, error); with
    ``--budget``, a diamond marks the pilot's predicted error at the M it chose.

    Args:
        allocation: ``eig_data["allocation"]`` (bits), from ``nmc.nmc_allocation``.
        n_outer, n_inner: The run's sample sizes.
        budget_split: ``eig_data["budget"]`` for a ``--budget`` run, else None.

    Returns:
        The figure.
    """
    a = allocation
    budget = a["budget"]
    sizes = np.asarray(a["n_inner_sizes"], dtype=float)
    hi = min(budget, 20 * max(n_inner, a["n_inner_opt"]))
    M = np.logspace(np.log10(sizes[0] / 4), np.log10(hi), 400)
    color = NMC_COLORS[0]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    m_opt, rmse_opt = _nmc_error_curves(ax, M, a["sigma"], a["b"] / M, budget, color)
    # The bias at n_inner carries the last drop's standard error, scaled like the bias itself.
    bias_se = a["step_se"] / (sizes[-1] / sizes[-2] - 1.0)
    measured = np.array(a["drop_to_full"] + [0.0]) + a["bias"]
    err = np.array(a["drop_to_full_se"] + [bias_se])
    ax.errorbar(sizes, measured, yerr=err, fmt="o", color=color, ms=5, capsize=2, zorder=4)
    run_error = np.hypot(a["sigma"] / np.sqrt(n_outer), a["bias"])
    ax.plot(n_inner, run_error, "*", color=color, ms=16, mec="black", zorder=6)
    extra = [
        Line2D(
            [],
            [],
            color="#555555",
            ls="",
            marker="*",
            ms=13,
            mec="black",
            label=f"this run (N={n_outer:,}, M={n_inner:,})",
        )
    ]
    if budget_split is not None:
        ax.plot(
            budget_split["n_inner"],
            budget_split["pilot"]["rmse_opt"],
            "D",
            ms=8,
            mfc="white",
            mec="black",
            zorder=6,
        )
        extra.append(
            Line2D(
                [],
                [],
                color="#555555",
                ls="",
                marker="D",
                ms=7,
                mfc="white",
                mec="black",
                label="pilot's choice and predicted error",
            )
        )
    status = "resolved" if a["status"] == "resolved" else "upper bound (not resolved)"
    rate = (
        ""
        if a["alpha_fit"] is None
        else f"\nlocal rate M^-{a['alpha_fit']:.2f} ± {a['alpha_fit_se']:.2f} (noisy)"
    )
    ax.text(
        0.02,
        0.03,
        f"M* ≈ {_sci(m_opt)}, N* ≈ {_sci(budget / m_opt)}, RMSE {rmse_opt:.2g} bits\n"
        f"bias at M={n_inner:,}: {a['bias']:.3g} bits, {status}{rate}",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        bbox=dict(fc="white", ec="none", alpha=0.85),
    )
    _nmc_error_axes(ax, budget, "inner bias b/M (fit; points measured)", extra)
    fig.tight_layout()
    return fig


def _load_nmc_run(path):
    """Sample sizes, per-draw spread sigma, pool-mean NMC - PCE gap (bits) and ``budget`` block
    of an nmc run: its artifacts directory (or MLflow run directory), latest eig_data."""
    artifacts = (
        os.path.join(path, "artifacts") if os.path.isdir(os.path.join(path, "artifacts")) else path
    )
    eig_paths = sorted(glob_module.glob(os.path.join(artifacts, "eig_data_*.json")))
    if not eig_paths:
        raise FileNotFoundError(f"No eig_data_*.json in {artifacts}")
    with open(eig_paths[-1]) as f:
        eig_data = json.load(f)
    if eig_data.get("eig_method") not in ("nmc", "vnmc"):
        raise ValueError(f"{eig_paths[-1]} is not an nmc run")
    stamp = os.path.basename(eig_paths[-1])[len("eig_data_") : -len(".json")]
    with np.load(os.path.join(artifacts, f"nmc_samples_{stamp}.npz")) as samples:
        lower, upper = samples["lower"], samples["upper"]  # (n_outer, D), bits
    return {
        "n_outer": eig_data["n_outer"],
        "n_inner": eig_data["n_inner"],
        "sigma": float((0.5 * (lower + upper)).mean(1).std()),
        "gap": float((upper - lower).mean()),
        "budget": eig_data.get("budget"),
    }


def plot_nmc_sweep(groups, budget):
    """Error budget at a fixed T = N x M from a sweep of nmc runs over inner draws M (bits).

    Unlike ``plot_nmc_allocation`` this assumes no rate: the inner bias at each M is the measured
    pool-mean NMC - PCE gap (an upper bound on the midpoint's bias) from the run with the most
    outer draws at that M, joined log-linearly; outer noise is sigma sqrt(M/T), with sigma from
    the run with the most inner draws. The bias depends only on M, so the runs need not be at
    T. Stars mark runs made at T (within 1%); diamonds mark ``--budget`` runs at their pilot's
    predicted error.

    Args:
        groups: {label: [run directories]}, one curve per label (e.g. per cosmo model), each with
            runs at two or more distinct n_inner.
        budget: T, total draws N x M.

    Returns:
        The figure.
    """
    if len(groups) > len(NMC_COLORS):
        raise ValueError(f"At most {len(NMC_COLORS)} groups, got {len(groups)}")
    fig, ax = plt.subplots(figsize=(8, 6.4))
    handles = []
    for (label, paths), color in zip(groups.items(), NMC_COLORS):
        runs = [_load_nmc_run(p) for p in paths]
        best = {}
        for r in runs:
            if r["n_outer"] > best.get(r["n_inner"], {"n_outer": 0})["n_outer"]:
                best[r["n_inner"]] = r
        if len(best) < 2:
            raise ValueError(f"{label}: need runs at two or more n_inner, got {sorted(best)}")
        sizes = np.array(sorted(best), dtype=float)
        gaps = np.array([best[m]["gap"] for m in sorted(best)])
        sigma = max(runs, key=lambda r: (r["n_inner"], r["n_outer"]))["sigma"]
        M = np.logspace(np.log10(sizes[0]), np.log10(sizes[-1]), 400)
        bias = np.exp(np.interp(np.log(M), np.log(sizes), np.log(gaps)))
        m_opt, rmse_opt = _nmc_error_curves(ax, M, sigma, bias, budget, color)
        ax.plot(sizes, gaps, "o", color=color, ms=4, alpha=0.8)
        for r in runs:
            if abs(r["n_outer"] * r["n_inner"] / budget - 1.0) < 0.01:
                ax.plot(
                    r["n_inner"],
                    np.hypot(sigma / np.sqrt(r["n_outer"]), best[r["n_inner"]]["gap"]),
                    "*",
                    color=color,
                    ms=16,
                    mec="black",
                    zorder=6,
                )
            if r["budget"] is not None:
                ax.plot(
                    r["n_inner"],
                    r["budget"]["pilot"]["rmse_opt"],
                    "D",
                    color=color,
                    ms=8,
                    mfc="white",
                    mec="black",
                    zorder=6,
                )
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                lw=2.4,
                label=f"{label}: M* ≈ {_sci(m_opt)}, N* ≈ {_sci(budget / m_opt)}, RMSE {rmse_opt:.2g}",
            )
        )
    handles += [
        Line2D([], [], color="#555555", ls="", marker="*", ms=13, mec="black", label="run at T"),
        Line2D(
            [],
            [],
            color="#555555",
            ls="",
            marker="D",
            ms=7,
            mfc="white",
            mec="black",
            label="--budget run (pilot's predicted error)",
        ),
    ]
    _nmc_error_axes(ax, budget, "inner bias (measured NMC − PCE gap)", handles)
    fig.tight_layout()
    return fig
