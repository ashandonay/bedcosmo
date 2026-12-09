"""MLflow run artifact helpers: designs, eig_data JSON, posterior sample npz."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Design args snapshot
# ---------------------------------------------------------------------------

# A design directory (``input_path``) holds the self-describing pool, its plot
# and generation provenance. Runtime identity of the pool is ``designs.npz``
# (``designs`` array + optional ``labels``); ``provenance.json`` is generation
# audit only (command, bounds, git, checksum).
DESIGNS_FILENAME = "designs.npz"
DESIGN_DIRNAME = "default_design"
DESIGN_PLOT_FILENAME = "designs.png"
DESIGN_PROVENANCE_FILENAME = "provenance.json"
# Name of the provenance copy frozen into a run's artifacts beside designs.npz.
DESIGN_PROVENANCE_ARTIFACT = "design_provenance.json"
# YAML keys that mean "build a grid", so we must not apply design_input_path.
_DESIGN_GRID_KEYS = ("step", "lower", "upper", "sum_lower", "sum_upper")


def _git_state() -> dict:
    """Commit and dirty flag of the bedcosmo checkout that generated a design."""
    repo = Path(__file__).resolve().parents[2]

    def git(*cmd):
        return subprocess.run(
            ["git", "-C", str(repo), *cmd], check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def write_designs_archive(
    path: str | Path,
    designs: np.ndarray,
    labels: Sequence[str] | None = None,
    **arrays: Any,
) -> Path:
    """Write ``designs.npz`` with the design pool and optional column labels."""
    path = Path(path)
    payload = {"designs": np.asarray(designs)}
    if labels is not None:
        payload["labels"] = np.asarray(list(labels), dtype=str)
    for key, value in arrays.items():
        if value is not None:
            payload[key] = np.asarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path


def load_designs_array(path: str | Path) -> np.ndarray:
    """Load the design pool array from a ``.npz`` archive or a bare ``.npy``."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "designs" not in data.files:
                raise ValueError(f"{path} is not a designs archive (missing 'designs' array)")
            return np.asarray(data["designs"])
    if path.suffix == ".npy":
        return np.load(path)
    raise ValueError(f"design input_path must be .npz or .npy, got {path}")


def read_design_pool_labels(path: str | Path) -> list[str] | None:
    """Return column labels embedded in a ``designs.npz``, or None for bare arrays."""
    path = Path(path)
    if path.suffix != ".npz" or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if "labels" not in data.files:
            return None
        return [str(x) for x in data["labels"]]


def write_design_dir(
    designs_dir: str | Path, name: str, designs: np.ndarray, provenance: dict
) -> Path:
    """Create ``<designs_dir>/<name>/`` with ``designs.npz`` and ``provenance.json``.

    ``provenance`` is the generator's own record (command, args, derived bounds).
    If it includes ``labels`` (and optionally ``nominal``), those are stored in
    the npz as the runtime band/class identity of the pool. Creation time, git
    state, array shape and sha256 are added to provenance. An existing directory
    is never overwritten.
    """
    design_dir = Path(designs_dir).expanduser().resolve() / name
    design_dir.mkdir(parents=True, exist_ok=False)
    designs = np.asarray(designs)
    labels = provenance.get("labels")
    npz_path = write_designs_archive(
        design_dir / DESIGNS_FILENAME,
        designs,
        labels=labels,
        nominal=provenance.get("nominal"),
    )
    document = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git": _git_state(),
        "shape": list(designs.shape),
        "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        **provenance,
    }
    (design_dir / DESIGN_PROVENANCE_FILENAME).write_text(json.dumps(document, indent=2) + "\n")
    return design_dir


def resolve_design_input_path(raw, config_path: str | Path | None = None) -> str | None:
    """Resolve a design ``input_path`` to an absolute ``.npz`` or ``.npy`` path.

    Environment variables and ``~`` are expanded. Relative paths are anchored to
    the directory containing ``config_path`` (the YAML), or to the current
    directory without one. A design directory resolves to its ``designs.npz``.
    """
    if raw in (None, ""):
        return None
    expanded = os.path.expandvars(os.path.expanduser(os.fspath(raw)))
    if "$" in expanded:
        raise ValueError(f"input_path contains an undefined environment variable: {raw}")
    path = Path(expanded)
    if not path.is_absolute():
        base = Path(config_path).expanduser().resolve().parent if config_path else Path.cwd()
        path = base / path
    if path.is_dir():
        npz_path = path / DESIGNS_FILENAME
        legacy_npy = path / "designs.npy"
        if not npz_path.is_file() and legacy_npy.is_file():
            raise ValueError(
                f"design directory {path} has designs.npy but no {DESIGNS_FILENAME}; "
                "regenerate the pool with the current bedcosmo.num_visits.design / "
                "bedcosmo.num_tracers.design so labels are embedded in the archive"
            )
        path = npz_path
    return str(path.resolve())


def _apply_design_pool_labels(resolved: dict) -> None:
    pool_labels = read_design_pool_labels(resolved["input_path"])
    if pool_labels is not None:
        resolved["labels"] = pool_labels


def _sibling_design_dir(config_path: str | Path) -> Path:
    return Path(config_path).expanduser().resolve().parent / DESIGN_DIRNAME


def merge_design_overrides(
    design_args: dict,
    design_cli_overrides: dict | None = None,
    *,
    design_input_path: str | Path | None = None,
) -> dict:
    """Combine ``--design-<field>`` overrides with top-level ``design_input_path``.

    ``design_input_path`` (from train_args / ``--design-input-path``) becomes
    ``input_path`` when the design YAML is not a grid or nominal config and the
    CLI overrides did not already set ``input_path``. Pass an absolute path (or
    one already resolved against the experiment config dir).
    """
    overrides = dict(design_cli_overrides or {})
    if "input_path" in overrides:
        return overrides
    if design_input_path in (None, ""):
        return overrides
    if design_args.get("input_type") == "nominal":
        return overrides
    if any(key in design_args for key in _DESIGN_GRID_KEYS):
        return overrides
    overrides["input_path"] = os.fspath(design_input_path)
    return overrides


def resolve_design_args_input_path(
    design_args: dict | None,
    config_path: str | Path | None = None,
    *,
    sibling_default: bool = True,
) -> dict | None:
    """Resolve ``input_path`` in a design-arguments document (see
    :func:`resolve_design_input_path`). The pre-rename key ``input_designs_path``
    (old runs' artifacts and YAMLs) is read as ``input_path``.

    When ``input_path`` is unset, ``input_type`` is not ``nominal``, and the YAML
    is not a grid config, a sibling ``default_design/`` directory beside the YAML
    is used if it contains ``designs.npz``. When the resolved path is a
    ``designs.npz`` with embedded ``labels``, those labels replace any YAML
    ``labels`` so the pool and band/class list stay paired.
    """
    if design_args is None:
        return None
    resolved = dict(design_args)
    if "input_designs_path" in resolved:
        if "input_path" in resolved:
            raise ValueError("design_args sets both input_path and its old name input_designs_path")
        resolved["input_path"] = resolved.pop("input_designs_path")
    if resolved.get("input_path") not in (None, ""):
        resolved["input_path"] = resolve_design_input_path(resolved["input_path"], config_path)
        _apply_design_pool_labels(resolved)
        return resolved

    if (
        sibling_default
        and config_path is not None
        and resolved.get("input_type") != "nominal"
        and not any(key in resolved for key in _DESIGN_GRID_KEYS)
    ):
        sibling = _sibling_design_dir(config_path)
        if (sibling / DESIGNS_FILENAME).is_file():
            resolved["input_path"] = resolve_design_input_path(sibling, config_path)
            _apply_design_pool_labels(resolved)
    return resolved


def snapshot_design_args(
    destination_path: str | Path,
    design_args: dict,
    *,
    overrides: dict | None = None,
    resolve_base: str | Path | None = None,
    source_name: str = "design_args",
) -> dict:
    """Freeze a design-args document and its referenced pool into artifacts.

    ``overrides`` replace existing fields before the freeze. An overridden
    relative ``input_path`` is cwd-anchored when ``resolve_base`` is None.
    Explicit ``labels`` that disagree with an embedded pool archive are rejected.
    """
    destination_path = Path(destination_path).expanduser().resolve()
    design_args = dict(design_args)
    if "input_designs_path" in design_args:
        if "input_path" in design_args:
            raise ValueError("design_args sets both input_path and its old name input_designs_path")
        design_args["input_path"] = design_args.pop("input_designs_path")
    if overrides:
        unknown = sorted(set(overrides) - set(design_args))
        if unknown:
            raise ValueError(
                f"--design-* overrides {unknown} are not fields of {source_name} "
                f"(fields: {sorted(design_args)})"
            )
        design_args.update(overrides)
    resolve_base = None if overrides and "input_path" in overrides else resolve_base
    sibling_default = not (
        overrides is not None
        and "input_path" in overrides
        and overrides["input_path"] in (None, "")
    )
    design_args = resolve_design_args_input_path(
        design_args, resolve_base, sibling_default=sibling_default
    )
    if overrides and "labels" in overrides:
        pool_labels = (
            read_design_pool_labels(design_args["input_path"])
            if design_args.get("input_path")
            else None
        )
        if pool_labels is not None and list(overrides["labels"]) != pool_labels:
            raise ValueError(
                f"--design-labels {list(overrides['labels'])} does not match "
                f"labels embedded in {design_args['input_path']}: {pool_labels}"
            )

    input_path = design_args.get("input_path")
    if input_path is not None:
        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"input_path not found: {input_path}")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_path = destination_path.parent / DESIGNS_FILENAME
        designs = load_designs_array(input_path)
        labels = read_design_pool_labels(input_path) or design_args.get("labels")
        if labels is not None:
            design_args["labels"] = list(labels)
        if input_path.resolve() != frozen_path.resolve():
            write_designs_archive(frozen_path, designs, labels=design_args.get("labels"))
            provenance = input_path.parent / DESIGN_PROVENANCE_FILENAME
            if provenance.is_file():
                shutil.copy2(provenance, destination_path.parent / DESIGN_PROVENANCE_ARTIFACT)
        design_args["input_path"] = str(frozen_path.resolve())

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with destination_path.open("w") as stream:
        yaml.safe_dump(design_args, stream, default_flow_style=False, sort_keys=False)
    return design_args


def snapshot_design_args_config(
    source_path: str | Path,
    destination_path: str | Path,
    overrides: dict | None = None,
) -> dict:
    """Freeze a design YAML and its referenced array into an artifact directory."""
    source_path = Path(source_path).expanduser().resolve()
    with source_path.open() as stream:
        design_args = yaml.safe_load(stream) or {}
    return snapshot_design_args(
        destination_path,
        design_args,
        overrides=overrides,
        resolve_base=source_path,
        source_name=source_path.name,
    )


def default_pool_design_args() -> dict:
    """Minimal design_args when only ``design_input_path`` selects the pool."""
    return {"input_type": "variable", "input_path": None}


def save_design_array(artifacts_dir: str | Path, designs, design_args: dict | None) -> str:
    """Freeze a run's design pool as ``designs.npz`` and point its ``design_args.yaml`` at it.

    ``load_experiment`` then rebuilds exactly this pool from the run, whatever the design
    YAML says later. ``designs`` is a (n_designs, n_dims) tensor; returns the array's path.
    """
    design_args = dict(design_args or {})
    designs_path = f"{artifacts_dir}/{DESIGNS_FILENAME}"
    write_designs_archive(
        designs_path,
        designs.cpu().detach().numpy(),
        labels=design_args.get("labels"),
    )
    design_args["input_path"] = designs_path
    with open(f"{artifacts_dir}/design_args.yaml", "w") as f:
        yaml.dump(design_args, f, default_flow_style=False, sort_keys=False)
    return designs_path


# ---------------------------------------------------------------------------
# eig_data JSON discovery
# ---------------------------------------------------------------------------


def _step_keys_for_eval(data, eval_step=None):
    """Return step_* keys to inspect, optionally restricted to eval_step."""
    if eval_step is not None:
        step_str = f"step_{eval_step}" if not str(eval_step).startswith("step_") else str(eval_step)
        return [step_str] if step_str in data else []
    return [k for k in data.keys() if k.startswith("step_")]


def _eig_data_has_variable_eigs(data, eval_step=None):
    """True when eig_data contains joint (variable) EIG averages."""
    for step_key in _step_keys_for_eval(data, eval_step):
        variable = data.get(step_key, {}).get("variable", {})
        if variable.get("eigs_avg") is not None:
            return True
    return False


def _eig_data_has_marginal_eigs(data, eval_step=None):
    """True when eig_data contains marginal EIG blocks."""
    for step_key in _step_keys_for_eval(data, eval_step):
        marginal = data.get(step_key, {}).get("marginal", {})
        if marginal:
            return True
    return False


def load_eig_data_file(artifacts_dir, eval_step=None, eig_kind="any"):
    """
    Load the most recent completed eig_data JSON file from the artifacts directory.

    Args:
        artifacts_dir (str): Path to the artifacts directory containing eig_data files
        eval_step (str or int, optional): If provided, verify that the loaded file contains this step
        eig_kind (str): Which EIG content the file must contain: ``'any'`` (default),
            ``'variable'`` (joint EIG under ``step_*/variable``), or ``'marginal'``
            (marginal EIG under ``step_*/marginal``). Use ``'variable'`` when comparing
            joint EIGs so a newer marginal-only eval file is skipped.

    Returns:
        tuple: (json_path, data) where json_path is the path to the file and data is the loaded JSON.

    Raises:
        ValueError: If no completed eig_data files are found, if file cannot be loaded,
            or if eval_step is not found in the data.
    """
    if eig_kind not in ("any", "variable", "marginal"):
        raise ValueError(f"eig_kind must be 'any', 'variable', or 'marginal', got {eig_kind!r}")

    if not os.path.exists(artifacts_dir):
        raise ValueError(f"Artifacts directory not found: {artifacts_dir}")

    eig_files = glob.glob(f"{artifacts_dir}/eig_data_*.json")

    if len(eig_files) == 0:
        raise ValueError(f"No eig_data JSON files found in {artifacts_dir}")

    # Sort by filename (most recent first)
    eig_files.sort(key=lambda x: os.path.basename(x), reverse=True)

    for json_path in eig_files:
        try:
            with open(json_path, "r") as f:
                data = json.load(f)

            status = data.get("status")
            if status != "complete":
                continue

            if eval_step is not None:
                step_str = (
                    f"step_{eval_step}"
                    if not str(eval_step).startswith("step_")
                    else str(eval_step)
                )
                if step_str not in data:
                    continue

            if eig_kind == "variable" and not _eig_data_has_variable_eigs(data, eval_step):
                continue
            if eig_kind == "marginal" and not _eig_data_has_marginal_eigs(data, eval_step):
                continue

            return json_path, data

        except Exception as e:
            print(f"Warning: Error loading {json_path}: {e}, skipping...")
            continue

    kind_suffix = f" with {eig_kind} EIG data" if eig_kind != "any" else ""
    if eval_step is not None:
        raise ValueError(
            f"No completed eig_data files with step {eval_step}{kind_suffix} found in {artifacts_dir}"
        )
    raise ValueError(f"No completed eig_data files{kind_suffix} found in {artifacts_dir}")


def resolve_eig_step(eig_data, eval_step):
    """Resolve ``eval_step`` to ``(step_int, 'step_N')``: the latest eig_data step <= ``eval_step``
    (the latest step overall when ``eval_step`` is None)."""
    step_ints = sorted(int(k.split("_")[1]) for k in eig_data if k.startswith("step_"))
    if not step_ints:
        raise ValueError("No step_* keys in eig_data")
    if eval_step is None:
        return step_ints[-1], f"step_{step_ints[-1]}"
    eval_step_int = int(str(eval_step).removeprefix("step_"))
    available = [s for s in step_ints if s <= eval_step_int]
    if not available:
        raise ValueError(
            f"No eig_data steps <= requested step {eval_step_int} (have {step_ints})"
        )
    return available[-1], f"step_{available[-1]}"


def nominal_value(eig_data, block, legacy_block, key="eigs_avg"):
    """The nominal design's entry of the per-design array ``block[key]``, or None.

    ``block`` is any per-design section: ``step['variable']``, its ``grid``
    sub-block, or ``step['marginal'][subset]``. Current eig_data locate the nominal
    row of the pool by the top-level ``nominal_index`` (None when the experiment
    has no nominal or eval ran with --exclude-nominal). Files written before the
    nominal design joined the pool instead keep a scalar, sometimes a 1-element
    list, under ``key`` of a sibling ``nominal`` block, passed as ``legacy_block``;
    this is the one reader of that format.
    """
    idx = eig_data.get("nominal_index")
    if idx is not None:
        values = (block or {}).get(key)
        return None if values is None else float(values[idx])
    val = (legacy_block or {}).get(key)
    if isinstance(val, list):
        val = val[0] if val else None
    return None if val is None else float(val)


def added_nominal_row(eig_data):
    """Row eval added to the configured pool for the nominal design, or None.

    Cross-run comparisons delete it so evals line up with evals of the configured
    pool (older files, --exclude-nominal); nominal still shows as its EIG value.
    """
    return eig_data["nominal_index"] if eig_data.get("nominal_added") else None


def parse_eig_for_posterior(eig_data, eval_step=None, params=None):
    """Extract EIG and entropy summaries from eig_data for posterior sampling/plots."""
    _, step_str = resolve_eig_step(eig_data, eval_step)
    step_data = eig_data[step_str]
    variable_data = step_data.get('variable', {})
    legacy_nominal = step_data.get('nominal')

    input_designs = np.array(eig_data.get('input_designs', []))
    if input_designs.size == 0:
        raise ValueError("No input designs found in EIG data")

    eig_values = np.array(variable_data.get('eigs_avg', []))
    nominal_eig = nominal_value(eig_data, variable_data, legacy_nominal)
    nominal_prior_entropy = nominal_value(
        eig_data, variable_data, legacy_nominal, "prior_entropy_avg"
    )
    nominal_posterior_entropy = nominal_value(
        eig_data, variable_data, legacy_nominal, "posterior_entropy_avg"
    )
    prior_entropy_by_design = variable_data.get("prior_entropy_avg")
    posterior_entropy_by_design = variable_data.get("posterior_entropy_avg")
    if prior_entropy_by_design is not None:
        prior_entropy_by_design = np.asarray(prior_entropy_by_design, dtype=float)
    if posterior_entropy_by_design is not None:
        posterior_entropy_by_design = np.asarray(posterior_entropy_by_design, dtype=float)

    # Fall back to the marginal block when joint (variable) EIG was not computed.
    if eig_values.size == 0 and params is not None:
        subset_id = "+".join(list(params))
        marginal = step_data.get("marginal", {}).get(subset_id)
        if marginal is not None:
            eig_values = np.array(marginal.get("eigs_avg", []), dtype=float)
            nominal_eig = nominal_value(eig_data, marginal, marginal.get("nominal"))
            nominal_prior_entropy = None
            nominal_posterior_entropy = None
            prior_entropy_by_design = None
            posterior_entropy_by_design = None

    if eig_values.size == 0:
        raise ValueError("No EIG values found in EIG data")

    entropy_info = {
        "nominal_prior_entropy": nominal_prior_entropy,
        "nominal_posterior_entropy": nominal_posterior_entropy,
        "prior_entropy_by_design": prior_entropy_by_design,
        "posterior_entropy_by_design": posterior_entropy_by_design,
    }
    return input_designs, eig_values, nominal_eig, entropy_info


def nominal_grid_eig(eig_data: dict, step_key: str):
    """Nominal-design grid EIG from eig_data (e.g. merged NF+grid), or None if absent."""
    step_data = eig_data[step_key]
    return nominal_value(
        eig_data,
        step_data.get("variable", {}).get("grid"),
        step_data.get("nominal", {}).get("grid"),
    )


# ---------------------------------------------------------------------------
# Posterior sample npz bundles
# ---------------------------------------------------------------------------

POSTERIOR_SAMPLES_SCHEMA_VERSION = 1
POSTERIOR_SAMPLES_SUBDIR = "posterior_samples"
# Backward-compatible aliases
SCHEMA_VERSION = POSTERIOR_SAMPLES_SCHEMA_VERSION
DEFAULT_SUBDIR = POSTERIOR_SAMPLES_SUBDIR


def _meta_to_array(meta: dict) -> np.ndarray:
    """Encode meta dict as a 0-d unicode array (npz-safe, no pickle)."""
    return np.asarray(json.dumps(meta, sort_keys=True), dtype=np.str_)


def _meta_from_array(raw) -> dict:
    if isinstance(raw, np.ndarray):
        raw = raw.item() if raw.ndim == 0 else raw.tolist()
    return json.loads(str(raw))


def observations_to_numpy(data_samples, num_data_samples: int) -> np.ndarray:
    """Flatten observation tensor/array to shape ``(n_data, n_obs)``."""
    if hasattr(data_samples, "detach"):
        arr = data_samples.detach().cpu().numpy()
    else:
        arr = np.asarray(data_samples)
    return np.reshape(arr, (int(num_data_samples), -1))


def posterior_samples_dir(artifacts_dir: str, subdir: str = DEFAULT_SUBDIR) -> str:
    return os.path.join(artifacts_dir, subdir)


def make_posterior_samples_path(
    artifacts_dir: str,
    step: Optional[int] = None,
    timestamp: Optional[str] = None,
    subdir: str = DEFAULT_SUBDIR,
) -> str:
    """Build a timestamped npz path under ``artifacts/posterior_samples/``."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = posterior_samples_dir(artifacts_dir, subdir=subdir)
    os.makedirs(out_dir, exist_ok=True)
    if step is not None:
        return os.path.join(out_dir, f"posterior_step{int(step)}_{timestamp}.npz")
    return os.path.join(out_dir, f"posterior_{timestamp}.npz")


def save_posterior_samples(
    path: str,
    *,
    theta: np.ndarray,
    y: np.ndarray,
    design: np.ndarray,
    series_names: list[str] | np.ndarray,
    param_names: list[str] | np.ndarray,
    meta: dict[str, Any],
    compress: bool = True,
) -> str:
    """
    Write one posterior-sample bundle (arrays + JSON meta) to ``path``.

    Array contract:
      theta:  (n_series, n_data, n_guide, n_params)
      y:      (n_series, n_data, n_obs)
      design: (n_series, n_design_dims)
    """
    theta = np.asarray(theta)
    y = np.asarray(y)
    design = np.asarray(design)
    series_names = np.asarray(list(series_names), dtype=np.str_)
    param_names = np.asarray(list(param_names), dtype=np.str_)

    if theta.ndim != 4:
        raise ValueError(f"theta must be 4-D (n_series, n_data, n_guide, n_params), got {theta.shape}")
    if y.ndim != 3:
        raise ValueError(f"y must be 3-D (n_series, n_data, n_obs), got {y.shape}")
    if design.ndim != 2:
        raise ValueError(f"design must be 2-D (n_series, n_design_dims), got {design.shape}")
    if theta.shape[0] != y.shape[0] or theta.shape[0] != design.shape[0]:
        raise ValueError(
            f"n_series mismatch: theta={theta.shape[0]}, y={y.shape[0]}, design={design.shape[0]}"
        )
    if theta.shape[1] != y.shape[1]:
        raise ValueError(f"n_data mismatch: theta={theta.shape[1]}, y={y.shape[1]}")
    if theta.shape[0] != series_names.shape[0]:
        raise ValueError("series_names length must match n_series")
    if theta.shape[-1] != param_names.shape[0]:
        raise ValueError("param_names length must match n_params")

    meta = dict(meta)
    meta.setdefault("schema_version", SCHEMA_VERSION)
    meta.setdefault("status", "complete")
    meta["param_names"] = param_names.tolist()
    meta["series_names"] = series_names.tolist()
    meta["shapes"] = {
        "theta": list(theta.shape),
        "y": list(y.shape),
        "design": list(design.shape),
    }

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if not path.endswith(".npz"):
        path = path + ".npz"

    saver = np.savez_compressed if compress else np.savez
    tmp_path = path + ".writing.npz"
    saver(
        tmp_path,
        theta=theta,
        y=y,
        design=design,
        series_names=series_names,
        param_names=param_names,
        meta=_meta_to_array(meta),
    )
    os.replace(tmp_path, path)
    return path


def read_posterior_samples_meta(path: str) -> dict:
    """Load only the meta JSON from an npz (lazy; does not load arrays)."""
    with np.load(path, allow_pickle=False) as z:
        if "meta" not in z.files:
            raise ValueError(f"No 'meta' key in {path}")
        return _meta_from_array(z["meta"])


def load_posterior_samples(path: str) -> dict[str, Any]:
    """
    Load a posterior-sample bundle.

    Returns dict with keys: path, meta, theta, y, design, series_names, param_names.
    """
    with np.load(path, allow_pickle=False) as z:
        required = ("theta", "y", "design", "series_names", "param_names", "meta")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f"Missing keys {missing} in {path}")
        return {
            "path": path,
            "meta": _meta_from_array(z["meta"]),
            "theta": np.asarray(z["theta"]),
            "y": np.asarray(z["y"]),
            "design": np.asarray(z["design"]),
            "series_names": np.asarray(z["series_names"]).astype(str),
            "param_names": np.asarray(z["param_names"]).astype(str),
        }


def _step_matches(meta: dict, step) -> bool:
    if step is None:
        return True
    meta_step = meta.get("step")
    if meta_step is None:
        return False
    try:
        return int(meta_step) == int(step)
    except (TypeError, ValueError):
        return str(meta_step) == str(step)


def _meta_has_series(meta: dict, require_series: Optional[Sequence[str]]) -> bool:
    if not require_series:
        return True
    return set(require_series) <= set(meta["series_names"])


def load_posterior_samples_file(
    artifacts_dir: str,
    step=None,
    *,
    status: str = "complete",
    subdir: str = DEFAULT_SUBDIR,
    path: Optional[str] = None,
    require_series: Optional[Sequence[str]] = None,
    generated_by: Optional[str] = None,
) -> dict[str, Any]:
    """
    Load the newest matching posterior-sample bundle under an artifacts dir.

    If ``path`` is given, load that file directly (still validates ``status``,
    ``step``, and ``require_series`` when set).
    Otherwise scan ``artifacts_dir/subdir/posterior*.npz``, prefer files whose meta
    matches ``step``, ``status``, ``generated_by`` (``Evaluator.run`` central
    bundles vs ``Evaluator.sample_posterior`` multi-y bundles), and contains every
    name in ``require_series``, newest by mtime.
    """
    if path is not None:
        bundle = load_posterior_samples(path)
        if status is not None and bundle["meta"].get("status") != status:
            raise ValueError(
                f"Posterior samples at {path} have status={bundle['meta'].get('status')!r}, "
                f"expected {status!r}"
            )
        if not _step_matches(bundle["meta"], step):
            raise ValueError(
                f"Posterior samples at {path} have step={bundle['meta'].get('step')!r}, "
                f"expected {step!r}"
            )
        if not _meta_has_series(bundle["meta"], require_series):
            raise ValueError(
                f"Posterior samples at {path} have series {bundle['meta']['series_names']}, "
                f"expected to include {list(require_series)}"
            )
        return bundle

    search_dir = posterior_samples_dir(artifacts_dir, subdir=subdir)
    patterns = [
        os.path.join(search_dir, "posterior_step*_*.npz"),
        os.path.join(search_dir, "posterior_*.npz"),
        os.path.join(artifacts_dir, "posterior_*.npz"),
    ]
    candidates: list[str] = []
    seen = set()
    for pattern in patterns:
        for p in glob.glob(pattern):
            if p not in seen:
                seen.add(p)
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"No posterior_*.npz files found under {search_dir} (or {artifacts_dir})"
        )

    matches: list[tuple[float, str, dict]] = []
    for p in candidates:
        try:
            meta = read_posterior_samples_meta(p)
        except Exception:
            continue
        if status is not None and meta.get("status") != status:
            continue
        if not _step_matches(meta, step):
            continue
        if not _meta_has_series(meta, require_series):
            continue
        if generated_by is not None and meta.get("generated_by") != generated_by:
            continue
        matches.append((os.path.getmtime(p), p, meta))

    if not matches:
        step_msg = f" for step={step}" if step is not None else ""
        series_msg = (
            f" containing series {list(require_series)}" if require_series else ""
        )
        source_msg = f" from {generated_by}" if generated_by is not None else ""
        raise FileNotFoundError(
            f"No {status!r} posterior sample files{source_msg}{step_msg}{series_msg} "
            f"under {search_dir}"
        )

    matches.sort(key=lambda t: t[0], reverse=True)
    return load_posterior_samples(matches[0][1])
