"""Empirical SED prior: MLflow artifacts, GPU pool, log-density, and sampling."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import yaml

from bedcosmo.prior_flow import SPACE_GAUSSIANIZED, SPACE_NATIVE, PriorFlow

from .fit_sed_prior_kde import load_sed_prior_kde, sample_sed_prior
from .paths import (
    EMPIRICAL_PRIOR_ROOT_DIR,
    JOINT_SPLINE_PRIOR_FILENAME,
    SED_PRIOR_KDE_GAUSSIANIZED_FILENAME,
    SED_PRIOR_KDE_NATIVE_FILENAME,
    TEMPLATE_BANK_SUBDIR,
    get_prior_build_dir,
    get_scratch_root,
)
from .provenance import template_settings_from_artifact

EMPIRICAL_ARTIFACT_DIR = "empirical"
SED_PRIOR_KDE_FILENAMES = {
    "native": SED_PRIOR_KDE_NATIVE_FILENAME,
    "gaussianized": SED_PRIOR_KDE_GAUSSIANIZED_FILENAME,
}
SED_PRIOR_FLOW_FILENAMES = {
    SPACE_NATIVE: "ilr_flow_native.pt",
    SPACE_GAUSSIANIZED: "ilr_flow_gaussianized.pt",
}

PRIOR_SOURCE_KDE = "kde"
PRIOR_SOURCE_FLOW = "flow"
VALID_PRIOR_SOURCES = (PRIOR_SOURCE_KDE, PRIOR_SOURCE_FLOW, "joint_pattern_flow")


def normalize_prior_source(value: Any) -> str:
    """Validate the KDE, ILR-flow or joint-pattern-flow density backend.

    An absent / null / empty value defaults to ``'kde'``; any other unrecognized
    value (e.g. a typo) is a loud ``ValueError`` rather than a silent KDE fallback.
    """
    if value is None:
        return PRIOR_SOURCE_KDE
    s = str(value).strip().lower()
    if s in ("", "null", "none"):
        return PRIOR_SOURCE_KDE
    if s not in VALID_PRIOR_SOURCES:
        raise ValueError(
            f"density_type must be one of {VALID_PRIOR_SOURCES} (or null for the "
            f"default 'kde'); got {value!r}."
        )
    return s


def config_density_type(prior_args: dict[str, Any] | None) -> Any:
    """Read the density backend from prior_args.

    Prefer ``density_type``; accept legacy ``source`` / ``prior_source``.
    """
    if not prior_args:
        return None
    if "density_type" in prior_args:
        return prior_args.get("density_type")
    if "source" in prior_args:
        return prior_args.get("source")
    return prior_args.get("prior_source")


def canonicalize_density_type(prior_args: dict[str, Any] | None) -> dict[str, Any]:
    """Rewrite legacy ``source`` / ``prior_source`` to ``density_type``."""
    out = dict(prior_args or {})
    if "density_type" in out:
        out.pop("source", None)
        out.pop("prior_source", None)
    elif "source" in out:
        out["density_type"] = out.pop("source")
        out.pop("prior_source", None)
    elif "prior_source" in out:
        out["density_type"] = out.pop("prior_source")
    return out


def _is_null_path(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
        return True
    return False


def sed_prior_kde_artifact_path(
    artifacts_dir: str | Path,
    space: str = "native",
) -> Path:
    """Frozen KDE path inside a run's MLflow artifacts (``native`` or ``gaussianized``)."""
    try:
        filename = SED_PRIOR_KDE_FILENAMES[space]
    except KeyError as exc:
        raise ValueError(
            f"space must be one of {tuple(SED_PRIOR_KDE_FILENAMES)}; got {space!r}"
        ) from exc
    return Path(artifacts_dir) / EMPIRICAL_ARTIFACT_DIR / filename


def sed_prior_flow_artifact_path(artifacts_dir: str | Path, space: str) -> Path:
    """Frozen prior-flow ``.pt`` path (``space`` in native/gaussianized) in run artifacts."""
    return Path(artifacts_dir) / EMPIRICAL_ARTIFACT_DIR / SED_PRIOR_FLOW_FILENAMES[space]


def resolve_prior_dir(
    prior_args: dict[str, Any] | None = None,
    *,
    prior_dir: str | Path | None = None,
) -> Path:
    """Resolve the empirical prior build directory.

    Contains ``ilr_kde.joblib`` and, when ``density_type=flow``, the
    ``ilr_flow_*.pt`` files. When ``prior_args`` includes
    ``template_source``, that (plus optional ``reduced_templates``) selects the
    build. Otherwise ``null`` / omitted ``prior_dir`` → default scratch build
    (``$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12``).
    """
    raw = prior_dir
    if _is_null_path(raw) and prior_args:
        from .template_config import materialize_empirical_prior_args

        materialized = materialize_empirical_prior_args(prior_args)
        raw = materialized.get("prior_dir")
        if _is_null_path(raw):
            raw = prior_args.get("prior_dir")
    if _is_null_path(raw):
        return get_prior_build_dir()
    path = str(raw)
    if path.startswith("$SCRATCH/"):
        path = str(get_scratch_root() / path[len("$SCRATCH/") :])
    return Path(os.path.expandvars(os.path.expanduser(path))).resolve()


def resolve_runtime_prior_root(
    *,
    artifacts_dir: str | Path | None = None,
    prior_dir: str | Path | None = None,
) -> Path:
    """Directory that holds the empirical prior files for this run.

    Uses the frozen ``artifacts/empirical/`` tree when present. A missing file
    in that snapshot is an error when the selected density is loaded.
    Runs without a snapshot use ``prior_dir`` or the default scratch build.
    """
    if artifacts_dir is not None:
        frozen_root = Path(artifacts_dir) / EMPIRICAL_ARTIFACT_DIR
        if frozen_root.is_dir():
            return frozen_root.resolve()
    return resolve_prior_dir(prior_dir=prior_dir)


RELEASE_PRIORS = {
    "desi4": "5b502a4382148c0e5545755b5047f7432c538a967692846ac9a8ddc468f74bf2",
    "desi6": "093003b51561d4c349e6865cab8b655e2a720e908a4022eda7f4342aeb2d6777",
    "desi8": "75e85d7ece6842f87d40ea70c241f234164d9d4de036f55fe7b179a72c1e96cf",
}
PRIOR_RELEASE_URL = "https://github.com/ashandonay/bedcosmo/releases/download/empirical-priors-v1"


def download_release_prior(name: str) -> Path:
    """Download and verify a versioned prior into the scratch cache."""
    cache = get_prior_build_dir(f"{EMPIRICAL_PRIOR_ROOT_DIR}/.release-v1").resolve()
    root = cache / name
    if root.is_dir():
        return root
    cache.mkdir(parents=True, exist_ok=True)
    url = f"{PRIOR_RELEASE_URL}/{name}-v1.zip"
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        temporary = Path(temporary)
        archive_path = temporary / "prior.zip"
        print(
            f"Downloading empirical prior {name} from {url}\n"
            f"Prior cache destination: {root}",
            file=sys.stderr,
            flush=True,
        )
        urllib.request.urlretrieve(url, archive_path)
        digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        if digest != RELEASE_PRIORS[name]:
            raise ValueError(f"Checksum mismatch for empirical prior {name}")
        unpacked = temporary / "prior"
        unpacked.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                path = Path(entry.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid path in empirical prior archive: {entry.filename}")
            archive.extractall(unpacked)
        required = [
            unpacked / JOINT_SPLINE_PRIOR_FILENAME,
            unpacked / "joint_kde_fit.npz",
            unpacked / "build_provenance.json",
            unpacked / "templates" / f"{name}.param",
        ]
        if not all(path.is_file() for path in required):
            raise ValueError(f"Empirical prior archive {name} is incomplete")
        try:
            unpacked.rename(root)
        except OSError:
            # Another process cached it first: renaming onto a non-empty directory raises ENOTEMPTY.
            if not root.is_dir():
                raise
    return root


def named_empirical_prior_args(name: str, overrides: dict | None = None) -> dict:
    """Resolve a local fitted prior or a versioned release prior by name."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("--prior must be an empirical build name, such as desi8 or eazy6")
    root = get_prior_build_dir(f"{EMPIRICAL_PRIOR_ROOT_DIR}/{name}").resolve()
    if name in RELEASE_PRIORS and not any(
        (root / filename).is_file()
        for filename in (JOINT_SPLINE_PRIOR_FILENAME, SED_PRIOR_KDE_NATIVE_FILENAME)
    ):
        root = download_release_prior(name)
    config = root / "prior_args.yaml"
    args = yaml.safe_load(config.read_text()) if config.is_file() else None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError(f"{config} must contain a mapping")
    overrides = overrides or {}
    if {"prior_dir", "template_source", "reduced_templates", "source", "prior_source"} & overrides.keys():
        raise ValueError("--prior selects the build directory; use --prior-density-type to select its density")
    for key in ("template_source", "reduced_templates", "source", "prior_source"):
        args.pop(key, None)
    args.update(overrides)
    spline = root / JOINT_SPLINE_PRIOR_FILENAME
    kde = root / SED_PRIOR_KDE_NATIVE_FILENAME
    if not spline.is_file() and not kde.is_file():
        raise FileNotFoundError(
            f"No fitted empirical prior in {root}; run the empirical build_prior command first, "
            f"or use a prebuilt prior ({', '.join(RELEASE_PRIORS)})"
        )
    density = normalize_prior_source(
        overrides.get("density_type", "joint_pattern_flow" if spline.is_file() else PRIOR_SOURCE_KDE)
    )
    args.update(prior_dir=str(root), density_type=density)
    artifact_path = spline if density == "joint_pattern_flow" else kde
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Prior {name!r} has no {density} artifact at {artifact_path}")
    if density == "joint_pattern_flow":
        from .joint_prior_flow import JointPriorFlow

        flow = JointPriorFlow.load(spline)
        artifact = {"metadata": {"build_provenance": flow.metadata["build_provenance"]}}
    else:
        artifact = load_sed_prior_kde(kde)
    template = template_settings_from_artifact(artifact) or {}
    template_param = template.get("template_param")
    if template_param is not None:
        args.setdefault("template_param", template_param)
    if not args.get("template_param"):
        raise ValueError(f"No template bank recorded for {artifact_path}")
    provenance = artifact.get("metadata", {}).get("build_provenance") or {}
    flux_scale = provenance.get("coefficient_scale", {}).get("runtime_flux_unit_scale_cgs")
    if flux_scale is not None:
        args.setdefault("flux_unit_scale", flux_scale)
    if args.get("flux_unit_scale") is None:
        raise ValueError(f"No flux_unit_scale recorded for {artifact_path}; set it in {config.name}")
    return args


def snapshot_sed_prior(
    prior_args: dict[str, Any],
    artifacts_dir: str | Path,
    *,
    cosmo_exp: str = "num_visits",
    template_source: Any = None,
    reduced_templates: Any = None,
) -> dict[str, Any]:
    """Freeze the empirical prior into ``artifacts/empirical/``.

    ILR builds copy ``ilr_kde.joblib`` and ``templates/`` from
    ``prior_dir``. When
    ``density_type == 'flow'`` also copies ``ilr_flow_*.pt`` from the same
    directory. Resolves ``template_source`` / ``reduced_templates`` into
    ``prior_dir`` / ``template_param`` / ``parameters`` before copying.
    Joint-pattern builds copy their NF, KDE inputs, build provenance and bank.
    """
    if cosmo_exp != "num_visits" or not prior_args:
        return prior_args
    from .template_config import materialize_empirical_prior_args

    out = canonicalize_density_type(
        materialize_empirical_prior_args(
            prior_args,
            template_source=template_source,
            reduced_templates=reduced_templates,
        )
    )
    prior_root = resolve_prior_dir(out)
    if normalize_prior_source(config_density_type(out)) == "joint_pattern_flow":
        dest = Path(artifacts_dir) / EMPIRICAL_ARTIFACT_DIR
        dest.mkdir(parents=True, exist_ok=True)
        joint_root = prior_root / "joint_prior"
        if not joint_root.is_dir():
            joint_root = prior_root
        shutil.copy2(prior_root / JOINT_SPLINE_PRIOR_FILENAME, dest / JOINT_SPLINE_PRIOR_FILENAME)
        for name in ["joint_kde_fit.npz", "build_provenance.json"]:
            shutil.copy2(joint_root / name, dest / name)
        shutil.copytree(
            joint_root / TEMPLATE_BANK_SUBDIR, dest / TEMPLATE_BANK_SUBDIR, dirs_exist_ok=True
        )
        return out
    src = prior_root / SED_PRIOR_KDE_NATIVE_FILENAME
    if not src.is_file():
        raise FileNotFoundError(f"prior KDE not found: {src}")

    dest = sed_prior_kde_artifact_path(artifacts_dir, space="native")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)

    template_src = prior_root / TEMPLATE_BANK_SUBDIR
    if not template_src.is_dir():
        raise FileNotFoundError(f"prior template bank not found: {template_src}")
    template_param = template_src / str(out["template_param"])
    if not template_param.is_file():
        raise FileNotFoundError(f"prior template parameter file not found: {template_param}")
    shutil.copytree(
        template_src,
        dest.parent / TEMPLATE_BANK_SUBDIR,
        dirs_exist_ok=True,
    )

    # NOTE: ilr_kde_gaussianized.joblib is intentionally NOT snapshotted.
    # Runtime empirical entropy uses the trained native/gaussianized PriorFlows
    # (or the N(0,I) shortcut when density_type=kde); the offline gaussianized
    # KDE is diagnostic only.

    # density_type=flow: freeze the trained flow(s) from the same prior_dir.
    if normalize_prior_source(config_density_type(out)) == PRIOR_SOURCE_FLOW:
        _snapshot_sed_prior_flows(artifacts_dir, src_dir=src.parent)

    return out


def _snapshot_sed_prior_flows(
    artifacts_dir: str | Path,
    *,
    src_dir: Path,
) -> None:
    """Copy the native (+ gaussianized) prior-flow ``.pt`` into ``artifacts/empirical/``."""
    native_src = src_dir / SED_PRIOR_FLOW_FILENAMES[SPACE_NATIVE]
    if not native_src.is_file():
        raise FileNotFoundError(
            f"density_type='flow' but native flow not found: {native_src}. Train it with "
            "python -m bedcosmo.num_visits.empirical.train_sed_prior_flow --space both."
        )
    dest_dir = Path(artifacts_dir) / EMPIRICAL_ARTIFACT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in SED_PRIOR_FLOW_FILENAMES.values():
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dest_dir / name)


def copy_sed_prior_artifacts(
    src_artifacts_dir: str | Path,
    dest_artifacts_dir: str | Path,
) -> bool:
    """Copy ``artifacts/empirical/`` from one MLflow run to another."""
    src = Path(src_artifacts_dir) / EMPIRICAL_ARTIFACT_DIR
    if not src.is_dir():
        return False
    shutil.copytree(
        src,
        Path(dest_artifacts_dir) / EMPIRICAL_ARTIFACT_DIR,
        dirs_exist_ok=True,
    )
    return True


@dataclass
class EmpiricalPriorPool:
    """GPU tensor pool of prior draws plus feature metadata."""

    pool: torch.Tensor
    feature_names: list[str]
    n_templates: int
    bounds_min: torch.Tensor
    bounds_max: torch.Tensor


def build_gpu_prior_pool(
    artifact: dict[str, Any],
    pool_size: int,
    *,
    seed: int = 7,
    device: str | torch.device = "cpu",
    chunk_size: int = 10000,
) -> EmpiricalPriorPool:
    """
    Fill a pool by CPU KDE sampling, then upload to ``device`` for O(1) indexed draws.
    """
    if pool_size <= 0:
        raise ValueError("pool_size must be positive")
    device = torch.device(device)
    feature_names = list(artifact["feature_names"])
    n_templates = int(artifact["n_templates"])
    chunks = []
    remaining = pool_size
    chunk_seed = seed
    while remaining > 0:
        n = min(chunk_size, remaining)
        x = sample_sed_prior(artifact, n, seed=chunk_seed)
        chunks.append(x)
        remaining -= n
        chunk_seed = chunk_seed + 1
    x_all = np.vstack(chunks).astype(np.float64)
    pool = torch.tensor(x_all, device=device, dtype=torch.float64)
    bmin = artifact.get("feature_bounds_min")
    bmax = artifact.get("feature_bounds_max")
    if bmin is None or bmax is None:
        bmin = x_all.min(axis=0)
        bmax = x_all.max(axis=0)
    return EmpiricalPriorPool(
        pool=pool,
        feature_names=feature_names,
        n_templates=n_templates,
        bounds_min=torch.tensor(bmin, device=device, dtype=torch.float64),
        bounds_max=torch.tensor(bmax, device=device, dtype=torch.float64),
    )


def sample_prior_batch(
    prior_pool: EmpiricalPriorPool,
    n: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw ``n`` rows from the GPU pool; shape ``(n, n_features)``."""
    if n <= 0:
        raise ValueError("n must be positive")
    n_pool = prior_pool.pool.shape[0]
    idx = torch.randint(
        0,
        n_pool,
        (n,),
        device=prior_pool.pool.device,
        generator=generator,
    )
    return prior_pool.pool[idx]


def sample_prior_pool_unique(
    prior_pool: EmpiricalPriorPool,
    n: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw up to ``n`` unique pool rows without replacement."""
    if n <= 0:
        raise ValueError("n must be positive")
    n_pool = int(prior_pool.pool.shape[0])
    if n > n_pool:
        raise ValueError(f"Cannot draw {n} unique rows from pool of size {n_pool}")
    perm = torch.randperm(n_pool, device=prior_pool.pool.device, generator=generator)
    return prior_pool.pool[perm[:n]]


def score_kde_artifact(artifact: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Log p(x) under the sklearn KDE in artifact feature space (natural log).

    ``x`` must have shape ``(n, D)`` with columns ordered like
    ``artifact['feature_names']``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    feature_names = list(artifact["feature_names"])
    if arr.shape[1] != len(feature_names):
        raise ValueError(f"Expected {len(feature_names)} KDE features, got {arr.shape[1]}")
    kde = artifact["kde"]
    scaler = artifact["scaler"]
    x_scaled = scaler.transform(arr)
    return kde.score_samples(x_scaled).astype(np.float64, copy=False)


class EmpiricalSedPrior:
    """Empirical SED prior: KDE artifact + GPU sample pool, optional PriorFlows."""

    def __init__(
        self,
        artifact: dict[str, Any],
        pool: EmpiricalPriorPool,
        *,
        path: str | Path | None = None,
    ) -> None:
        self.artifact = artifact
        self.pool = pool
        self.path = str(path) if path is not None else None
        # "kde" draws the pool from the frozen KDE; "flow" rebuilds it from an
        # attached native PriorFlow (see build_pool_from_flow) and scores entropy
        # with the same flow (native) / gaussianized_flow (transform_input).
        self.prior_source = "kde"
        # Trained PriorFlows (see bedcosmo.prior_flow.PriorFlow): native_flow models the
        # native/ILR density; gaussianized_flow models the NF-coordinate density.
        self.native_flow: Any | None = None
        self.gaussianized_flow: Any | None = None
        self.feature_names = list(artifact["feature_names"])
        self.n_templates = int(artifact["n_templates"])
        self.parameterization = artifact.get("parameterization", "weights")

    @classmethod
    def from_joint_path(cls, path, *, pool_size, pool_seed=7, device="cpu"):
        """Load the pattern-preserving NF and populate physical coefficient rows."""
        from .joint_prior_flow import JointPriorFlow

        if pool_size <= 0:
            raise ValueError("pool_size must be positive")
        path = Path(path).resolve()
        flow = JointPriorFlow.load(path)
        names = flow.metadata["feature_names"]
        k = len(names) - 2
        rows = flow.sample(int(pool_size), seed=int(pool_seed))
        lower = np.r_[np.zeros(k), flow.metadata["lower"]]
        upper = np.r_[np.ones(k), flow.metadata["upper"]]
        pool = EmpiricalPriorPool(
            pool=torch.tensor(rows, device=device, dtype=torch.float64),
            feature_names=names,
            n_templates=k,
            bounds_min=torch.tensor(lower, device=device, dtype=torch.float64),
            bounds_max=torch.tensor(upper, device=device, dtype=torch.float64),
        )
        artifact = {
            "parameterization": "weights",
            "feature_names": names,
            "n_templates": k,
            "metadata": {"build_provenance": flow.metadata["build_provenance"]},
        }
        result = cls(artifact, pool, path=path)
        result.native_flow = flow
        result.prior_source = "flow"
        return result

    @classmethod
    def from_kde_path(
        cls,
        kde_path: str | Path,
        *,
        pool_size: int,
        pool_seed: int = 7,
        device: str | torch.device = "cpu",
    ) -> EmpiricalSedPrior:
        """Load a KDE joblib and build the GPU prior pool."""
        path = Path(os.path.expandvars(os.path.expanduser(str(kde_path)))).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"KDE artifact not found: {path}")
        artifact = load_sed_prior_kde(path)
        pool = build_gpu_prior_pool(
            artifact,
            int(pool_size),
            seed=int(pool_seed),
            device=device,
        )
        return cls(artifact, pool, path=path)

    def attach_flow(self, flow: Any) -> None:
        """Attach a trained ``PriorFlow``; dispatched on its ``space`` attribute.

        A ``native`` flow becomes the alternative estimator for :meth:`log_prob`
        (``use_flow=True``); a ``gaussianized`` flow for
        :meth:`log_prob_gaussianized_from_native`.
        """
        space = getattr(flow, "space", None)
        if space == SPACE_NATIVE:
            self.native_flow = flow
        elif space == SPACE_GAUSSIANIZED:
            self.gaussianized_flow = flow
        else:
            raise ValueError(f"PriorFlow has unknown space {space!r}")

    def attach_flow_from_path(self, path: str | Path) -> None:
        """Load a ``PriorFlow`` from ``path`` and attach it (see :meth:`attach_flow`)."""
        self.attach_flow(PriorFlow.load(path))

    def has_native_flow(self) -> bool:
        return self.native_flow is not None

    def has_gaussianized_flow(self) -> bool:
        return self.gaussianized_flow is not None

    def uses_flow_prior(self) -> bool:
        """True when the native flow (not the KDE) is the active prior."""
        return self.prior_source == "flow" and self.native_flow is not None

    def enable_flow_prior(
        self,
        pool_size: int,
        *,
        seed: int = 7,
        device: str | torch.device | None = None,
        flow_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        """Load PriorFlows from ``flow_dir`` (default: beside the KDE) and rebuild the pool.

        Requires ``ilr_flow_native.pt``. Attaches ``ilr_flow_gaussianized.pt``
        when present (needed for ``transform_input=True`` entropy). Returns the paths
        that were loaded.
        """
        if self.path is None and flow_dir is None:
            raise RuntimeError("enable_flow_prior needs flow_dir or a KDE path on the prior")
        root = Path(flow_dir).expanduser() if flow_dir is not None else Path(self.path).parent
        native_path = root / SED_PRIOR_FLOW_FILENAMES[SPACE_NATIVE]
        if not native_path.is_file():
            raise FileNotFoundError(
                f"density_type='flow' requires a native flow at {native_path}. Train it with "
                "python -m bedcosmo.num_visits.empirical.train_sed_prior_flow --space both."
            )
        self.attach_flow_from_path(native_path)
        if self.native_flow.dim != len(self.feature_names):
            raise ValueError(
                f"native flow dim {self.native_flow.dim} != "
                f"{len(self.feature_names)} KDE features; retrain the flow on this artifact."
            )
        loaded = {SPACE_NATIVE: native_path}
        gauss_path = root / SED_PRIOR_FLOW_FILENAMES[SPACE_GAUSSIANIZED]
        if gauss_path.is_file():
            self.attach_flow_from_path(gauss_path)
            loaded[SPACE_GAUSSIANIZED] = gauss_path
        self.build_pool_from_flow(int(pool_size), seed=int(seed), device=device)
        return loaded

    def build_pool_from_flow(
        self,
        pool_size: int,
        *,
        seed: int = 7,
        device: str | torch.device | None = None,
    ) -> None:
        """Replace the GPU pool with draws from the attached native flow.

        Mirrors :func:`build_gpu_prior_pool` but samples the native ``PriorFlow``
        instead of the KDE, and flips ``prior_source`` to ``"flow"`` so entropy is
        scored against the same flow that generated the pool.
        """
        if self.native_flow is None:
            raise RuntimeError(
                "build_pool_from_flow requires a native flow; call attach_flow() first."
            )
        if int(pool_size) <= 0:
            raise ValueError("pool_size must be positive")
        dev = torch.device(device) if device is not None else self.pool.pool.device
        x = self._sample_native_flow(int(pool_size), int(seed))
        bmin = self.artifact.get("feature_bounds_min")
        bmax = self.artifact.get("feature_bounds_max")
        if bmin is None or bmax is None:
            bmin = x.min(axis=0)
            bmax = x.max(axis=0)
        pool = torch.tensor(x, device=dev, dtype=torch.float64)
        self.pool = EmpiricalPriorPool(
            pool=pool,
            feature_names=list(self.pool.feature_names),
            n_templates=int(self.pool.n_templates),
            bounds_min=torch.tensor(bmin, device=dev, dtype=torch.float64),
            bounds_max=torch.tensor(bmax, device=dev, dtype=torch.float64),
        )
        self.prior_source = "flow"

    def _sample_native_flow(self, n: int, seed: int) -> np.ndarray:
        """``n`` native-flow rows, redrawn until inside the artifact's training support if it has one."""
        bmin = self.artifact.get("feature_bounds_min")
        bmax = self.artifact.get("feature_bounds_max")
        if bmin is None or bmax is None:
            return self.native_flow.sample(n, seed=seed).astype(np.float64)
        accepted: list[np.ndarray] = []
        n_accepted = 0
        attempt = 0
        while n_accepted < n and attempt < 100:
            remaining = n - n_accepted
            candidates = self.native_flow.sample(
                max(1024, 2 * remaining), seed=seed + attempt
            ).astype(np.float64)
            inside = np.all((candidates >= bmin) & (candidates <= bmax), axis=1)
            if np.any(inside):
                kept = candidates[inside][:remaining]
                accepted.append(kept)
                n_accepted += len(kept)
            attempt += 1
        if n_accepted < n:
            raise RuntimeError(
                "Could not draw enough native-flow samples inside the empirical "
                f"training support: accepted {n_accepted}/{n} after {attempt} batches"
            )
        return np.concatenate(accepted, axis=0)

    def log_prob_gaussianized_from_native(
        self,
        native_samples: torch.Tensor,
        transform_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        param_names: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Score the gaussianized prior at ``y = transform_fn(native_samples)``.

        ``transform_fn`` is typically ``params_to_unconstrained`` (the same
        gaussianizer used by the NF guide). ``log p(y)`` comes from
        ``gaussianized_flow`` directly (no Jacobian).
        """
        if self.gaussianized_flow is None:
            raise RuntimeError(
                "log_prob_gaussianized_from_native requires a gaussianized flow; "
                "call attach_flow() with space='gaussianized'."
            )
        flat = self._align_samples(native_samples, param_names)
        with torch.no_grad():
            y = transform_fn(flat)
        batch_shape = native_samples.shape[:-1]
        y_flat = y.reshape(-1, y.shape[-1])
        lp = self.gaussianized_flow.log_prob(y_flat.detach().cpu().numpy())
        return torch.as_tensor(lp, device=flat.device, dtype=torch.float64).reshape(batch_shape)

    def _align_samples(
        self,
        samples: torch.Tensor,
        param_names: Sequence[str] | None,
    ) -> torch.Tensor:
        """Reorder ``samples`` columns to ``feature_names`` when needed."""
        flat = samples.reshape(-1, samples.shape[-1])
        if param_names is None:
            if flat.shape[-1] != len(self.feature_names):
                raise ValueError(
                    f"Expected {len(self.feature_names)} parameters, " f"got {flat.shape[-1]}"
                )
            return flat
        if list(param_names) == self.feature_names:
            return flat
        idx = [param_names.index(n) for n in self.feature_names]
        return flat[:, idx]

    def log_prob(
        self,
        samples: torch.Tensor,
        *,
        param_names: Sequence[str] | None = None,
        chunk_size: int | None = None,
        use_flow: bool = False,
    ) -> torch.Tensor:
        """Joint log prior in physical space under the empirical KDE or flow (natural log).

        Args:
            samples: Physical parameter rows, shape ``(..., n_params)``.
            param_names: Names for each column of ``samples`` (defaults to
                ``feature_names`` order).
            chunk_size: Chunk size for sklearn ``score_samples`` calls.
            use_flow: If True, score with the attached ``native_flow``
                (:meth:`attach_flow`) instead of the KDE plug-in.
        """
        batch_shape = samples.shape[:-1]
        flat = self._align_samples(samples, param_names)

        total = flat.shape[0]
        if chunk_size is None:
            chunk_size = total
        chunk_size = max(1, min(int(chunk_size), total))

        log_prob_all = torch.empty(total, device=flat.device, dtype=torch.float64)
        if use_flow:
            if self.native_flow is None:
                raise RuntimeError(
                    "log_prob(use_flow=True) requires a native flow; call attach_flow()."
                )
            lp = self.native_flow.log_prob(flat.detach().cpu().numpy())
            log_prob_all = torch.as_tensor(lp, device=flat.device, dtype=torch.float64)
        else:
            with torch.no_grad():
                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)
                    chunk_np = flat[start:end].detach().cpu().numpy()
                    lp = score_kde_artifact(self.artifact, chunk_np)
                    log_prob_all[start:end] = torch.as_tensor(
                        lp, device=flat.device, dtype=torch.float64
                    )

        return log_prob_all.reshape(batch_shape)

    def sample_batch(
        self,
        n: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw ``n`` rows from the GPU pool; shape ``(n, n_features)``."""
        return sample_prior_batch(self.pool, n, generator=generator)

    def sample_unique(
        self,
        n: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw up to ``n`` unique pool rows without replacement."""
        return sample_prior_pool_unique(self.pool, n, generator=generator)

    def sample_fresh(self, n: int) -> torch.Tensor:
        """Draw ``n`` new rows from the prior itself rather than the pool; shape ``(n, n_features)``.

        The pool is a fixed set of rows that training reuses for speed. This samples the
        distribution the pool came from (joint spline, native flow or KDE), on the CPU. The
        seed comes from torch's global generator, whose state the draw leaves alone otherwise.
        """
        seed = int(torch.randint(2**31, ()))
        with torch.random.fork_rng(devices=[]):  # the flows seed the global generator
            if self.uses_flow_prior():
                rows = self._sample_native_flow(n, seed)
            else:
                rows = sample_sed_prior(self.artifact, n, seed=seed)
        return torch.tensor(rows, device=self.pool.pool.device, dtype=torch.float64)

    def rows_to_param_dict(
        self,
        rows: torch.Tensor,
        param_names: Sequence[str],
        sample_shape: tuple[int, ...],
    ) -> dict[str, torch.Tensor]:
        """Map feature rows to named parameter tensors with trailing dim 1."""
        col = {n: i for i, n in enumerate(self.feature_names)}
        out: dict[str, torch.Tensor] = {}
        flat = sample_shape if sample_shape else (rows.shape[0],)
        for name in param_names:
            if name not in col:
                raise KeyError(
                    f"Unknown empirical prior parameter '{name}'. "
                    f"Available: {self.feature_names}"
                )
            out[name] = rows[:, col[name]].reshape(*flat, 1)
        return out
