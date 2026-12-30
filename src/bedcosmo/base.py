"""
Base experiment class for bedcosmo experiments.

This module provides the BaseExperiment abstract base class that defines
the common interface and shared functionality for all experiment classes.
"""

import contextlib
import io
from abc import ABC, abstractmethod
from pathlib import Path

import getdist
import numpy as np
import pyro
from pyro import distributions as dist
from pyro.contrib.util import lexpand
import torch
from bedcosmo.transform import Bijector
from bedcosmo.custom_dist import EmpiricalPrior
from bedcosmo.profiling import profile_method
from bedcosmo.util import (
    GETDIST_SETTINGS,
    sample_guide,
)


def find_nominal_index(designs, nominal, atol=1e-5):
    """Row of ``designs`` (n_designs, design_dim) equal to ``nominal`` within ``atol``, or None."""
    designs = np.asarray(torch.as_tensor(designs).detach().cpu(), dtype=np.float64)
    nominal = np.asarray(torch.as_tensor(nominal).detach().cpu(), dtype=np.float64).reshape(-1)
    if designs.shape[1] != nominal.shape[0]:
        raise ValueError(
            f"Nominal design has {nominal.shape[0]} dimensions but the design pool has "
            f"{designs.shape[1]}."
        )
    matches = np.flatnonzero(np.all(np.abs(designs - nominal) <= atol, axis=1))
    return int(matches[0]) if matches.size else None


class BaseExperiment(ABC):
    """
    Abstract base class for all bedcosmo experiments.

    This class defines the common interface that all experiment classes
    must implement, as well as shared functionality for parameter
    transformations, sampling, and evaluation.

    Subclasses must implement:
        - __init__: Initialize experiment with configuration
        - init_designs: Initialize design space
        - init_prior: Initialize prior distributions
        - pyro_model: Define probabilistic model for inference
        - sample_parameters: Sample parameters from prior with constraints

    Subclasses may override:
        - params_to_unconstrained: Transform parameters to unconstrained space
        - params_from_unconstrained: Transform parameters from unconstrained space
        - get_guide_samples: Get samples from trained guide
        - get_nominal_samples: Get nominal/reference samples
        - sample_data: Sample synthetic data
        - sample_params_from_data_samples: Sample parameters given data

    Concrete methods (shared by all subclasses):
        - get_prior_samples: Get samples from prior (uses prior_flow if available)
        - apply_multipliers: Apply parameter multipliers to stacked parameter tensor

    Required attributes (set by subclass):
        - name: Experiment name (str)
        - device: Torch device
        - cosmo_params: List of cosmological parameter names
        - prior: Dictionary of prior distributions
        - latex_labels: List of LaTeX labels for parameters
        - observation_labels: List of observation names
        - context_dim: Dimension of context vector
        - nominal_context: Nominal context for guide sampling
        - transform_input: Whether to transform parameters to unconstrained space
        - central_params: dict mapping cosmological parameter names to reference
          values used for synthetic data (via central_val) and posterior plot markers,
          in reported units (``{name}_multiplier`` applied, like posterior samples)
        - central_val: tensor of central feature / observation values in context space

    Optional attributes:
        - nominal_design: (design_dim,) reference design, or None for an experiment
          without one. Evaluation folds it into the design pool via
          ``add_nominal_to_designs``.
    """

    nominal_design = None

    @abstractmethod
    def __init__(self, **kwargs):
        """
        Initialize experiment.

        Subclasses must set required attributes and call init_prior and init_designs.
        """
        raise NotImplementedError

    @abstractmethod
    def init_designs(self, **kwargs):
        """
        Initialize design space.

        Must set self.designs tensor with shape (n_designs, design_dim).
        """
        raise NotImplementedError

    @abstractmethod
    def init_prior(self, parameters, **kwargs):
        """
        Initialize prior distributions.

        Must return prior dictionary and set related attributes.
        """
        raise NotImplementedError

    @abstractmethod
    def pyro_model(self, design):
        """
        Pyro probabilistic model for inference.

        Args:
            design: Design tensor(s)

        Returns:
            Sampled observations
        """
        raise NotImplementedError

    @abstractmethod
    def sample_parameters(self, sample_shape, prior=None, **kwargs):
        """
        Sample valid parameters from prior.

        Must handle any parameter constraints specific to the experiment.

        Args:
            sample_shape: Shape of samples to draw
            prior: Optional prior dictionary (defaults to self.prior)
            **kwargs: Additional arguments

        Returns:
            Dictionary of parameter tensors
        """
        raise NotImplementedError

    def prior_log_prob(self, samples):
        """Log-density (nats) of the prior that ``sample_parameters`` draws from.

        ``bedcosmo.nmc`` weights a flow's draws by it, so unlike the densities recorded in the
        Pyro trace it must hold at any parameter values: ``samples`` is (..., n_params) in
        ``cosmo_params`` order and raw (pre-multiplier) units, the result (...), normalized, and
        -inf outside the prior's support.
        """
        raise NotImplementedError(f"prior_log_prob not implemented for {self._name}")

    def exact_prior_marginals(self, use_prior_flow=True):
        """Names whose ``sample_parameters`` marginal is exactly ``self.prior[name]``.

        The Bijector uses the analytic CDF for these and samples the rest. The
        default claims none; experiments whose sampler is known override it.
        """
        return set()

    def training_batch_stats(self, context):
        """Experiment-specific health metrics of one training batch, as {name: float}.

        ``context`` is the flow's conditioning input, shape (..., context_dim). The
        Trainer averages each value over ranks and logs it beside the loss. The default
        reports none.
        """
        return {}

    def prediction_stats(self):
        """Health of the likelihood's predictions since the last call, as {name: float}.

        ``bedcosmo.nmc`` reads it after scoring the designs, saves it in ``eig_data`` and logs
        each value to MLflow. The default reports none.
        """
        return {}

    @property
    def _name(self):
        """Experiment name."""
        return getattr(self, "name", self.__class__.__name__.lower())

    def add_nominal_to_designs(self):
        """Make the nominal design a member of ``self.designs``; return its row index.

        Returns None when the experiment has no nominal design. A missing nominal is
        appended as the last row, so the configured pool keeps its order. A
        ``designs_grid`` is rebuilt from the explicit points: its ``idx`` constraint
        admits exactly the pool, so an off-tick nominal adds no other cells (a new tick
        in an axis-product grid would, e.g. many new combinations under a sum budget).
        The grid enumerates cells in its own order; grid EIG maps them back by design.
        """
        if self.nominal_design is None:
            return None
        nominal_index = find_nominal_index(self.designs, self.nominal_design)
        if nominal_index is not None:
            return nominal_index
        nominal_row = torch.as_tensor(
            self.nominal_design, dtype=self.designs.dtype, device=self.designs.device
        ).reshape(1, -1)
        self.designs = torch.cat([self.designs, nominal_row], dim=0)
        if self.designs_grid is not None:
            self.designs_grid = self._build_design_grid(
                design_pts=self.designs, labels=list(self.designs_grid.names)
            )
        return len(self.designs) - 1

    def _build_design_grid(
        self,
        design_pts=None,
        labels=None,
        design_axes=None,
        constraint=None,
        full_shape=None,
    ):
        """
        Build a bed.grid.Grid for experiment designs.

        Exactly one input mode must be provided:
        1) Explicit points via design_pts (n_designs x design_dim)
        2) Axis definitions via design_axes, with optional Grid constraint
        """
        from bed.grid import Grid  # Local import to avoid hard dependency at import time.

        has_axes = design_axes is not None
        has_pts = design_pts is not None
        if has_axes == has_pts:
            raise ValueError("Provide exactly one of design_axes or design_pts.")

        if has_axes:
            axis_values = {}
            for raw_name, values in design_axes.items():
                name = str(raw_name)
                arr = np.asarray(values, dtype=np.float64).reshape(-1)
                if arr.size == 0:
                    raise ValueError(f"Design axis '{name}' is empty.")
                axis_values[name] = np.unique(arr)

            if constraint is None:
                return Grid(**axis_values)

            # A single-cell grid makes the constraint vacuous, and bed.Grid cannot
            # represent it: it squeezes the (1, ..., 1) mask to a 0-d array, which
            # jnp.nonzero rejects. Check the lone point here and drop the constraint.
            if all(len(v) == 1 for v in axis_values.values()):
                keep = np.asarray(constraint(**{n: np.asarray(v) for n, v in axis_values.items()}))
                if not np.all(keep > 0):
                    raise ValueError(
                        "The only design in the grid violates the design constraint: "
                        + ", ".join(f"{n}={v[0]:g}" for n, v in axis_values.items())
                    )
                return Grid(**axis_values)

            if full_shape is None:
                full_shape = tuple(len(v) for v in axis_values.values())
            return Grid(**axis_values, constraint=constraint, full_shape=tuple(full_shape))

        if torch.is_tensor(design_pts):
            points = design_pts.detach().cpu().numpy().astype(np.float64)
        else:
            points = np.asarray(design_pts, dtype=np.float64)

        if points.ndim != 2:
            raise ValueError(f"Design points must be 2D, got shape {points.shape}")

        n_rows, n_dim = points.shape
        if labels is None:
            labels = getattr(self, "design_labels", None)
        if labels is None or len(labels) != n_dim:
            labels = [f"d_{i}" for i in range(n_dim)]

        axis_names = []
        for label in labels:
            name = str(label)
            axis_names.append(name)

        axis_values = {}
        for j, name in enumerate(axis_names):
            axis_values[name] = np.unique(points[:, j])

        full_shape = tuple(len(axis_values[name]) for name in axis_names)
        cart_size = int(np.prod(full_shape))
        if cart_size == n_rows:
            return Grid(**axis_values)

        index_maps = [{float(v): i for i, v in enumerate(axis_values[name])} for name in axis_names]
        multi_idx = []
        for row in points:
            row_idx = []
            for j, val in enumerate(row):
                key = float(val)
                if key in index_maps[j]:
                    row_idx.append(index_maps[j][key])
                else:
                    candidates = axis_values[axis_names[j]]
                    row_idx.append(int(np.argmin(np.abs(candidates - key))))
            multi_idx.append(tuple(row_idx))
        multi_idx = np.array(multi_idx, dtype=int).T
        allowed_flat = np.unique(np.ravel_multi_index(multi_idx, full_shape))

        def _constraint(idx, **kwargs):
            return np.isin(idx, allowed_flat).astype(int)

        return Grid(**axis_values, constraint=_constraint, full_shape=full_shape)

    def _designs_from_grid(self, design_grid, device=None, dtype=torch.float64):
        """
        Convert a bed.grid.Grid of design axes into an (n_designs, design_dim) tensor.
        """
        if device is None:
            device = getattr(self, "device", "cpu")
        design_cols = []
        for name in design_grid.names:
            col = np.asarray(getattr(design_grid, name), dtype=np.float64).reshape(-1)
            design_cols.append(
                torch.as_tensor(col, dtype=dtype, device=device).reshape(-1, 1)
            )
        if design_cols:
            return torch.cat(design_cols, dim=1)
        return torch.empty((0, 0), dtype=dtype, device=device)

    # =========================================================================
    # Parameter Transformation Methods
    # =========================================================================

    def _init_input_transform_options(
        self,
        input_transform_type="marginal",
        joint_transform_shrinkage=1e-3,
        joint_transform_fit_path=None,
        joint_transform_fit_samples=None,
        flow_squash_params=None,
    ):
        """Store input-transform settings (per-param CDF vs joint empirical Gaussianizer)."""
        from bedcosmo.transform import _normalize_input_transform_type

        self.input_transform_type = _normalize_input_transform_type(
            str(input_transform_type)
        )
        self.joint_transform_shrinkage = float(joint_transform_shrinkage)
        self.joint_transform_fit_path = joint_transform_fit_path
        self.joint_transform_fit_samples = joint_transform_fit_samples
        self.flow_squash_params = flow_squash_params

    def get_joint_transform_fit_matrix(self, n_max: int) -> np.ndarray | None:
        """Optional override: return (N, D_c) physical samples for joint transform correlation fit."""
        return None

    def _init_target_params(self, target_params):
        """Resolve which cosmo_params the guide infers (default: all).

        ``target_params`` may be None, an empty list, or a list of param names
        (any order). None / [] / a list covering every cosmo_param -> the full
        set (current behavior). A strict subset trains a focused guide whose
        flow output dimension is ``len(target_params)``; the generative model
        still samples the full parameter vector, so the omitted params are
        marginalized by simulation.

        Sets ``self.target_params`` (always concrete), ``self.target_indices``
        (columns into the full cosmo_params-ordered sample tensor), and
        ``self.n_targets``. Subclasses call this once, after ``self.cosmo_params``
        and ``self.transform_input`` are set.
        """
        all_params = list(self.cosmo_params)
        if not target_params or set(target_params) == set(all_params):
            resolved = all_params
        else:
            unknown = [p for p in target_params if p not in all_params]
            if unknown:
                raise ValueError(
                    f"target_params {unknown} not in cosmo_params {all_params}"
                )
            resolved = list(target_params)

        self.target_params = resolved
        self.target_indices = [all_params.index(p) for p in resolved]
        self.n_targets = len(self.target_indices)

        # A strict subset needs transform_input=False: the joint whitening
        # transform mixes all params, so a post-transform column is not a
        # function of its param alone and a subset guide would be incoherent.
        if self.n_targets < len(all_params) and getattr(self, "transform_input", False):
            raise ValueError(
                "target_params subset requires transform_input=False "
                "(the joint whitening transform entangles all parameters, so a "
                f"subset guide over {resolved} is not well defined). "
                "Set transform_input: false for focused-target runs."
            )

    def _uses_joint_transform(self) -> bool:
        return (
            getattr(self, "transform_input", False)
            and getattr(self, "input_transform_type", "marginal") == "joint"
        )

    def _joint_transform_param_names(self) -> list[str]:
        return list(self.cosmo_params)

    def _joint_transform_param_indices(self) -> list[int]:
        names = self._joint_transform_param_names()
        return [self.cosmo_params.index(n) for n in names]

    def _flow_squash_param_names(self) -> set[str]:
        explicit = getattr(self, "flow_squash_params", None)
        if explicit is not None:
            return set(explicit)
        return {n for n in self.cosmo_params if n.startswith("f")}

    def _resolve_joint_transform_fit_matrix(self, n_max: int) -> np.ndarray:
        """Physical samples (N, D_c) for fitting the joint empirical Gaussianizer."""
        names = self._joint_transform_param_names()
        dc = len(names)

        custom = self.get_joint_transform_fit_matrix(n_max)
        if custom is not None:
            x = np.asarray(custom, dtype=np.float64)
            if x.shape[-1] != dc:
                raise ValueError(
                    f"get_joint_transform_fit_matrix expected {dc} columns, got {x.shape[-1]}"
                )
            if len(x) > n_max:
                rng = np.random.default_rng(0)
                x = x[rng.choice(len(x), size=n_max, replace=False)]
            return x

        fit_path = getattr(self, "joint_transform_fit_path", None)
        if fit_path is not None:
            return self._load_joint_transform_fit_path(fit_path, n_max, dc)

        n_draw = getattr(self, "joint_transform_fit_samples", None)
        if n_draw is None:
            n_draw = n_max
        n_draw = int(min(n_draw, n_max))

        with pyro.plate_stack("plate", (n_draw,)):
            drawn = self.sample_parameters((n_draw,), use_prior_flow=True)
        cols = [
            drawn[name].detach().cpu().numpy().reshape(-1)
            for name in names
        ]
        return np.column_stack(cols)

    @staticmethod
    def _load_joint_transform_fit_path(path, n_max: int, n_cols: int) -> np.ndarray:
        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"joint_transform_fit_path not found: {p}")
        if p.suffix == ".npz":
            data = np.load(p)
            if "x" in data:
                x = np.asarray(data["x"], dtype=np.float64)
            else:
                key = list(data.files)[0]
                x = np.asarray(data[key], dtype=np.float64)
        else:
            x = np.asarray(np.load(p), dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != n_cols:
            raise ValueError(
                f"joint_transform_fit_path array must be (N, {n_cols}), got {x.shape}"
            )
        if len(x) > n_max:
            rng = np.random.default_rng(0)
            x = x[rng.choice(len(x), size=n_max, replace=False)]
        return x

    def _init_param_bijector(
        self,
        bijector_state=None,
        cdf_bins=5000,
        cdf_samples=int(1e7),
    ):
        """
        Build self.param_bijector, only when self.transform_input is set.

        Resolution order for the loaded state:
            1. The `bijector_state` argument (e.g. resume training).
            2. self.prior_flow_metadata['bijector_state'] when a prior_flow
               is being used as the prior -- the saved bijector matches the
               flow that produced the samples, so reusing it avoids a
               train/sample distribution mismatch.
            3. Otherwise, build a fresh bijector by sampling.

        When a state is loaded the bijector is constructed in skip_sampling
        mode to avoid re-running the expensive empirical-CDF sampling.
        """
        # 1. Build self.param_bijector if the current experiment uses transforms.
        if getattr(self, "transform_input", False):
            source = "checkpoint"
            if bijector_state is None:
                metadata = getattr(self, "prior_flow_metadata", None)
                if metadata is not None:
                    pf_state = metadata.get("bijector_state")
                    if pf_state is not None:
                        bijector_state = pf_state
                        source = "prior_flow"

            skip = bijector_state is not None
            if self._uses_joint_transform():
                bijector_keys = list(self._joint_transform_param_names())
            else:
                bijector_keys = None
            self.param_bijector = Bijector(
                self,
                cdf_bins=cdf_bins,
                cdf_samples=cdf_samples,
                skip_sampling=skip,
                param_keys=bijector_keys,
            )
            if bijector_state is not None:
                if getattr(self, "global_rank", 0) == 0:
                    print(f"Restoring bijector state from {source}.")
                self.param_bijector.set_state(bijector_state, device=self.device)

            if self._uses_joint_transform() and not self.param_bijector.uses_joint_gaussianizer():
                n_fit = int(
                    getattr(self, "joint_transform_fit_samples", None) or cdf_samples
                )
                n_fit = min(n_fit, 50_000)
                x_fit = self._resolve_joint_transform_fit_matrix(n_fit)
                if getattr(self, "global_rank", 0) == 0:
                    print(
                        f"Fitting joint empirical Gaussianizer on {x_fit.shape[0]} samples, "
                        f"D_c={x_fit.shape[1]} ({', '.join(self._joint_transform_param_names())})."
                    )
                self.param_bijector.fit_joint_gaussianizer(
                    x_fit,
                    param_names=self._joint_transform_param_names(),
                    param_indices=self._joint_transform_param_indices(),
                    shrinkage=getattr(self, "joint_transform_shrinkage", 1e-3),
                    max_rows=50_000,
                    device=self.device,
                )

        # Build self.prior_flow_bijector if the prior_flow was trained with
        # transform_input=True. The prior_flow's log_prob lives in *its* training
        # space, which uses *its* bijector -- not necessarily the current
        # experiment's. Keeping it as a separate object lets the EIG code apply
        # symmetric change-of-variables (T_pf to theta to T_cur) without
        # assuming the two bijectors agree.
        metadata = getattr(self, "prior_flow_metadata", None)
        if metadata is not None and metadata.get("transform_input", False):
            pf_state = metadata.get("bijector_state")
            if pf_state is None:
                raise RuntimeError(
                    "prior_flow was trained with transform_input=True but its "
                    "checkpoint did not include a bijector_state. The prior_flow "
                    "log_prob cannot be evaluated against an unknown bijector. "
                    "Re-export the prior_flow checkpoint with bijector_state."
                )
            self.prior_flow_bijector = Bijector(
                self,
                cdf_bins=cdf_bins,
                cdf_samples=cdf_samples,
                skip_sampling=True,
            )
            self.prior_flow_bijector.set_state(pf_state, device=self.device)
            if getattr(self, "global_rank", 0) == 0:
                print("Built prior_flow_bijector from prior_flow checkpoint state.")

    def get_central_param(self, name, default=None):
        """Return a central reference value for a cosmological parameter, if set."""
        if not hasattr(self, "central_params"):
            return default
        return self.central_params.get(name, default)

    def _bijector_param_names(self) -> set[str]:
        """Parameters that use marginal CDF bijector (per-dimension, not joint transform block).

        Not gated on transform_input: callers decide whether a bijector applies
        (the prior flow's applies even when this experiment's does not).
        """
        if self._uses_joint_transform():
            joint_transform = set(self._joint_transform_param_names())
            return set(self.cosmo_params) - joint_transform
        return set(self.cosmo_params)

    def _joint_transform_param_name_set(self) -> set[str]:
        if not self._uses_joint_transform():
            return set()
        return set(self._joint_transform_param_names())

    def _squash_logit_for_flow(self, x: torch.Tensor) -> torch.Tensor:
        """Bounded tanh map for logit coords left in physical space for the NF."""
        h = float(getattr(self, "logit_flow_scale", 8.0))
        return h * torch.tanh(x / h)

    def _unsquash_logit_for_flow(self, y: torch.Tensor) -> torch.Tensor:
        h = float(getattr(self, "logit_flow_scale", 8.0))
        return h * torch.atanh(torch.clamp(y / h, -1.0 + 1e-6, 1.0 - 1e-6))

    def _transform_log_abs_det_flat(self, bijector, samples: torch.Tensor) -> torch.Tensor:
        """log|det dT/dx| for physical -> NF input; flattened batch dimension."""
        flat = samples.reshape(-1, samples.shape[-1])
        n = flat.shape[0]
        if bijector.uses_joint_gaussianizer():
            log_det = bijector.joint_log_abs_det_jacobian(flat)
            for name in self._bijector_param_names():
                idx = self.cosmo_params.index(name)
                log_det = log_det + bijector.log_abs_det_jacobian(
                    flat[:, idx : idx + 1], name
                ).reshape(n)
            return log_det
        log_det = flat.new_zeros(n)
        for i, name in enumerate(self.cosmo_params):
            if name in self._bijector_param_names():
                log_det = log_det + bijector.log_abs_det_jacobian(
                    flat[:, i : i + 1], name
                ).reshape(n)
        return log_det

    @profile_method
    def params_to_unconstrained(self, params, bijector_class=None):
        """
        Transform parameters from physical space to unconstrained R^D.

        Iterates self.cosmo_params and transforms each via the bijector keyed by
        the parameter's name. Position in cosmo_params is used as the tensor index.

        Args:
            params: Parameter tensor with shape (..., D)
            bijector_class: Optional bijector to use. Defaults to self.param_bijector,
                or the identity when transform_input is False.

        Returns:
            Unconstrained parameter tensor with same shape
        """
        # An explicit bijector (e.g. the prior flow's) applies regardless of
        # this experiment's own transform_input.
        if bijector_class is None:
            if not getattr(self, "transform_input", False):
                return params
            bijector_class = self.param_bijector

        D = len(self.cosmo_params)
        assert params.shape[-1] == D, f"Expected last dim {D}, got {params.shape[-1]}"
        y = params.clone()

        if bijector_class.uses_joint_gaussianizer():
            y = bijector_class.prior_to_gaussian_joint(params)
            bijector_names = self._bijector_param_names()
            squash = self._flow_squash_param_names()
            for i, param_name in enumerate(self.cosmo_params):
                if param_name in self._joint_transform_param_name_set():
                    continue
                sl = slice(i, i + 1)
                if param_name in bijector_names:
                    y[..., sl] = bijector_class.prior_to_gaussian(
                        params[..., sl], param_name
                    )
                elif param_name in squash:
                    y[..., sl] = self._squash_logit_for_flow(params[..., sl])
            return y

        bijector_names = self._bijector_param_names()
        squash = self._flow_squash_param_names()
        for i, param_name in enumerate(self.cosmo_params):
            sl = slice(i, i + 1)
            if param_name in bijector_names:
                y[..., sl] = bijector_class.prior_to_gaussian(params[..., sl], param_name)
            elif param_name in squash:
                y[..., sl] = self._squash_logit_for_flow(params[..., sl])
            else:
                y[..., sl] = params[..., sl]

        return y

    @profile_method
    def params_from_unconstrained(self, y, bijector_class=None):
        """
        Transform parameters from unconstrained R^D to physical space.

        Iterates self.cosmo_params and transforms each via the bijector keyed by
        the parameter's name. Position in cosmo_params is used as the tensor index.

        Args:
            y: Unconstrained parameter tensor with shape (..., D)
            bijector_class: Optional bijector to use. Defaults to self.param_bijector,
                or the identity when transform_input is False.

        Returns:
            Physical parameter tensor with same shape
        """
        # An explicit bijector (e.g. the prior flow's) applies regardless of
        # this experiment's own transform_input.
        if bijector_class is None:
            if not getattr(self, "transform_input", False):
                return y
            bijector_class = self.param_bijector

        D = len(self.cosmo_params)
        assert y.shape[-1] == D, f"Expected last dim {D}, got {y.shape[-1]}"
        x = y.clone()

        if bijector_class.uses_joint_gaussianizer():
            x = bijector_class.gaussian_to_prior_joint(y)
            bijector_names = self._bijector_param_names()
            squash = self._flow_squash_param_names()
            for i, param_name in enumerate(self.cosmo_params):
                if param_name in self._joint_transform_param_name_set():
                    continue
                sl = slice(i, i + 1)
                if param_name in bijector_names:
                    x[..., sl] = bijector_class.gaussian_to_prior(y[..., sl], param_name)
                elif param_name in squash:
                    x[..., sl] = self._unsquash_logit_for_flow(y[..., sl])
            return x

        bijector_names = self._bijector_param_names()
        squash = self._flow_squash_param_names()
        for i, param_name in enumerate(self.cosmo_params):
            sl = slice(i, i + 1)
            if param_name in bijector_names:
                x[..., sl] = bijector_class.gaussian_to_prior(y[..., sl], param_name)
            elif param_name in squash:
                x[..., sl] = self._unsquash_logit_for_flow(y[..., sl])
            else:
                x[..., sl] = y[..., sl]

        return x

    def _sanitize_physical_samples(self, param_samples: torch.Tensor) -> torch.Tensor:
        """Clamp empirical-prior parameters and replace non-finite values for plotting.

        Presentation only. Every out-of-bounds row is mapped onto the *same*
        bound value, which is fatal for neighbor-based estimators: ``k + 1``
        identical rows make the k-NN distance exactly zero. Estimator paths must
        use :meth:`_physical_samples_valid_mask` and drop the offending rows
        instead of clamping them.
        """
        if not getattr(self, "prior", None):
            return param_samples
        x = param_samples.clone()
        for i, param_name in enumerate(self.cosmo_params):
            prior_dist = self.prior.get(param_name)
            if not isinstance(prior_dist, EmpiricalPrior):
                continue
            sl = slice(i, i + 1)
            col = torch.clamp(x[..., sl], prior_dist.low, prior_dist.high)
            mid = 0.5 * (prior_dist.low + prior_dist.high)
            col = torch.where(torch.isfinite(col), col, mid)
            x[..., sl] = col
        return x

    def _physical_samples_valid_mask(self, param_samples: torch.Tensor) -> torch.Tensor:
        """Element-wise mask of usable physical samples; shape matches the input.

        The estimator-safe counterpart to :meth:`_sanitize_physical_samples`: an
        entry is ``True`` when it is finite and, for ``EmpiricalPrior``
        parameters, inside the prior's support. Callers reduce over the columns
        they care about (``mask[..., idx].all(-1)``) and drop the failing rows,
        so a draw is never silently relocated onto a bound.
        """
        valid = torch.isfinite(param_samples)
        if not getattr(self, "prior", None):
            return valid
        for i, param_name in enumerate(self.cosmo_params):
            prior_dist = self.prior.get(param_name)
            if not isinstance(prior_dist, EmpiricalPrior):
                continue
            col = param_samples[..., i]
            valid[..., i] &= (col >= prior_dist.low) & (col <= prior_dist.high)
        return valid

    # =========================================================================
    # Sampling Methods
    # =========================================================================

    @profile_method
    def get_guide_samples(
        self,
        guide,
        context=None,
        num_samples=5000,
        params=None,
        transform_output=True,
    ):
        """
        Sample parameters from the guide (variational distribution).

        Args:
            guide: Trained guide/normalizing flow
            context: Context tensor (defaults to self.nominal_context)
            num_samples: Number of samples to draw
            params: Optional list of parameter names to return (defaults to all)
            transform_output: Whether to transform from unconstrained to physical space

        Returns:
            getdist.MCSamples object with parameter samples
        """
        if context is None:
            context = self.nominal_context

        param_samples = sample_guide(guide, context.squeeze(), num_samples)

        # The guide outputs one column per inferred (target) param, in
        # target_params order. For a default run this is all cosmo_params; for a
        # focused-target guide it is the subset. Map columns accordingly so
        # multipliers/names/labels align with the actual guide output.
        n_targets = getattr(self, "n_targets", len(self.cosmo_params))
        if n_targets < len(self.cosmo_params):
            guide_params = list(self.target_params)
            guide_indices = list(self.target_indices)  # positions in cosmo_params
        else:
            guide_params = list(self.cosmo_params)
            guide_indices = list(range(len(self.cosmo_params)))

        # Transform if needed (skipped for focused runs, which use transform_input=False)
        if getattr(self, "transform_input", False) and not getattr(self, "internal_prior_transform", False) and transform_output:
            param_samples = self.params_from_unconstrained(param_samples)
            param_samples = self._sanitize_physical_samples(param_samples)

        # Apply multipliers per guide column (keyed by the column's param name).
        for j, pname in enumerate(guide_params):
            multiplier = getattr(self, f"{pname}_multiplier", None)
            if multiplier is not None:
                param_samples[..., j] *= multiplier

        # Filter parameters if requested
        if params is None:
            names = guide_params
            labels = [self.latex_labels[i] for i in guide_indices]
        else:
            sel = [j for j, pname in enumerate(guide_params) if pname in params]
            param_samples = param_samples[:, sel]
            names = [guide_params[j] for j in sel]
            labels = [self.latex_labels[guide_indices[j]] for j in sel]

        # Add tiny noise to constant columns to prevent getdist from excluding them
        for i in range(param_samples.shape[1]):
            col = param_samples[:, i]
            if torch.all(col == col[0]):
                if getattr(self, "global_rank", 0) == 0:
                    print(f"Column {i} ({names[i]}) is constant with value {col[0]}, adding tiny noise")
                noise_scale = abs(col[0]) * 1e-10 if col[0] != 0 else 1e-10
                param_samples[:, i] = col + torch.randn_like(col) * noise_scale

        with contextlib.redirect_stdout(io.StringIO()):
            param_samples_gd = getdist.MCSamples(
                samples=param_samples.cpu().numpy(),
                names=names,
                labels=labels,
                settings=GETDIST_SETTINGS,
            )

        return param_samples_gd

    def apply_multipliers(self, param_samples):
        """
        Apply parameter multipliers to a stacked parameter tensor.

        Checks for {param_name}_multiplier attributes (set by init_prior from YAML config).

        Args:
            param_samples: Tensor with shape (..., n_params) ordered by self.cosmo_params

        Returns:
            The same tensor with multipliers applied in-place
        """
        for i, param_name in enumerate(self.cosmo_params):
            multiplier = getattr(self, f"{param_name}_multiplier", None)
            if multiplier is not None:
                param_samples[..., i] *= multiplier
        return param_samples

    @profile_method
    def get_prior_samples(self, num_samples=100000):
        """
        Sample from prior or prior_flow if available; return GetDist MCSamples in physical units.

        Applies parameter multipliers (e.g. hrdrag_multiplier) so output is in display units.

        Args:
            num_samples: Number of samples to draw

        Returns:
            getdist.MCSamples object with parameter samples
        """
        if hasattr(self, "prior_flow") and self.prior_flow is not None:
            param_samples = self._sample_prior_flow(total_samples=num_samples).to(
                device=self.device, dtype=torch.float64
            )
        else:
            with pyro.plate("plate", num_samples):
                parameters = self.sample_parameters(
                    (num_samples,), use_prior_flow=False
                )
            param_samples = torch.stack(
                [parameters[k].squeeze(-1) for k in self.cosmo_params], dim=-1
            )

        if param_samples.dtype != torch.float64:
            param_samples = param_samples.to(torch.float64)

        self.apply_multipliers(param_samples)
        param_samples = self._sanitize_physical_samples(param_samples)

        with contextlib.redirect_stdout(io.StringIO()):
            samples_gd = getdist.MCSamples(
                samples=param_samples.cpu().numpy(),
                names=self.cosmo_params,
                labels=self.latex_labels,
                settings=GETDIST_SETTINGS,
            )
        return samples_gd

    @profile_method
    def get_nominal_samples(self, num_samples=10000, params=None, transform_output=True):
        """
        Get nominal/reference samples (e.g., from MCMC chains).

        Default implementation raises NotImplementedError.
        Subclasses should override if they have reference samples.

        Args:
            num_samples: Number of samples to return
            params: Optional list of parameter names to return
            transform_output: Whether to transform parameters

        Returns:
            getdist.MCSamples object with parameter samples
        """
        raise NotImplementedError(f"get_nominal_samples not implemented for {self._name}")

    @profile_method
    def sample_data(self, design, num_samples=100, central=False):
        """
        Sample synthetic data given design.

        Default implementation uses pyro_model with expanded design.
        Subclasses may override for experiment-specific behavior.

        Args:
            design: Design tensor
            num_samples: Number of data samples to draw
            central: If True, use central values instead of sampling parameters

        Returns:
            Data samples tensor
        """
        expanded_design = lexpand(design, num_samples)
        with torch.no_grad():
            data_samples = self.pyro_model(expanded_design)
        return data_samples

    @profile_method
    def sample_params_from_data_samples(
        self,
        design,
        guide,
        num_data_samples=100,
        num_param_samples=1000,
        central=False,
        transform_output=True,
    ):
        """
        Sample parameters from posterior given data samples.

        Vectorized implementation that batches all sampling operations.

        Args:
            design: Design tensor
            guide: Trained guide for parameter sampling
            num_data_samples: Number of data realizations to sample
            num_param_samples: Number of parameter samples per data realization
            central: If True, use central values for data generation
            transform_output: If True, transform parameters to physical space

        Returns:
            tuple ``(theta, y)`` where
              theta: ndarray ``(num_data_samples, num_param_samples, num_params)``
              y: ndarray ``(num_data_samples, n_obs)`` observations used in context
        """
        from bedcosmo.artifacts import observations_to_numpy

        data_samples = self.sample_data(design, num_data_samples, central)
        y_np = observations_to_numpy(data_samples, num_data_samples)

        # Create context: concatenate design and observations
        if design.dim() == 2:
            expanded_design = design.unsqueeze(0).expand(num_data_samples, -1, -1)
        else:
            expanded_design = design.expand(num_data_samples, -1, -1)

        if data_samples.dim() == 2:
            data_samples = data_samples.unsqueeze(1)

        context = torch.cat([expanded_design, data_samples], dim=-1)

        # Vectorized sampling
        context_squeezed = context.squeeze(1) if context.dim() == 3 else context
        expanded_context = context_squeezed.unsqueeze(1).expand(-1, num_param_samples, -1).contiguous()
        expanded_context = expanded_context.view(-1, expanded_context.shape[-1])

        # Sample all parameters at once
        with torch.no_grad():
            param_samples = guide(expanded_context).sample(())

        # Apply transformations if needed
        if getattr(self, "transform_input", False) and not getattr(self, "internal_prior_transform", False) and transform_output:
            param_samples = self.params_from_unconstrained(param_samples)

        self.apply_multipliers(param_samples)

        # Reshape to [num_data_samples, num_param_samples, num_params]
        param_samples = param_samples.view(num_data_samples, num_param_samples, -1)

        # Add tiny noise to constant columns
        for i in range(param_samples.shape[2]):
            col = param_samples[:, :, i]
            if torch.all(col == col[0, 0]):
                if getattr(self, "global_rank", 0) == 0:
                    print(f"Column {i} ({self.cosmo_params[i]}) is constant, adding tiny noise")
                noise_scale = abs(col[0, 0]) * 1e-10 if col[0, 0] != 0 else 1e-10
                param_samples[:, :, i] = col + torch.randn_like(col) * noise_scale

        return param_samples.cpu().numpy(), y_np
    # =========================================================================
    # Prior Flow Sampling Methods
    # =========================================================================
    #
    # These methods support using a trained normalizing flow as a prior.
    # Subclasses that use prior flows should set the following attributes:
    #
    #   prior_flow: The trained flow model (required if using prior flow)
    #   prior_flow_nominal_context: Context for sampling (defaults to nominal_context)
    #   prior_flow_transform_input: Whether flow outputs unconstrained params (default: False)
    #   prior_flow_batch_size: Batch size for direct sampling (default: 10000)
    #   prior_flow_cache_size: Size of the sample cache (default: 100000)
    #   prior_flow_use_cache: Whether to use caching for speed (default: True)
    #
    # Internal cache state (managed by methods):
    #   _prior_flow_cache: Tensor of cached samples
    #   _prior_flow_cache_idx: Current index into cache

    @profile_method
    def _sample_prior_flow(self, total_samples):
        """
        Sample directly from the prior flow (slow but fresh samples each time).

        This method samples from the prior flow in batches to avoid memory issues.
        It does NOT register samples with pyro - the caller handles registration.

        Args:
            total_samples: Number of samples to generate

        Returns:
            Tensor of shape (total_samples, n_params) with parameter values
        """
        if not hasattr(self, "prior_flow") or self.prior_flow is None:
            raise RuntimeError("prior_flow not set - cannot sample from prior flow")

        # Get configuration with defaults
        nominal_context = getattr(
            self, "prior_flow_nominal_context", getattr(self, "nominal_context", None)
        )
        if nominal_context is None:
            raise RuntimeError("No nominal context available for prior flow sampling")

        nominal_context = nominal_context.to(self.device)
        batch_size = getattr(self, "prior_flow_batch_size", 10000)
        prior_transform_input = getattr(self, "prior_flow_transform_input", False)

        all_samples = []
        with torch.no_grad():
            for i in range(0, total_samples, batch_size):
                batch_end = min(i + batch_size, total_samples)
                batch_size_actual = batch_end - i

                expanded_context = nominal_context.unsqueeze(0).expand(batch_size_actual, -1)
                posterior_dist = self.prior_flow(expanded_context)
                batch_samples = posterior_dist.sample()

                if prior_transform_input:
                    batch_samples = self.params_from_unconstrained(batch_samples)

                all_samples.append(batch_samples)

        return torch.cat(all_samples, dim=0)

    @profile_method
    def _init_prior_flow_cache(self, cache_size=None):
        """
        Pre-generate a cache of samples from the prior flow for fast access during training.

        NAF (Neural Autoregressive Flow) is inherently slow due to sequential computation.
        By pre-sampling a large cache at initialization, we can draw from it instantly
        during training instead of running expensive forward passes each step.

        Args:
            cache_size: Number of samples to pre-generate (default from prior_flow_cache_size
                        or 100000, ~2MB memory for 5 params)
        """
        if cache_size is None:
            cache_size = getattr(self, "prior_flow_cache_size", 100000)

        if getattr(self, "global_rank", 0) == 0:
            print(f"Pre-generating {cache_size:,} samples from prior_flow for cache...")

        self._prior_flow_cache = self._sample_prior_flow(cache_size)
        self._prior_flow_cache_idx = 0

    @profile_method
    def _sample_prior_flow_cache(self, sample_shape):
        """
        Sample parameter values from a trained flow model used as prior, with caching.

        If prior_flow_use_cache is True, uses a pre-generated cache for fast access.
        If False, samples directly from the prior flow each time (slow but fresh).

        The flow model is conditional on context (design + observations),
        so we sample at the nominal context (nominal design + central values).

        Args:
            sample_shape: int or tuple specifying the desired sample shape

        Returns:
            Tensor of shape (*sample_shape, n_params) with raw parameter values.
            Does NOT register with pyro - caller handles registration.
        """
        total_samples = int(np.prod(sample_shape)) if isinstance(sample_shape, tuple) else int(sample_shape)

        # A request larger than the cache (e.g. the bijector's 1e7 CDF samples) draws fresh.
        use_cache = getattr(self, "prior_flow_use_cache", True) and total_samples <= getattr(
            self, "prior_flow_cache_size", 100000
        )

        if use_cache:
            # Initialize cache if needed
            if not hasattr(self, "_prior_flow_cache") or self._prior_flow_cache is None:
                self._init_prior_flow_cache()

            # Check if we need to wrap around - shuffle and reuse
            if self._prior_flow_cache_idx + total_samples > len(self._prior_flow_cache):
                perm = torch.randperm(len(self._prior_flow_cache), device=self.device)
                self._prior_flow_cache = self._prior_flow_cache[perm]
                self._prior_flow_cache_idx = 0

            # Draw samples from cache
            samples = self._prior_flow_cache[
                self._prior_flow_cache_idx : self._prior_flow_cache_idx + total_samples
            ]
            self._prior_flow_cache_idx += total_samples
        else:
            # Sample directly from prior flow (slow)
            samples = self._sample_prior_flow(total_samples)

        # Reshape to match sample_shape
        if isinstance(sample_shape, tuple):
            samples = samples.reshape(sample_shape + (-1,))
        else:
            samples = samples.reshape(sample_shape, -1)

        return samples

    def clear_prior_flow_cache(self):
        """Clear the prior flow cache to free memory or force regeneration."""
        if hasattr(self, "_prior_flow_cache"):
            del self._prior_flow_cache
        self._prior_flow_cache = None
        self._prior_flow_cache_idx = 0

    # =========================================================================
    # Likelihood Methods
    # =========================================================================

    def likelihood(self, parameters, designs):
        """Gaussian likelihood ``(mean, covariance)`` of the data, for ``bedcosmo.nmc``.

        ``parameters`` holds ``sample_parameters``-shaped tensors (batch + (1,)) that broadcast
        against ``designs`` (batch + (n_design_dims,)). Each output keeps only the batch axes it
        depends on. Subclasses with a Gaussian likelihood override this.

        When the noise depends on an unknown that is not a parameter, the likelihood averages over
        it: ``(mean, covariance, log_weights)`` is a mixture of K Gaussians with one mean, their
        covariances stacked on a leading axis and ``log_weights`` (K,) normalized.
        """
        raise NotImplementedError(f"likelihood not implemented for {self._name}")

    @profile_method
    def unnorm_lfunc(self, params, features, designs):
        """
        Compute unnormalized log-likelihood for BED calculations.

        This method is used by the bayesdesign package for brute force
        EIG calculations.

        Default implementation raises NotImplementedError.
        Subclasses should override if they support brute force calculations.

        Args:
            params: Grid object containing cosmological parameters
            features: Grid object containing observed features
            designs: Grid object containing design variables

        Returns:
            numpy array of unnormalized likelihood values
        """
        raise NotImplementedError(f"unnorm_lfunc not implemented for {self._name}")
