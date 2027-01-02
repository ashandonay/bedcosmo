import math
import os
import sys
import yaml
import json
import mlflow
import pandas as pd
import jax.numpy as jnp
import numpy as np
import pyro
from pyro import distributions as dist
from pyro.contrib.util import lexpand
from astropy.cosmology import Planck18
from astropy import constants
import torch
from torch import trapezoid
from bed.grid import GridStack
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import contextlib
import io
import getdist
import math
import inspect
from bedcosmo.profiling import profile_method
from bedcosmo.artifacts import load_designs_array, resolve_design_input_path
from bedcosmo.num_tracers.lya import (
    LYA_FOREST_FRACTION,
    budget_tracers,
    resolve_lya_accounting,
)
from bedcosmo.util import (
    load_prior_flow_from_file,
    auto_seed,
    load_nominal_samples,
    get_experiment_config_path,
    ReferenceChain,
    GETDIST_CHAIN_SETTINGS,
    sample_guide,
)
from bedcosmo.transform import Bijector
from bedcosmo.prior_flow import PriorFlow, is_prior_flow_file
from bedcosmo.custom_dist import ConstrainedUniform2D, PresampledPrior, constrained_prior_log_prob
from bedcosmo.base import BaseExperiment
from bedcosmo.cosmology import CosmologyMixin, FIDUCIAL_PARAMS, matter_outweighs_de_above

storage_path = os.environ["SCRATCH"] + "/bedcosmo/num_tracers"
home_dir = os.environ["HOME"]
mlflow.set_tracking_uri(storage_path + "/mlruns")


class NumTracers(BaseExperiment, CosmologyMixin):
    def __init__(
        self,
        prior_args=None,
        design_args=None,
        dataset="dr2",
        analysis="bao",
        cosmo_model="base",
        flow_type="MAF",
        nominal_design=None,
        include_D_M=True,
        include_D_V=True,
        bijector_state=None,
        seed=None,
        global_rank=0,
        transform_input=False,
        device="cuda:0",
        mode="train",
        verbose=False,
        profile=False,
        prior_flow_batch_size=10000,
        prior_flow_cache_size=100000,
        prior_flow_use_cache=True,
        likelihood_mode="scaling",
        apply_desi_syst=False,
        vary_z_eff=False,
        lya_in_budget=None,
        lya_accounting=None,
        ref_cov=None,
        emulator_sqrtn_ref=None,
        emulator_space=None,
        emulator_covariance="cosmology",
        artifacts_dir=None,
        input_transform_type="marginal",
        joint_transform_shrinkage=1e-3,
        joint_transform_fit_path=None,
        joint_transform_fit_samples=None,
        flow_squash_params=None,
        target_params=None,
    ):

        self.name = "num_tracers"
        self.dataset = dataset
        # Same values as tracer-forecast-emulator's --analysis: they select the tracer bins
        # (util.tracers_for), the emulators.yaml subtree and the models.yaml block.
        if analysis not in ("bao", "shapefit"):
            raise ValueError(f"analysis must be 'bao' or 'shapefit'; got {analysis!r}.")
        self.analysis = analysis
        self.desi_data = pd.read_csv(
            os.path.join(home_dir, f"data/desi/bao_{self.dataset}", "desi_data.csv")
        )
        self.desi_tracers = pd.read_csv(
            os.path.join(home_dir, f"data/desi/bao_{self.dataset}", "desi_tracers.csv")
        )
        # Reference covariance (scaling mode scales this; also sets corr_matrix/sigmas).
        # Defaults to the dataset's desi_cov.npy, but can be overridden via ref_cov
        # (train_arg). An absolute/user path is used as-is; a relative path resolves
        # against the dataset data dir (where desi_cov.npy lives), so e.g.
        # ref_cov="ref_cov_alt.npy" drops in a sibling file.
        default_cov_dir = os.path.join(home_dir, f"data/desi/bao_{self.dataset}")
        if ref_cov is None:
            resolved_ref_cov = os.path.join(default_cov_dir, "desi_cov.npy")
        else:
            ref_cov = os.path.expanduser(ref_cov)
            resolved_ref_cov = (
                ref_cov if os.path.isabs(ref_cov)
                else os.path.join(default_cov_dir, ref_cov)
            )
        if not os.path.exists(resolved_ref_cov):
            raise FileNotFoundError(f"Reference covariance file not found: {resolved_ref_cov}")
        self.ref_cov_path = resolved_ref_cov
        self.ref_cov = np.load(resolved_ref_cov)
        self.DH_idx = np.where(self.desi_data["quantity"] == "DH_over_rs")[0]
        self.DM_idx = np.where(self.desi_data["quantity"] == "DM_over_rs")[0]
        self.DV_idx = np.where(self.desi_data["quantity"] == "DV_over_rs")[0]
        # How Lya QSO enters the design (num_tracers/lya.py). "outside" (the default, and
        # lya_in_budget=False): its fibers are outside the budget and its count and error
        # stay nominal. "in_budget_fixed" (lya_in_budget=True, runs logged before the
        # option existed): its fibers sit in the QSO class while its error stays nominal.
        # "qso_coupled": its forest fibers sit in the QSO class and its count follows the
        # QSO class; its block comes from the Lya table in emulator mode and scales as
        # 1/sqrt(N) in scaling mode, like every other row.
        self.lya_accounting = resolve_lya_accounting(lya_accounting, lya_in_budget)
        self.lya_in_budget = self.lya_accounting != "outside"
        self._lya_qso_rows = np.where(self.desi_data["tracer"] == "Lya QSO")[0]
        self._budget_tracers = budget_tracers(self.desi_tracers, self.dataset, self.lya_accounting)
        self.cosmo_model = cosmo_model
        self.flow_type = flow_type
        self.device = device
        self.mode = mode
        self.global_rank = global_rank
        self.seed = seed
        self.verbose = verbose
        self.profile = profile
        self.prior_flow_batch_size = prior_flow_batch_size
        self.prior_flow_cache_size = prior_flow_cache_size
        self.prior_flow_use_cache = prior_flow_use_cache
        if seed is not None:
            auto_seed(self.seed)
        self.rdrag = 149.77
        self.c = constants.c.to("km/s").value
        self.corr_matrix = torch.tensor(
            self.ref_cov
            / np.sqrt(np.outer(np.diag(self.ref_cov), np.diag(self.ref_cov))),
            device=self.device,
        )
        self.include_D_M = include_D_M
        self.include_D_V = include_D_V
        self.efficiency = torch.tensor(
            self.desi_data.drop_duplicates(subset=["tracer"])["efficiency"].tolist(),
            device=self.device,
        )
        self.sigmas = torch.sqrt(
            torch.tensor(np.diag(self.ref_cov), device=self.device, dtype=torch.float32)
        )
        self.central_val = torch.tensor(self.desi_data["value_at_z"].tolist(), device=self.device)
        self.tracer_bins = self.desi_data.drop_duplicates(subset=["tracer"])["tracer"].tolist()
        # The observed fibers the design fractions divide (the design budget at sum 1):
        # desi_data's counts, Lya QSO's weighted by the share of its fibers in the budget.
        bins = self.desi_data.drop_duplicates(subset=["tracer"]).set_index("tracer")["observed"]
        lya_share = {"outside": 0.0, "in_budget_fixed": 1.0,
                     "qso_coupled": LYA_FOREST_FRACTION.get(self.dataset)}[self.lya_accounting]
        self.nominal_total_obs = int(
            bins.drop("Lya QSO", errors="ignore").sum() + lya_share * bins.get("Lya QSO", 0.0))
        self.nominal_passed_ratio = (
            torch.tensor(self.desi_data["passed"].tolist(), device=self.device)
            / self.nominal_total_obs
        )
        # Create dictionary with upper limits and lower limit lists for each class
        # Extract labels from design_args if provided, otherwise use default
        if design_args is not None and "labels" in design_args:
            self.design_labels = design_args["labels"]
        else:
            self.design_labels = ["BGS", "LRG", "ELG", "QSO"]
        self.num_targets = (
            self._budget_tracers.groupby("class").sum()["targets"].reindex(self.design_labels)
        )
        if nominal_design is None:
            # desi_tracers' observed column is a fraction of all observed fibers; renormalize
            # over the budget so the nominal design sums to 1.
            observed = self._budget_tracers.groupby("class").sum()["observed"]
            self.nominal_design = torch.tensor(
                (observed / observed.sum()).reindex(self.design_labels).values,
                device=self.device,
            )
        else:
            self.nominal_design = nominal_design
        # calc_passed's map from the design to each desi_data row's passed fraction; a row's
        # tracer may combine sub-tracers ("LRG3+ELG1").
        self._passed_weights, self._passed_offset = self._passed_map(
            [tracer.split("+") for tracer in self.desi_data["tracer"]])

        # Initialize emulator-based likelihood mode
        self.likelihood_mode = likelihood_mode
        # Which cosmology the covariance emulators see. "cosmology": the sampled one, so
        # the covariance's own theta-dependence is information in the likelihood.
        # "fiducial": the analysis's fiducial (_BAO_FIDUCIAL or _SHAPEFIT_FIDUCIAL), as a
        # real analysis fixes its covariance; the design dependence (through N) is kept.
        # A dict: fixed at the fiducial with those parameters overridden (BAO hrdrag in
        # reported km/s units), to test how the design ranking depends on that choice.
        # The default stays "cosmology" because runs that predate this option don't
        # record it and were trained that way; train_args.yaml selects "fiducial".
        # covariance_cosmology is None when the covariance follows theta, else the
        # fixed {name: value} cosmology.
        fiducial = self._SHAPEFIT_FIDUCIAL if self.analysis == "shapefit" else self._BAO_FIDUCIAL
        if emulator_covariance == "cosmology":
            self.covariance_cosmology = None
        elif emulator_covariance == "fiducial":
            self.covariance_cosmology = dict(fiducial)
        elif isinstance(emulator_covariance, dict):
            if likelihood_mode != "emulator":
                raise ValueError(
                    "A cosmology dict for emulator_covariance needs likelihood_mode='emulator'; "
                    f"got {likelihood_mode!r}.")
            unknown = sorted(set(emulator_covariance) - set(fiducial))
            if unknown:
                raise ValueError(
                    f"emulator_covariance has unknown parameters {unknown} for analysis "
                    f"{self.analysis!r}; expected a subset of {sorted(fiducial)}.")
            self.covariance_cosmology = {**fiducial, **emulator_covariance}
        else:
            raise ValueError(
                "emulator_covariance must be 'cosmology', 'fiducial' or a {parameter: value} "
                f"dict; got {emulator_covariance!r}.")
        if self.analysis == "shapefit":
            # The ShapeFit emulators already derive z_eff(N) internally, so the BAO-only
            # switches have no meaning here.
            for name, value in (("vary_z_eff", vary_z_eff), ("emulator_sqrtn_ref", emulator_sqrtn_ref)):
                if value:
                    raise ValueError(f"{name} is BAO-only; got {name}={value!r} with analysis='shapefit'.")
        # Add DESI's systematic covariance (tracer_forecast_emulator.desi_syst) to the
        # emulators' statistical one. More tracers reduce it little. Scaling mode adds
        # nothing: it starts from DESI's published errors, which include it. The default is
        # off because runs from before this option don't record it; train_args.yaml turns it on.
        self.apply_desi_syst = apply_desi_syst and likelihood_mode == "emulator"
        if self.apply_desi_syst and self.analysis == "shapefit" and self.covariance_cosmology != fiducial:
            raise ValueError(
                "apply_desi_syst with analysis='shapefit' needs emulator_covariance='fiducial': DESI adds "
                "these systematics to the power spectrum, so their effect on the parameters depends on "
                "cosmology, and it is tabulated at the fiducial one only. Use that, or turn "
                f"apply_desi_syst off; got emulator_covariance={emulator_covariance!r}.")
        # Evaluate the BAO means at each tracer bin's effective redshift for the
        # design's N_tracers (tracer_forecast_emulator util.effective_redshift, DESI 2024 III
        # Eq. 2.1 in the fiducial frame) instead of desi_data.csv's fixed DR1 z. The
        # emulator's sigma labels are defined at z_eff(N) (tracer-forecast-emulator shapefit
        # CHANGELOG §159), so this makes mean and covariance describe the same
        # redshift. Emulator mode only: scaling-mode sigmas are DESI's, measured at
        # DESI's z. DR1 only: tracer-forecast-emulator ships DR1 n(z) tables. Off by default.
        if vary_z_eff and likelihood_mode != "emulator":
            raise ValueError(
                "vary_z_eff requires likelihood_mode='emulator': scaling-mode sigmas "
                "are DESI's own, measured at desi_data.csv's fixed z.")
        if vary_z_eff and dataset != "dr1":
            raise ValueError(
                f"vary_z_eff is DR1-only (tracer-forecast-emulator has no {dataset} n(z) "
                "tables); got dataset={dataset!r}.")
        self.vary_z_eff = bool(vary_z_eff)
        self._effective_redshift = None
        if self.vary_z_eff:
            # Import now so a missing or pre-#37 tracer_forecast_emulator fails at
            # construction, not at the first likelihood call of a queued job.
            from tracer_forecast_emulator.util import effective_redshift
            self._effective_redshift = effective_redshift
        self._init_mean_z_eff_rows()
        # Diagnostic: replace the emulator's nonlinear N-dependence with pure 1/sqrt(N)
        # scaling anchored to the nominal design, while keeping the emulator's magnitude.
        # None -> off (full emulator); "sampled" -> reference sigma at sampled cosmology,
        # nominal N (cosmology dependence retained, only N-law replaced); "fiducial" ->
        # reference sigma at fiducial cosmology + nominal N, cached once (cosmology-independent,
        # the direct analog of likelihood_mode='scaling').
        if emulator_sqrtn_ref not in (None, "sampled", "fiducial"):
            raise ValueError(
                f"emulator_sqrtn_ref must be None, 'sampled', or 'fiducial'; got {emulator_sqrtn_ref!r}."
            )
        if emulator_sqrtn_ref == "sampled" and self.covariance_cosmology is not None:
            raise ValueError(
                "emulator_sqrtn_ref='sampled' evaluates the covariance at the sampled cosmology, "
                "which contradicts a fixed emulator_covariance.")
        self.emulator_sqrtn_ref = emulator_sqrtn_ref
        # Which forecast space's BAO emulators to load (bao's emulators.yaml entries are
        # keyed by space). Unused by shapefit, which always loads both mean and covar.
        self.emulator_space = emulator_space
        self._sqrtn_n_ref_cache = None  # per-bin nominal N_tracers (design-independent)
        self._sqrtn_ref_cov_cache = None  # frozen fiducial reference covariance
        self._n_extrap_warned = set()  # checkpoint paths already warned (warn once)
        # Prefer checkpoints snapshotted into the run's artifacts at submission time
        # (bao: artifacts/emulators/<tracer_bin>.pt, shapefit:
        # artifacts/emulators/<quantity>/<tracer_bin>.pt). When no artifacts dir is
        # provided (direct/local init), resolve from emulators.yaml against $SCRATCH.
        emu_dir = os.path.join(artifacts_dir, "emulators") if artifacts_dir else None
        if self.analysis == "shapefit":
            self._init_shapefit(emu_dir)
        elif self.likelihood_mode == "emulator":
            # Bins with neither a .pt nor a .npz (table) in the artifacts are treated as
            # fallback (null) bins.
            if emu_dir is not None and os.path.isdir(emu_dir):
                checkpoints = {}
                for tracer_bin in self._EMULATOR_TRACER_TO_DESI:
                    found = [os.path.join(emu_dir, f"{tracer_bin}{ext}") for ext in (".pt", ".npz")]
                    found = [f for f in found if os.path.exists(f)]
                    checkpoints[tracer_bin] = found[0] if found else None
            else:
                checkpoints = self.resolve_emulator_checkpoints(
                    self.analysis, self.cosmo_model, self.dataset, self.emulator_space,
                )
            self._emulator_checkpoints = checkpoints
            self._load_emulators()

        if self.analysis == "shapefit":
            nominal_data = self.central_val
        else:
            nominal_data = self.central_val if self.include_D_M else self.central_val[1::2]
        self.nominal_context = torch.cat([self.nominal_design, nominal_data], dim=-1)
        # Compute context_dim dynamically from the actual nominal_context size
        # This ensures it matches the actual data structure regardless of flags
        self.context_dim = self.nominal_context.shape[-1]

        # initialize the prior
        self.prior_args = prior_args

        (
            self.prior,
            self.param_constraints,
            self.latex_labels,
            self.prior_flow,
            self.prior_flow_metadata,
        ) = self.init_prior(**self.prior_args)
        self.cosmo_params = list(self.prior.keys())
        if self.analysis != "shapefit" and self.likelihood_mode == "emulator" and self.covariance_cosmology is None:
            for tracer_bin, emu in self._emulators.items():
                ignored = [p for p in self.cosmo_params if p not in emu["param_names"]]
                if ignored:
                    raise ValueError(
                        f"emulator_covariance='cosmology' makes the covariance follow the sampled "
                        f"{ignored}, but the {tracer_bin} emulator takes only {emu['param_names']} "
                        f"and would ignore them. Use emulator_covariance='fiducial', or train "
                        f"{self.cosmo_model} emulators.")
        if self.analysis == "shapefit":
            self._omega_m_log_acceptance = self._omega_m_domain_log_acceptance()
            self._equality_log_acceptance = self._matter_de_equality_log_acceptance()

        if isinstance(self.prior_flow, PriorFlow):
            self.prior_flow_metadata["log_acceptance"] = self._prior_flow_log_acceptance()

        # Extract prior_flow settings for use in _sample_prior_flow
        if self.prior_flow_metadata is not None:
            self.prior_flow_transform_input = self.prior_flow_metadata.get("transform_input", False)
            self.prior_flow_nominal_context = self.prior_flow_metadata.get(
                "nominal_context", self.nominal_context
            )
        else:
            self.prior_flow_transform_input = False
            self.prior_flow_nominal_context = None

        # Load DESI prior from the default location. It is a BAO prior (Om, hrdrag, ...),
        # so shapefit's omega-basis parameters use their own prior.
        desi_prior_path = os.path.join(home_dir, f"data/desi/bao_{self.dataset}", "prior_args.yaml")
        if self.analysis == "bao" and os.path.exists(desi_prior_path):
            with open(desi_prior_path, "r") as file:
                desi_prior_data = yaml.safe_load(file)
            self.desi_prior, _, _, _, _ = self.init_prior(**desi_prior_data)
        else:
            # If DESI prior not found, use the same as the main prior
            self.desi_prior = self.prior

        self.transform_input = transform_input
        self._init_input_transform_options(
            input_transform_type=input_transform_type,
            joint_transform_shrinkage=joint_transform_shrinkage,
            joint_transform_fit_path=joint_transform_fit_path,
            joint_transform_fit_samples=joint_transform_fit_samples,
            flow_squash_params=flow_squash_params,
        )
        self._init_target_params(target_params)

        # The bijectors draw 1e7 prior samples each, so they are built only when
        # transform_input uses them (NMC, grid and untransformed flows never do).
        self._init_param_bijector(bijector_state=bijector_state)

        # If the main prior differs from the DESI prior, build a separate
        # bijector against the uniform DESI prior (not the prior_flow).
        if self.transform_input:
            if self.prior.items() != self.desi_prior.items():
                self.desi_bijector = Bijector(
                    self,
                    prior=self.desi_prior,
                    cdf_bins=5000,
                    cdf_samples=int(1e7),
                    use_prior_flow=False,
                )
            else:
                self.desi_bijector = self.param_bijector

        self.observation_labels = ["y"]

        # Pass design_args using ** unpacking if provided, otherwise use defaults
        if design_args is not None:
            self.init_designs(**design_args)
        else:
            self.init_designs()
        self._report_emulator_coverage()

    @profile_method
    def init_designs(
        self,
        input_path=None,
        step=0.05,
        lower=0.05,
        upper=None,
        sum_lower=1.0,
        sum_upper=1.0,
        tol=1e-3,
        labels=None,
        input_type="variable",
    ):
        """
        Initialize design space.

        Args:
            input_path: Path to numpy file containing designs
            step: Step size(s) for design grid (default: 0.05)
            lower: Lower bound(s) for each design variable (default: 0.05)
            upper: Upper bound(s) for each design variable (default: None)
            sum_lower: Lower bound on sum of design variables (default: 1.0)
            sum_upper: Upper bound on sum of design variables (default: 1.0)
            tol: Tolerance for sum constraint (default: 1e-3),
            labels: Labels for design variables (default: None)
            input_type: Type of input designs ("nominal" or "variable")

        """
        if labels is None:
            labels = list(self.design_labels)
        grid_labels = [str(label) for label in labels]
        design_pts = None
        design_axes = None
        constraint = None

        # Check if input_type is "nominal"
        if input_type == "nominal":
            design_pts = self.nominal_design.unsqueeze(0)  # Add batch dimension
        elif input_type == "variable":
            # A design dir resolves to its designs.npz, for direct callers too.
            input_path = resolve_design_input_path(input_path)
            if input_path is not None:
                if not os.path.exists(input_path):
                    raise FileNotFoundError(f"input_path not found: {input_path}")
                self._check_pool_accounting(input_path)

                input_designs_array = load_designs_array(input_path)
                # Convert to tensor
                design_pts = torch.tensor(
                    input_designs_array, device=self.device, dtype=torch.float64
                )
                # Handle 1D input (single design)
                if design_pts.ndim == 1:
                    if len(design_pts) != len(labels):
                        raise ValueError(
                            f"Input design must have {len(labels)} values, got {len(design_pts)}"
                        )
                    design_pts = design_pts.reshape(1, -1)
                elif design_pts.ndim == 2:
                    if design_pts.shape[1] != len(labels):
                        raise ValueError(
                            f"Input design must have {len(labels)} columns, got {design_pts.shape[1]}"
                        )
                else:
                    raise ValueError(f"Input design must be 1D or 2D, got shape {design_pts.shape}")
            else:
                # Generate design grid
                if type(step) == float:
                    design_steps = [step] * len(labels)
                elif type(step) == list:
                    design_steps = step
                else:
                    raise ValueError("step must be a float or list")

                if type(lower) == float:
                    lower_limits = [lower] * len(labels)
                elif type(lower) == list:
                    lower_limits = lower
                else:
                    raise ValueError("lower must be a float or list")

                if upper is None:
                    upper_limits = [
                        self.num_targets[target] / self.nominal_total_obs for target in labels
                    ]
                elif type(upper) == float:
                    upper_limits = [upper] * len(labels)
                elif type(upper) == list:
                    upper_limits = upper
                else:
                    raise ValueError("upper must be a float or list")

                designs_dict = {
                    grid_labels[i]: np.arange(lower_limits[i], upper_limits[i], design_steps[i])
                    for i, target in enumerate(labels)
                }

                # Create constrained grid based on sum_lower and sum_upper
                if sum_lower is None and sum_upper is None:
                    pass
                elif sum_lower is not None and sum_upper is not None:
                    if abs(sum_lower - sum_upper) < tol:
                        # Equal bounds: sum must equal this value
                        target_sum = sum_lower
                        constraint = (
                            lambda **kwargs: np.abs(sum(kwargs.values()) - target_sum) < tol
                        )
                    else:
                        # Range: sum must be between lower and upper
                        constraint = lambda **kwargs: (
                            (sum(kwargs.values()) >= sum_lower - tol)
                            & (sum(kwargs.values()) <= sum_upper + tol)
                        )
                elif sum_lower is not None:
                    # Only lower bound: sum >= lower
                    constraint = lambda **kwargs: sum(kwargs.values()) >= (sum_lower - tol)
                else:
                    # Only upper bound: sum <= upper
                    constraint = lambda **kwargs: sum(kwargs.values()) <= (sum_upper + tol)

                design_axes = designs_dict
        else:
            raise ValueError(
                f"Unknown input_type '{input_type}'. Expected 'nominal' or 'variable'."
            )

        self.designs_grid = self._build_design_grid(
            design_axes=design_axes,
            design_pts=design_pts,
            labels=grid_labels,
            constraint=constraint,
        )
        if design_pts is None:
            design_pts = self._designs_from_grid(
                self.designs_grid, device=self.device, dtype=torch.float64
            )
        self.designs = design_pts.to(self.device)

    def _check_pool_accounting(self, input_path):
        """Refuse a design pool built for another lya_accounting.

        The same fractions mean a different allocation in each accounting, and nothing
        downstream would notice. Pools written by ``bedcosmo.num_tracers.design`` record
        theirs in ``provenance.json`` beside ``designs.npz``; a pool without one is
        accepted as it always was.
        """
        prov = os.path.join(os.path.dirname(input_path), "provenance.json")
        if not os.path.exists(prov):
            return
        with open(prov) as f:
            pool_accounting = (json.load(f).get("args") or {}).get("lya_accounting")
        if pool_accounting is not None and pool_accounting != self.lya_accounting:
            raise ValueError(
                f"design pool {os.path.dirname(input_path)} was built for "
                f"lya_accounting={pool_accounting!r}, but this run uses "
                f"{self.lya_accounting!r}; rebuild it with "
                f"`python -m bedcosmo.num_tracers.design --lya-accounting {self.lya_accounting}`.")

    @profile_method
    def init_prior(self, parameters, constraints=None, prior_flow_path=None, **kwargs):
        """
        Load cosmological prior and constraints from prior arguments.

        This function dynamically constructs the prior and latex labels based on the
        specified cosmology model in the YAML file. It supports uniform distributions
        and handles parameter constraints like Om + Ok < 1 and w0 + wa < 0.

        Args:
            parameters (dict): Dictionary defining each parameter with distribution type and bounds.
                Each parameter should have:
                - distribution: dict with 'type' ('uniform'), 'lower', 'upper'
                - latex: LaTeX label for the parameter
                - multiplier: optional multiplier for the parameter
            constraints (dict, optional): Dictionary defining parameter constraints.
                Keys are constraint names, values are dicts with 'affected_parameters' and 'bounds'.
            prior_flow_path (str, optional): Absolute path to a flow used as the prior, with
                environment variables such as ``$SCRATCH`` expanded:
                either a conditional bedcosmo posterior checkpoint, evaluated at the
                nominal context, or an unconditional ``bedcosmo.prior_flow.PriorFlow``
                over the model's parameters in their raw (pre-multiplier) units. The
                PriorFlow is truncated to ``parameters`` and ``constraints``.
            **kwargs: Additional arguments (ignored, for compatibility with YAML structure).

        Returns:
            tuple: (prior, param_constraints, latex_labels, prior_flow, prior_flow_metadata)
                - prior: Dictionary of parameter distributions
                - param_constraints: Dictionary of parameter constraints
                - latex_labels: List of LaTeX labels for parameters
                - prior_flow: Loaded prior flow model or None
                - prior_flow_metadata: Metadata dict from prior flow or None
        """
        try:
            models_yaml_path = get_experiment_config_path("num_tracers", "models.yaml")
            with open(models_yaml_path, "r") as file:
                cosmo_models = yaml.safe_load(file)
        except Exception as e:
            raise ValueError(f"Error parsing models.yaml file: {e}")

        # Load prior flow if specified
        if prior_flow_path:
            # $SCRATCH and other env vars let a prior_args YAML work on any machine
            prior_flow_path = os.path.expandvars(prior_flow_path)
            if "$" in prior_flow_path:
                raise ValueError(f"prior_flow_path '{prior_flow_path}' references an unset environment variable")
            if not os.path.isabs(prior_flow_path):
                raise ValueError(
                    f"prior_flow path '{prior_flow_path}' must be an absolute path. "
                    "Relative paths are not supported."
                )

            if is_prior_flow_file(prior_flow_path):
                prior_flow = PriorFlow.load(prior_flow_path).to(self.device)
                prior_flow_metadata = {
                    "transform_input": False,
                    "nominal_context": None,
                    "bijector_state": None,
                }
                if self.global_rank == 0:
                    print(f"Using unconditional prior flow {prior_flow_path} as the prior")
            else:
                prior_flow, prior_flow_metadata = load_prior_flow_from_file(
                    prior_flow_path, self.device, self.global_rank
                )
                prior_flow_metadata["nominal_context"] = (
                    self.nominal_context.to(self.device)
                    if prior_flow_metadata["nominal_context"] is None
                    else prior_flow_metadata["nominal_context"]
                )

                if self.global_rank == 0:
                    print(
                        "Using trained posterior model as prior for parameter sampling (loaded from prior_args.yaml)"
                    )
        else:
            prior_flow = None
            prior_flow_metadata = None

        # Get the specified cosmology model
        if self.cosmo_model not in cosmo_models[self.analysis]:
            raise ValueError(
                f"Cosmology model '{self.cosmo_model}' not found in cosmo_models.yaml. Available models: {list(cosmo_models.keys())}"
            )

        # Initialize prior, constraints, and latex labels
        prior = {}
        param_constraints = {}
        latex_labels = []

        model_parameters = cosmo_models[self.analysis][self.cosmo_model]["parameters"]
        latex_labels = cosmo_models[self.analysis][self.cosmo_model]["latex_labels"]
        if isinstance(prior_flow, PriorFlow) and prior_flow.feature_names != model_parameters:
            raise ValueError(
                f"Prior flow {prior_flow_path} models {prior_flow.feature_names}, but "
                f"cosmo_model {self.cosmo_model!r} samples {model_parameters}"
            )

        # Process constraints if provided
        if constraints is not None:
            for constraint in cosmo_models[self.analysis][self.cosmo_model].get("constraints", []):
                if constraint not in constraints:
                    raise ValueError(
                        f"Constraint '{constraint}' required by model '{self.cosmo_model}' not found in constraints"
                    )
                param_constraints[constraint] = constraints[constraint]
            for constraint in cosmo_models[self.analysis][self.cosmo_model].get("optional_constraints", []):
                if constraint in constraints:
                    param_constraints[constraint] = constraints[constraint]

        # Create prior for each parameter in the model
        for param_name in model_parameters:
            if param_name not in parameters:
                raise ValueError(
                    f"Parameter '{param_name}' not found in prior_args.yaml parameters section"
                )

            param_config = parameters[param_name]

            # Validate parameter configuration
            if "distribution" not in param_config:
                raise ValueError(
                    f"Parameter '{param_name}' missing 'distribution' section in prior_args.yaml"
                )
            if "latex" not in param_config:
                raise ValueError(
                    f"Parameter '{param_name}' missing 'latex' section in prior_args.yaml"
                )

            dist_config = param_config["distribution"]

            if dist_config["type"] == "uniform":
                if "lower" not in dist_config or "upper" not in dist_config:
                    raise ValueError(
                        f"Prior distribution for '{param_name}' is missing 'lower' or 'upper' bounds"
                    )
                lower = dist_config.get("lower", 0.0)
                upper = dist_config.get("upper", 1.0)
                if lower >= upper:
                    raise ValueError(
                        f"Invalid bounds for '{param_name}': lower ({lower}) must be < upper ({upper})"
                    )
                prior[param_name] = dist.Uniform(*torch.tensor([lower, upper], device=self.device))
            elif dist_config["type"] == "gaussian":
                if "loc" not in dist_config or "scale" not in dist_config:
                    raise ValueError(
                        f"Prior distribution for '{param_name}' is missing 'loc' or 'scale' bounds"
                    )
                loc = dist_config.get("loc", 0.0)
                scale = dist_config.get("scale", 1.0)
                if scale <= 0:
                    raise ValueError(
                        f"Invalid scale for '{param_name}': scale ({scale}) must be > 0"
                    )
                prior[param_name] = dist.Normal(
                    torch.tensor(loc, device=self.device), torch.tensor(scale, device=self.device)
                )
            else:
                raise ValueError(
                    f"Distribution type '{dist_config['type']}' not supported. Supported types: 'uniform', 'gaussian'."
                )

            if "multiplier" in param_config.keys():
                setattr(self, f"{param_name}_multiplier", float(param_config["multiplier"]))

        return prior, param_constraints, latex_labels, prior_flow, prior_flow_metadata

    @profile_method
    def sigma_scaling_factor(self, passed_ratio, index):
        """
        Calculate the scaling factor for likelihood uncertainties from the passed-tracer counts
        implied by the design.

        ``passed_ratio`` (``calc_passed`` output) is linear in the design ``class_ratio``, so it
        already encodes *both* the split across tracers *and* the total observation budget (the
        design sum): a design scaled uniformly by ``s`` gives ``passed_ratio = s *
        nominal_passed_ratio``. The per-bin count is ``N_i = passed_ratio_i * nominal_total_obs``
        (see ``_passed_ratio_to_n_tracers``), so the shot-noise scaling ``sigma ~ 1/sqrt(N)`` is

            factor = sqrt(nominal_passed_ratio / passed_ratio)

        which reduces to ``1/sqrt(s)`` under uniform scaling.

        Do NOT also divide by the design sum ("total_obs_multiplier"): ``passed_ratio`` already
        carries the budget, so that double-counts it and yields ``sigma ~ 1/s``. It is a no-op at
        the historical ``sum == 1`` designs, which is why it went unnoticed; it only biases
        designs whose sum is free. See tests/test_num_tracers_sigma_scaling.py.

        Note this is scaling mode's shot-noise *idealization*. Emulator mode learns the true BAO
        forecast (including sample-variance saturation, where dense bins improve far more slowly
        than 1/sqrt(N)) and does not use this method.

        Args:
            passed_ratio: Fraction of passed objects in each tracer bin (``calc_passed`` output);
                carries both the split and the budget.
            index: Index for the specific measurement

        Returns:
            Scaling factor for sigma: sigma_new = sigma_nominal * scaling_factor

        """
        factor = torch.sqrt(self.nominal_passed_ratio[index] / passed_ratio[..., index])
        if self._lya_qso_rows.size and self.lya_accounting != "qso_coupled":
            # Lya QSO rows scale as 1/sqrt(N) like every other row under "qso_coupled".
            # Otherwise their error is held nominal (under "in_budget_fixed" their count
            # moves with the QSO class but the error is pinned here). `index` is a
            # positional array into desi_data rows; torch.where keeps this autograd-safe.
            is_lya = torch.as_tensor(
                np.isin(np.asarray(index), self._lya_qso_rows), device=factor.device
            )
            factor = torch.where(is_lya, torch.ones_like(factor), factor)
        return factor

    def _passed_map(self, bins):
        """The affine map from a design to the passed fraction of each bin.

        ``bins`` lists each bin's sub-tracers (``desi_tracers`` names). Returns ``(W, b)``,
        float64 tensors of shape (n_bins, n_design_labels) and (n_bins,), such that

            passed_ratio = class_ratio @ W.T + b,   passed N = passed_ratio * nominal_total_obs

        A design fraction is shared among its class's tracers in the design budget in
        proportion to their observed counts, and each tracer's share is scaled by its
        redshift efficiency:

            W[bin, class_t] += observed_t / observed_{class_t} * efficiency_t

        with observed_t the tracer's full count and observed_{class} its class's fibers in
        the budget (``_budget_tracers``). The two differ only for Lya QSO under
        ``lya_accounting="qso_coupled"``, whose tracer count overlaps the QSO bin and
        only its forest fibers are in the budget: its count then scales with the QSO
        class and equals the dataset's at the nominal design. A tracer outside the
        budget (Lya QSO under "outside") keeps the dataset's count whatever the design:
        b[bin] += observed_t * efficiency_t / nominal_total_obs.

        BAO's desi_data rows and ShapeFit's bins both come from here, so both analyses
        share one definition of the split.
        """
        tracers = self.desi_tracers.set_index("tracer")
        budget = set(self._budget_tracers["tracer"])
        class_observed = self._budget_tracers.groupby("class")["observed"].sum()
        # desi_tracers' observed column is a fraction; desi_data carries the counts.
        observed_count = self.desi_data.drop_duplicates("tracer").set_index("tracer")["observed"]
        labels = [str(label) for label in self.design_labels]
        W = torch.zeros(len(bins), len(labels), dtype=torch.float64)
        b = torch.zeros(len(bins), dtype=torch.float64)
        for i, components in enumerate(bins):
            for tracer in components:
                row = tracers.loc[tracer]
                if tracer in budget:
                    if row["class"] not in labels:
                        raise ValueError(
                            f"Tracer {tracer!r} is in class {row['class']!r}, which is not a "
                            f"design label (design_labels={labels}).")
                    W[i, labels.index(row["class"])] += (
                        row["observed"] / class_observed[row["class"]] * row["efficiency"])
                else:
                    b[i] += observed_count[tracer] * row["efficiency"] / self.nominal_total_obs
        return W.to(self.device), b.to(self.device)

    @profile_method
    def calc_passed(self, class_ratio):
        """Passed fraction of each desi_data row for designs ``class_ratio`` (..., n_labels).

        Returns (..., n_desi_rows) in the default dtype; times ``nominal_total_obs`` it is the
        passed count. Affine in the design (see ``_passed_map``), so autograd-safe.
        """
        if not isinstance(class_ratio, torch.Tensor):
            raise TypeError(f"class_ratio must be a torch.Tensor; got {type(class_ratio).__name__}.")
        if class_ratio.shape[-1] != len(self.design_labels):
            raise ValueError(
                f"class_ratio should have {len(self.design_labels)} columns; "
                f"got shape {tuple(class_ratio.shape)}.")
        passed = class_ratio.to(torch.float64) @ self._passed_weights.T + self._passed_offset
        return passed.to(torch.get_default_dtype())

    # Note: _E_of_z, D_H_func, D_M_func, D_V_func are inherited from CosmologyMixin

    @profile_method
    def get_guide_samples(
        self, guide, context=None, num_samples=5000, params=None, transform_output=True
    ):
        """
        Samples parameters from the guide (variational distribution).
        Args:
            guide (pyro.infer.guide.Guide): The guide to sample from.
            context (torch.Tensor): The context to sample from.
            num_samples (int): The number of parameter samples to draw.
        """
        if context is None:
            context = self.nominal_context
        param_samples = sample_guide(guide, context.squeeze(), num_samples)
        if self.transform_input and transform_output:
            param_samples = self.params_from_unconstrained(param_samples)
        self.apply_multipliers(param_samples)

        if params is None:
            names = self.cosmo_params
            labels = self.latex_labels
        else:
            param_indices = [
                self.cosmo_params.index(param) for param in params if param in self.cosmo_params
            ]
            param_samples = param_samples[:, param_indices]
            names = [self.cosmo_params[i] for i in param_indices]
            labels = [self.latex_labels[i] for i in param_indices]

        # Check for any constant columns and add tiny noise to prevent getdist from excluding them
        for i in range(param_samples.shape[1]):
            col = param_samples[:, i]
            if torch.all(col == col[0]):
                print(f"Column {i} ({names[i]}) is constant with value {col[0]}, adding tiny noise")
                # Add tiny noise to make it non-constant (1e-10 times the value)
                noise_scale = abs(col[0]) * 1e-10
                param_samples[:, i] = col + torch.randn_like(col) * noise_scale

        with contextlib.redirect_stdout(io.StringIO()):
            param_samples_gd = getdist.MCSamples(
                samples=param_samples.cpu().numpy(), names=names, labels=labels
            )

        return param_samples_gd

    def get_nominal_samples(self, num_samples=100000, params=None, transform_output=False):
        param_samples, target_labels, latex_labels = load_nominal_samples(
            "num_tracers", self.cosmo_model, dataset=self.dataset, analysis=self.analysis
        )
        param_samples = param_samples[:num_samples]
        if transform_output:
            param_samples = torch.tensor(param_samples, device=self.device)
            if self.analysis == "bao":
                param_samples[..., -1] /= 100  # to get hrdrag in units of 100 km/s/Mpc
            if self.transform_input:
                param_samples = self.params_to_unconstrained(
                    param_samples, bijector_class=self.desi_bijector
                )
            param_samples = param_samples.cpu().numpy()

        if params is None:
            names = target_labels
            labels = latex_labels
        else:
            param_indices = [
                target_labels.index(param) for param in params if param in target_labels
            ]
            param_samples = param_samples[:, param_indices]
            names = [target_labels[i] for i in param_indices]
            labels = [latex_labels[i] for i in param_indices]

        # The legend label of every plot that overlays this reference.
        source = {"bao": "BAO", "shapefit": "ShapeFit"}[self.analysis]
        with contextlib.redirect_stdout(io.StringIO()):
            desi_samples_gd = ReferenceChain(
                samples=param_samples, names=names, labels=labels,
                label=f"DESI {self.dataset.upper()} {source}",
                settings=GETDIST_CHAIN_SETTINGS,
            )

        return desi_samples_gd

    @profile_method
    def sample_data(self, tracer_ratio, num_samples=100, central=True):
        """
        Samples data from the likelihood.
        Args:
            tracer_ratio (torch.Tensor): The tracer ratio (design variables).
            num_samples (int): The number of data samples to draw.
            central (bool): Whether to use the fixed central value of the data samples.

        """
        if central and self.analysis == "shapefit":
            # Fixed fiducial mean (central_val); covariance from the emulators at the
            # fixed covariance cosmology (the template fiducial if the covariance follows
            # theta) and this design's N_tracers.
            n_tracers = self._shapefit_n_tracers(lexpand(tracer_ratio, num_samples))
            _, covariance_matrix = self._shapefit_likelihood(
                n_tracers, self._shapefit_parameters(self.covariance_cosmology or self._SHAPEFIT_FIDUCIAL))
            with pyro.plate("data", num_samples):
                data_samples = pyro.sample(
                    self.observation_labels[0],
                    dist.MultivariateNormal(self.central_val, covariance_matrix.squeeze(-3)),
                ).unsqueeze(1)
        elif central:
            # Expand tracer_ratio for batching with num_samples
            expanded_tracer_ratio = lexpand(tracer_ratio, num_samples)
            passed_ratio = self.calc_passed(expanded_tracer_ratio)
            means = torch.zeros(
                passed_ratio.shape[:-1] + (self.sigmas.shape[-1],), device=self.device
            )
            # Broadcast central values across batch dimensions
            means[:, :, self.DH_idx] = self.central_val[self.DH_idx]
            rescaled_sigmas = torch.zeros(
                passed_ratio.shape[:-1] + (self.sigmas.shape[-1],), device=self.device
            )
            rescaled_sigmas[:, :, self.DH_idx] = self.sigmas[
                self.DH_idx
            ] * self.sigma_scaling_factor(passed_ratio, self.DH_idx)
            if self.include_D_M:
                means[:, :, self.DM_idx] = self.central_val[self.DM_idx]
                rescaled_sigmas[:, :, self.DM_idx] = self.sigmas[
                    self.DM_idx
                ] * self.sigma_scaling_factor(passed_ratio, self.DM_idx)
            if self.include_D_V:
                means[:, :, self.DV_idx] = self.central_val[self.DV_idx]
                rescaled_sigmas[:, :, self.DV_idx] = self.sigmas[
                    self.DV_idx
                ] * self.sigma_scaling_factor(passed_ratio, self.DV_idx)

            if self.include_D_V and self.include_D_M:
                covariance_matrix = self.corr_matrix * (
                    rescaled_sigmas.unsqueeze(-1) * rescaled_sigmas.unsqueeze(-2)
                )
            else:
                covariance_matrix = self.corr_matrix[self.DH_idx, self.DH_idx] * (
                    rescaled_sigmas[:, :, self.DH_idx].unsqueeze(-1)
                    * rescaled_sigmas[:, :, self.DH_idx].unsqueeze(-2)
                )

            with pyro.plate("data", num_samples):
                data_samples = pyro.sample(
                    self.observation_labels[0],
                    dist.MultivariateNormal(means.squeeze(), covariance_matrix.squeeze()),
                ).unsqueeze(1)
        else:
            data_samples = self.pyro_model(tracer_ratio)
        return data_samples

    def sample_params_from_data_samples(
        self,
        tracer_ratio,
        guide,
        num_data_samples=100,
        num_param_samples=1000,
        central=True,
        transform_output=True,
    ):
        """
        Samples parameters from the posterior distribution conditioned on the data sampled from the likelihood.
        Vectorized version that batches all sampling operations for improved performance.
        Args:
            tracer_ratio (torch.Tensor): The tracer ratio (design variables).
            guide (pyro.infer.guide.Guide): The guide to sample from.
            num_data_samples (int): The number of data samples to use.
            num_param_samples (int): The number of parameter samples to draw.
            central (bool): Whether to use the fixed central value of the data samples.

        """
        from bedcosmo.artifacts import observations_to_numpy

        data_samples = self.sample_data(tracer_ratio, num_data_samples, central)
        y_np = observations_to_numpy(data_samples, num_data_samples)
        # Expand tracer_ratio to match data_samples shape for concatenation
        # tracer_ratio is [1, 4], need to expand to [num_data_samples, 1, 4]
        if tracer_ratio.dim() == 2:
            expanded_tracer_ratio = tracer_ratio.unsqueeze(0).expand(num_data_samples, -1, -1)
        else:
            expanded_tracer_ratio = tracer_ratio.expand(num_data_samples, -1, -1)
        context = torch.cat([expanded_tracer_ratio, data_samples], dim=-1)

        # Vectorized sampling: expand contexts to (num_data_samples * num_param_samples, context_dim)
        # Each context is repeated num_param_samples times
        context_squeezed = (
            context.squeeze(1) if context.dim() == 3 else context
        )  # Shape: [num_data_samples, context_dim]
        # Expand: [num_data_samples, context_dim] -> [num_data_samples, num_param_samples, context_dim] -> [num_data_samples * num_param_samples, context_dim]
        expanded_context = (
            context_squeezed.unsqueeze(1).expand(-1, num_param_samples, -1).contiguous()
        )
        expanded_context = expanded_context.view(
            -1, expanded_context.shape[-1]
        )  # [num_data_samples * num_param_samples, context_dim]

        # Sample all parameters at once
        with torch.no_grad():
            param_samples = guide(expanded_context).sample(
                ()
            )  # Shape: [num_data_samples * num_param_samples, num_params]

        # Apply transformations if needed
        if self.transform_input and transform_output:
            param_samples = self.params_from_unconstrained(param_samples)
        self.apply_multipliers(param_samples)

        # Reshape to [num_data_samples, num_param_samples, num_params]
        param_samples = param_samples.view(num_data_samples, num_param_samples, -1)

        # Check for any constant columns and add tiny noise to prevent getdist from excluding them
        for i in range(param_samples.shape[2]):
            col = param_samples[:, :, i]
            if torch.all(col == col[0, 0]):
                if self.global_rank == 0:
                    print(
                        f"Column {i} ({self.cosmo_params[i]}) is constant with value {col[0, 0]}, adding tiny noise"
                    )
                noise_scale = abs(col[0, 0]) * 1e-10
                param_samples[:, :, i] = col + torch.randn_like(col) * noise_scale

        # Convert to numpy array: [num_data_samples, num_param_samples, num_params]
        param_samples_array = param_samples.cpu().numpy()

        return param_samples_array, y_np
    def sample_brute_force(
        self,
        tracer_ratio,
        grid_designs,
        grid_features,
        grid_params,
        designer,
        num_data_samples=100,
        num_param_samples=1000,
    ):

        rescaled_sigmas = torch.zeros(self.sigmas.shape, device=self.device)
        rescaled_sigmas[self.DH_idx] = self.sigmas[self.DH_idx] * torch.sqrt(
            (self.efficiency[self.DH_idx] * tracer_ratio) / self.nominal_passed_ratio[self.DH_idx]
        )
        if self.include_D_M:
            means = self.central_val
            rescaled_sigmas[self.DM_idx] = self.sigmas[self.DM_idx] * torch.sqrt(
                (self.efficiency[self.DM_idx] * tracer_ratio)
                / self.nominal_passed_ratio[self.DM_idx]
            )
            covariance_matrix = self.corr_matrix * (
                rescaled_sigmas.unsqueeze(-1) * rescaled_sigmas.unsqueeze(-2)
            )
        else:
            means = self.central_val[self.DH_idx]
            covariance_matrix = self.corr_matrix[self.DH_idx, self.DH_idx] * (
                rescaled_sigmas[self.DH_idx].unsqueeze(-1)
                * rescaled_sigmas[self.DH_idx].unsqueeze(-2)
            )

        with pyro.plate("data", num_data_samples):
            data_samples = pyro.sample(
                self.observation_labels[0], dist.MultivariateNormal(means, covariance_matrix)
            )

        post_samples = []
        post_input = {}
        for j in range(num_data_samples):
            for i, k in enumerate(grid_designs.names):
                post_input[k] = tracer_ratio[i].item()
            for i, k in enumerate(grid_features.names):
                post_input[k] = data_samples[j, i].item()
            posterior_pdf = designer.get_posterior(**post_input)
            param_samples = []
            flat_pdf = posterior_pdf.flatten()
            indices = np.array(list(np.ndindex(posterior_pdf.shape)))
            sampled_indices = np.random.choice(len(indices), size=num_param_samples, p=flat_pdf)
            indices = indices[sampled_indices]
            param_samples = []
            param_mesh = np.stack(
                np.meshgrid(
                    *[
                        getattr(grid_params, grid_params.names[i]).squeeze()
                        for i in range(len(grid_params.names))
                    ],
                    indexing="ij",
                ),
                axis=-1,
            )
            for i in range(num_param_samples):
                param_samples.append(param_mesh[tuple(indices[i])])
            post_samples.append(param_samples)
        param_samples = torch.tensor(np.array(post_samples), device=self.device)
        return param_samples.reshape(-1, len(grid_params.names))

    def brute_force_posterior(self, tracer_ratio, designer, grid_params, num_param_samples=1000):

        with pyro.plate("plate", num_param_samples):
            parameters = {}
            for i, (k, v) in enumerate(self.prior.items()):
                if isinstance(v, dist.Distribution):
                    parameters[k] = pyro.sample(k, v).unsqueeze(-1)
                else:
                    parameters[k] = v

        rescaled_sigmas = torch.zeros(grid_params.shape + (len(self.sigmas),), device=self.device)
        rescaled_sigmas[..., self.DH_idx] = self.sigmas[self.DH_idx] * torch.sqrt(
            (self.efficiency[self.DH_idx] * tracer_ratio) / self.nominal_passed_ratio[self.DH_idx]
        )
        if self.include_D_M:
            y = self.central_val
            rescaled_sigmas[..., self.DM_idx] = self.sigmas[self.DM_idx] * torch.sqrt(
                (self.efficiency[self.DM_idx] * tracer_ratio)
                / self.nominal_passed_ratio[self.DM_idx]
            )
            covariance_matrix = self.corr_matrix * (
                rescaled_sigmas.unsqueeze(-1) * rescaled_sigmas.unsqueeze(-2)
            )
        else:
            y = self.central_val[self.DH_idx]
            covariance_matrix = self.corr_matrix[self.DH_idx, self.DH_idx] * (
                rescaled_sigmas[..., self.DH_idx].unsqueeze(-1)
                * rescaled_sigmas[..., self.DH_idx].unsqueeze(-2)
            )
        with GridStack(grid_params):
            parameters = {
                k: torch.tensor(getattr(grid_params, k), device=self.device).unsqueeze(-1)
                for k in grid_params.names
            }
        mean = torch.zeros(grid_params.shape + (len(self.sigmas),), device=self.device)
        mean[..., self.DH_idx] = self.D_H_func(**parameters)

        if self.include_D_M:
            mean[..., self.DM_idx] = self.D_M_func(**parameters)
        else:
            mean = mean[..., self.DH_idx]

        # evaluate the multivariate normal likelihood
        likelihood = dist.MultivariateNormal(mean, covariance_matrix).log_prob(y).exp()

        # normalize the likelihood to get the posterior
        posterior_pdf = likelihood / likelihood.sum()

        flat_pdf = posterior_pdf.cpu().flatten()
        indices = np.array(list(np.ndindex(posterior_pdf.shape)))
        sampled_indices = np.random.choice(len(indices), size=num_param_samples, p=flat_pdf)
        indices = indices[sampled_indices]
        param_samples = []
        param_mesh = np.stack(
            np.meshgrid(
                *[
                    getattr(grid_params, grid_params.names[i]).squeeze()
                    for i in range(len(grid_params.names))
                ],
                indexing="ij",
            ),
            axis=-1,
        )
        for i in range(num_param_samples):
            param_samples.append(param_mesh[tuple(indices[i])])
        return torch.tensor(np.array(param_samples), device=self.device)

    def exact_prior_marginals(self, use_prior_flow=True):
        # Mirrors sample_parameters: a prior flow, or a 2D constraint drawn by
        # ConstrainedUniform2D, reshapes the marginals; the other parameters it
        # draws come straight from their priors.
        if use_prior_flow and self.prior_flow is not None:
            return set()
        drawn = {
            "bao": {"Om", "Ok", "w0", "wa", "hrdrag"},
            "shapefit": {"omega_cdm", "omega_b", "h", "ln10A_s", "n_s"},
        }[self.analysis]
        constrained = {
            p for c in self.param_constraints.values() for p in c["affected_parameters"]
        }
        return (set(self.prior) & drawn) - constrained

    def training_batch_stats(self, context):
        stats = self.prediction_stats()
        if self.likelihood_mode != "emulator":
            return stats
        # A draw outside the emulators' domain gets sigma at _SIGMA_CEILING, so its
        # simulated observations are ~1e8 against in-domain values of at most ~1e3.
        # Such draws are rare, unfamiliar inputs the flow can overflow on (NaN).
        # |y| above 1% of the ceiling flags them; a capped draw drops under it only
        # when every observation's noise is below 0.01 sigma.
        y = context[..., self.nominal_design.shape[-1]:]
        capped = (y.abs() > 1e-2 * self._SIGMA_CEILING).any(-1)
        # Always present in emulator mode: the trainer averages these over ranks by name.
        return {**stats,
                "frac_sigma_ceiling": capped.double().mean().item(),
                "frac_emulator_inputs_clamped": self._input_clamp_stats()}

    def prediction_stats(self):
        """ShapeFit: ``frac_f_sigmar_nonpositive``, the fraction of likelihood evaluations since
        the last call where a mean network gave f_sigmar <= 0 (or NaN) in any bin.

        f_sigmar, a growth rate times a fluctuation amplitude, is positive in every cosmology,
        so such a prediction is an extrapolation, and one draw's can dominate an EIG. The draws
        are kept: this only reports them, and warns the first time there are any. The counts
        accumulate on the device (_count_nonpositive_f_sigmar); they are read and reset here.
        BAO reports nothing.
        """
        if self.analysis != "shapefit":
            return {}
        counts = self.__dict__.pop("_f_sigmar_counts", None)
        if counts is None:
            return {"frac_f_sigmar_nonpositive": 0.0}
        frac = int(counts["rows"]) / counts["total"]
        if frac > 0 and not self.__dict__.get("_f_sigmar_warned"):
            self._f_sigmar_warned = True
            per_bin = ", ".join(f"{b} {100 * int(n) / counts['total']:.2g}%"
                                for b, n in zip(self.shapefit_bins, counts["bins"]) if n)
            import warnings
            warnings.warn(
                f"the ShapeFit mean emulators predicted f_sigmar <= 0, which is unphysical, in "
                f"{100 * frac:.2g}% of {counts['total']} likelihood evaluations ({per_bin}). These draws "
                "are outside what the networks learned and can dominate the EIG: restrict the "
                "prior or retrain. Logged as frac_f_sigmar_nonpositive; warned once.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {"frac_f_sigmar_nonpositive": frac}

    def _count_nonpositive_f_sigmar(self, mean):
        """Accumulate, on ``mean``'s device and without a host sync, how many ShapeFit mean
        vectors (..., 4 * n_bins) have f_sigmar <= 0 or NaN: per bin, and in any bin."""
        with torch.no_grad():
            f_sigmar = mean[..., self.shapefit_quantities.index("f_sigmar")::len(self.shapefit_quantities)]
            bad = ~(f_sigmar.reshape(-1, len(self.shapefit_bins)) > 0)
            counts = self.__dict__.setdefault("_f_sigmar_counts", {"bins": 0, "rows": 0, "total": 0})
            counts["bins"] = counts["bins"] + bad.sum(0)
            counts["rows"] = counts["rows"] + bad.any(-1).sum()
            counts["total"] += len(bad)

    def _input_clamp_stats(self):
        """Fraction of emulator evaluations since the last call whose cosmology input was clipped
        into its network's trained box (_emulator_predict), and warn once per network that does it.

        The counts accumulate on the device inside _emulator_predict, so the per-call cost is
        a few elementwise ops and no host sync; they are read and reset here, once per logged
        training step. 0.0 when nothing was evaluated.
        """
        rows = total = 0
        warned = self.__dict__.setdefault("_input_clamp_warned", set())
        for tracer_bin, emu in (getattr(self, "_emulators", None) or {}).items():
            counts = emu.get("_clamp_counts")
            if counts is None or not counts["total"]:
                continue
            n = int(counts["rows"])
            rows += n
            total += counts["total"]
            if n and emu["ckpt_path"] not in warned:
                warned.add(emu["ckpt_path"])
                below, above = counts["below"].tolist(), counts["above"].tolist()
                parts = [f"{p} below {emu['theta_lo'][i].item():.4g} ({below[i]})"
                         for i, p in enumerate(emu["param_names"]) if below[i]]
                parts += [f"{p} above {emu['theta_hi'][i].item():.4g} ({above[i]})"
                          for i, p in enumerate(emu["param_names"]) if above[i]]
                import warnings
                warnings.warn(
                    f"[{tracer_bin}] emulator inputs outside the trained box were clipped to its "
                    f"edge: {', '.join(parts)} of {counts['total']} evaluations so far. Logged per "
                    "step as frac_emulator_inputs_clamped; warned once per network.",
                    RuntimeWarning,
                )
            counts["rows"].zero_()
            counts["below"].zero_()
            counts["above"].zero_()
            counts["total"] = 0
        return rows / total if total else 0.0

    @staticmethod
    def _count_input_clamps(emu, x, lo, hi):
        """Accumulate, on x's device and without a host sync, how many evaluations had an input
        clipped into the trained box: per parameter below/above, and per row."""
        with torch.no_grad():
            flat = x.reshape(-1, x.shape[-1])
            below, above = flat < lo, flat > hi
            counts = emu.get("_clamp_counts")
            if counts is None:
                zeros = torch.zeros(flat.shape[-1], dtype=torch.long, device=flat.device)
                counts = emu["_clamp_counts"] = {
                    "below": zeros, "above": zeros.clone(),
                    "rows": torch.zeros((), dtype=torch.long, device=flat.device), "total": 0}
            counts["below"] += below.sum(0)
            counts["above"] += above.sum(0)
            counts["rows"] += (below | above).any(-1).sum()
            counts["total"] += flat.shape[0]

    def _in_prior_support(self, samples):
        """Mask of rows inside the uniform bounds and the constraints; samples (..., n_params)."""
        inside = torch.ones(samples.shape[:-1], dtype=torch.bool, device=samples.device)
        for i, name in enumerate(self.cosmo_params):
            if isinstance(self.prior[name], dist.Uniform):
                inside &= (samples[..., i] > self.prior[name].low) & (samples[..., i] < self.prior[name].high)
        for name, constraint in self.param_constraints.items():
            if name == "omega_m_domain":
                # Bounds the derived Omega_m, not the sum of its parameters.
                inside &= self._omega_m_in_domain(
                    *(samples[..., self.cosmo_params.index(p)] for p in self._OMEGA_M_COUPLED))
                continue
            if name == "matter_de_equality":
                inside &= self._matter_de_equality_in_domain(
                    {p: samples[..., self.cosmo_params.index(p)] for p in constraint["affected_parameters"]})
                continue
            total = sum(samples[..., self.cosmo_params.index(p)] for p in constraint["affected_parameters"])
            bounds = constraint["bounds"]
            if "lower" in bounds:
                inside &= total > bounds["lower"]
            if "upper" in bounds:
                inside &= total < bounds["upper"]
        return inside

    def _prior_flow_log_acceptance(self, n_samples=1_000_000):
        """Log of the PriorFlow's mass inside the prior support, which normalizes its truncation."""
        x = self.prior_flow.sample_tensor(n_samples)
        n_inside = int(self._in_prior_support(x).sum())
        if n_inside == 0:
            raise ValueError(
                "No prior-flow sample lies inside the prior support. Check that the flow was fit "
                "in the prior_args' raw parameter units."
            )
        if self.global_rank == 0:
            print(f"Prior flow: {n_inside / n_samples:.5f} of its mass lies inside the prior support")
        return math.log(n_inside / n_samples)

    def _sample_prior_flow(self, total_samples):
        if not isinstance(self.prior_flow, PriorFlow):
            return super()._sample_prior_flow(total_samples)
        # The flow's density spills past the box and constraints; truncate it by rejection.
        # Each draw covers the shortfall at the known acceptance (10% spare), so the
        # bijector's 1e7 request does not redraw 1e7 to top up a 0.3% rejection.
        acceptance = math.exp(self.prior_flow_metadata["log_acceptance"])
        kept, n_kept = [], 0
        while n_kept < total_samples:
            n_draw = math.ceil(1.1 * (total_samples - n_kept) / acceptance)
            x = self.prior_flow.sample_tensor(max(self.prior_flow_batch_size, n_draw))
            x = x[self._in_prior_support(x)]
            kept.append(x)
            n_kept += len(x)
        return torch.cat(kept)[:total_samples]

    def prior_flow_log_prob(self, samples):
        """Log-density of the truncated PriorFlow prior in raw parameter units; samples (..., n_params)."""
        flat = samples.reshape(-1, samples.shape[-1])
        log_prob = self.prior_flow.log_prob_tensor(flat) - self.prior_flow_metadata["log_acceptance"]
        log_prob = torch.where(self._in_prior_support(flat), log_prob, -math.inf)
        return log_prob.reshape(samples.shape[:-1])

    def prior_log_prob(self, samples):
        if self.prior_flow is not None:
            if not isinstance(self.prior_flow, PriorFlow):
                raise NotImplementedError(
                    "prior_log_prob does not support a trained posterior checkpoint as the prior; "
                    "use an unconditional PriorFlow or the explicit prior")
            return self.prior_flow_log_prob(samples)
        # omega_m_domain and matter_de_equality bound derived quantities: they cut the support, and
        # their acceptances normalize what is left. The other constraints bound a pair's sum.
        sums = [c for name, c in self.param_constraints.items()
                if name not in ("omega_m_domain", "matter_de_equality")]
        values = {name: samples[..., i] for i, name in enumerate(self.cosmo_params)}
        log_prob = constrained_prior_log_prob(self.prior, sums, values)
        if self.analysis == "shapefit":
            log_prob = log_prob - self._omega_m_log_acceptance - self._equality_log_acceptance
        return torch.where(self._in_prior_support(samples), log_prob, -math.inf)

    @profile_method
    def sample_parameters(self, sample_shape, prior=None, use_prior_flow=True):
        """
        Sample parameters from prior or from a trained posterior model if available.

        If prior_flow is set and use_prior_flow is True, samples are drawn from
        the posterior model at the nominal context. Otherwise, samples are drawn
        from the uniform prior.

        All samples are registered with pyro.sample for proper tracing.

        Args:
            sample_shape: Shape of the samples to draw.
            prior: Optional prior dict to sample from. Defaults to self.prior.
            use_prior_flow: If True (default), use prior_flow when available.
                Set to False to bypass prior_flow and sample from the explicit prior.
        """
        parameters = {}

        # Check if we should use a posterior model as prior
        if use_prior_flow and hasattr(self, "prior_flow") and self.prior_flow is not None:
            # Get raw samples from prior flow (shape: *sample_shape, n_params)
            samples = self._sample_prior_flow_cache(sample_shape)

            # Register each parameter with pyro.sample
            for i, param_name in enumerate(self.cosmo_params):
                param_values = samples[..., i]
                parameters[param_name] = pyro.sample(
                    param_name, dist.Delta(param_values)
                ).unsqueeze(-1)

            return parameters

        # Otherwise sample from explicit prior distributions
        if prior is None:
            prior = self.prior

        if self.analysis == "shapefit":
            return self._sample_shapefit_parameters(sample_shape, prior)

        # Handle constraints based on YAML configuration
        if hasattr(self, "param_constraints"):
            # Check for valid density constraint
            if "valid_densities" in self.param_constraints:
                # 0 < Om + Ok < 1
                OmOk_prior = {"Om": prior["Om"], "Ok": prior["Ok"]}
                OmOk = ConstrainedUniform2D(
                    OmOk_prior, **self.param_constraints["valid_densities"]["bounds"]
                )
                OmOk_samples = OmOk.sample(sample_shape)
                # The pair is uniform on the constrained region; record its density once, on Om.
                parameters["Om"] = pyro.sample(
                    "Om", PresampledPrior(OmOk_samples[..., 0], log_density=-math.log(float(OmOk.areas.sum())))
                ).unsqueeze(-1)
                parameters["Ok"] = pyro.sample("Ok", PresampledPrior(OmOk_samples[..., 1])).unsqueeze(-1)
            else:
                # Sample Om, Ok normally if no constraint or Ok not present
                if "Om" in prior.keys():
                    parameters["Om"] = pyro.sample("Om", prior["Om"]).unsqueeze(-1)
                if "Ok" in prior.keys():
                    parameters["Ok"] = pyro.sample("Ok", prior["Ok"]).unsqueeze(-1)

            # Check for high z matter domination constraint
            if "high_z_matter_dom" in self.param_constraints:
                # w0 + wa < 0
                w0wa_prior = {"w0": prior["w0"], "wa": prior["wa"]}
                w0wa = ConstrainedUniform2D(
                    w0wa_prior, **self.param_constraints["high_z_matter_dom"]["bounds"]
                )
                w0wa_samples = w0wa.sample(sample_shape)
                # Uniform on the constrained region; density recorded once, on w0 (see Om/Ok).
                parameters["w0"] = pyro.sample(
                    "w0", PresampledPrior(w0wa_samples[..., 0], log_density=-math.log(float(w0wa.areas.sum())))
                ).unsqueeze(-1)
                parameters["wa"] = pyro.sample("wa", PresampledPrior(w0wa_samples[..., 1])).unsqueeze(-1)
            else:
                # Sample w0, wa normally if no constraint or wa not present
                if "w0" in prior.keys():
                    parameters["w0"] = pyro.sample("w0", prior["w0"]).unsqueeze(-1)
                if "wa" in prior.keys():
                    parameters["wa"] = pyro.sample("wa", prior["wa"]).unsqueeze(-1)
        else:
            # if no parameter constraints defined
            if "Om" in prior.keys():
                parameters["Om"] = pyro.sample("Om", prior["Om"]).unsqueeze(-1)
            if "w0" in prior.keys():
                parameters["w0"] = pyro.sample("w0", prior["w0"]).unsqueeze(-1)

        # Always sample hrdrag
        parameters["hrdrag"] = pyro.sample("hrdrag", prior["hrdrag"]).unsqueeze(-1)

        return parameters

    # Fixed neutrino density of the DESI fiducial (one massive neutrino, 0.06 eV), as in
    # tracer_forecast_emulator bao/core.py _OMEGA_NU_FID. Enters the derived Omega_m that bounds
    # the shapefit emulators' training domain.
    _OMEGA_NU_FID = 0.06 / 93.14

    _OMEGA_M_COUPLED = ("omega_cdm", "omega_b", "h")

    def _omega_m_in_domain(self, omega_cdm, omega_b, h):
        bounds = self.param_constraints["omega_m_domain"]["bounds"]
        omega_m = (omega_cdm + omega_b + self._OMEGA_NU_FID) / h ** 2
        return (omega_m >= bounds["lower"]) & (omega_m <= bounds["upper"])

    def _omega_m_domain_log_acceptance(self, n_chunks=4, chunk_size=10_000_000):
        """log P(accept) of the omega_m_domain cut under the independent prior.

        The truncated prior's normalizer. Monte Carlo over n_chunks * chunk_size draws:
        relative error ~2e-4 at the defaults, i.e. a ~2e-4 nat, design-independent shift
        of H_prior. Seeded under a forked RNG, so every rank gets the same value and the
        run's seeded stream is untouched.
        """
        if "omega_m_domain" not in self.param_constraints:
            raise ValueError(
                "analysis='shapefit' needs the 'omega_m_domain' constraint in prior_args: "
                "the emulators are only trained on Omega_m inside it.")
        accepted = 0
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(0)
            for _ in range(n_chunks):
                draws = {n: self.prior[n].sample((chunk_size,)) for n in self._OMEGA_M_COUPLED}
                accepted += int(self._omega_m_in_domain(**draws).sum())
        return math.log(accepted / (n_chunks * chunk_size))

    def _matter_de_equality_in_domain(self, draws):
        """Rows where matter outweighs dark energy at every redshift above the constraint's bound."""
        omega_m = (draws["omega_cdm"] + draws["omega_b"] + self._OMEGA_NU_FID) / draws["h"] ** 2
        return matter_outweighs_de_above(
            self.param_constraints["matter_de_equality"]["bounds"]["upper"], omega_m, draws["w0"], draws["wa"])

    def _matter_de_equality_log_acceptance(self, n_samples=10_000_000):
        """log P(accept) of the matter_de_equality cut, given that the other constraints hold; 0 without it.

        Monte Carlo, seeded under a forked RNG like _omega_m_domain_log_acceptance.
        """
        if "matter_de_equality" not in self.param_constraints:
            return 0.0
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(0)
            inside = self._matter_de_equality_in_domain(self._draw_shapefit_constrained((n_samples,), self.prior))
        return math.log(int(inside.sum()) / n_samples)

    def _draw_shapefit_constrained(self, shape, prior):
        """Draws of the parameters under omega_m_domain and high_z_matter_dom, each constraint on its own."""
        coupled = self._OMEGA_M_COUPLED
        draws = {name: prior[name].sample(shape) for name in coupled}
        while True:
            reject = ~self._omega_m_in_domain(**draws)
            if not reject.any():
                break
            for name in coupled:
                draws[name] = torch.where(reject, prior[name].sample(shape), draws[name])
        if "high_z_matter_dom" in self.param_constraints:
            w0wa_samples = self._w0wa_prior(prior).sample(shape)
            draws["w0"], draws["wa"] = w0wa_samples[..., 0], w0wa_samples[..., 1]
        return draws

    def _w0wa_prior(self, prior):
        return ConstrainedUniform2D(
            {"w0": prior["w0"], "wa": prior["wa"]},
            **self.param_constraints["high_z_matter_dom"]["bounds"])

    def _sample_shapefit_parameters(self, sample_shape, prior):
        """Draw the omega-basis cosmology, rejecting Omega_m outside the emulator domain.

        The shapefit training generator rejects samples whose derived
        Omega_m = (omega_cdm + omega_b + omega_nu) / h^2 falls outside
        [lower, upper] (tracer_forecast_emulator shapefit/core.py _check_omega_m; ~62% of the
        raw prior box), so the emulators are only valid inside it. The
        ``omega_m_domain`` constraint carries those bounds; rejected rows are redrawn
        jointly from the prior until every row is inside. Under ``high_z_matter_dom``
        (base_w_wa) the (w0, wa) pair is uniform on w0 + wa < 0, as in the BAO models and
        the emulators' training generator. The other parameters are independent.

        ``matter_de_equality`` (optional, base_w_wa) couples all five: rows where dark energy
        outweighs matter above its redshift bound are redrawn jointly, so the accepted draws
        follow the same prior restricted to the rest. Its -log P(accept) also goes on omega_cdm.

        Accepted draws have density prior(theta) * 1[in domain] / P(accept). Each coupled
        site records its marginal prior log-density, and omega_cdm also carries
        -log P(accept), so the trace's summed prior log-prob (and hence H_prior) is exact;
        a plain Delta would score 0 (see PresampledPrior). The (w0, wa) pair records its
        uniform density once, on w0.
        """
        if prior is not self.prior:
            raise ValueError(
                "shapefit's Omega_m acceptance is computed for self.prior; sampling another "
                "prior would record the wrong truncated density.")
        shape = torch.Size(sample_shape)
        coupled = self._OMEGA_M_COUPLED
        draws = self._draw_shapefit_constrained(shape, prior)
        if "matter_de_equality" in self.param_constraints:
            while True:
                reject = ~self._matter_de_equality_in_domain(draws)
                n_reject = int(reject.sum())
                if n_reject == 0:
                    break
                redrawn = self._draw_shapefit_constrained((n_reject,), prior)
                for name in draws:
                    draws[name][reject] = redrawn[name]
        log_densities = {name: prior[name].log_prob(draws[name]) for name in coupled}
        log_densities[coupled[0]] = (
            log_densities[coupled[0]] - self._omega_m_log_acceptance - self._equality_log_acceptance)

        if "high_z_matter_dom" in self.param_constraints:
            log_densities["w0"] = -math.log(float(self._w0wa_prior(prior).areas.sum()))
            log_densities["wa"] = 0.0

        parameters = {}
        for name in prior:
            if name in draws:
                parameters[name] = pyro.sample(
                    name, PresampledPrior(draws[name], log_density=log_densities[name])).unsqueeze(-1)
            else:
                parameters[name] = pyro.sample(name, prior[name]).unsqueeze(-1)
        return parameters

    @staticmethod
    def resolve_emulator_checkpoints(analysis, cosmo_model, dataset, quantity):
        """Resolve emulator checkpoint paths for one (analysis, cosmo_model, dataset, quantity).

        Emulator checkpoints live in emulators.yaml under
        <analysis>.<dataset>.<cosmo_model>.<quantity>, mirroring the storage path
        models/{dataset}/{cosmo_model}/{quantity}/. ``quantity`` is tracer-forecast-emulator's
        ``--quantity``: the forecast space for bao (config | fourier, one per run, set by
        ``emulator_space``), and mean or covar for shapefit (both loaded together).
        Relative paths resolve against tracer-forecast-emulator's data root
        (``util.data_root``: $SCRATCH/tracer-forecast-emulator, or $TFE_DATA_ROOT),
        at {root}/{analysis}/models/{dataset}/{cosmo_model}/;
        absolute paths are used verbatim; null -> fall back to fixed DESI nominal covariance
        (bao only).

        The {analysis} segment is required: the emulator repo stores each analysis in its own
        subtree, and 'covar' is a valid quantity for both bao and shapefit, so an analysis-less
        path is ambiguous. Omitting it resolves to a non-existent directory, which this method
        reports as null -> every bin silently falls back to the fixed DESI covariance instead of
        using the emulator at all.

        Returns:
            dict mapping tracer-bin -> absolute checkpoint path (or None for fallback bins).
        """
        emulators_yaml_path = get_experiment_config_path("num_tracers", "emulators.yaml")
        with open(emulators_yaml_path, "r") as f:
            all_emulators = yaml.safe_load(f)
        by_analysis = all_emulators.get(analysis, {})
        if dataset not in by_analysis:
            raise ValueError(
                f"No emulator checkpoints for dataset '{dataset}' under '{analysis}' "
                f"in emulators.yaml (have: {sorted(by_analysis)})"
            )
        by_dataset = by_analysis[dataset]
        if cosmo_model not in by_dataset:
            raise ValueError(
                f"Cosmo model '{cosmo_model}' has no emulator entry under "
                f"{analysis}.{dataset} in emulators.yaml (have: {sorted(by_dataset)})"
            )
        by_quantity = by_dataset[cosmo_model]
        if quantity is None:
            raise ValueError(
                f"emulator_space is required: {analysis}.{dataset}.{cosmo_model} in "
                f"emulators.yaml is keyed by forecast space (have: {sorted(by_quantity)}). "
                f"Set it in train_args.yaml or pass --emulator-space."
            )
        if quantity not in by_quantity:
            raise ValueError(
                f"No emulator checkpoints for '{quantity}' under "
                f"{analysis}.{dataset}.{cosmo_model} (have: {sorted(by_quantity)})"
            )
        entry = by_quantity[quantity]

        from tracer_forecast_emulator.util import data_root
        base_dir = os.path.join(
            str(data_root(analysis)), "models", dataset, cosmo_model)
        return {
            tb: (None if p is None else (p if os.path.isabs(p) else os.path.normpath(os.path.join(base_dir, p))))
            for tb, p in entry.items()
        }

    def _load_emulators(self):
        """Load trained NN emulators for each tracer bin from checkpoint files.

        Tracer bins whose checkpoint is null (None) are skipped and recorded in
        ``self._emulator_fallback_bins``; their covariance blocks fall back to the
        fixed DESI nominal covariance in ``_build_emulator_covariance``. A ``.npz``
        path is a table (``_load_emulator_table``), held in ``self._emulator_tables``.
        """
        self._emulators = {}
        self._emulator_tables = {}
        self._emulator_fallback_bins = []
        for tracer_bin, ckpt_path in self._emulator_checkpoints.items():
            if ckpt_path is None:
                self._emulator_fallback_bins.append(tracer_bin)
                continue
            if ckpt_path.endswith(".npz"):
                self._emulator_tables[tracer_bin] = self._load_emulator_table(tracer_bin, ckpt_path)
                continue
            self._emulators[tracer_bin] = self._load_emulator(ckpt_path)

        if self.global_rank == 0:
            self._print_emulator_summary(self._emulators)
            for tb, tab in self._emulator_tables.items():
                print(f"  {tb}  table, output {tab['output']}, n_ratio "
                      f"[{np.exp(tab['log_r'][0].item()):.3g}, {np.exp(tab['log_r'][-1].item()):.3g}]"
                      f"{'' if self.lya_accounting == 'qso_coupled' else ' (held nominal: lya_accounting=' + self.lya_accounting + ')'}")
                print(f"     {tab['path']}  | {tab['provenance']}")
            if self._emulator_fallback_bins:
                print(
                    f"No emulator checkpoint for tracer bins {self._emulator_fallback_bins}; "
                    f"falling back to fixed DESI nominal covariance for these."
                )

    def _load_emulator(self, ckpt_path):
        """Load one emulator checkpoint into the dict ``_emulator_predict`` consumes."""
        from tracer_forecast_emulator.util import DEFAULT_SIGMA_FLOOR, load_model, model_label

        # Sigma clamps passed to decode_and_unscale. The floor is the
        # emulator's own convention (single-sourced from util, so it can't drift
        # from what the model was decoded with); the ceiling is a bedcosmo choice
        # (util has no default -- it defaults OFF) that caps non-detection-tail
        # extrapolation so the covariance stays finite and PD. See _SIGMA_CEILING.
        self._sigma_floor = DEFAULT_SIGMA_FLOOR
        self._sigma_ceiling = self._SIGMA_CEILING

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        # A trained network predicts absolute sigmas; a checkpoint that says otherwise
        # was written for a consumer this method is not.
        if ckpt.get("output", "absolute") != "absolute":
            raise ValueError(f"{ckpt_path}: emulator checkpoints must have output='absolute'; "
                             f"got {ckpt.get('output')!r}")
        # load_model builds the network in the default dtype, which bedcosmo sets to float64.
        # It was trained in its checkpoint's float32: float64 is several times slower on a GPU.
        dtype = next(iter(ckpt["state_dict"].values())).dtype
        model = load_model(ckpt).to(device=self.device, dtype=dtype)
        model.requires_grad_(False)

        # The trained N_tracers box. Checkpoints that record it (x_train_min /
        # x_train_max) give it exactly, and N below its floor is clamped to the
        # floor in _emulator_predict: σ there is the floor's σ, which carries
        # ~1e-4 of DR1's information at a 0.01x floor, so the clamp stands in for
        # "no information" without extrapolating the net. Older checkpoints only
        # have the standardization stats, from which the box is estimated for a
        # uniform draw (mu -+ sqrt(3)*sigma, in log space for a log input); they
        # are never clamped and only warn on gross extrapolation.
        pnames = list(ckpt["param_names"])
        log_inputs = list(ckpt.get("log_inputs") or [])
        n_index = pnames.index("N_tracers") if "N_tracers" in pnames else None
        n_train_lo = n_train_hi = n_floor = None
        if n_index is not None and ckpt.get("x_train_min") is not None:
            n_train_lo = float(ckpt["x_train_min"].reshape(-1)[n_index])
            n_train_hi = float(ckpt["x_train_max"].reshape(-1)[n_index])
            n_floor = n_train_lo
        elif n_index is not None:
            xmu = ckpt["x_mu"].reshape(-1)[n_index].item()
            half = (3.0 ** 0.5) * ckpt["x_sigma"].reshape(-1)[n_index].item()
            n_train_lo, n_train_hi = xmu - half, xmu + half
            if "N_tracers" in log_inputs:
                n_train_lo, n_train_hi = math.exp(n_train_lo), math.exp(n_train_hi)

        # The trained box of every other input (the cosmology): the net is evaluated
        # with each one clipped into it (_emulator_predict). Outside it the net
        # extrapolates, and a tempered prior can reach there: base_omegak_w_wa's
        # reaches Om = 0.01 against a trained floor of 0.051 (below ~0.05 the
        # cosmology is unphysical anyway, omega_cdm < 0), where the extrapolated
        # sigma hit _SIGMA_CEILING, the simulated data reached ~1e8 and the flow's
        # loss overflowed. Only a checkpoint that records its box is clamped;
        # N_tracers keeps its floor-only clamp above.
        theta_lo = theta_hi = None
        if ckpt.get("x_train_min") is not None:
            theta_lo = ckpt["x_train_min"].reshape(-1).to(self.device).clone()
            theta_hi = ckpt["x_train_max"].reshape(-1).to(self.device).clone()
            if n_index is not None:
                theta_lo[n_index] = -math.inf
                theta_hi[n_index] = math.inf

        # scale_data.py recipe recorded by train.py. Empty = unscaled (legacy).
        # Must be passed to decode_and_unscale or σ comes back still multiplied
        # by the scale factor (e.g. hrdrag ~ 100) and hits _SIGMA_CEILING.
        scale_expressions = list(ckpt.get("scale_expressions") or [])

        # The label cap the network was trained under (tracer-forecast-emulator
        # scale_data.py --sigma-cap), or None. Training rows whose
        # s = max_j sigma_j * sqrt(N / n_ref) exceeded the cap were scaled down onto it,
        # so s = cap already means "effectively unconstrained" to the network. Its
        # output can still overshoot the cap (by orders of magnitude at some prior
        # draws), which says nothing more about the physics but feeds the flow
        # simulated data far outside anything it sees elsewhere. _emulator_predict
        # applies the same rule to the output.
        sigma_cap = ckpt.get("sigma_cap")
        cap_value = cap_n_ref = None
        if sigma_cap is not None:
            cap_value, cap_n_ref = float(sigma_cap["value"]), sigma_cap.get("n_ref")
            if cap_n_ref is None or n_index is None:
                raise ValueError(f"{ckpt_path}: sigma_cap needs the tracer's n_ref and an "
                                 f"N_tracers input; got n_ref={cap_n_ref!r}, inputs {pnames}")
            cap_n_ref = float(cap_n_ref)

        return {
            "model": model,
            "n_train_lo": n_train_lo,
            "n_train_hi": n_train_hi,
            "n_index": n_index,
            "n_floor": n_floor,
            "theta_lo": theta_lo,
            "theta_hi": theta_hi,
            "log_inputs": log_inputs,
            "param_names": list(ckpt["param_names"]),
            "target_names": list(ckpt["target_names"]),
            "x_mu": ckpt["x_mu"].to(self.device),
            "x_sigma": ckpt["x_sigma"].to(self.device),
            "y_mu": ckpt["y_mu"].to(self.device),
            "y_sigma": ckpt["y_sigma"].to(self.device),
            "log_normalize": ckpt.get("log_normalize", False),
            "y_linthresh": (
                ckpt["y_linthresh"].to(self.device)
                if ckpt.get("y_linthresh") is not None
                else None
            ),
            "scale_expressions": scale_expressions,
            "sigma_cap": cap_value,
            "sigma_cap_n_ref": cap_n_ref,
            # Provenance, for the summary printed below. A forecast is only
            # as good as the emulator behind it, and the run log is the only
            # place that pairing is recorded.
            "ckpt_path": str(ckpt_path),
            "arch": model_label(ckpt.get("architecture", "resnet"), ckpt["model_kwargs"]),
            "n_params": sum(p_.numel() for p_ in model.parameters()),
            "git_commit": str(ckpt.get("git_commit", "") or ""),
        }

    _TABLE_TARGETS = {
        "absolute": ("sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"),
        "ratio_to_nominal": ("ratio_sigma_DH_over_rd", "ratio_sigma_DM_over_rd", "delta_rho"),
    }

    def _load_emulator_table(self, tracer_bin, path):
        """Load a self-describing table (tracer-forecast-emulator bao/lya.py) for one bin.

        The file declares how it is applied: ``kind`` must be "table", and ``output``
        is either

        - "absolute": the block is the tabulated sigma_DH, sigma_DM and rho, the forecast's
          own errors, as the networks give for the other bins. They are in units of the
          table's fiducial ``hrdrag`` (h r_d), and sigma(D/r_d) scales exactly as 1/(h r_d),
          so at another h r_d they are multiplied by hrdrag / h r_d.
        - "ratio_to_nominal": sigma_DH and sigma_DM of the bin's reference (DESI nominal)
          block are multiplied by the tabulated ratios and its correlation shifted by
          delta_rho.

        Both are functions of n_ratio = N / ``n_nominal``. ``n_nominal`` must equal the
        dataset's passed count, so a table built for one release cannot be applied to
        another.
        """
        t = np.load(path, allow_pickle=False)
        kind, output = str(t["kind"]), str(t["output"])
        if kind != "table":
            raise ValueError(f"{path}: unknown emulator file kind {kind!r}; expected 'table'")
        if output not in self._TABLE_TARGETS:
            raise ValueError(f"{path}: table output {output!r} is not supported; "
                             f"expected one of {sorted(self._TABLE_TARGETS)}")
        if list(t["param_names"]) != ["N_tracers"]:
            raise ValueError(f"{path}: table inputs {list(t['param_names'])}; expected ['N_tracers']")
        if tuple(t["target_names"]) != self._TABLE_TARGETS[output]:
            raise ValueError(f"{path}: table targets {list(t['target_names'])}; "
                             f"expected {list(self._TABLE_TARGETS[output])}")
        hrdrag = None
        if output == "absolute":
            if "hrdrag" not in t.files:
                raise ValueError(f"{path}: an absolute table must record the hrdrag it is in units of")
            hrdrag = float(t["hrdrag"])
        if str(t["tracer_bin"]) != tracer_bin:
            raise ValueError(f"{path}: table is for {str(t['tracer_bin'])!r}, slot is {tracer_bin!r}")
        desi_name = self._EMULATOR_TRACER_TO_DESI[tracer_bin]
        passed = float(self.desi_data.loc[self.desi_data["tracer"] == desi_name, "passed"].iloc[0])
        if not np.isclose(float(t["n_nominal"]), passed, rtol=1e-9):
            raise ValueError(f"{path}: table n_nominal {float(t['n_nominal']):,.0f} != "
                             f"{self.dataset} passed count {passed:,.0f} for {desi_name}")
        log_r = np.asarray(t["log_n_ratio"], float)
        if np.any(np.diff(log_r) <= 0):
            raise ValueError(f"{path}: log_n_ratio is not increasing")
        as_t = lambda a: torch.as_tensor(np.asarray(a, float), device=self.device, dtype=torch.float64)
        return dict(path=path, output=output, n_nominal=passed, log_r=as_t(log_r),
                    values=as_t(t["values"]), hrdrag=hrdrag,
                    provenance=str(t.get("provenance", "")))

    def _table_values(self, tracer_bin, n_tracers):
        """The table's three targets at the design's N, linear in log(n_ratio).

        Held at the table's nominal row unless lya_accounting is "qso_coupled": the
        other accountings pin the Lya error at nominal. N outside the table's grid is
        clamped to its edge with a one-time warning.
        """
        tab = self._emulator_tables[tracer_bin]
        n = torch.as_tensor(n_tracers[tracer_bin], dtype=torch.float64, device=self.device)
        if tracer_bin != "Lya_QSO" or self.lya_accounting != "qso_coupled":
            n = torch.full_like(n, tab["n_nominal"])
        x = torch.log(n / tab["n_nominal"])
        lo, hi = tab["log_r"][0], tab["log_r"][-1]
        if ((x < lo) | (x > hi)).any() and tab["path"] not in self._n_extrap_warned:
            self._n_extrap_warned.add(tab["path"])
            print(f"Warning: {tracer_bin} n_ratio outside the table's "
                  f"[{torch.exp(lo).item():.3g}, {torch.exp(hi).item():.3g}]; clamped to its edge.")
        x = x.clamp(lo, hi)
        i = torch.searchsorted(tab["log_r"], x.contiguous()).clamp(1, len(tab["log_r"]) - 1)
        x0, x1 = tab["log_r"][i - 1], tab["log_r"][i]
        w = ((x - x0) / (x1 - x0)).unsqueeze(-1)
        v = tab["values"][i - 1] * (1 - w) + tab["values"][i] * w
        return v[..., 0], v[..., 1], v[..., 2]

    def _fill_table_block(self, covariance, tracer_bin, n_tracers, ref_cov, hrdrag_phys=None):
        """Write a table bin's block: the table's own sigmas and rho ("absolute", in units
        of h r_d = ``hrdrag_phys``, the table's fiducial when None), or the reference
        block rescaled per the table ("ratio_to_nominal")."""
        desi_name = self._EMULATOR_TRACER_TO_DESI.get(tracer_bin)
        rows = self.desi_data.index[self.desi_data["tracer"] == desi_name].tolist()
        if not rows:
            return
        quantities = self.desi_data.loc[rows, "quantity"].tolist()
        if set(quantities) != {"DM_over_rs", "DH_over_rs"}:
            raise ValueError(f"table bin '{tracer_bin}' needs a (DH, DM) block; got {quantities}")
        dh, dm = rows[quantities.index("DH_over_rs")], rows[quantities.index("DM_over_rs")]
        tab = self._emulator_tables[tracer_bin]
        from tracer_forecast_emulator.util import cov_block_from_marginals

        if tab["output"] == "absolute":
            v_dh, v_dm, v_rho = self._table_values(tracer_bin, n_tracers)
            scale = 1.0 if hrdrag_phys is None else tab["hrdrag"] / torch.as_tensor(
                hrdrag_phys, dtype=torch.float64, device=self.device)
            sig_dh, sig_dm = v_dh * scale, v_dm * scale
            rho = v_rho.clamp(-1 + 1e-6, 1 - 1e-6)
        else:
            if tracer_bin != "Lya_QSO" or self.lya_accounting != "qso_coupled":
                for i in rows:
                    for j in rows:
                        covariance[..., i, j] = ref_cov[i, j]
                return
            r_dh, r_dm, d_rho = self._table_values(tracer_bin, n_tracers)
            s_dh, s_dm = torch.sqrt(ref_cov[dh, dh]), torch.sqrt(ref_cov[dm, dm])
            rho = (ref_cov[dh, dm] / (s_dh * s_dm) + d_rho).clamp(-1 + 1e-6, 1 - 1e-6)
            sig_dh, sig_dm = s_dh * r_dh, s_dm * r_dm
        c11, c12, c22 = cov_block_from_marginals(sig_dh, sig_dm, rho)
        covariance[..., dh, dh] = c11
        covariance[..., dm, dm] = c22
        covariance[..., dh, dm] = c12
        covariance[..., dm, dh] = c12

    def _print_emulator_summary(self, emulators):
        """Log WHICH emulators were loaded and their defining properties.

        Every forecast this class produces is conditioned on these checkpoints, and
        a run log that records only "loaded 6 emulators" cannot be audited later:
        the same tracer name has meant a 6/4/4 unscaled net and a 64/6/4 net trained
        on hrdrag-scaled targets within one week. Printing the path, architecture,
        target transform and scaling recipe makes a stale or mixed pool obvious at a
        glance instead of after re-deriving it from the numbers.
        """
        if not emulators:
            print("No emulators loaded; every tracer bin falls back to the fixed "
                  "DESI nominal covariance.")
            return
        print(f"Loaded {len(emulators)} emulator(s):")
        w = max(len(tb) for tb in emulators)
        for tb, emu in emulators.items():
            n_lo, n_hi = emu.get("n_train_lo"), emu.get("n_train_hi")
            nbox = (f"N[{n_lo:.3g}, {n_hi:.3g}]" if n_lo is not None else "N box unknown")
            if "N_tracers" in emu.get("log_inputs", []):
                nbox += " log-N"
            if emu.get("n_floor") is not None:
                nbox += " (clamped below)"
            print(f"  {tb:<{w}}  {emu['arch']} ({emu['n_params']:,} params)  "
                  f"{'symlog' if emu['log_normalize'] else 'raw'}  {nbox}")
            print(f"  {'':<{w}}  {emu['ckpt_path']}")
            # An empty recipe is meaningful, not missing: it says the targets are
            # already physical. Say so rather than printing nothing.
            recipe = (" * ".join(emu["scale_expressions"]) if emu["scale_expressions"]
                      else "none (targets already physical)")
            extra = f"  git {emu['git_commit'][:8]}" if emu["git_commit"] else ""
            if emu.get("sigma_cap") is not None:
                recipe += f"  | sigma cap {emu['sigma_cap']:g} (sigma*sqrt(N/{emu['sigma_cap_n_ref']:.6g}))"
            print(f"  {'':<{w}}  targets {', '.join(emu['target_names'])}"
                  f"  | inputs {', '.join(emu['param_names'])}"
                  f"  | scaling: {recipe}{extra}")

    def _emulator_predict(self, emu, emulator_input):
        """Run differentiable inference through an emulator.

        Args:
            emu: A loaded emulator (``_load_emulator`` output), e.g. self._emulators['LRG1'].
            emulator_input: Tensor of shape (..., in_dim) with columns
                matching the checkpoint's ``param_names`` (raw / physical).

        Returns:
            Tensor of shape (..., n_targets) in physical units (σ ≥ sigma_floor;
            ρ from tanh decode). Target order matches the checkpoint's
            ``target_names``. The network itself runs in its checkpoint's
            dtype (float32); the inputs are standardized and the outputs
            decoded in float64, which is also the dtype returned.
            Checkpoints trained on scale_data.py-rewritten
            labels are unscaled here via ``decode_and_unscale``. N_tracers below
            a recorded training floor is evaluated at the floor (see
            ``_load_emulator``), so a class with no fibers is finite under a
            log-N input. The other inputs (the cosmology) are clipped into the
            recorded training box before the net sees them, so a prior draw
            outside it gets the box edge's covariance, not an extrapolation.
            The scale-expression unscaling (e.g. ``sigma_*:hrdrag``) still uses
            the draw's own values: those scalings are exact, so the clipped net
            output times the true factor is the right sigma.
        """
        from tracer_forecast_emulator.util import decode_and_unscale, standardize_emulator_inputs

        x = emulator_input.to(torch.float64)
        if emu.get("n_floor") is not None:
            i = emu["n_index"]
            x = torch.cat([x[..., :i], x[..., i:i + 1].clamp(min=emu["n_floor"]),
                           x[..., i + 1:]], dim=-1)
        x_net = x
        if emu.get("theta_lo") is not None:
            lo, hi = emu["theta_lo"].to(torch.float64), emu["theta_hi"].to(torch.float64)
            self._count_input_clamps(emu, x, lo, hi)
            x_net = torch.clamp(x, min=lo, max=hi)
        x_norm = standardize_emulator_inputs(x_net, emu)
        model_dtype = next(emu["model"].parameters()).dtype
        y_norm = emu["model"](x_norm.to(model_dtype)).to(torch.float64)
        # Numerical guard on non-detection / out-of-domain extrapolation: cap
        # sigma to a finite ceiling (inf/nan -> ceiling; encodes "no info") and
        # pull rho strictly inside (-1, 1) so the assembled covariance is always
        # finite and every 2x2 block is strictly positive-definite. Both are
        # applied inside the decode (rho clip is always-on there; the ceiling is
        # opt-in via sigma_ceiling and off for training/eval). Floor/ceiling run
        # AFTER unscaling so they keep physical units (see _SIGMA_CEILING).
        y = decode_and_unscale(
            y_norm,
            emu["y_mu"].to(torch.float64),
            emu["y_sigma"].to(torch.float64),
            emu["target_names"],
            log_normalize=emu["log_normalize"],
            y_linthresh=emu["y_linthresh"],
            sigma_floor=self._sigma_floor,
            sigma_ceiling=self._sigma_ceiling,
            scale_expressions=emu["scale_expressions"],
            x_raw=x,
            param_names=emu["param_names"],
        )
        if emu.get("sigma_cap") is not None:
            y = self._apply_sigma_cap(emu, y, emulator_input)
        return y

    @staticmethod
    def _apply_sigma_cap(emu, y, emulator_input):
        """Bring the output onto the checkpoint's training label cap where it overshoots.

        The training rule, applied to the prediction: per row
        s = max_j sigma_j * sqrt(N / n_ref) over the sigma_* targets, and where s > cap
        every sigma_* target is multiplied by cap / s (rho untouched). N is the draw's
        own N_tracers. Differentiable; rows at or below the cap pass through unchanged.
        """
        sig = [j for j, t in enumerate(emu["target_names"]) if t.startswith("sigma_")]
        n = emulator_input[..., emu["n_index"]].to(y.dtype)
        # N below one tracer is held at one: sqrt has an infinite slope at 0, which
        # would turn the zero gradient of an uncapped row into NaN.
        s = y[..., sig].amax(dim=-1) * torch.sqrt(n.clamp(min=1.0) / emu["sigma_cap_n_ref"])
        cap = emu["sigma_cap"]
        # cap / max(s, cap): 1 at or below the cap, never a division by zero.
        factor = (cap / torch.clamp(s, min=cap)).unsqueeze(-1)
        is_sigma = torch.zeros(y.shape[-1], dtype=torch.bool, device=y.device)
        is_sigma[sig] = True
        return torch.where(is_sigma, y * factor, y)

    # How far outside the trained N_tracers box counts as "gross" extrapolation
    # worth warning about. Values far beyond the box (e.g. raw counts, a bad
    # hrdrag_multiplier) indicate a wiring bug, so we warn. Only a checkpoint
    # that records its training box is clamped, and only at the floor (see
    # _load_emulator); one without it keeps its small excursions unbiased.
    _N_EXTRAP_LO = 0.5   # warn below 0.5 x trained low
    _N_EXTRAP_HI = 2.0   # warn above 2.0 x trained high

    def _report_emulator_coverage(self):
        """Compare each emulator's trained N box with the N the designs feed it.

        Prints one line per network on rank 0, in tracer counts and, for a bin fed by a
        single class, in that class's fraction of the budget, and warns when any design
        asks for N above the trained top: the net is extrapolated there. N below the
        trained floor is clamped (``_load_emulator``), so only the top is checked.
        Covers the BAO networks and both ShapeFit networks (mean, covar) per bin.
        """
        designs = getattr(self, "designs", None)
        if designs is None or designs.numel() == 0:
            return
        x = designs.to(torch.float64)
        # (name, emulator, per-class N weights in tracer counts, N offset)
        nets = []
        for tracer_bin, emu in (getattr(self, "_emulators", None) or {}).items():
            desi_name = self._EMULATOR_TRACER_TO_DESI.get(tracer_bin)
            rows = self.desi_data.index[self.desi_data["tracer"] == desi_name].tolist()
            if rows:
                nets.append((tracer_bin, emu,
                             self._passed_weights[rows[0]] * self.nominal_total_obs,
                             float(self._passed_offset[rows[0]]) * self.nominal_total_obs))
        for quantity, by_bin in (getattr(self, "_shapefit_emulators", None) or {}).items():
            for i, tracer_bin in enumerate(self.shapefit_bins):
                nets.append((f"{tracer_bin} {quantity}", by_bin[tracer_bin],
                             self._shapefit_n_weights[i], float(self._shapefit_n_offset[i])))
        if not nets:
            return
        labels = [str(label) for label in self.design_labels]
        short, lines = [], []
        w = max(len(name) for name, *_ in nets)
        for name, emu, weights, offset in nets:
            n_hi = emu.get("n_train_hi")
            if n_hi is None:
                continue
            weights = weights.to(torch.float64)
            n = x @ weights + offset
            n_max = float(n.max())
            above = int((n > n_hi).sum())
            feeding = [j for j in range(len(labels)) if float(weights[j]) > 0.0]
            line = f"  {name:<{w}}  trained N <= {n_hi:.3g}"
            if len(feeding) == 1 and offset == 0.0:
                j = feeding[0]
                line += (f" ({labels[j]} f <= {n_hi / float(weights[j]):.3g} of the budget); "
                         f"designs reach {n_max:.3g} (f = {float(x[:, j].max()):.3g})")
            else:
                line += f"; designs reach {n_max:.3g}"
            if above:
                line += f": {above}/{x.shape[0]} designs above"
                short.append(f"{name} ({above}/{x.shape[0]} designs)")
            lines.append(line)
        if self.global_rank == 0 and lines:
            print("Emulator N coverage of the design pool:")
            for line in lines:
                print(line)
        if short:
            import warnings
            warnings.warn(
                "Designs ask emulators for N above their trained box, where the net is "
                f"extrapolated: {', '.join(short)}. Retrain those bins over the design "
                "budget (tracer_forecast_emulator util.ntracers_range) or narrow the pool.",
                RuntimeWarning,
            )

    def _warn_n_extrapolation(self, tracer_bin, emu, n_values):
        """Warn once per emulator if fed N_tracers grossly outside training."""
        if emu["ckpt_path"] in self._n_extrap_warned:
            return
        lo, hi = emu["n_train_lo"], emu["n_train_hi"]
        if lo is None or hi is None:
            return
        with torch.no_grad():
            nmin = float(torch.as_tensor(n_values).min())
            nmax = float(torch.as_tensor(n_values).max())
        # Below a recorded floor, N is clamped, which is the defined behavior.
        too_low = emu.get("n_floor") is None and nmin < self._N_EXTRAP_LO * lo
        if too_low or nmax > self._N_EXTRAP_HI * hi:
            self._n_extrap_warned.add(emu["ckpt_path"])
            import warnings
            warnings.warn(
                f"[{tracer_bin}] N_tracers fed to emulator "
                f"[{nmin:.3e}, {nmax:.3e}] is grossly outside the trained box "
                f"[{lo:.3e}, {hi:.3e}] (tolerance x{self._N_EXTRAP_LO}/"
                f"x{self._N_EXTRAP_HI}); predictions there are extrapolated and "
                f"may be unreliable. This usually signals an N_tracers wiring "
                f"bug, not a valid design.",
                RuntimeWarning,
            )

    def _passed_ratio_to_n_tracers(self, passed_ratio):
        """Convert a passed *ratio* (``calc_passed`` output) to absolute passed ``N_tracers``.

        ``calc_passed`` is the single source of the passed-tracer computation (shared with
        scaling mode) and returns a passed fraction per desi_data row. The emulator's
        ``N_tracers`` feature is an absolute redshift-confirmed count (tracer_forecast_emulator
        ``_get_ntracers`` reads the ``passed`` column), so this helper does just the final
        conversion: scale by ``self.nominal_total_obs`` and remap rows onto emulator-bin keys
        via ``_EMULATOR_TRACER_TO_DESI``.

        Identity: ``passed_ratio * nominal_total_obs == passed count`` for any design, because
        ``passed_ratio = class_ratio * observed_frac * efficiency`` and ``nominal_total_obs`` is
        the observed sum. At the nominal design this reproduces ``desi_data["passed"]`` per bin
        (== the emulator's ``_get_ntracers`` values).

        Args:
            passed_ratio: Tensor of shape (..., n_desi_rows) from ``calc_passed``.

        Returns:
            Dict mapping emulator tracer-bin name to a tensor of passed N_tracers (batch shape).
        """
        n_tracers = {}
        for tracer_bin, desi_name in self._EMULATOR_TRACER_TO_DESI.items():
            rows = self.desi_data.index[self.desi_data["tracer"] == desi_name].tolist()
            if not rows:
                continue  # bin absent from this dataset's data vector (never consumed)
            # All rows of a given tracer carry the same passed value; take the first.
            n_tracers[tracer_bin] = passed_ratio[..., rows[0]] * self.nominal_total_obs
        return n_tracers

    # Sigma ceiling for emulator extrapolation into the non-detection tail. At
    # degenerate cosmologies (e.g. very low Om) the true BAO forecast is itself
    # non-finite -- the training generator discards those rows -- so the emulator
    # has no signal there and its decode's expm1 overflows sigma to +inf, which
    # poisons the assembled covariance and crashes the MultivariateNormal
    # Cholesky. Passing this as ``sigma_ceiling`` to decode_and_unscale
    # caps sigma to a finite value that reproduces the true "no information"
    # verdict (precision -> 0) instead of crashing. Applied after unscaling so
    # a scale_data.py factor (e.g. hrdrag) is not mistaken for a non-detection.
    # Chosen to never touch in-domain values: it sits far above any real
    # forecast (in-domain sigma <~ 1e2, training-tail finite max ~1.5e7). The
    # companion rho clip to strictly inside (-1, 1) -- which keeps every 2x2
    # block PD -- lives in the decode itself (util._RHO_CLIP), always-on,
    # mirroring the forward transform. A checkpoint trained on capped labels
    # (``sigma_cap``) is held to that much lower, N-dependent cap as well
    # (_apply_sigma_cap); this ceiling is the bound for every other checkpoint.
    _SIGMA_CEILING = 1.0e8          # cap on decoded sigma (encodes zero precision)

    # Maps emulator tracer-bin keys (models.yaml likelihood_emulator) to the
    # tracer names used in desi_data.csv.
    _EMULATOR_TRACER_TO_DESI = {
        "BGS": "BGS",
        "LRG1": "LRG1",
        "LRG2": "LRG2",
        "LRG3_ELG1": "LRG3+ELG1",
        "ELG2": "ELG2",
        "QSO": "QSO",
        "Lya_QSO": "Lya QSO",
    }

    def _build_emulator_covariance(self, passed_ratio, parameters):
        """Build the block-diagonal covariance from emulator predictions.

        The emulator for each tracer bin predicts per-tracer targets:

        - Isotropic tracers (BGS; BGS+QSO for dr1): ``[sigma_DV_over_rd]`` only.
        - Anisotropic tracers: ``[sigma_DH_over_rd, sigma_DM_over_rd, rho_DH_DM]``
          assembled directly into the 2×2 block (PSD by construction).
        - Tracer bins with a null checkpoint (e.g. Lya_QSO in base): the
          within-tracer block falls back to the fixed DESI nominal covariance.

        Args:
            passed_ratio: Tensor of shape (..., n_desi_rows) from ``calc_passed`` — the passed
                (redshift-confirmed) fraction per desi_data row. The caller already computes this
                (``pyro_model`` needs it for the plate shape), so it is passed in rather than
                recomputed here.
            parameters: Dict of cosmological parameter tensors (from sample_parameters);
                unused when ``emulator_covariance`` fixes the cosmology.

        Returns:
            Tensor of shape (..., n_data, n_data) — block-diagonal covariance.
        """
        n_tracers = self._passed_ratio_to_n_tracers(passed_ratio)

        # Extract cosmo params, filling missing ones with FIDUCIAL_PARAMS from cosmology.py
        Om = (
            parameters["Om"].squeeze(-1)
            if "Om" in parameters
            else torch.tensor(FIDUCIAL_PARAMS.get("Om", 0.3), device=self.device)
        )
        Ok = (
            parameters["Ok"].squeeze(-1)
            if "Ok" in parameters
            else torch.tensor(FIDUCIAL_PARAMS["Ok"], device=self.device)
        )
        w0 = (
            parameters["w0"].squeeze(-1)
            if "w0" in parameters
            else torch.tensor(FIDUCIAL_PARAMS["w0"], device=self.device)
        )
        wa = (
            parameters["wa"].squeeze(-1)
            if "wa" in parameters
            else torch.tensor(FIDUCIAL_PARAMS["wa"], device=self.device)
        )
        hrdrag = (
            parameters["hrdrag"].squeeze(-1)
            if "hrdrag" in parameters
            else torch.tensor(FIDUCIAL_PARAMS.get("hrdrag", 1.0), device=self.device)
        )

        # Convert bedcosmo's hrdrag parameter to the emulator's hrdrag feature,
        # which is the physical h*r_d (desilike _FID convention, fiducial ~99.08).
        # bedcosmo:  D_H/rd = c / (hrdrag_multiplier * hrdrag * E(z))
        # emulator:  D_H/rd = (c/100) / (h*r_d * E(z))
        # => h*r_d = hrdrag_multiplier * hrdrag / 100  (= 100*hrdrag when mult=1e4).
        hrdrag_multiplier = getattr(self, "hrdrag_multiplier", 100.0)
        hrdrag_phys = hrdrag * hrdrag_multiplier / 100.0

        # Batch shape: the design's, broadcast with theta's when the covariance follows theta.
        # At a fixed cosmology the covariance has no theta axes.
        batch_shape = passed_ratio.shape[:-1]
        if self.covariance_cosmology is not None:
            Om, Ok, w0, wa, hrdrag_phys = self._bao_covariance_cosmology()
        else:
            batch_shape = torch.broadcast_shapes(
                batch_shape, *(torch.as_tensor(v).shape for v in (Om, Ok, w0, wa, hrdrag_phys)))

        # Normal path: emulator covariance at the actual design N and the cosmology
        # emulator_covariance selects.
        if self.emulator_sqrtn_ref is None:
            covariance = self._fill_emulator_blocks(n_tracers, Om, Ok, w0, wa, hrdrag_phys, batch_shape)
            return covariance + self._bao_syst_covariance(parameters) if self.apply_desi_syst else covariance

        # 1/sqrt(N) diagnostic: freeze the emulator at the nominal-design N (per bin) and
        # impose pure 1/sqrt(N) on the design dependence by scaling each tracer block by
        # N_ref/N (each sigma by sqrt(N_ref/N), rho unchanged). The reference covariance is
        # taken either at the sampled cosmology (N pinned to nominal) or at a cached fiducial
        # point (cosmology-independent, the analog of likelihood_mode='scaling').
        n_ref = self._sqrtn_nominal_n_tracers()
        if self.emulator_sqrtn_ref == "fiducial":
            cov_ref = self._sqrtn_fiducial_cov_ref()
        else:  # "sampled"
            cov_ref = self._fill_emulator_blocks(n_ref, Om, Ok, w0, wa, hrdrag_phys, batch_shape)

        # Per-data-row factor g[row] = sqrt(N_ref[bin] / N[bin]) for the owning tracer bin,
        # so cov_ref * g g^T scales each block by N_ref/N (rho intact). Only bins with a
        # real emulator are scaled this way. Null-checkpoint fallback bins (e.g. Lya_QSO in
        # base without a Lya table) take the normal path's factor (_fallback_variance_scale:
        # fixed, or 1/sqrt(N) under lya_accounting="qso_coupled"), as scaling mode does.
        cov_size = len(self.desi_data)
        g = torch.ones(batch_shape + (cov_size,), device=self.device, dtype=torch.float64)
        for tracer_bin in self._emulators:
            desi_name = self._EMULATOR_TRACER_TO_DESI.get(tracer_bin)
            rows = self.desi_data.index[self.desi_data["tracer"] == desi_name].tolist()
            if not rows:
                continue
            factor = torch.sqrt(n_ref[tracer_bin] / n_tracers[tracer_bin])
            for r in rows:
                g[..., r] = factor
        for tracer_bin in self._emulator_fallback_bins:
            rows = self.desi_data.index[
                self.desi_data["tracer"] == self._EMULATOR_TRACER_TO_DESI.get(tracer_bin)].tolist()
            if not rows:
                continue
            factor = torch.sqrt(torch.as_tensor(
                self._fallback_variance_scale(tracer_bin, n_tracers), dtype=torch.float64,
                device=self.device))
            for r in rows:
                g[..., r] = factor
        covariance = cov_ref * g.unsqueeze(-1) * g.unsqueeze(-2)
        # Table bins take the normal path's block at the design N, as fallback bins do.
        ref_cov = torch.as_tensor(self.ref_cov, device=self.device, dtype=torch.float64)
        for tracer_bin in self._emulator_tables:
            self._fill_table_block(covariance, tracer_bin, n_tracers, ref_cov, hrdrag_phys)
        return covariance + self._bao_syst_covariance(parameters) if self.apply_desi_syst else covariance

    def _fill_emulator_blocks(self, n_tracers, Om, Ok, w0, wa, hrdrag_phys, batch_shape):
        """Assemble the block-diagonal emulator covariance for given N_tracers and cosmology.

        Shared by the normal emulator path and the 1/sqrt(N) diagnostic (which calls it with
        N pinned to the nominal design). Returns a (``batch_shape``, n_data, n_data) tensor.
        """
        cov_size = len(self.desi_data)
        covariance = torch.zeros(
            batch_shape + (cov_size, cov_size), device=self.device, dtype=torch.float64
        )

        # Fixed reference covariance, used as fallback for tracer bins whose
        # emulator checkpoint was null (e.g. Lya_QSO in the base config).
        ref_cov = torch.as_tensor(self.ref_cov, device=self.device, dtype=torch.float64)

        def _to_broadcastable(value):
            if not isinstance(value, torch.Tensor):
                value = torch.tensor(value, device=self.device, dtype=torch.float64)
            return torch.broadcast_to(value.to(torch.float64), batch_shape)

        def _build_emulator_input(tracer_bin):
            # Build emulator inputs in the exact feature order expected by the
            # checkpoint (e.g. current BAO models use ['N_tracers', 'Om', 'hrdrag']).
            emu = self._emulators[tracer_bin]
            n_bin = n_tracers[tracer_bin]
            if tracer_bin == "Lya_QSO" and self.lya_accounting != "qso_coupled":
                # The other accountings hold the Lya error at nominal (as scaling mode and
                # tables do); under "in_budget_fixed" its count still moves with the QSO class.
                n_bin = torch.full_like(torch.as_tensor(n_bin, dtype=torch.float64, device=self.device),
                                        float(self._sqrtn_nominal_n_tracers()["Lya_QSO"]))
            self._warn_n_extrapolation(tracer_bin, emu, n_bin)
            feature_values = {
                "N_tracers": n_bin,
                "Om": Om,
                "Omega_m": Om,  # alias safety
                "Ok": Ok,
                "w0": w0,
                "wa": wa,
                "hrdrag": hrdrag_phys,
            }

            expanded = []
            for name in emu["param_names"]:
                if name not in feature_values:
                    raise ValueError(
                        f"Unsupported emulator input '{name}' in tracer '{tracer_bin}'. "
                        f"Available features: {sorted(feature_values.keys())}"
                    )
                expanded.append(_to_broadcastable(feature_values[name]))
            return torch.stack(expanded, dim=-1)

        def _predict_sigmas(tracer_bin):
            """Return dict {target_name: tensor} of emulator sigma predictions."""
            emu_input = _build_emulator_input(tracer_bin)
            pred = self._emulator_predict(self._emulators[tracer_bin], emu_input)
            return {
                name: pred[..., k]
                for k, name in enumerate(self._emulators[tracer_bin]["target_names"])
            }

        # Iterate over every tracer bin declared in the emulator config and fill
        # its covariance block, driven by the actual desi_data row layout.
        for tracer_bin in self._emulator_checkpoints:
            desi_name = self._EMULATOR_TRACER_TO_DESI.get(tracer_bin)
            if desi_name is None:
                raise ValueError(
                    f"No desi_data mapping for emulator tracer bin '{tracer_bin}'. "
                    f"Known: {sorted(self._EMULATOR_TRACER_TO_DESI.keys())}"
                )
            rows = self.desi_data.index[self.desi_data["tracer"] == desi_name].tolist()
            if not rows:
                # Tracer not present in this dataset's data vector — skip.
                continue
            quantities = self.desi_data.loc[rows, "quantity"].tolist()

            # Table bin -> the table's block (absolute, or the reference block rescaled);
            # Lya QSO follows N only under lya_accounting="qso_coupled".
            if tracer_bin in self._emulator_tables:
                self._fill_table_block(covariance, tracer_bin, n_tracers, ref_cov, hrdrag_phys)
                continue

            # Null checkpoint -> the reference covariance's within-tracer block, rescaled
            # with N for Lya QSO under lya_accounting="qso_coupled" (fixed otherwise).
            if tracer_bin in self._emulator_fallback_bins:
                scale = self._fallback_variance_scale(tracer_bin, n_tracers)
                for i in rows:
                    for j in rows:
                        covariance[..., i, j] = ref_cov[i, j] * scale
                continue

            sig = _predict_sigmas(tracer_bin)
            emu_targets = set(self._emulators[tracer_bin]["target_names"])

            if quantities == ["DV_over_rs"]:
                if "sigma_DV_over_rd" not in sig:
                    raise ValueError(
                        f"Tracer '{tracer_bin}' is isotropic (DV only) but its "
                        f"emulator has no 'sigma_DV_over_rd' target."
                    )
                idx = rows[0]
                covariance[..., idx, idx] = sig["sigma_DV_over_rd"] ** 2
            elif set(quantities) == {"DM_over_rs", "DH_over_rs"}:
                dm_row = rows[quantities.index("DM_over_rs")]
                dh_row = rows[quantities.index("DH_over_rs")]

                required = {"sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"}
                if not required.issubset(emu_targets):
                    raise ValueError(
                        f"Tracer '{tracer_bin}' anisotropic layout requires emulator "
                        f"targets {sorted(required)}; got {sorted(emu_targets)}."
                    )
                from tracer_forecast_emulator.util import cov_block_from_marginals

                c11, c12, c22 = cov_block_from_marginals(
                    sig["sigma_DH_over_rd"],
                    sig["sigma_DM_over_rd"],
                    sig["rho_DH_DM"],
                )
                covariance[..., dh_row, dh_row] = c11
                covariance[..., dm_row, dm_row] = c22
                covariance[..., dh_row, dm_row] = c12
                covariance[..., dm_row, dh_row] = c12
            else:
                raise ValueError(
                    f"Unexpected quantity layout {quantities} for tracer "
                    f"'{tracer_bin}' ({desi_name}); expected ['DV_over_rs'] or "
                    f"{{'DM_over_rs', 'DH_over_rs'}}."
                )

        return covariance

    def _fallback_variance_scale(self, tracer_bin, n_tracers):
        """Variance factor on a null-checkpoint bin's reference block.

        1 except for Lya QSO under ``lya_accounting="qso_coupled"``, where it is
        ``N_nominal / N`` (sigma ∝ 1/sqrt(N), as in scaling mode) with N_nominal the
        dataset's passed count.
        """
        if tracer_bin != "Lya_QSO" or self.lya_accounting != "qso_coupled":
            return 1.0
        n_nominal = float(self.desi_data.loc[self._lya_qso_rows[0], "passed"])
        return n_nominal / n_tracers[tracer_bin].to(torch.float64)

    def _sqrtn_nominal_n_tracers(self):
        """Per-bin N_tracers at the nominal DESI design, cached.

        Reference anchor for the 1/sqrt(N) diagnostic; design-independent. The nominal
        design is ``self.nominal_design`` (class shares, e.g. [0.037, 0.265, 0.410, 0.288]),
        the same design the scaling-mode nominal and the emulator wiring check use.
        """
        if self._sqrtn_n_ref_cache is None:
            nd = self.nominal_design.to(torch.float64).view(1, len(self.design_labels))
            passed_ratio = self.calc_passed(nd)
            self._sqrtn_n_ref_cache = {
                bin_name: val.squeeze(0)
                for bin_name, val in self._passed_ratio_to_n_tracers(passed_ratio).items()
            }
        return self._sqrtn_n_ref_cache

    # DESI 2024 fiducial cosmology, BAO's covariance_cosmology for emulator_covariance=
    # 'fiducial' (and the base a dict overrides; also the 'fiducial' 1/sqrt(N) diagnostic's). hrdrag is in reported units, H0*r_d in km/s (multiplier x raw),
    # so it does not depend on the prior's hrdrag multiplier.
    _BAO_FIDUCIAL = {"Om": 0.3152, "Ok": 0.0, "w0": -1.0, "wa": 0.0, "hrdrag": 9908.0}

    def _bao_covariance_cosmology(self):
        """(Om, Ok, w0, wa, h*r_d) scalar tensors at the fixed covariance cosmology.

        That is ``covariance_cosmology``, or DESI's fiducial when the covariance follows
        theta (the 'fiducial' 1/sqrt(N) reference still needs one). h*r_d is the emulators'
        physical feature in Mpc (H0*r_d [km/s] / 100, ~99.08).
        """
        c = self.covariance_cosmology or self._BAO_FIDUCIAL
        return tuple(torch.tensor(v, device=self.device) for v in
                     (c["Om"], c["Ok"], c["w0"], c["wa"], c["hrdrag"] / 100.0))

    def _sqrtn_fiducial_cov_ref(self):
        """Emulator covariance at nominal N and the fixed covariance cosmology, cached once.

        Used as the frozen reference for ``emulator_sqrtn_ref='fiducial'`` (cosmology-independent
        1/sqrt(N) scaling).
        """
        if self._sqrtn_ref_cov_cache is None:
            n_ref = self._sqrtn_nominal_n_tracers()
            Om, Ok, w0, wa, hrdrag_phys = self._bao_covariance_cosmology()
            self._sqrtn_ref_cov_cache = self._fill_emulator_blocks(
                n_ref, Om, Ok, w0, wa, hrdrag_phys, batch_shape=()
            )
        return self._sqrtn_ref_cov_cache

    def _bao_syst_covariance(self, parameters):
        """DESI's systematic covariance of the BAO data vector, (..., n_data, n_data): fixed
        fractional errors of the distances, the same for every design.

        ``desi_syst`` gives it per tracer bin as a fraction of the distances, which are the
        model's at the covariance's cosmology (``parameters`` are used only when
        ``emulator_covariance="cosmology"``) and desi_data.csv's z. It has no design axes.
        Bins without an entry (Lya QSO) get zero.
        """
        from tracer_forecast_emulator.desi_syst import desi_syst_cov

        fractional = torch.zeros((len(self.desi_data),) * 2, device=self.device, dtype=torch.float64)
        for tracer_bin, desi_name in self._EMULATOR_TRACER_TO_DESI.items():
            block = desi_syst_cov("bao", tracer_bin)
            of_bin = self.desi_data[self.desi_data["tracer"] == desi_name]
            if block is None or of_bin.empty:
                continue
            quantities = ["DV_over_rs"] if len(block) == 1 else ["DH_over_rs", "DM_over_rs"]
            if set(of_bin["quantity"]) != set(quantities):
                raise ValueError(
                    f"DESI's systematic covariance for {tracer_bin} is in {quantities}, but the "
                    f"{self.dataset} data vector has {of_bin['quantity'].tolist()}.")
            rows = torch.tensor([of_bin.index[of_bin["quantity"] == q][0] for q in quantities],
                                device=self.device)
            fractional[rows[:, None], rows] = torch.as_tensor(block, device=self.device)

        if self.covariance_cosmology is not None or self.emulator_sqrtn_ref == "fiducial":
            Om, Ok, w0, wa, hrdrag_phys = (v.to(torch.float64).view(1) for v in self._bao_covariance_cosmology())
            parameters = {"Om": Om, "Ok": Ok, "w0": w0, "wa": wa,
                          "hrdrag": hrdrag_phys * 100.0 / getattr(self, "hrdrag_multiplier", 100.0)}
        z_eff = {quantity: z for quantity, (z, _) in self._mean_z_eff_rows.items()}
        distances = self._bao_means(parameters, z_eff).to(torch.float64)
        return fractional * distances.unsqueeze(-1) * distances.unsqueeze(-2)

    def _stabilize_covariance(self, covariance_matrix):
        """Make covariance numerically SPD for MultivariateNormal sampling."""
        cov = 0.5 * (covariance_matrix + covariance_matrix.transpose(-1, -2))
        if not torch.isfinite(cov).all():
            # Map a non-finite variance to a LARGE finite one, not zero: +inf
            # variance means "no information", so zeroing it (the old behavior)
            # inverts the physics into "infinite precision". With the upstream
            # sigma cap in _emulator_predict this branch should never trigger
            # for the emulator path; kept as defense in depth. Ceiling^2 matches
            # the sigma cap's variance scale.
            big = self._sigma_ceiling ** 2
            cov = torch.nan_to_num(cov, nan=0.0, posinf=big, neginf=-big)
            cov = 0.5 * (cov + cov.transpose(-1, -2))
        n_dim = cov.shape[-1]
        eye = torch.eye(n_dim, device=cov.device, dtype=cov.dtype)
        eye = eye.view(*([1] * (cov.ndim - 2)), n_dim, n_dim)

        # Ensure strictly positive diagonal entries.
        diag = torch.diagonal(cov, dim1=-2, dim2=-1)
        cov = cov.clone()
        idx = torch.arange(n_dim, device=cov.device)
        cov[..., idx, idx] = torch.clamp(diag, min=1e-12)

        # Try adaptive diagonal jitter first.
        mean_diag = torch.diagonal(cov, dim1=-2, dim2=-1).abs().mean(dim=-1)
        jitter = torch.clamp(mean_diag, min=1.0) * 1e-10
        for _ in range(6):
            info = torch.linalg.cholesky_ex(cov).info
            if torch.all(info == 0):
                return cov
            failing = (info > 0).to(cov.dtype)
            cov = cov + failing[..., None, None] * jitter[..., None, None] * eye
            jitter = jitter * 10.0

        # Final robust fallback: project to SPD by clipping eigenvalues.
        try:
            evals, evecs = torch.linalg.eigh(cov)
        except RuntimeError:
            cov_cpu = cov.detach().cpu()
            evals, evecs = torch.linalg.eigh(cov_cpu)
            evals = evals.to(device=cov.device, dtype=cov.dtype)
            evecs = evecs.to(device=cov.device, dtype=cov.dtype)
        evals = torch.clamp(evals, min=1e-10)
        cov = evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        return cov

    # Tracer bins with no n(z) tables: their mean stays at desi_data.csv's z.
    _FIXED_Z_EFF_TRACERS = ("Lya QSO",)
    _MEAN_QUANTITIES = ("DH_over_rs", "DM_over_rs", "DV_over_rs")

    def _init_mean_z_eff_rows(self):
        """Per-quantity row layout for ``_mean_z_eff``, built once.

        For each mean quantity: the desi_data.csv ``z`` of its rows as a tensor on
        ``self.device``, and each row's emulator tracer bin (``None`` for tracers in
        ``_FIXED_Z_EFF_TRACERS``). Row order matches ``DH_idx``/``DM_idx``/``DV_idx``.
        """
        desi_to_bin = {v: k for k, v in self._EMULATOR_TRACER_TO_DESI.items()}
        self._mean_z_eff_rows = {}
        for quantity in self._MEAN_QUANTITIES:
            rows = self.desi_data[self.desi_data["quantity"] == quantity]
            bins = [None if t in self._FIXED_Z_EFF_TRACERS else desi_to_bin[t]
                    for t in rows["tracer"].to_list()]
            z_fixed = torch.tensor(rows["z"].to_list(), device=self.device)
            self._mean_z_eff_rows[quantity] = (z_fixed, bins)

    def _mean_z_eff(self, passed_ratio):
        """Redshifts at which the BAO mean is evaluated, keyed by quantity.

        Without ``vary_z_eff``: desi_data.csv's fixed ``z`` per row, shape
        ``(n_rows,)``. With it: ``util.effective_redshift(bin, N)`` at the design's
        passed ``N_tracers``, computed once per tracer bin and shared by the
        D_H/D_M/D_V rows, shape ``passed_ratio.shape[:-1] + (n_rows,)``; tracers in
        ``_FIXED_Z_EFF_TRACERS`` keep their fixed z. ``D_H_func``/``D_M_func``/
        ``D_V_func`` accept both shapes.
        """
        if not self.vary_z_eff:
            return {q: z for q, (z, _) in self._mean_z_eff_rows.items()}
        if self._effective_redshift is None:  # flag switched on after construction
            from tracer_forecast_emulator.util import effective_redshift
            self._effective_redshift = effective_redshift

        n_tracers = self._passed_ratio_to_n_tracers(passed_ratio)
        batch_shape = passed_ratio.shape[:-1]
        z_bin = {}
        out = {}
        for quantity, (z_fixed, bins) in self._mean_z_eff_rows.items():
            cols = []
            for i, tracer_bin in enumerate(bins):
                if tracer_bin is None:
                    cols.append(z_fixed[i].to(passed_ratio.dtype).expand(batch_shape))
                    continue
                if tracer_bin not in z_bin:
                    z_bin[tracer_bin] = self._effective_redshift(
                        tracer_bin, n_tracers[tracer_bin], "dr1")
                cols.append(z_bin[tracer_bin])
            out[quantity] = torch.stack(cols, dim=-1)
        return out

    _SHAPEFIT_QUANTITIES = ("mean", "covar")
    # DESI template fiducial (AbacusSummit c000): tracer_forecast_emulator shapefit/core.py
    # FIDUCIAL_SAMPLE, the cosmology the mean labels are measured against. Copied rather
    # than imported because that module needs desilike, which this env does not install.
    # w0 and wa are the cosmological constant (core.py PARAM_DEFAULTS); only the base_w_wa
    # networks take them, and a network ignores inputs outside its param_names.
    _SHAPEFIT_FIDUCIAL = {
        "omega_cdm": 0.1200,
        "omega_b": 0.02237,
        "h": 0.6736,
        "ln10A_s": 3.036394,
        "n_s": 0.9649,
        "w0": -1.0,
        "wa": 0.0,
    }
    # Eigenvalue floor for each tracer's 4x4 ShapeFit correlation matrix. The covar
    # emulator predicts the six rho independently, and the tanh decode only keeps each
    # 2x2 block PD, so the 4x4 needs a nearest-PD projection (tracer-forecast-emulator
    # shapefit/README "Target contract"). Blocks already above the floor are unchanged.
    _SHAPEFIT_CORR_EIG_FLOOR = 1e-6

    def _init_shapefit(self, emu_dir):
        """Tracer bins, N_tracers weights, both emulator sets and the central data vector.

        Bins are tracer-forecast-emulator's ``tracers_for("shapefit")``: the 0.8-1.1 bin is
        LRG3 alone, not BAO's LRG3+ELG1 (ELG1 is excluded from full shape, DESI 2024 V
        Sec 2). A bin's passed count sums its ``components`` (default: the bin itself)
        in desi_tracers.csv, as ``util.ntracers`` does, through ``_passed_map``: the same
        split and efficiencies ``calc_passed`` uses, scaled to counts so
        ``_shapefit_n_tracers`` is one matmul.
        """
        from tracer_forecast_emulator.util import get_tracer_config, tracers_for

        self.shapefit_bins = tracers_for("shapefit")
        weights, offset = self._passed_map([
            get_tracer_config(tracer_bin, analysis="shapefit", data_release=self.dataset)
            .get("components", [tracer_bin])
            for tracer_bin in self.shapefit_bins])
        self._shapefit_n_weights = weights * self.nominal_total_obs
        self._shapefit_n_offset = offset * self.nominal_total_obs

        self._shapefit_emulators = {}
        for quantity in self._SHAPEFIT_QUANTITIES if self.likelihood_mode == "emulator" else ("mean",):
            if emu_dir is not None and os.path.isdir(emu_dir):
                paths = {tb: os.path.join(emu_dir, quantity, f"{tb}.pt") for tb in self.shapefit_bins}
            else:
                paths = self.resolve_emulator_checkpoints(
                    "shapefit", self.cosmo_model, self.dataset, quantity)
            missing = [tb for tb in self.shapefit_bins if paths.get(tb) is None]
            if missing or set(paths) != set(self.shapefit_bins):
                raise ValueError(
                    f"shapefit {quantity} emulators must cover exactly {self.shapefit_bins} "
                    f"(no null fallback); got {paths}.")
            self._shapefit_emulators[quantity] = {
                tb: self._load_emulator(paths[tb]) for tb in self.shapefit_bins}

        # Target contract: mean -> the physical parameters, covar -> their sigma_* then the
        # upper-triangle rho_*, row-major (tracer_forecast_emulator shapefit/core.py TARGET_NAMES).
        self.shapefit_quantities = self._shapefit_emulators["mean"][self.shapefit_bins[0]]["target_names"]
        names = self.shapefit_quantities
        covar_names = [f"sigma_{n}" for n in names] + [
            f"rho_{names[i]}_{names[j]}"
            for i in range(len(names)) for j in range(i + 1, len(names))]
        for tracer_bin in self.shapefit_bins:
            for quantity, expected in (("mean", names), ("covar", covar_names)):
                if quantity not in self._shapefit_emulators:
                    continue
                got = self._shapefit_emulators[quantity][tracer_bin]["target_names"]
                if got != expected:
                    raise ValueError(
                        f"[{tracer_bin}] shapefit {quantity} emulator targets {got}; expected {expected}.")

        if self.global_rank == 0:
            self._print_emulator_summary({
                f"{quantity}/{tb}": emu
                for quantity, by_bin in self._shapefit_emulators.items()
                for tb, emu in by_bin.items()})

        # The flow's nominal data: DESI's measured ShapeFit data vector, as BAO uses DESI's
        # measured distances. f_sigmar is carried over as a fraction of the fiducial, so it
        # needs our fiducial f_sigmar: the mean emulator at the fiducial and the nominal
        # design (a batch of one: the emulators' (1, in_dim) x_mu adds that dim anyway).
        n_nominal = self._shapefit_n_tracers(self.nominal_design.view(1, -1))
        fiducial_mean = torch.cat([
            self._shapefit_predict("mean", tb, n_nominal[..., i], self._shapefit_parameters(self._SHAPEFIT_FIDUCIAL))
            for i, tb in enumerate(self.shapefit_bins)], dim=-1)[0].reshape(len(self.shapefit_bins), -1)
        self.central_val = self._desi_shapefit_data_vector(fiducial_mean[:, names.index("f_sigmar")])
        if self.likelihood_mode == "scaling":
            # DESI's published 4x4 block per bin, (n_bins, 4, 4), and the counts it was measured at.
            self._shapefit_ref_blocks = torch.tensor(
                self.desi_shapefit_covariance_blocks(), device=self.device, dtype=torch.float64)
            self._shapefit_n_nominal = n_nominal[0]

    def _desi_shapefit_data_vector(self, f_sigmar_fid):
        """DESI DR1's measured ShapeFit-alone data vector in the emulators' basis, (24,).

        ``f_sigmar_fid``: our fiducial f_sigmar per bin, in ``shapefit_bins`` order.
        """
        if self.dataset != "dr1":
            raise ValueError(f"DESI ShapeFit data vectors exist for dr1 only; got {self.dataset!r}.")
        if self.shapefit_quantities != ["qiso", "qap", "f_sigmar", "m"]:
            raise ValueError(f"desi_shapefit_to_targets assumes [qiso, qap, f_sigmar, m]; "
                             f"the mean emulators give {self.shapefit_quantities}.")
        from tracer_forecast_emulator.shapefit import desi_reference

        rows = []
        for i, tracer_bin in enumerate(self.shapefit_bins):
            _, measured, _ = desi_reference.datavector(tracer_bin)
            rows.append(self.desi_shapefit_to_targets(
                measured, desi_reference.published_fiducial(tracer_bin), float(f_sigmar_fid[i])))
        return torch.tensor(np.concatenate(rows), device=self.device, dtype=torch.float64)

    def desi_shapefit_covariance_blocks(self):
        """DESI DR1's published 4x4 covariance per bin in the emulators' basis, (n_bins, 4, 4).

        ``desi_shapefit_to_targets`` rescales each of DESI's (D_V/r_d, D_H/D_M, f sigma_s8, m)
        and keeps m, so the covariance transforms by that diagonal Jacobian. f_sigmar's factor
        (our fiducial f_sigmar over Table 11's f sigma_s8) is central / measured.
        """
        from tracer_forecast_emulator.shapefit import desi_reference

        central = self.central_val.cpu().numpy().reshape(len(self.shapefit_bins), -1)
        blocks = []
        for b, tracer_bin in enumerate(self.shapefit_bins):
            _, measured, cov = desi_reference.datavector(tracer_bin)
            fid = desi_reference.published_fiducial(tracer_bin)
            jac = np.array([1 / fid["DV_over_rd"], 1 / fid["DH_over_DM"], central[b, 2] / measured[2], 1.0])
            blocks.append(cov * np.outer(jac, jac))
        return np.stack(blocks)

    @staticmethod
    def desi_shapefit_to_targets(measured, fiducial, f_sigmar_fid):
        """One tracer's DESI ShapeFit measurement -> [qiso, qap, f_sigmar, m].

        DESI publishes (D_V/r_d, D_H/D_M, f sigma_s8, m+n) (DESI 2024 V App. A; n is fixed
        to 0, so the last entry is m in our convention). Against the same template
        fiducial (``fiducial``: DESI's Table 11 row):

        - qiso, qap: the measured distance ratios over their fiducial values.
        - f_sigmar: the mean emulator's labels are in DESI's own Eq. (4.10) convention,
          m-dependence included (tracer_forecast_emulator fix_desilike_fsigmar), so DESI's
          f sigma_s8 carries over unchanged, as a fraction of the fiducial: the <=4.4%
          offset between our fiducial f_sigmar and Table 11's is not read as a measurement.
        """
        dv, dh_dm, f_sigma_s8, m = (float(x) for x in measured)
        return np.array([
            dv / fiducial["DV_over_rd"],
            dh_dm / fiducial["DH_over_DM"],
            f_sigmar_fid * f_sigma_s8 / fiducial["f_sigma_s8"],
            m,
        ])

    def _shapefit_n_tracers(self, tracer_ratio):
        """Passed N_tracers per shapefit bin, shape (..., n_bins) in ``shapefit_bins`` order."""
        return tracer_ratio.to(torch.float64) @ self._shapefit_n_weights.T + self._shapefit_n_offset

    def _shapefit_parameters(self, values):
        """``sample_parameters``-shaped (1,) tensors for a {name: value} cosmology."""
        return {
            name: torch.tensor([value], device=self.device, dtype=torch.float64)
            for name, value in values.items()}

    def _shapefit_predict(self, quantity, tracer_bin, n_tracers, parameters):
        """One shapefit emulator's physical targets at (N_tracers, cosmology).

        ``parameters`` holds (..., 1) tensors (``sample_parameters`` output); inputs are
        stacked in the checkpoint's ``param_names`` order and broadcast against N.
        """
        emu = self._shapefit_emulators[quantity][tracer_bin]
        self._warn_n_extrapolation(tracer_bin, emu, n_tracers)
        features = {"N_tracers": n_tracers, **{k: v.squeeze(-1) for k, v in parameters.items()}}
        missing = [p for p in emu["param_names"] if p not in features]
        if missing:
            raise ValueError(
                f"[{quantity}/{tracer_bin}] emulator needs inputs {missing}, which cosmo_model "
                f"'{self.cosmo_model}' does not sample (have {sorted(features)}).")
        x = torch.stack(torch.broadcast_tensors(
            *[features[p].to(torch.float64) for p in emu["param_names"]]), dim=-1)
        return self._emulator_predict(emu, x)

    def _shapefit_syst_fraction(self, tracer_bin, n_tracers):
        """DESI's fractional systematic covariance (..., 4, 4) of one bin at N_tracers (...).

        ``desi_syst.desi_syst_cov`` in torch, so that gradients reach the design: entries
        linear in ln N between the table's points and constant past its ends.
        """
        from tracer_forecast_emulator.desi_syst import shapefit_table

        grid, covs = shapefit_table()[tracer_bin]
        log_n = torch.as_tensor(np.log(grid), device=self.device, dtype=torch.float64)
        covs = torch.as_tensor(covs, device=self.device, dtype=torch.float64)
        x = torch.log(n_tracers.to(torch.float64)).clamp(log_n[0], log_n[-1])
        i = torch.searchsorted(log_n, x.detach().contiguous()).clamp(1, len(log_n) - 1)
        w = ((x - log_n[i - 1]) / (log_n[i] - log_n[i - 1]))[..., None, None]
        return covs[i - 1] * (1 - w) + covs[i] * w

    def _shapefit_cov_block(self, sigma, rho):
        """4x4 covariance from sigma (..., 4) and the row-major upper-triangle rho (..., 6).

        A correlation matrix with an eigenvalue below ``_SHAPEFIT_CORR_EIG_FLOOR`` is
        projected to its nearest PD neighbour by flooring its eigenvalues there and
        restoring the unit diagonal; the others are used as predicted. Only those blocks
        go through eigh, in chunks: cuSOLVER's batched eigh raises INVALID_VALUE at
        batch >= 32768 (eval's particle batches are 50000), and they are ~5e-5 of draws.
        """
        n = sigma.shape[-1]
        i, j = torch.triu_indices(n, n, offset=1, device=sigma.device)
        eye = torch.eye(n, dtype=sigma.dtype, device=sigma.device)
        corr = eye.expand(sigma.shape + (n,)).clone()
        corr[..., i, j] = rho
        corr[..., j, i] = rho
        # Cholesky of corr - floor*I succeeds iff every eigenvalue exceeds the floor.
        below = torch.linalg.cholesky_ex(corr - self._SHAPEFIT_CORR_EIG_FLOOR * eye).info != 0
        if below.any():
            projected = []
            for chunk in torch.split(corr[below], 16384):
                evals, evecs = torch.linalg.eigh(chunk)
                evals = evals.clamp(min=self._SHAPEFIT_CORR_EIG_FLOOR)
                chunk = evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)
                d = torch.diagonal(chunk, dim1=-2, dim2=-1).sqrt()
                projected.append(chunk / (d.unsqueeze(-1) * d.unsqueeze(-2)))
            corr[below] = torch.cat(projected)
        cov = corr * sigma.unsqueeze(-1) * sigma.unsqueeze(-2)
        return 0.5 * (cov + cov.transpose(-1, -2))

    def _shapefit_likelihood(self, n_tracers, parameters):
        """ShapeFit Gaussian likelihood: mean (..., 4 * n_bins) and block-diagonal covariance.

        Per bin, the mean emulator gives [qiso, qap, f_sigmar, m] at the bin's N_tracers and
        the sampled cosmology, and the covar emulator its 4x4 covariance at the same N and
        the cosmology ``emulator_covariance`` selects. Under ``likelihood_mode="scaling"`` the
        block is DESI's published one times N_nominal / N instead (sigma ~ 1/sqrt(N)).
        ``apply_desi_syst`` adds DESI's systematic covariance to the emulator's block.
        Bins are independent (distinct redshift slices), so off-diagonal blocks are zero.
        """
        n_q = len(self.shapefit_quantities)
        cov_parameters = (parameters if self.covariance_cosmology is None
                          else self._shapefit_parameters(self.covariance_cosmology))
        means, blocks = [], []
        for i, tracer_bin in enumerate(self.shapefit_bins):
            n = n_tracers[..., i]
            means.append(self._shapefit_predict("mean", tracer_bin, n, parameters))
            if self.likelihood_mode == "scaling":
                blocks.append(self._shapefit_ref_blocks[i]
                              * (self._shapefit_n_nominal[i] / n)[..., None, None])
                continue
            pred = self._shapefit_predict("covar", tracer_bin, n, cov_parameters)
            block = self._shapefit_cov_block(pred[..., :n_q], pred[..., n_q:])
            if self.apply_desi_syst:
                # A fraction of qiso, qap and f_sigmar at the fiducial cosmology; m's is absolute.
                values = self._shapefit_predict("mean", tracer_bin, n, cov_parameters)
                values = torch.cat([values[..., :3], torch.ones_like(values[..., 3:])], dim=-1)
                syst = self._shapefit_syst_fraction(tracer_bin, n)
                block = block + syst * values.unsqueeze(-1) * values.unsqueeze(-2)
            blocks.append(block)
        mean = torch.cat(means, dim=-1)
        self._count_nonpositive_f_sigmar(mean)
        # At a fixed covariance cosmology the blocks carry only the design's batch axes.
        cov_batch = torch.broadcast_shapes(*(block.shape[:-2] for block in blocks))
        covariance = torch.zeros(
            cov_batch + (mean.shape[-1], mean.shape[-1]), device=mean.device, dtype=torch.float64)
        for i, block in enumerate(blocks):
            covariance[..., i * n_q:(i + 1) * n_q, i * n_q:(i + 1) * n_q] = block
        return mean, covariance

    @profile_method
    def pyro_model(self, tracer_ratio):
        batch_shape = tracer_ratio.shape[:-1]
        with pyro.plate_stack("plate", batch_shape):
            parameters = self.sample_parameters(batch_shape)
            means, covariance_matrix = self.likelihood(parameters, tracer_ratio)
            return pyro.sample(
                self.observation_labels[0], dist.MultivariateNormal(means, covariance_matrix)
            )

    def likelihood(self, parameters, tracer_ratio):
        """Gaussian likelihood of the data vector: ``(mean, covariance)``.

        ``parameters`` holds ``sample_parameters``-shaped tensors, batch_theta + (1,), and
        ``tracer_ratio`` is batch_d + (n_classes,); the two batches broadcast. Each output keeps
        only the batch axes it depends on: a covariance at a fixed cosmology has none of theta's,
        and with ``vary_z_eff`` off the BAO mean has none of the design's. ``bedcosmo.nmc`` uses
        this to factor a design's covariance once.

        Returns:
            mean (..., n_data) and covariance (..., n_data, n_data).
        """
        if self.analysis == "shapefit":
            return self._shapefit_likelihood(self._shapefit_n_tracers(tracer_ratio), parameters)

        passed_ratio = self.calc_passed(tracer_ratio)
        if self.likelihood_mode == "emulator":
            means = self._bao_means(parameters, self._mean_z_eff(passed_ratio))
            covariance_matrix = self._build_emulator_covariance(passed_ratio, parameters)
            return means, self._stabilize_covariance(covariance_matrix)

        # Scaling mode: the mean at desi_data's fixed z, and DESI's correlations with each
        # sigma rescaled for the design's passed counts.
        z_eff = {
            quantity: torch.tensor(
                self.desi_data[self.desi_data["quantity"] == quantity]["z"].to_list(),
                device=self.device,
            )
            for quantity in ("DH_over_rs", "DM_over_rs", "DV_over_rs")
        }
        means = self._bao_means(parameters, z_eff)
        rescaled_sigmas = torch.zeros(
            passed_ratio.shape[:-1] + (self.sigmas.shape[-1],), device=self.device
        )
        rows = [self.DH_idx]
        if self.include_D_M:
            rows.append(self.DM_idx)
        if self.include_D_V:
            rows.append(self.DV_idx)
        for idx in rows:
            rescaled_sigmas[..., idx] = self.sigmas[idx] * self.sigma_scaling_factor(passed_ratio, idx)

        if self.include_D_V and self.include_D_M:
            # convert correlation matrix to covariance matrix using rescaled sigmas
            covariance_matrix = self.corr_matrix * (
                rescaled_sigmas.unsqueeze(-1) * rescaled_sigmas.unsqueeze(-2)
            )
            return means, covariance_matrix
        # only use D_H values for mean and covariance matrix
        covariance_matrix = self.corr_matrix[self.DH_idx, self.DH_idx] * (
            rescaled_sigmas[..., self.DH_idx].unsqueeze(-1)
            * rescaled_sigmas[..., self.DH_idx].unsqueeze(-2)
        )
        return means[..., self.DH_idx], covariance_matrix

    def _bao_means(self, parameters, z_eff):
        """D_H, D_M, D_V over r_d at ``z_eff`` ({quantity: z}), in desi_data row order.

        The batch is the broadcast of the parameters' and the redshifts' (a per-design z_eff
        under ``vary_z_eff``), so a mean at fixed z carries no design axes.
        """
        pieces = [(self.DH_idx, self.D_H_func(z_eff["DH_over_rs"], **parameters))]
        if self.include_D_M:
            pieces.append((self.DM_idx, self.D_M_func(z_eff["DM_over_rs"], **parameters)))
        if self.include_D_V:
            pieces.append((self.DV_idx, self.D_V_func(z_eff["DV_over_rs"], **parameters)))
        batch_shape = torch.broadcast_shapes(*(values.shape[:-1] for _, values in pieces))
        means = torch.zeros(batch_shape + (self.sigmas.shape[-1],), device=self.device)
        for idx, values in pieces:
            means[..., idx] = values
        return means

    def unnorm_lfunc(self, params, features, designs):
        parameters = {}
        for key in params.names:
            parameters[key] = torch.tensor(
                np.asarray(getattr(params, key)), device=self.device, dtype=torch.float64
            )
        likelihood = jnp.asarray(1.0, dtype=jnp.float64)
        passed_ratio = self.calc_passed(designs)
        for i in range(len(self.tracer_bins)):
            D_H_mean = self.D_H_func(**parameters)
            D_H_diff = jnp.asarray(getattr(features, features.names[i])) - jnp.asarray(
                D_H_mean.cpu().numpy()
            )
            D_H_sigma = jnp.asarray(self.sigmas[self.DH_idx].cpu().numpy()[i]) * jnp.sqrt(
                jnp.asarray(self.nominal_passed_ratio[i].cpu().numpy())
                / jnp.asarray(passed_ratio[i])
            )
            likelihood = jnp.exp(-0.5 * (D_H_diff / D_H_sigma) ** 2) * likelihood

            if self.include_D_M:
                D_M_mean = self.D_M_func(**parameters)
                D_M_diff = jnp.asarray(
                    getattr(features, features.names[i + len(self.tracer_bins)])
                ) - jnp.asarray(D_M_mean.cpu().numpy())
                D_M_sigma = jnp.asarray(self.sigmas[self.DM_idx].cpu().numpy()[i]) * jnp.sqrt(
                    jnp.asarray(self.nominal_passed_ratio[i].cpu().numpy())
                    / jnp.asarray(passed_ratio[i])
                )
                likelihood = jnp.exp(-0.5 * (D_M_diff / D_M_sigma) ** 2) * likelihood

        if (
            getattr(params, "_stack_offset", 0) == 0
            and getattr(features, "_stack_offset", 0) == 0
            and getattr(designs, "_stack_offset", 0) == 0
        ):
            param_shape = tuple(params.shape)
            likelihood = jnp.asarray(likelihood, dtype=jnp.float64)
            if likelihood.shape != param_shape and likelihood.size == int(np.prod(param_shape)):
                likelihood = likelihood.reshape(param_shape)

        return likelihood
