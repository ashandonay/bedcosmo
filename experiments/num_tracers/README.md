# NumTracers Experiment

This experiment optimizes how a DESI-like spectroscopic survey divides its observing budget across target classes, maximizing the expected information gain (EIG) for cosmological parameters inferred from BAO distance measurements (`analysis: bao`) or from ShapeFit full-shape measurements (`analysis: shapefit`, see [ShapeFit analysis](#shapefit-analysis-analysis-shapefit)). The design variable is the fraction of total observations allocated to each tracer class; the goal is to find allocations more informative about cosmology than DESI's nominal split.

`analysis` takes the same values as tracer-forecast-emulator's `--analysis` and selects the tracer bins, the `emulators.yaml` subtree and the `models.yaml` block.

## Problem Description

DESI measures BAO distances in redshift bins, each dominated by a different target class:

| Tracer bin  | Target class | Role |
|-------------|--------------|------|
| BGS         | BGS          | Bright galaxies, lowest z |
| LRG1, LRG2  | LRG          | Luminous red galaxies |
| LRG3 + ELG1 | LRG, ELG     | Blended bin fed by *both* classes |
| ELG2        | ELG          | Emission-line galaxies |
| QSO         | QSO          | Quasars |
| Lya QSO     | QSO (see `lya_accounting`) | Lyman-alpha forest, highest z |

Observing more of a class shrinks the BAO error in its bins, but the total number of fibers is finite, so gains in one class are paid for elsewhere. The design problem has three components:

1. **Designs** — the per-class observation split: `d = {f_BGS, f_LRG, f_ELG, f_QSO}`
2. **Parameters** — cosmological parameters, e.g. `theta = {Om, H0*rd}` for `base`
3. **Features** — the BAO distance ratios `y = {DH/rd, DM/rd, DV/rd}` across bins (12 values for dr1, 13 for dr2)

Two facts drive everything downstream:

- **A design's *sum* is the total-observation budget.** The four entries are fractions of the nominal observations in the budget (under the default `lya_accounting: qso_coupled`, every class's fibers plus the Lya forest quasars beyond the QSO bin: dr1 7,761,318; under `outside`, all but Lya QSO's: dr1 7,089,170; dr2 16,708,794), so a design summing to 1.0 spends the nominal budget and one summing to 1.2 spends 20% more. Budget is therefore a *design axis*, not a separate setting.
- **Lya QSO's place in the budget is `lya_accounting`.** See [below](#lya-qso-accounting).
- **Observed != passed.** The emulator and the noise model both want redshift-confirmed (*passed*) counts, obtained as `observed x efficiency` per tracer. `calc_passed` does this conversion, correctly blending the LRG3+ELG1 bin from both parent classes.

### Lya QSO accounting

Tracer QSOs and Lya QSOs come from one QSO target selection, and which side of z = 2.1 a target lands on is known only after its spectrum. `lya_accounting` sets how the Lya QSO bin enters the design (`src/bedcosmo/num_tracers/lya.py`):

| `lya_accounting` | Lya fibers in the budget | Lya count | Lya error |
|---|---|---|---|
| `outside` (legacy `lya_in_budget: false`) | none | dataset's, every design | nominal |
| `in_budget_fixed` (legacy `lya_in_budget: true`; runs logged without either option) | full `observed` row, in the QSO class | follows the QSO class | nominal |
| `qso_coupled` (default) | quasars beyond the QSO bin (z > 2.1), in the QSO class | follows the QSO class | nominal block rescaled: by the `Lya_QSO` table in emulator mode, as 1/sqrt(N) otherwise |

The `Lya QSO` row's `passed` count (dr1 709,565; dr2 1,289,874) is DESI's Lya x QSO *tracer* sample, quasar positions at z > 1.77 (DESI 2024 IV Table 1; DESI DR2 Lya BAO, Sec 2). It overlaps the QSO bin over 1.77 < z < 2.1, so its `observed` column double counts those fibers. `qso_coupled` puts only the quasars beyond the QSO bin (z > 2.1) in the budget (dr1 448,995, from the DR1 Lya quasar catalog, VAC zlya v1.0; dr2 824,989 at z > 2.09), and scales the Lya count by the design's QSO fraction relative to nominal, so the nominal design reproduces 709,565. DESI 2024 IV Table 1's 531,000 "Lya region A" is the z > 1.988 count and includes quasars already in the QSO bin, so it is not used. dr1's nominal design there is `[0.0391, 0.2781, 0.4310, 0.2518]` over 7,761,318 fibers. A design pool for it must be built with `python -m bedcosmo.num_tracers.design --lya-accounting qso_coupled ...`: the same fractions mean a different allocation in each accounting. The tool's default `--lower`/`--upper` are written in `outside` units and converted to the chosen accounting at the same multiple of each class's nominal share (`design.default_bounds`), so the target-availability caps carry over: dr1 `qso_coupled` caps BGS 0.0615, LRG 0.4013, QSO 0.2882 (ELG's hand-set 0.525).

In emulator mode `emulators.yaml` points `Lya_QSO` at a network, `lya/v1_sigma_hrdrag_scaled/Lya_QSO.pt`, trained like the other bins on (N_tracers, cosmology) from tracer-forecast-emulator's first-principles DR1 Lya forecast (`bao/lya.py`: auto + cross, regions A and B, DR1 noise, P_1D, HCDs, continuum fitting; labels from `generate_covar_data.py --space lya`, bao/§146-§165 there). It gives the forecast's own sigma(D_H/r_d), sigma(D_M/r_d) and their correlation, as the networks do for the other bins, rather than rescaling DESI's measured block. The Lya forecast has no config/fourier split, so one network serves both spaces; base_omegak_w_wa's fourier space has its own, trained on (N_tracers, Om, Ok, w0, wa, hrdrag), and the other extended models reuse base's, as for the galaxy bins. The network follows N only under `qso_coupled`; under `outside` and `in_budget_fixed` it is evaluated at nominal N. A `.npz` path is a table instead (`kind: table`): `output: absolute` gives the bin's sigmas and rho at the fiducial cosmology as functions of N / N_nominal (in units of the table's h r_d, rescaled as 1/(h r_d)), and `output: ratio_to_nominal` rescales the DESI nominal block. A table's `n_nominal` must equal the dataset's passed count, so a dr1 table is refused for dr2. Runs snapshot the slot into `artifacts/emulators/`; runs from before it existed have no file there and keep the fallback below.

Where no table is loaded (scaling mode, and the emulator path's null-checkpoint fallback), the nominal DESI Lya block is rescaled as sigma ∝ 1/sqrt(N), the same rule as every other row, so scaling mode stays one uniform shot-noise idealization. The Lya error physics (noise-dominated forest, D_H/D_M split) lives only in the table.

#### `outside`

The Lya QSO bin keeps the dataset's own counts (dr1: 1,062,223 observed) in every design, and its error stays at the nominal value in both likelihood modes. The QSO class therefore covers only the QSO bin (z 0.8–2.1), and the nominal design is each class's share of the remaining fibers: dr1 `[0.0428, 0.3044, 0.4719, 0.1809]`. The target-availability upper bounds are taken over the same budget: dr1 BGS 0.0673, LRG 0.4393, QSO 0.2070 (ELG's 0.575 is hand-set).

#### `in_budget_fixed`

`lya_accounting: in_budget_fixed` (legacy `lya_in_budget: true`) restores the accounting runs were trained with before the option existed: Lya fibers inside the QSO class (nominal QSO 0.2876 = 0.1573 QSO bin + 0.1303 Lya), split between the two bins in proportion, with the Lya error still held nominal. A design that cut QSO there freed Lya's fibers for the other classes at no cost to the Lya measurement, which favored low QSO. `init_experiment` loads a run logged with neither parameter that way.

## Design Space (`design_args_*.yaml`)

| Field                | Type            | Description |
|----------------------|-----------------|-------------|
| `labels`             | list of strings | Target classes in the design, always `["BGS","LRG","ELG","QSO"]`. |
| `input_type`         | string          | `"variable"` builds a grid (or loads a file); `"nominal"` uses the single DESI nominal split. |
| `input_path` | string or null  | Path to a design `.npz` archive containing a `designs` array of shape `(n_designs, 4)` or `(4,)`, or to a directory holding `designs.npz`. When set, the grid fields are ignored. The old name `input_designs_path` is still accepted. |
| `step`               | float or list   | Per-class grid spacing. |
| `lower`              | float or list   | Per-class lower bound (inclusive). |
| `upper`              | float or list   | Per-class upper bound (**exclusive**, via `np.arange`). |
| `sum_lower`          | float or null   | Minimum design sum, i.e. minimum budget. |
| `sum_upper`          | float or null   | Maximum design sum. Equal to `sum_lower` pins the budget. |

### Variant files

| File | Budget (sum) | Designs | Purpose |
|------|--------------|---------|---------|
| `design_args_dr1.yaml` | 1.0 (pinned) | 50 (pool `dr1_coupled_caps_50_b449k`; its grid without `input_path` is 323) | Default dr1 designs; split-only optimization |
| `design_args_dr2.yaml` | 1.0 (pinned) | 276 | Same for dr2 bounds |
| `design_args_nominal.yaml` | 1.0 | 1 | The DESI nominal split, computed internally |
| `design_args_unconstrained.yaml` | 1.0 (pinned) | 560 | Coarse step, bounds opened to 1.0 |
| `design_args_dr1_budget.yaml` | [1.0, 1.2] | 3044 | Budget as an axis inside one flow |
| `design_args_dr1.yaml` + `--design-input-path …/nominal_scaled_pNN` | 1.05 … 1.30 | 1 each | Uniformly scaled nominal, one design directory per budget (see [`scaled`](#scaled--one-single-design-pool-per-budget)) |

## Creating design spaces

Use `bedcosmo.num_tracers.design` (the num_tracers counterpart of `bedcosmo.num_visits.design`). It writes a design directory `$SCRATCH/bedcosmo/num_tracers/designs/<name>/` (`--designs-dir`) holding `designs.npz` (fractions + tracer labels), a `designs.png` plot (`--no-plot` to skip) and `provenance.json` (command and parsed args, git commit and dirty flag, creation time, array shape and sha256). To use it, point a design_args YAML's `input_path` at the directory, or pass `--design-input-path <dir>` at submission. A training run freezes the archive as `designs.npz` and copies `provenance.json` to `design_provenance.json`.

Both commands print effective arguments before generating designs, including the resolved grid bounds for `pool`. In an interactive terminal, an existing design directory prompts for confirmation. Press Enter to keep it, or answer `y` to replace it once the new files are ready. With `scaled`, the prompt applies to each existing scale directory, so declining one still lets the next scale run. Non-interactive runs require fresh output paths.

Global flags (`--dataset`, `--designs-dir`, `--no-plot`) go **before** the subcommand; mode flags go after.

At submission, `--design-input-path` overrides the pool in the selected design YAML even when it also defines grid bounds. A nominal-only YAML cannot be combined with a pool.

### `pool` — one multi-design pool (preferred)

Enumerates the per-class grid and keeps rows whose sum falls in `[sum_lower, sum_upper]`, so a single amortized flow measures the whole budget axis.

```bash
python -m bedcosmo.num_tracers.design pool \
    --sum-lower 1.0 --sum-upper 1.25 \
    --upper 0.07 0.42 0.58 0.40 \
    --include-scales 1.0 1.05 1.10 1.15 1.20 1.25 \
    --n-target 1000 --name budget_1p0_1p25
```

| Flag | Effect |
|------|--------|
| `--sum-lower/--sum-upper` | Budget range spanned by the pool |
| `--step/--lower/--upper` | Per-class grid, 4 values each in `[BGS, LRG, ELG, QSO]` order |
| `--include-scales` | Force-add uniformly scaled nominal designs as within-pool reference points (they fall between grid nodes) |
| `--include BGS LRG ELG QSO` | Force-add one arbitrary design (repeatable), e.g. a previous run's optimum. It need not lie on the grid or inside `--lower`/`--upper`; only the sum range applies. The plot draws pinned designs in red and the build prints any that fall outside the grid |
| `--n-target`, `--seed` | Cap pool size by seeded random subsample; pinned rows always survive |
| `--name` | Names the design directory `<name>/`. Omit for a date-stamped default |

The generator reproduces the experiment's own grid exactly: `design_args_dr1.yaml`'s bounds give **323** designs at sum 1.0 and `design_args_dr1_budget.yaml`'s **3044** over [1.0, 1.2]. Every design_args file gives its bounds in `qso_coupled` units (`design.convert_bounds` of the `outside`-unit originals).

### `scaled` — one single-design pool per budget

```bash
python -m bedcosmo.num_tracers.design scaled --scales 1.00 1.05 1.10 1.15 1.20 1.25
```

Writes a `nominal_scaled_pNN/` design directory per scale — the nominal split times `s`, so the split is fixed and only the budget moves. Each one feeds one training run, contributing one point to `plotting.compare_increasing_design`. A run set (`run_ids` or `mlflow_exp`) is drawn as one colored line with a linear fit; to compare likelihood modes on one EIG figure, pass `run_groups={"Emulator": [...], "Scaling": [...]}` instead, one line and fit per group, with the design bars from the first group. A reference run (`ref_id`, or `ref_ids={"Emulator": run_id, ...}` for groups), e.g. a flow trained over the full budget-1.0 design space, adds its nominal-design (square) and optimal-design (star) EIGs as points, and its optimal EIG as a dotted line marked with the % increase at which the fit reaches it. Read each run's `optimal_eig`, not `nominal_eig` — the latter scores the flow at the 1.0 nominal design, which a scaled run never trained on.

### Choosing between them

**Pool size sets the training data.** The batch is `n_particles_per_device x n_designs` (`lexpand` in `pyro_oed_src.py`), so a 1-design pool sees far less data per step than a grid pool at the same `total_steps`. Because the NF EIG estimator is a variational *lower* bound, an underfit flow reads *low* — fit error masquerades as a design effect.

Measured on identical settings (emulator mode, 200k steps, npd=100):

| Run | Pool | Pairs/step | Nominal-design EIG |
|-----|------|------------|--------------------|
| `f7ac6d99` | 287 designs | 114,800 | **8.591** |
| `176650a8` | 1 design (same nominal vector) | 400 | **8.393** |

Same design, bit-identical prior entropy — the 0.198 bit gap is entirely posterior fit. So:

- **Never compare EIG across separately-trained flows.** Within one flow (nominal 8.591 → optimal 8.628 = +0.037 bits) is trustworthy; across flows is not.
- `eigs_std` (~0.012) is the sampling error for a *fixed* flow. It does not capture flow-to-flow variability (~0.2 bits here), so error bars badly understate cross-run uncertainty.
- To measure a budget trend, put the whole axis in **one** pool rather than one run per point.
- Match a proven footprint: 287 designs x npd 100 = 28,700/device. `pool` prints the `--n-particles-per-device` that hits it.

### Watch the budget skew

The per-class `upper` values cap the reachable sum. With the `design_args_dr1.yaml` bounds the maximum is **1.28**, and the grid is heavily bottom-weighted:

| Budget bin | Designs |
|------------|---------|
| [1.00, 1.05) | 1430 |
| [1.05, 1.10) | 949 |
| [1.10, 1.15) | 432 |
| [1.15, 1.20) | 185 |
| [1.20, 1.25) | 14 |

A pool built this way is well-fit at low budget and underfit at high budget, which mimics saturation that isn't physical. Raise `--upper` alongside `--sum-upper` (e.g. `--upper 0.07 0.42 0.58 0.40` lifts the ceiling to 1.42 and puts ~9% of designs above 1.20), then use `--n-target` to bring the size back down. Note this widens the design space beyond `design_args_dr1.yaml`, so results are not directly comparable to runs on the default grid.

Also note `--upper` is exclusive via `np.arange`, and float accumulation makes that unreliable at the boundary — set it slightly above the value you want rather than exactly on it.

## Parameters (`prior_args_*.yaml`)

Each entry under `parameters` defines a `distribution` (type + bounds), optional `multiplier`, `plot` ranges, and a `latex` label. `constraints` prune the prior:

- `valid_densities` — `Om + Ok` within `[0, 1]`
- `high_z_matter_dom` — `w0 + wa <= 0`
- `matter_de_equality` (optional, ShapeFit `base_w_wa`) — matter outweighs dark energy at every redshift above `upper`. `w0 + wa < 0` alone only guarantees this at infinite redshift: with Ω_m = 0.315, `w0 = 0.9, wa = -1.12` is dark-energy dominated up to z ≈ 520. Many cosmologies like that have no ShapeFit forecast to train on (the no-wiggle spectrum fails), so the emulators extrapolate there and can predict f_σr ≤ 0. The cut does not bound the ratio itself: at w0 + wa ≈ 0 and high Ω_m, dark energy can stay a large, constant fraction of matter without exceeding it, and a few negative predictions remain. EIGs under it are conditional on it. `prior_args_shapefit.yaml` sets it, at z = 10; the tempered ShapeFit prior does not. A model that does not list it in `models.yaml`, such as ShapeFit `base`, ignores it without a warning. To run without it, use a copy of the file that leaves out

  ```yaml
  constraints:
    matter_de_equality:
      affected_parameters: ["omega_cdm", "omega_b", "h", "w0", "wa"]
      bounds:
        upper: 10
  ```

| File | Use |
|------|-----|
| `prior_args_hrdrag.yaml` | Default; `Om`, `Ok`, `w0`, `wa`, `hrdrag` |
| `prior_args_hrdrag_realistic.yaml` | `prior_args_hrdrag.yaml` with `Om` in [0.2, 0.45] and H₀r_d in [8000, 12000] km/s: a generous box around Planck and DESI DR1 that stays inside the BAO emulators' training domain |
| `prior_args.yaml` | Base prior set |
| `prior_args_small.yaml` | Narrowed ranges for fast tests |
| `prior_args_shapefit.yaml` | `analysis: shapefit`; omega-basis cosmology (and `w0`, `wa` for `base_w_wa`) matching the emulators' training box, plus the `omega_m_domain` constraint and, for `base_w_wa`, `high_z_matter_dom` and `matter_de_equality` |
| `prior_args_posterior*.yaml` | Posterior-informed priors, per model/dataset |
| `prior_args_dr1_tempered_<model>.yaml` | `prior_args_hrdrag.yaml`'s box and constraints plus a `PriorFlow` fit to the tempered DESI DR1 BAO posterior (see below), one per BAO model |
| `prior_args_dr1_tempered_shapefit_<model>.yaml` | `prior_args_shapefit.yaml`'s box and constraints, without `matter_de_equality`, plus a `PriorFlow` fit to the tempered DESI DR1 ShapeFit-alone posterior (see below), for `base` and `base_w_wa` |

### Flow priors (`prior_flow_path`)

`prior_flow_path` (absolute; environment variables such as `$SCRATCH` are expanded) replaces the box with a normalizing flow, in one of two formats:

- **A conditional bedcosmo posterior checkpoint** (`checkpoint_*.pt` from an earlier run), evaluated at the nominal context. The `prior_args_posterior*.yaml` files use this format.
- **An unconditional `bedcosmo.prior_flow.PriorFlow`** (`train_prior_flow`, also used by num_visits' SED prior), fit over the model's parameters in `models.yaml` order and in the YAML's raw units (`hrdrag` before its `multiplier`). Its `feature_names` must match the model's parameters. The `parameters` box and the `constraints` still apply: the flow is truncated to them. Samples come from rejection, and the EIG's prior log-density is the flow's minus the log of its mass inside the support, estimated from 10⁶ flow draws at start-up. The flow samples and scores on the experiment's device. On a GPU, start-up (those 10⁶ draws plus the parameter bijector's 10⁷) takes about 15 s for `base` and about 70 s for `base_omegak_w_wa`, since an autoregressive flow samples one dimension at a time. The same draws on CPU take several minutes for `base_omegak_w_wa`. Both analyses take one; for `analysis: shapefit` the `omega_m_domain` constraint truncates the flow on the derived Ωm, and its Gaussian `omega_b` and `n_s` are not truncated.

### Tempered DESI DR1 posterior (`prior.py`)

`python -m bedcosmo.num_tracers.prior --cosmo-model <model> --temperature T --out <file>.npz` samples `π_box(θ) · L_DR1(θ)^(1/T)`. `π_box` is a `prior_args` YAML's box and constraints (default `prior_args.yaml`, the bounds of the cobaya configs in `cobaya/mcmc/`). `L_DR1` is the Gaussian likelihood of DESI's compressed DR1 BAO data (`~/data/desi/bao_dr1/desi_2024_gaussian_bao_ALL_GCcomb_{mean,cov}.txt`, cobaya's `desi_bao_all`), computed with bedcosmo's distances at the cobaya configs' fixed h = 0.6736, N_eff = 3.044 and Σm_ν = 0.06 eV. Near-Gaussian widths scale by √T. The sampler is a vectorized affine-invariant ensemble MCMC; `--device cuda` runs it on GPU and gives the same chain as CPU for a given `--seed`. The second half of the run is kept and thinned by the autocorrelation time, and the run fails if that half spans fewer than 50 autocorrelation times: the default 4000 steps suit `base`, 3-parameter models need about 8000 and 4–5-parameter models about 16000 (`--n-steps`). The `.npz` holds `samples` (N, D) and a JSON `metadata` string: T, the file hashes, the sampler diagnostics and the bedcosmo commit.

At T = 1 the sampler reproduces DESI's BAO-only posterior in all five models. `~/data/desi/bao_dr1/mcmc_samples/<model>.npy` are DESI's public DR1 chains (`bao-cosmo-params/v1.0/cobaya/<model>/desi-bao-all/`, v1.2 catalogs, 30% burn-in, h·r_d in km/s), and against them the means agree within 0.022σ, the widths within 1%, the 2.5/50/97.5% quantiles within 0.043σ and the correlations within 0.017. For `base` that is Ωm = 0.2947 ± 0.0147 and h·r_d = 101.89 ± 1.28 Mpc, as in DESI 2024 VI. The boxes match DESI's, and DESI's chains have no weight outside the extra constraints. CAMB is not needed: h·r_d is sampled directly, so the thermal history never enters, and the distances include radiation and the massive neutrino.

`python -m bedcosmo.num_tracers.fit_prior_flow <samples>.npz --prior-args prior_args_hrdrag.yaml` fits a `PriorFlow` to those samples in the target YAML's raw units, rescaling `hrdrag` between multipliers, and writes `<samples>_flow.pt` with a validation triangle plot. It holds 20% of the samples out of the fit (and `train_prior_flow` keeps 10% of the rest for early stopping, `--early-stop-fraction`) and records these checks in the flow's `meta["validation"]`:

- **Marginals:** the KS statistic per parameter, flow draws against held-out samples.
- **Calibration on flow draws:** with `log w = log(π_box · L^(1/T) / q_flow)`, the KL divergence from flow to target in nats, the fraction of flow mass with `|log w| > 1` against its normalizer, and the importance ESS fraction. The ESS is dominated by a few draws ~5σ out and swings between seeds, so read it after the KL.
- **Coverage on held-out target samples:** `log(p/q)` against its median, as its 99.9% quantile and the fraction above 3. Flow draws cannot show target mass the flow misses; this does.
- **Leakage:** the flow's mass outside the box and constraints.

The `prior_args_dr1_tempered_<model>.yaml` files point at flows in `$SCRATCH/bedcosmo/num_tracers/priors/dr1_tempered/`, so they work on any machine where those files have been copied. Each model's T keeps the prior shaped by DR1 rather than by the box, with little mass below Ωm = 0.1:

| Model | T | Ωm, h·r_d widths vs DR1 | Limited by |
|---|---|---|---|
| `base` | 16 | ~4× | nothing within T ≤ 25 |
| `base_w` | 4 | ~2.2× | the Ωm–w0–h·r_d ridge toward low Ωm |
| `base_omegak` | 4 | ~1.8× | Ωk filling its ±0.3 box |
| `base_w_wa` | 2 | ~1.3× | wa is the box at any T; low-Ωm ridge |
| `base_omegak_w_wa` | 2 | ~1.4× | as `base_w_wa`, and Ωk's box |

Validation of the flows the YAMLs point at:

| Model | T | worst KS | KL (nats) | `|log w|>1` | coverage 99.9% | coverage >3 | leakage |
|---|---|---|---|---|---|---|---|
| `base` | 16 | 0.015 | 0.004 | 0.04% | 0.6 | 0.03% | 0.00% |
| `base_w` | 4 | 0.013 | 0.013 | 0.10% | 12.5 | 0.30% | 0.00% |
| `base_omegak` | 4 | 0.007 | 0.009 | 0.07% | 1.0 | 0.01% | 0.07% |
| `base_w_wa` | 2 | 0.009 | 0.023 | 0.30% | 2.3 | 0.09% | 0.26% |
| `base_omegak_w_wa` | 2 | 0.013 | 0.075 | 0.48% | 1.9 | 0.02% | 0.31% |

`base_w`'s flow under-covers ~0.3% of its target, at the thin low-Ωm tip of its Ωm–w0–h·r_d ridge (median Ωm ≈ 0.09, w0 at its upper cutoff), in every variant tried: more capacity, decorrelating the inputs, and logit-mapping the box edges (the last two made coverage worse for every model). That region is mostly Ωm < 0.1, which the prior is meant to keep small anyway. Leakage is truncated at runtime.

### Tempered DESI DR1 ShapeFit posterior (`shapefit_prior.py`)

`python -m bedcosmo.num_tracers.prior --analysis shapefit --surrogate <surrogate>.pt ...` samples `π_box(θ) · L_SF(θ)^(1/T)` over a `models.yaml["shapefit"]` model. `π_box` is `prior_args_shapefit.yaml`'s box, Gaussian `omega_b` and `n_s`, and constraints (the shipped `base_w_wa` flow was fit before that file set `matter_de_equality`). `L_SF` is the Gaussian likelihood of DESI 2024 V's ShapeFit-alone compressed fits (Appendix A): per tracer, (D_V/r_d, D_H/D_M, fσ_s8, m) at DESI's z_eff, with the six tracers independent. The theory is tracer-forecast-emulator's `shapefit.dr1_likelihood`, the ShapeFit mean labels' own extractor (tracer-forecast-emulator 0.4.1 or later). One evaluation is a CLASS run, so the chain runs on an MLP surrogate of it. `shapefit_prior.py` draws design cosmologies (`design`), fits the surrogate to tracer-forecast-emulator's exact evaluations of them (`fit`), and checks the finished chain by importance-reweighting rows with exact evaluations (`reweight`). Its module docstring gives the full workflow. `fit_prior_flow.py` then fits the flow as for BAO.

The `prior_args_dr1_tempered_shapefit_<model>.yaml` files point at flows in `$SCRATCH/bedcosmo/num_tracers/priors/dr1_tempered_shapefit/`. ShapeFit alone constrains fσ_s8 rather than A_s, so `ln10A_s` spans most of its box at either T, and `omega_b` and `n_s` stay at their Gaussian priors.

| Model | T | Ωm 0.1–99.9% | Exact reweight ESS | worst KS | KL (nats) | `|log w|>1` | coverage 99.9% | coverage >3 | leakage |
|---|---|---|---|---|---|---|---|---|---|
| `base` | 16 | 0.20–0.45 | 0.9998 | 0.013 | 0.015 | 0.21% | 1.1 | 0.03% | 0.22% |
| `base_w_wa` | 2 | 0.18–0.45 | 0.994 | 0.017 | 0.064 | 0.98% | 2.3 | 0.05% | 0.67% |

## Likelihood Model

`pyro_model` samples parameters from the prior, computes BAO means, and draws features from a multivariate normal. The means are `D_H/rd`, `D_M/rd`, `D_V/rd` at each bin's effective redshift, which is DESI's published `z` in `desi_data.csv` for every design unless [`vary_z_eff`](#vary_z_eff) is on (emulator mode only). With it off, the modes differ only in the **covariance**:

### `likelihood_mode: scaling`

Rescales the reference DESI covariance by a shot-noise idealization:

```
factor_i = sqrt(nominal_passed_ratio_i / passed_ratio_i)
```

`passed_ratio` already carries both the split and the budget (`calc_passed` is linear in the design), so a uniform scale `s` gives `sigma -> 1/sqrt(s)`. Do **not** divide by the design sum again — that double-counts the budget and yields `1/s`. It is a no-op at sum 1.0, so it only ever affected free-budget designs. Regression tests: `tests/test_num_tracers_sigma_scaling.py`.

The Lya QSO rows follow `lya_accounting` (see [Lya QSO accounting](#lya-qso-accounting)): nominal error, or rescaled as 1/sqrt(N) under `qso_coupled`, like every other row.

The reference covariance is `ref_cov` (default `desi_cov.npy`): the published DESI 2024 BAO result, built on the **v1.2** clustering catalogs. The DR1 `full-shape-bao-clustering` VAC also ships per-tracer BAO likelihoods for the **v1.5** catalogs (DESI's default, used in DR1 full-shape), which differ by up to ±11% per row. `scripts/num_tracers/generate_ref_cov_vac.py --catalog {v1.5,v1.2}` (repo root) builds a drop-in `ref_cov` from them: the VAC's fractional (q_iso or q_∥, q_⊥) covariance placed on the `desi_data.csv` rows, Lya QSO kept from `desi_cov.npy`. `experiments/num_tracers/scripts/generate_ref_cov.py` builds one from the emulators instead. No v1.5 BAO-only DESI posterior exists, so the reference samples (`mcmc_samples/`) stay v1.2.

### `likelihood_mode: emulator`

`_build_emulator_covariance` evaluates per-bin neural emulators (checkpoints in `emulators.yaml`) on the passed tracer counts and the cosmology `emulator_covariance` selects, giving a learned BAO forecast rather than an idealization. It departs from `1/sqrt(N)` both ways. Scaling every class to 1.2x nominal with `base`'s fourier networks at the fiducial cosmology gives sigma ratios (D_M, D_H; D_V for BGS and QSO) of BGS 0.934, LRG1 0.933/0.945, LRG2 0.927/0.940, LRG3_ELG1 0.915/0.929, ELG2 0.866/0.879, QSO 0.848 and Lya QSO 0.860/0.881, versus `1/sqrt(1.2) = 0.913`. The dense BGS and LRG bins improve more slowly, because sample variance limits them, and the sparse ELG2, QSO and Lya QSO bins faster, because there shot noise dominates and the effective volume grows as N^2. This mode never calls `sigma_scaling_factor`.

**`emulator_covariance`** (`cosmology` | `fiducial` | a `{parameter: value}` dict; `train_args.yaml` sets `fiducial`) applies to both analyses:

- **`fiducial`** evaluates the covariance emulators at the fiducial cosmology, as a real analysis fixes its covariance. The covariance still depends on the design through N_tracers. For BAO the fiducial is DESI 2024's (Ω_m = 0.3152, H0·r_d = 9908 km/s, Ω_k = 0, w0 = −1, wa = 0); for ShapeFit it is the emulators' DESI template fiducial.
- **A dict** fixes the covariance as `fiducial` does, at the fiducial with the given parameters overridden. Use it to test whether the design ranking depends on the fiducial. For BAO the keys are any of `Om, Ok, w0, wa, hrdrag`, with `hrdrag` in reported units (H0·r_d in km/s, independent of the prior's multiplier); the current emulators take only `Om` and `hrdrag`, so the others have no effect. For ShapeFit the keys are any of `omega_cdm, omega_b, h, ln10A_s, n_s, w0, wa` (w0 and wa reach only the `base_w_wa` networks). Unknown keys are rejected, and it needs `likelihood_mode: emulator`. It also moves the reference of `emulator_sqrtn_ref: fiducial`. Each fiducial needs its own training run, compared through the design ranking within each run:

  ```bash
  ./submit.sh train num_tracers base --emulator-covariance '{"Om": 0.28}'
  ```

  To see what a choice does to the covariance itself, `python -m bedcosmo.num_tracers.covariance_fiducials --out cov.png [--analysis shapefit] [--param P --values ...]` plots the nominal-design emulator covariance at each value against DESI DR1's published covariance, and each row relative to the emulator at the fiducial. BAO varies Ω_m by default (0.25, 0.3152, 0.40) and shows D_M–D_H ellipses, the D_V-only bins and each row's error as a fraction of the DESI central values. ShapeFit varies ω_cdm by default (0.0904, 0.12, 0.1585, the same Ω_m at the template's h and ω_b) and shows q_iso–q_ap ellipses and absolute errors, since m's central value is ≈0; DESI's covariance is converted to the (q_iso, q_ap, f_σr, m) basis as the data are. `--values` must include the fiducial.
- **`cosmology`** evaluates them at the sampled cosmology, so the covariance's own cosmology dependence becomes information in the likelihood. Every sampled parameter must then be an emulator input; NumTracers raises otherwise, which rules it out for the extended models until they have their own emulators (see below). A Gaussian likelihood with a θ-dependent covariance double-counts that information (Carron 2013), and here it rides on the emulators' derivatives. It is the constructor default because runs from before this option don't record it and were trained this way.
- `emulator_sqrtn_ref: sampled` needs `cosmology`, because it evaluates the reference covariance at the sampled cosmology.

**Where the `cosmology` EIG gain comes from.** `python -m bedcosmo.num_tracers.covariance_split <run_id> out.npz` splits each design's EIG(cosmology) − EIG(fiducial) into error volume and θ-dependence. It takes the experiment from any emulator-likelihood run. The volume offset Δ(d) = E_θ[½ log det C_cos(θ, d)] − ½ log det C_fid(d) is estimated on the outer draws, and NMC/PCE (`bedcosmo.nmc`, same draws for every run) scores four covariances:

| Run | Covariance | Volume | Follows θ |
|---|---|---|---|
| `fiducial` | C_fid(d) | fiducial | no |
| `matched` | C_fid(d) · e^(2Δ(d)/n) | cosmology's mean | no |
| `cosmology` | C_cos(θ, d) | cosmology's mean | yes |
| `scaled` | C_cos(θ, d) · e^(−2Δ(d)/n) | fiducial | yes |

matched − fiducial is the volume piece and cosmology − matched the θ-dependence piece; `scaled` gives the same split in the other order. The `.npz` holds `{run}_lower`/`{run}_upper` per outer draw (bits), `offset_bits` and `designs`. Flags: `--runs` (a subset), `--n-outer`, `--n-inner`, `--chunk-size`, `--seed`, `--exclude-nominal`, `--device` (as for `nmc`). The two θ-dependent runs dominate the cost: on the dr1 simplex121 pool at the defaults each took about 45 min on one RTX 3090 (before 0.13.5, with the networks in float64). There (base_omegak_w_wa, tempered T=2 prior) the 1.85-bit gain split into volume 0.84 + θ-dependence 1.01 bits (0.74 + 1.11 in the other order). The θ-dependence piece followed the QSO fraction (1.23 bits at QSO 0, 0.69 at 0.99), and the volume piece carried the penalty of LRG at its floor.

Emulator bins map to data rows as `BGS, LRG1, LRG2, LRG3_ELG1 -> "LRG3+ELG1", ELG2, QSO, Lya_QSO`. A `null` checkpoint falls back to the nominal covariance, rescaled for Lya QSO under `lya_accounting: qso_coupled`.

Each network covers the N_tracers box it was trained on (`x_train_min`/`x_train_max` in the checkpoint). Below it, N is clamped to the floor; above it, the net extrapolates. After the designs are built, NumTracers prints each bin's trained top against the largest N the design pool feeds it, as tracer counts and, for a bin fed by one class, as that class's fraction of the budget (e.g. `BGS trained N <= 3e+06 (BGS f <= 0.39 of the budget); designs reach 7.6e+06 (f = 0.99): 35/121 designs above`), and warns when any design is above the box. tracer-forecast-emulator's `util.ntracers_range` sizes new training boxes to cover the whole design budget.

`emulators.yaml` is keyed `<analysis>: <dataset>: <cosmo_model>: <quantity>: <tracer_bin>`, mirroring `$SCRATCH/tracer-forecast-emulator/{analysis}/models/{dataset}/{cosmo_model}/` (tracer-forecast-emulator's `util.data_root`). For bao, `<quantity>` is the forecast space (`config` | `fourier`) and `emulator_space` picks one per run. At submission the checkpoints are copied into the run's `artifacts/emulators/<tracer_bin>.pt`.

The extended BAO models (`base_omegak`, `base_w`, `base_w_wa`, `base_omegak_w_wa`) point at `base`'s checkpoints (`../base/...`; relative paths are normalised, so no `models/dr1/<cosmo_model>/` directory has to exist). Those take `(N_tracers, Om, hrdrag)`, which is exact under `fiducial`: the covariance is fixed at flat ΛCDM, as DESI fixes its BAO covariance whatever model it fits, and `Ok`, `w0` and `wa` only enter the mean. A dict may move `Om` and `hrdrag`. `cosmology` needs emulators trained on the extended model and is refused until those exist.

### `apply_desi_syst`

`apply_desi_syst: true`, which every `train_args.yaml` block sets, adds DESI DR1's systematic errors to the emulators' covariance, which is statistical only. It works for both analyses. `--apply-desi-syst false` turns it off, to see what a design would gain if the systematics were gone. It adds nothing under `likelihood_mode: scaling`, which starts from DESI's published errors and so already includes them. The constructor default is `false`, because runs from before the option don't record it and were trained without it.

The numbers come from `tracer_forecast_emulator.desi_syst` and follow DESI's own treatment. Lya QSO has none and is unchanged.

- **BAO**: 0.245% in q_iso and 0.3% in q_ap for every tracer bin, the budget DESI states. It is a fixed fraction of the distances at the covariance's cosmology, whatever the design. The effect is small.
- **ShapeFit**: DESI adds its systematics (galaxy-halo connection, window rotation, imaging) to the power spectrum covariance. Their effect on (q_iso, q_ap, f_σr, m) was forecast at each tracer count, and the likelihood interpolates it at the design's. It changes much less with the count than the statistical error, so its share of the error grows with more tracers, enough to move the optimal design, mostly through QSO. It is tabulated at the fiducial cosmology only, so ShapeFit needs `emulator_covariance: fiducial` and raises otherwise.

DESI's systematics are taken at their DR1 size. Better modeling of how galaxies populate halos would shrink them.

### `vary_z_eff`

`vary_z_eff: true` (or `--vary-z-eff`; default `false`) evaluates each bin's BAO mean at the effective redshift of the design's passed `N_tracers` instead of the fixed `z` in `desi_data.csv`. The emulators' sigmas are defined at z_eff(N), so the mean and covariance then describe the same redshift. z_eff follows from the tracer counts; it is not a design variable.

`_mean_z_eff` gets it from tracer-forecast-emulator's `util.effective_redshift` (DESI 2024 III Eq. 2.1): the n(z) slices weighted by the squared FKP-weighted density, whose weights change with N. It is computed in the fiducial frame, so it does not depend on the sampled cosmology. At the nominal design it is within 0.13% of DESI's published values. z_eff when a bin's DR1 count is scaled by 0.25, 1 and 4:

| Bin | 0.25x | 1x | 4x |
|---|---|---|---|
| BGS | 0.2931 | 0.2954 | 0.2968 |
| LRG1 | 0.5098 | 0.5096 | 0.5094 |
| LRG2 | 0.7062 | 0.7059 | 0.7057 |
| LRG3+ELG1 | 0.9169 | 0.9293 | 0.9371 |
| ELG2 | 1.3040 | 1.3167 | 1.3353 |
| QSO | 1.4891 | 1.4904 | 1.4938 |

- **Requires** `analysis: bao`, `likelihood_mode: emulator` and `dataset: dr1`; NumTracers raises otherwise. Scaling mode's sigmas are DESI's own, measured at DESI's `z`; tracer-forecast-emulator has n(z) tables for DR1 only; and the ShapeFit `mean` networks already include z_eff(N).
- **Lya QSO** keeps its fixed `z`, because it has no n(z) tables.
- **`nmc`** works as with fixed `z`, `--optimize-design` included: the distance integral is done once per prior draw and evaluated at each design's z_eff, and the design gradient includes z_eff(N).

## ShapeFit analysis (`analysis: shapefit`)

The data vector is DESI's ShapeFit compression per tracer bin, `y = [qiso, qap, f_sigmar, m]` for each of `BGS, LRG1, LRG2, LRG3, ELG2, QSO`, giving 24 values. Each bin has two tracer-forecast-emulator networks, both taking `(N_tracers, omega_cdm, omega_b, h, ln10A_s, n_s)`, plus `(w0, wa)` under `base_w_wa`:

| Quantity | Predicts | Role |
|----------|----------|------|
| `mean`  | `qiso, qap, f_sigmar, m` | Likelihood mean. It depends on `N_tracers` because z_eff(N) moves the compressed parameters. |
| `covar` | 4 `sigma_*` and 6 `rho_*` | That bin's 4x4 covariance block. |

Both are listed under `shapefit: <dataset>: <cosmo_model>: {mean, covar}` in `emulators.yaml` (`dr1/base` and `dr1/base_w_wa`: mean `v3`, covar `v1`). All of them cover tracer-forecast-emulator's full design N box, and the covar networks take log N as their input. Under `likelihood_mode: emulator` every bin needs both checkpoints (there is no null fallback); under `scaling` only the `mean` networks are loaded. They are snapshotted to `artifacts/emulators/{mean,covar}/<tracer_bin>.pt`.

- **Tracer bins** come from tracer-forecast-emulator's `tracers_for("shapefit")`. The 0.8–1.1 bin is **LRG3 only**, not BAO's LRG3+ELG1, because ELG1 is excluded from DESI's full-shape analysis. A bin's passed `N_tracers` sums its `components` in `desi_tracers.csv` (design class fraction × observed share × efficiency × nominal total), as tracer-forecast-emulator's `util.ntracers` does. At the nominal design it reproduces `util.ntracers` exactly (LRG3: 859,822).
- **Covariance** is block-diagonal across bins. The six `rho` are predicted independently, so each 4x4 correlation is projected to its nearest positive-definite matrix by flooring the eigenvalues at 1e-6 and restoring the unit diagonal. Blocks that are already positive-definite are used as predicted.
- **Prior** (`prior_args_shapefit.yaml`) follows the emulators' training box, except ω_b, which is N(0.021976, 0.000534): the Schöneberg 2024 BBN (ω_b, N_eff) Gaussian conditioned on N_eff = 3.044, as DESI's DR1 full-shape chains apply it (the emulators were trained on N(0.02218, 0.00055), 0.37σ away). The `omega_m_domain` constraint redraws samples until `(omega_cdm + omega_b + omega_nu)/h^2` lies in [0.01, 0.99], the emulators' domain. Under `base_w_wa`, w0 ∈ [−3, 1] and wa ∈ [−3, 2] are drawn uniform on w0 + wa < 0 (`high_z_matter_dom`), the box and cut the emulators were trained on, and `matter_de_equality` then removes the 2.2% of those draws where dark energy outweighs matter at some z > 10. Nuisance parameters are marginalized inside the emulators, so they are not sampled.
- **`likelihood_mode`**: `emulator` (default) takes each bin's 4x4 block from its covar network. `scaling` takes DESI DR1's published ShapeFit block instead (DESI 2024 V, via `desi_reference`, converted to the emulators' basis as for the nominal data below) and multiplies it by `N_nominal / N` for the design's passed count, so every σ goes as 1/sqrt(N) and the correlations stay DESI's. It is the ShapeFit counterpart of BAO's scaling mode; the means still come from the `mean` networks, so they move with z_eff(N) as in emulator mode.
- **`emulator_covariance`** chooses the cosmology the covar emulators see, as for BAO (see `likelihood_mode: emulator` above). With `fiducial`, every design's covariance is the covar emulators at the DESI template fiducial (w0 = −1, wa = 0 for `base_w_wa`) and that design's N_tracers; a dict moves that point.
- **Unphysical predictions**: f_σr is positive in every cosmology, but a mean network can predict f_σr ≤ 0 where it extrapolates, and one such draw can dominate an EIG. `frac_f_sigmar_nonpositive` is the fraction of likelihood evaluations where any bin does. Training logs it beside the loss, and `nmc` after it scores the design pool (MLflow and `eig_data`'s `prediction_stats`). The first time it is above 0, a warning in the job log gives the fraction for each bin. The draws are kept.
- **Nominal data** (`central_val`, the flow's nominal context) is DESI DR1's measured ShapeFit-alone data vector (DESI 2024 V App. A, via tracer-forecast-emulator's `desi_reference`), as BAO uses DESI's measured distances. Each tracer's (D_V/r_d, D_H/D_M, fσ_s8, m+n) becomes (q_iso, q_ap, f_σr, m): distance ratios over their Table 11 fiducials, fσ_s8 as a fraction of the fiducial (the mean emulator's f_σr labels are in DESI's own m-dependent convention, so no m-correction applies), and m directly. It affects posterior plots, not EIG.
- **Not applicable**: `vary_z_eff` and `emulator_sqrtn_ref` are rejected, and `emulator_space`, `include_D_M` and `include_D_V` are unused.
- **DESI reference posterior**: `load_nominal_samples` reads DESI's DR1 ShapeFit-alone chain (`desi-shapefit-all-nolya` with the BBN and ns10 priors, the same tracers and priors as this forecast) from `~/data/desi/shapefit_dr1/mcmc_samples/base.npy`, converted from the public DR1 full-shape VAC as recorded in `PROVENANCE.md` beside it. It is DESI's posterior for the real data, so it is centred on the measured cosmology, not the fiducial.

## Cosmology Models (`models.yaml`)

Keyed by `<analysis>: <cosmo_model>`, giving `parameters`, `latex_labels`, and optional `constraints`.

| Model | Parameters |
|-------|------------|
| `base` | `Om`, `hrdrag` |
| `base_omegak` | `+ Ok` (constraint: `valid_densities`) |
| `base_w` | `+ w0` |
| `base_w_wa` | `+ w0`, `wa` (constraint: `high_z_matter_dom`) |
| `base_omegak_w_wa` | all five (both constraints) |

The `shapefit` analysis has two models: `base`, with `omega_cdm`, `omega_b`, `h`, `ln10A_s`, `n_s` (constraint: `omega_m_domain`), and `base_w_wa`, which adds `w0`, `wa` (constraints: `omega_m_domain`, `high_z_matter_dom`). There is no DESI ShapeFit reference chain for `base_w_wa`, so its plots carry no DESI posterior.

## Running

```bash
# Default dr1 grid
./submit.sh train num_tracers base

# A generated pool (the `pool` example above), sized to it
./submit.sh train num_tracers base \
    --design-args-path design_args_dr1.yaml \
    --design-input-path $SCRATCH/bedcosmo/num_tracers/designs/budget_1p0_1p25 \
    --n-particles-per-device 29

# One budget point, scaling mode (x1.0: --design-args-path design_args_nominal.yaml instead)
./submit.sh train num_tracers base \
    --mlflow-exp uniform_increasing_design_scaling \
    --likelihood-mode scaling \
    --design-args-path design_args_dr1.yaml \
    --design-input-path $SCRATCH/bedcosmo/num_tracers/designs/nominal_scaled_p20 \
    --n-particles-per-device 4000 --total-steps 150000 --time 04:00
```

```bash
# ShapeFit, from the base entry
./submit.sh train num_tracers base \
    --analysis shapefit --prior-args-path prior_args_shapefit.yaml \
    --mlflow-exp shapefit_base

# ShapeFit w0waCDM, from the base_w_wa entry
./submit.sh train num_tracers base_w_wa \
    --analysis shapefit --prior-args-path prior_args_shapefit.yaml \
    --mlflow-exp shapefit_base_w_wa
```

ShapeFit runs from the BAO model's entry (`base`, `base_w_wa`) rather than an entry of its own. `train.py` reads its defaults from `train_args.yaml[cosmo_model]`, so a separate entry with `cosmo_model: base` would inherit `base`'s values for any key it set to null or false.

Any `train_args.yaml` key is overridable on the command line (`--likelihood-mode`, `--design-args-path`, `--n-particles-per-device`, …).
