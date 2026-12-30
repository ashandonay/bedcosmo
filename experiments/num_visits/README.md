# NumVisits Experiment

This experiment optimizes the per-filter visit allocation for the Vera C. Rubin Observatory's Legacy Survey of Space and Time (LSST), maximizing the expected information gain (EIG) for photometric redshift inference. The design variable is the number of visits in each LSST broadband filter; the goal is to find allocations that are more informative about galaxy redshift than the baseline survey strategy.

## Problem Description

LSST images the southern sky through six broadband filters spanning the optical to near-infrared:

| Filter | Wavelength range (nm) | Nominal visits (10 yr) |
|--------|-----------------------|------------------------|
| u      | 320 -- 400            | 70                     |
| g      | 400 -- 550            | 100                    |
| r      | 550 -- 700            | 230                    |
| i      | 700 -- 820            | 230                    |
| z      | 820 -- 920            | 200                    |
| y      | 950 -- 1050           | 200                    |

By observing each galaxy in multiple filters we measure its broadband colors (magnitude differences), which encode the redshift through the shifting of spectral features across the filter set. More visits in a given band reduce photometric noise, but the total number of visits is constrained by the survey schedule.

The Bayesian experimental design problem has three components:

1. **Designs** -- the number of visits per filter: `d = {N_u, N_g, N_r, N_i, N_z, N_y}`
2. **Parameters** -- the redshift of the source galaxy: `theta = {z}`
3. **Features** -- the observed apparent magnitudes: `y = {m_u, m_g, m_r, m_i, m_z, m_y}`

## Design Space (`design_args.yaml`)

The design configuration controls which filters are varied and how the grid of candidate designs is built. Training defaults include `design_input_path: experiments/num_visits/default_design` in `train_args.yaml` (100 ugrizy designs summing to 1030 visits, each band within 0.75–1.25x nominal). An explicit `--design-args-path` takes precedence over the bundled pool. An explicit `--design-input-path` selects the pool even when the design YAML includes grid bounds. For a grid or the nominal design alone, pass just `--design-args-path` with a variant YAML below.

| Field                | Type              | Description |
|----------------------|-------------------|-------------|
| `labels`             | list of strings   | Filter bands in the experiment (e.g. `["u","g","r","i","z","y"]`), in design-column order. Embedded archive labels take precedence. The forward model, nominal design and flow context only cover the listed bands. |
| `input_type`         | string            | `"variable"` builds a grid over the bands; `"nominal"` uses a single fixed design equal to the fiducial visit counts. |
| `input_path` | string or null    | Path to a design `.npz` archive containing a `designs` array, or to a directory holding `designs.npz`. Default training selects the bundled archive via `design_input_path`. When set, the grid parameters below are ignored. The old name `input_designs_path` is still accepted. |
| `step`               | float or list     | Grid spacing for each filter. A scalar applies to all filters; a list sets per-filter spacing. |
| `lower`              | float or list     | Lower bound on visits for each filter (scalar or per-filter list). |
| `upper`              | float or list     | Upper bound on visits for each filter (scalar or per-filter list). |
| `sum_lower`          | float or null     | Minimum total visits across all varied filters. Defaults to the nominal total if null. |
| `sum_upper`          | float or null     | Maximum total visits across all varied filters. Defaults to the nominal total if null. |

The `sum_lower` / `sum_upper` constraint prunes the Cartesian grid so that only designs whose visit counts sum to a value within `[sum_lower, sum_upper]` are retained. Setting both to the same value (e.g. `1030`) enforces a fixed total-visit budget.

### Variant files

- **`design_args_2d.yaml`** -- varies only `u` and `g` (2 filters), with `sum_lower = sum_upper = 170`.
- **`design_args_3d.yaml`** -- varies `u`, `g`, and `r` (3 filters), with `sum_lower = sum_upper = 400`.

These are useful for low-dimensional visualization or faster exploratory runs.

### Generating explicit design pools (`bedcosmo.num_visits.design`)

For a fixed-budget pool too sparse or too large for a Cartesian grid, generate explicit designs. The generator writes a design directory `$SCRATCH/bedcosmo/num_visits/designs/<name>/` holding:

- `designs.npz`: the design array plus embedded band `labels` (and `nominal` visits)
- `designs.png`: a parallel-coordinates plot
- `provenance.json`: generation audit — command and parsed args, git commit and dirty flag, creation time, bands, nominal, budget, per-band bounds, array shape and sha256

Pass a generated pool with `--design-input-path` (or set `design_input_path` in train_args). Embedded labels set the experiment bands for both the launcher and direct `NumVisits` construction. A training run copies the archive intact to `designs.npz` and copies `provenance.json` to `design_provenance.json`.

The stock default is `design_input_path: experiments/num_visits/default_design`. To replace it with a new 100-design pool:

```bash
python -m bedcosmo.num_visits.design --n-target 100 --exact-target --name default_design --designs-dir experiments/num_visits
```

Custom pools still go under scratch (or any other directory):

```bash
python -m bedcosmo.num_visits.design --bands gri --n-target 100 --exact-target --ratio-min 0.7 --ratio-max 1.3 --name gri_100
./submit.sh train num_visits empirical --design-input-path $SCRATCH/bedcosmo/num_visits/designs/gri_100
```

Every design sums to the nominal total for the chosen bands. Each band has a lower and upper bound from the ratio limits, rounded to the nearest 10 visits with a floor of 10. The grid starts from each band's nominal count and moves in whole steps in either direction, keeping the nominal allocation in the pool.

With a target and no fixed step, the generator tries step sizes from 10 visits down to 1 and returns the entire first grid that reaches the target. For example, `--bands ug --n-target 50 --ratio-min 0.5 --ratio-max 1.5` returns all 61 designs on the 1-visit grid. Add `--exact-target` to sample exactly 50, including nominal. Set `--design-step` by itself to get all designs at a fixed spacing. The chosen step is recorded in `provenance.json`.

Before building the grid, the generator prints the effective arguments, including defaults, the output parent directory, and the configured per-band bounds. Automatic step selection and naming are labeled in the startup output. The completion summary gives the chosen step, final output directory, and observed range for each band. The fixed total budget can narrow the observed range.

If the output design directory already exists, the generator asks for confirmation in an interactive terminal. Press Enter to keep the existing pool, or answer `y` to replace it after the new archive, provenance, and plot are ready. For scripts and other non-interactive runs, use a new output name.

| Flag | Default | Effect |
|------|---------|--------|
| `--bands` | `ugrizy` | Filters to vary, in column order |
| `--n-target` | 100 if neither a target nor a step is supplied | Minimum number of designs |
| `--design-step` | automatic | Grid spacing in whole visits |
| `--exact-target` | off | Subsample to exactly `--n-target`, including nominal |
| `--ratio-min` / `--ratio-max` | 0.75 / 1.25 | Per-band bounds as a fraction of nominal |
| `--seed` | 0 | RNG seed for `--exact-target` |
| `--name` | `<bands>_<n>_<YYYYMMDD_HHMMSS>` | Names the design directory `<name>/` |
| `--designs-dir` | `$SCRATCH/bedcosmo/num_visits/designs` | Parent of the design directory |

## Parameters (`prior_args.yaml`)

Prior configuration files define the parameter space and their prior distributions.

### Structure

```yaml
parameters:
  <name>:
    distribution:
      type: "<distribution_type>"
      # distribution-specific fields
    plot:
      lower: <float>
      upper: <float>
    latex: "<LaTeX label>"

constraints: {}

prior_flow_path: null   # optional
```

Each parameter entry contains:

- **`distribution`** -- specifies the prior type and its hyperparameters:
  - `uniform`: requires `lower` and `upper`.
  - `gamma`: requires `shape` (concentration) and `z_0` (scale; internally converted to rate = 1/z_0). Models the LSST-style redshift distribution `p(z) ~ (z/z_0)^(shape-1) * exp(-z/z_0)`.
  - `gaussian`: requires `loc` (mean) and `scale` (standard deviation).
- **`plot`** -- plotting range (`lower`, `upper`) used for posterior visualization.
- **`latex`** -- LaTeX string for axis labels.

**`constraints`** is a placeholder dictionary (currently unused).

**`prior_flow_path`** (optional) -- absolute path to a trained normalizing-flow checkpoint. When set, the flow is loaded and used as the prior instead of the analytic distribution, enabling sequential experimental design where the posterior from a previous round becomes the prior for the next.

### Prior files

- **`prior_args_uniform.yaml`** -- `z ~ Uniform(0.1, 3.0)`.
- **`prior_args_gamma.yaml`** -- `z ~ Gamma(shape=3.0, z_0=0.3)`, a more realistic galaxy redshift distribution.
- **`prior_args_bbt.yaml`** -- the gamma `z` prior plus a broad `T ~ Uniform(4000, 10000)` K (for `bbt`). Band normalization lets `T` span a wide color range without cool sources dropping out of the LSST bands.
- **`prior_args_bbtm.yaml`** -- the gamma `z` prior plus `T ~ Uniform(4000, 10000)` K and `M_ref ~ Uniform(-22, -20)` (for `bbtm`). `M_ref` is the rest-frame AB absolute magnitude at `ref_wavelength`; under `norm_mode: monochromatic` the SED amplitude is pinned to it, so brightness (`M_ref`) and color (`T`) are decoupled and cooling does not dim the source in-band. The range straddles a bright super-L* galaxy (-22) and a fainter one (-20); `M* ~ -21` for the local luminosity function.
- **`prior_args_joint.yaml`** and **`prior_args_empirical.yaml`** -- explicit YAML configurations for the joint spline and ILR paths. For a named build, use [`--prior`](#select-an-empirical-prior).

## Likelihood Model

The forward model is implemented in `src/bedcosmo/num_visits/experiment.py` and consists of three stages. The **signal SED** (§1) has two variants selected by `--cosmo-model`: a blackbody (`bb`, `bbt`) or a data-driven EAZY template mixture (`empirical`, §1b). The **noise model** (§2) and the diagonal-Gaussian sampling (§3) are shared by both.

### 1. Magnitude calculation — blackbody (`_observed_spectral_flux`, `_calculate_magnitudes`)

Every galaxy is modeled as a single blackbody at temperature `T`. This is a deliberate **toy SED** — it lacks the 4000 Å break, nebular emission lines, and dust of a real galaxy (use the `empirical` model, §1b, for a data-driven alternative) — but it gives a smooth, differentiable map from `(z, T, brightness)` to LSST magnitudes for exercising the design pipeline.

A blackbody's **shape** is fixed by `T`; its **amplitude** (how luminous the source is) needs a separate convention, selected by `norm_mode`.

Throughout this section, `B(lambda, T)` denotes the blackbody **surface flux** — the emergent power per unit area per unit wavelength, `pi` times the Planck specific intensity `B_lambda`:

```
B(lambda, T) = pi * B_lambda(lambda, T),   with   integral_0^inf B(lambda, T) dlambda = sigma * T^4
```

This is what `_blackbody_flux` returns (the `pi` is already folded in), so the code writes `4*pi*R^2 * B` with a single explicit `pi`. Note this is *not* the bare Planck intensity `B_lambda` (per steradian); the hemisphere solid-angle integral `integral B_lambda cos(theta) dOmega = pi * B_lambda` supplies the extra `pi`.

#### SED normalization (`norm_mode`)

**`monochromatic` (default) — anchor an in-band absolute magnitude.** Used by `bbt` and `bbtm`. The rest-frame spectral luminosity at a single reference wavelength `ref_wavelength` (default 5000 Å, rest-frame optical) is pinned to a fixed rest-frame **AB absolute magnitude** `M_ref`. ("Monochromatic" because the anchor is `L_lambda` at one wavelength, not integrated over a filter bandpass; `band` is accepted as a deprecated alias.)

1. `M_ref → L_lambda(lambda_ref)` via the AB definition (`m_AB = -2.5 log10(f_nu) - 48.6`, "absolute" referenced to 10 pc).
2. Scale the blackbody to hit that anchor: `4*pi*R^2 = L_lambda(lambda_ref) / B(lambda_ref, T)`. **`T` enters the normalization here** — it sets how much to scale the curve so its value at `lambda_ref` equals the fixed in-band luminosity.
3. The spectral luminosity at every wavelength is then `L_lambda(lambda) = 4*pi*R^2 * B(lambda, T)`.

This **decouples brightness from color**: `M_ref` controls how bright the source is *in the band LSST sees*, and `T` controls the SED shape, independently. A cooler source is **not** dimmed out of the optical the way a fixed-bolometric source is — that dimming was an artifact of holding the wavelength-integrated total fixed while the blackbody peak moved into the rest-IR.

`L_bol` and the emitting radius are **derived diagnostics, not inputs**. `L_bol = 4*pi*R^2 * sigma*T^4 = L_ref * BC(T)` (a bolometric correction that floats with `T`), and *neither appears on the flux path* — the observed magnitudes depend only on `L_lambda` at the filter wavelengths, never on the bolometric total.

`M_ref` is a **single variable** whose status is decided by whether a model lists it in `models.yaml`:

- **`bbt`** does not list it → `M_ref` is a fixed experiment constant (set in `train_args`, default `-21 ≈ M*`). Only `z` and `T` are sampled; every galaxy shares the same in-band brightness.
- **`bbtm`** lists it → `M_ref` is a sampled per-galaxy parameter with a prior. A prior on `M_ref` *is* a luminosity-function prior; giving it realistic width breaks the zero-scatter standard candle, so colors (hence the per-band visit allocation) carry real weight.

**`bolometric` (legacy) — anchor the total luminosity.** Used by `bb`. Normalize to a fixed bolometric luminosity `l_bol` (default `1e9` L_sun) and back-solve the radius from Stefan-Boltzmann, `R_eff = sqrt(l_bol / (4*pi*sigma*T^4))`, making the source a zero-scatter standard candle whose SNR scale is set by `l_bol`. Here `T` and `l_bol` are experiment-level scalars (`bb` samples only `z`).

#### From SED to magnitudes

Given the normalized rest-frame SED and a redshift `z`:

1. Shift the common wavelength grid to the rest frame: `lambda_rest = lambda_obs / (1 + z)`.
2. Evaluate the spectral luminosity `L_lambda(lambda_rest) = 4*pi*R^2 * B(lambda_rest, T)` (per the normalization above).
3. Observed flux: `f = L_lambda / [(1 + z) * 4*pi * D_L(z)^2]`, where `D_L` is the luminosity distance (Planck18 flat LCDM: H0 = 67.4 km/s/Mpc, Omega_m = 0.315). Distance dimming (`1/D_L^2`) is what carries redshift information through *brightness*; colors carry it through the wavelength shift.
4. The photon flux in each LSST filter is obtained by integrating `f * T_b(lambda) * lambda / (hc)` over the filter transmission curve `T_b` (loaded via `speclite`).
5. Fluxes are converted to AB magnitudes using the LSST photometric zeropoints from SMTN-002.

### 1b. Magnitude calculation — empirical EAZY template mixture (`_observed_spectral_flux`, `_calculate_magnitudes`)

The `empirical` cosmo-model replaces the blackbody with a **data-driven mixture of 12 EAZY templates** fit to DESI galaxies (see [`empirical/README.md`](../../src/bedcosmo/num_visits/empirical/README.md)). The rest-frame SED is a non-negative weighted sum of the template spectra; the parameters are the mixture weights (on the simplex), an overall amplitude, and the redshift.

Parameters (13D, **ILR** parameterization; `K = 12` templates):

- `f1`…`f11` — isometric-log-ratio (ILR) coordinates of the 12 simplex weights. `a = ilr_to_weights_torch(f1..f11)` maps the 11 ILR coordinates to 12 non-negative weights that sum to 1 (`bedcosmo.num_visits.empirical.simplex`).
- `log_c_scale` — log overall amplitude. Raw per-template coefficients are `c_k = exp(log_c_scale) * a_k` (`_coeffs_from_a_log_s`).
- `z` — redshift.

Given these, the observed-frame flux density is computed by `_observed_spectral_flux`:

1. Shift the common wavelength grid to the rest frame: `lambda_rest = lambda_obs / (1 + z)`.
2. Interpolate each of the 12 templates onto `lambda_rest` and take the weighted sum, with the `(1 + z)` bandpass factor: `flux(lambda_obs) = (1 / (1 + z)) * sum_k c_k * T_k(lambda_rest)` (a single batched `einsum` over templates).
3. Convert the fitted DESI coadd flux numbers to physical flux density using their
   `1e-17 erg / (s cm^2 Angstrom)` unit (`flux_unit_scale` in `prior_args`),
   then convert to AB magnitudes with the same filter integration + zeropoints as
   steps 4–5 of §1 (`_calculate_magnitudes`).

Unlike the blackbody model, absolute brightness is a **free amplitude** (`log_c_scale`) rather than a luminosity-distance normalization: redshift enters only through the wavelength shift and the `1/(1 + z)` factor — i.e. through **colors**, not a distance modulus. Photometric redshift is therefore constrained by how spectral features move across the six filters, marginalizing over template shape (`f1..f11`) and amplitude (`log_c_scale`).

### 2. Magnitude errors (`_magnitude_errors`)

Photometric uncertainties are derived from a matched-filter signal-to-noise calculation on a simulated postage stamp:

1. A Gaussian galaxy profile of width `galaxy_sigma` (sigma in arcsec, default 2.0; the half-light radius is 1.18 times this; or `desi`, an unknown width drawn for each galaxy, see below) convolved with a Gaussian PSF (FWHM = 0.67 arcsec) is rendered when the experiment is built, onto a pixel grid (pixel scale 0.2 arcsec, stamp size 31x31) using GalSim. This gives the fraction `p` of the source's flux in each pixel.
2. Source counts per pixel are `F * p`, with `F` from the model magnitude, the zeropoint, and the total exposure time (`N_visits * t_visit`, where `t_visit = 30 s` by default: 2 exposures of 15 s each).
3. Noise variance per pixel sums four terms:
   - **Sky background**: `sbar * N_visits * t_visit * (pixel_scale)^2`, where `sbar` is the dark-sky brightness in counts/s/arcsec^2.
   - **Source Poisson noise**: the pixel counts themselves.
   - **Dark current**: `dark_current * N_visits * t_visit` (default 0.2 e-/s).
   - **Read noise**: `read_noise^2 * N_visits * n_exp` (default 8.8 e- per read, 2 reads per visit).
4. The matched-filter SNR is `SNR = sum(pixel^2) / sqrt(sum(pixel^2 * variance))` over every pixel of the stamp. Only the source term varies between pixels, so the sums reduce to two constants of the stamp, `m2 = sum(p^2)` and `m3 = sum(p^3)`:

   `SNR = F * m2 / sqrt(F * m3 + B * m2)`

   where `B` is the sum of the other three variances. `F` and `B` are both proportional to `N_visits`, so `SNR` grows as `sqrt(N_visits)` at any brightness.
5. The photon and sky noise give an error of `(2.5 / ln 10) / SNR`, which falls as `1 / sqrt(N_visits)`. A systematic error `mag_err_sys` (mag, default 0.0) is added in quadrature, the same in every band and for any number of visits:

   `sigma_m^2 = ((2.5 / ln 10) / SNR)^2 + mag_err_sys^2`

   The total is capped at `mag_err_cap` (default 10 mag, effectively undetectable), which also covers a source with no flux or a band with no visits, and floored at `1e-6`. With `mag_err_cap=None` there is no cap, and those two cases get `sigma_m = 1.1e10`.

Set `galaxy_sigma` and `mag_err_sys` in `train_args.yaml`, or on the command line with `--galaxy-sigma` and `--mag-err-sys`. The defaults treat every galaxy as large: at `galaxy_sigma: 2.0` the 6.2 arcsec stamp holds only 77% of the flux (99% at 1.0, 100% at 0.5 and below), and one r-band visit reaches 22.6 mag at 5 sigma, against 24.0 mag at 0.5 and 24.7 mag for a point source. To see what each noise source contributes, run `python -m bedcosmo.num_visits.plot_diagnostics sigma-decomposition --galaxy-sigma 0.5 --mag-err-sys 0.005` (`--galaxy-sigma desi` needs `--filters` with r).

#### Unknown sizes with a DESI prior (`galaxy_sigma: desi`)

One width cannot suit both bright and faint galaxies, and galaxies of one brightness differ in size too. With `galaxy_sigma: desi` (or `--galaxy-sigma desi`) every simulated galaxy draws its size from those of real DESI galaxies of its r magnitude. The size is a nuisance parameter: it changes the noise, nobody is told its value, and the likelihood averages over it. It is not one of the model's parameters, so the flow neither infers it nor sees it, and the EIG is that of the other parameters.

The size prior is a table of widths (sigma, arcsec). At each r magnitude the galaxies are ranked by size and split into nine groups, and each group has its mean size:

| r (mag) | smallest 20% | next 20% | middle 20% | next 15% | next 11% | next 7% | next 4% | next 2% | largest 1% |
|---|---|---|---|---|---|---|---|---|---|
| 19.82 | 0.29 | 0.99 | 1.42 | 2.02 | 3.05 | 3.61 | 4.95 | 6.14 | 8.66 |
| 20.60 | 0.35 | 0.87 | 1.18 | 1.53 | 1.91 | 2.46 | 3.21 | 4.40 | 5.67 |
| 21.59 | 0.15 | 0.56 | 0.81 | 1.09 | 1.44 | 1.87 | 2.44 | 3.41 | 6.07 |
| 22.69 | 0.06 | 0.27 | 0.42 | 0.60 | 0.82 | 1.08 | 1.42 | 1.95 | 3.42 |
| 23.39 | 0.00 | 0.20 | 0.28 | 0.38 | 0.50 | 0.67 | 0.90 | 1.24 | 2.21 |
| 24.13 | 0.00 | 0.02 | 0.20 | 0.27 | 0.35 | 0.52 | 0.69 | 0.97 | 1.53 |

`pyro_model` draws the group (sample site `size_group`) with these probabilities, and the width is linear in r between the rows and constant beyond them. r is the noise-free model magnitude, so the filters must include r. With one of nine sizes per galaxy, the likelihood is an exact sum of nine Gaussians, and simulation, grid and NMC all use the same one. Nine sizes are enough: the likelihood is within 0.004 bits of the one with the full DESI distribution. `m2` and `m3` come from a closed form of the rendered stamp, since galaxy and PSF are both Gaussian.

The table comes from `scripts/fit_desi_galaxy_sizes.py`, which reads the DESI galaxies behind the empirical prior. The width is `SHAPE_R / 1.177`, where `SHAPE_R` is the PSF-corrected half-light radius from the Legacy Surveys (0 for a point source). r is the magnitude of the DESI spectrum, which is what the prior's brightness is fitted to; each row is the median r of a 1 mag bin. 12,522 of the 13,070 galaxies have both.

What it does with a 0.005 mag systematic error, by a k-NN estimate of the entropy of the magnitudes: the nominal design's EIG is 24.55 bits, 0.54 of them lost to not knowing the size. A fixed 0.5 arcsec gives 24.33. The best of the 100 default designs is the same for both, and the rankings agree (rank correlation 0.998).

Limits of the size prior:

- The galaxies are DESI targets, not LSST's faint population. The spectra and redshifts of the empirical prior have the same limit.
- Only 69 galaxies are behind the row at r = 19.82 and 271 behind the one at 24.13. Beyond those magnitudes the sizes are extrapolated.
- The spectrum's r misses light of large galaxies outside the fiber: at r = 22 to 23 it is typically 0.4 mag fainter than the total magnitude. The table matches sizes to the brightness that the prior uses, but the prior's galaxies are that much fainter than the real ones.
- Size depends on r alone, not on redshift or galaxy type, and is the same in every band.
- LSST would measure each galaxy's size along with its magnitudes. That measurement is not part of the simulated data.

`plot_diagnostics` shows galaxies of the middle group. The errors are computed in torch on the experiment's device and are differentiable in the magnitudes and the visits, including through the size. `./submit.sh nmc --optimize-design` needs the gradient in the visits. Where the cap binds, the gradient is zero.

### 3. Generative model (`pyro_model`)

The Pyro probabilistic model ties the components together. The mean magnitudes are built differently per cosmo-model, then a shared noise model is applied.

For the blackbody models (`bb`, `bbt`, `bbtm`):

1. Sample `z` (plus `T` for `bbt`, plus `T` and `M_ref` for `bbtm`) from the prior (analytic distribution or prior flow).
2. Compute mean magnitudes `mu = _calculate_magnitudes(z)` for each filter (§1).

For the `empirical` model:

1. Draw a row of template fractions, `log_c_scale`, and `z` from the default DESI8 joint spline via `sed_prior.sample_batch` and record each parameter as a `Delta` sample site. The optional ILR backends draw log-ratio coordinates and decode them to fractions.
2. Compute mean magnitudes `mu` from the physical SED and the template mixture (§1b).

Both variants then share the same noise model:

3. Compute per-filter magnitude errors `sigma = _magnitude_errors(mu, N_visits)` (§2). With `galaxy_sigma: desi`, first draw the galaxy's size group.
4. Build a **diagonal** covariance matrix `C = diag(sigma^2)` — the six band magnitudes are independent given the SED.
5. Sample observed magnitudes `y ~ MultivariateNormal(mu, C)`.

Steps 2–4 are `likelihood(parameters, nvisits) -> (mu, C)`, which `pyro_model` calls after sampling the prior. The grid calculation (`unnorm_lfunc`) and the nested Monte Carlo job (`./submit.sh nmc`, see the top-level `README.md`) evaluate the same `likelihood`, so all three score one model. With `galaxy_sigma: desi`, `likelihood` called without a `size_group` returns the average over sizes: `(mu, C, log_weights)`, with nine covariances on the leading axis of `C`. That makes `nmc` about 7 times slower on the empirical prior and `vnmc`'s likelihood about 8% slower. The mean depends on the SED parameters alone; `C` depends on them and the visits, so NMC factors it per (draw, design) pair.

With the empirical prior, NMC draws every row from the fitted density itself (joint spline, ILR flow or KDE), as training and evaluation do. Check the bracket: these posteriors are far narrower than the prior, and at 10⁶ inner draws the PCE and NMC bounds of the default DESI8 prior are still about 10 bits apart at the nominal design.

`./submit.sh vnmc` takes the inner draws from a trained `MaskNSF` flow instead (joint spline priors only; see the top-level `README.md`). Use a flow trained with 0.15.0 or later: earlier runs reused one pool of prior rows, and the flow can have memorized it. One such flow (88,000 steps), used at the nominal design with 600 observations and 4096 draws each, gave 13.8 to 18.5 bits with 41% of the observations unresolved. The entropy of the simulated magnitudes gives 16.75.

NMC gives the **joint** EIG over every sampled parameter. For EIG on a subset such as `z` alone, use a focused guide with an ILR prior. This task requires integrating over the SED parameters given `z`.

## Cosmology Models (`models.yaml`)

Defines which parameters belong to each named training variant. `train_args.yaml` selects a block via `--cosmo-model`.

| Model | Parameters | SED forward model | Prior |
|-------|------------|-------------------|-------|
| `bb` | `z` | Blackbody (fixed T, bolometric) | Analytic gamma on `z` |
| `bbt` | `z`, `T` | Blackbody (band-normalized, fixed `M_ref`) | Analytic gamma + uniform `T` |
| `bbtm` | `z`, `T`, `M_ref` | Blackbody (band-normalized) | Analytic gamma + uniform `T` + uniform `M_ref` |
| `empirical` | Template fractions `a1`…`a8`, `log_c_scale`, `z` by default | DESI template mixture by default | DESI8 joint spline by default, with optional ILR KDE and flow backends |

### Optional ILR backends

For an ILR run, select a built KDE with `--prior eazy6` or choose the KDE in a
build that also contains a spline with `--prior desi8 --prior-density-type kde`.
The default posterior for both ILR backends is `NSF`. They represent the
fractions with `K-1` log-ratio coordinates.

- **`flow`** uses a trained normalizing flow over the ILR features. Train the native and Gaussianized checkpoints with `python -m bedcosmo.num_visits.empirical.train_sed_prior_flow --space both` and select them with `--prior-density-type flow`.
- **`kde`** uses the fitted ILR density in `ilr_kde.joblib`.

Either way, training draws rows from that density and integrates the template SEDs on the GPU.

**No prior row is used twice.** Rows come from a pool of `prior_pool_size` (default 65,536) that is drawn again when it runs out; with the default 25 particles x 100 designs that is every 26 steps. On an RTX 3090 a pool of the joint spline takes 0.65 s, about 25 ms per step, while a flow call for a single step's rows would take 0.36 s. Before 0.15.0 one pool served the whole run, and the posterior flow memorized it: after 88,000 steps one run's EIG bound at the nominal design was 12.2 bits on its training pool and 6.5 bits on new rows.

Evaluation draws its own rows the same way, with seeds that training never uses, so the EIG it reports is for rows the flow has not seen. This also holds for runs trained on a fixed pool: evaluated again, they report a lower EIG than before. See [`empirical/README.md`](../../src/bedcosmo/num_visits/empirical/README.md).

### Select an empirical prior

Run `./submit.sh train num_visits empirical` to use the prebuilt DESI8
joint spline without downloading spectra or fitting a prior. DESI4, DESI6 and
DESI8 download from the versioned release on first use and are cached under
`$SCRATCH/bedcosmo/num_visits/empirical_prior/.release-v1/`.
Select another prior with `--prior <name>`. Fitted builds under
`$SCRATCH/bedcosmo/num_visits/empirical_prior/` take precedence, including a
local `desi8`. With `SCRATCH` unset the launcher uses `~/scratch`.
The default density is the joint spline when present and the
ILR KDE otherwise. The spline uses `MaskNSF` and `transform_input: true` by
default. Its fitted artifact defines the physical fraction names, `log_c_scale`,
and `z`, with exact inactive zeros and singleton atoms.

```bash
./submit.sh train num_visits empirical --prior desi8
./submit.sh train num_visits empirical --prior eazy6
```

The artifact defines the parameter order and default plot ranges. A build's
optional `prior_args.yaml` can set runtime options such as `prior_pool_size`
and override plot ranges under `parameters.<name>.plot`.

The posterior learns a categorical activation-pattern distribution conditioned
on photometry and visits, plus conditional spline flows within each continuous
face. Those flows use the saved prior's Gaussian coordinates internally; the
`transform_input` selects the saved prior transform, which the posterior applies internally.
Singleton-pattern posterior probabilities are categorical masses at their exact
saved points. Prior and posterior physical scores use the same pattern/face/atom
measure and Jacobians for joint EIG. Both frozen prior and learned posterior
weights, masks, bounds and normalization constants are embedded in checkpoints.
The run also snapshots the source prior, KDE inputs, build provenance and bank
under `artifacts/empirical/`.

Use joint EIG with the joint spline. The continuous k-NN marginal estimator
requires the optional ILR backend.

## Marginal EIG over parameter subsets (`eval_args.yaml`)

In addition to the joint EIG over all cosmological parameters, evaluation can
compute the **marginal EIG** over a chosen subset `S` of parameters,
marginalizing over the rest. For the `empirical` model with an ILR prior this is useful to ask,
e.g., how informative a design is about `log_c_scale` and `z` alone while
marginalizing the SED mixture weights `f_i`.

For a subset `S`:

```
EIG_S(d) = H[p(θ_S)] − E_y[ H[ q(θ_S | y, d) ] ]
```

Because the trained guide `q(θ|y,d)` is a joint normalizing flow and the
ILR prior is a joint density (normalizing flow or KDE),
neither marginal is available in closed form.
Both entropies are estimated from samples in **physical** parameter space with a
k-nearest-neighbor (Kozachenko–Leonenko) estimator (`src/bedcosmo/entropy.py`).
The marginal posterior entropy is a nested Monte Carlo estimate: outer samples
`y ~ p(y|d)` and, for each, `K` guide samples whose subset marginal entropy is
estimated and averaged.

For the empirical prior (flow or KDE), the prior rows are drawn from the density with
the eval seed, so no row repeats and k-NN entropy is not biased by
duplicates. The prior sample count tracks `marginal_inner_samples * marginal_outer_y`
(with a floor of 4096), matching the posterior MC depth rather than a fixed 20k.
Per design, inner posterior samples are drawn for each outer ``y ~ p(y|d)``;
k-NN entropy is computed per outer ``y`` (on ``K`` samples) and averaged over
``M`` outers, matching ``E_y[H(q(theta_S|y,d))]``. Do not pool ``K×M`` rows
into one k-NN call — that estimates mixture entropy ``H[q(theta_S|d)]``, which
is larger and biases marginal EIG low (often negative).

YAML fields (under a cosmo-model block):

| Field | Meaning | Default |
|-------|---------|---------|
| `marginal_eig_subsets` | List of subsets; each inner list is the param names to keep (e.g. `[[log_c_scale, z]]`). Empty/absent disables the feature. | none |
| `marginal_outer_y` | Outer `y ~ p(y|d)` samples per design | 8 |
| `marginal_inner_samples` | Guide samples `K` per outer `y` | 200 |
| `marginal_knn_k` | Neighbor rank `k` for the k-NN estimator | 3 |

CLI override (manual eval, or `--eval-`-prefixed for auto-eval):

```bash
./submit.sh eval num_visits <run_id> --marginal-eig-subsets "log_c_scale,z"
# multiple subsets: semicolon-separated groups, or a JSON list-of-lists
./submit.sh eval num_visits <run_id> --marginal-eig-subsets "log_c_scale,z; f1,f2"
```

Results are written into the same `eig_data` JSON under
`step_{N}["marginal"][subset_id]` (where `subset_id = "+".join(params)`), with
per-design `eigs_avg`/`eigs_std` (the nominal design's value is
`eigs_avg[nominal_index]`) and the marginal prior entropy. Evaluation also produces `eig_designs_marginal_<subset_id>` (EIG
vs design for the subset, over all input designs) and
`posterior_marginal_<subset_id>` (triangle plot restricted to the subset).

### Build and run the direct multiscale DESI spline

Start with a local DESI8 source build containing
`desi_eazy_empirical_weights.csv`, `templates/`, `prior_args.yaml`, and
`build_provenance.json`. Set `SOURCE` to that directory. The builder
reuses those coefficients and the extrapolated templates.

```bash
export SCRATCH="${SCRATCH:-$HOME/scratch}"
SOURCE="$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8"
python -m bedcosmo.num_visits.empirical.build_prior --source desi --method spline \
  --prior-dir "$SOURCE" \
  --epochs 100 --direct-multiscale-steps 1000 --seed 197

./submit.sh train num_visits empirical --local --gpus 1 --debug \
  --prior desi8 \
  --total-steps 20 --n-particles-per-device 25
```

The build reserves roughly 20% of rows per sufficiently populated exact
mask for checkpoint selection, fits a 96-wide, five-transform, 12-bin
spline directly on the remaining rows, then applies the same multiscale
objective as the large-spline audit. It writes `joint_spline_prior.pt` beside
the source KDE in `$SOURCE`, with the flow's own templates, validation
diagnostics, provenance, and saved split under `$SOURCE/joint_prior/`.
The joint KDE artifact is built from the fit partition and used for
diagnostics. This fresh build can produce a different checkpoint from the
offline two-split audit. `density_type: joint_pattern_flow` selects the spline;
`density_type: kde` selects the native KDE. The BED run snapshots the selected
checkpoint and its matching template bank.
For a longer run, remove `--debug` and set the step budget and execution
mode appropriate to the destination GPU or scheduler.
