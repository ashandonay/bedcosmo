# Empirical galaxy SED prior (`empirical`)

Build and sample empirical galaxy-SED priors for the `num_visits` BED
experiment. The supported source families are trained on DESI galaxy spectra:

- `eazy12` / `eazy6` fit nonnegative mixtures of fixed EAZY templates; and
- direct-DESI builds (`desi4`, `desi6`, `desi8`, and other configured ranks)
  learn nonnegative component spectra before fitting the population coefficients.

Each source produces fitted coefficients, log amplitude, redshift, and a
spectral-template bank. The density build turns those inputs into a prior for
`NumVisits` (`cosmo_model: empirical`).

## Use the prebuilt prior

```bash
./submit.sh train num_visits empirical
```

The default `desi8` downloads a fitted joint spline on first use when
there is no fitted `desi8` under `$SCRATCH/bedcosmo/num_visits/empirical_prior/`
(or under `~/scratch` when `SCRATCH` is unset). The same applies to `desi4`
and `desi6`. The archives are cached in `empirical_prior/.release-v1/` and
include the matching template bank, fit inputs, and build provenance. The
launcher prints the cache destination when a download starts.
Use of this prior in publications requires the DESI DR1 citation and
[DESI acknowledgment](https://data.desi.lbl.gov/doc/acknowledgments/).

Use the build instructions below to refit the prior or produce a custom one.

## Build a custom prior

A direct joint-pattern spline can be built into `<source>/joint_prior/`. The
completed `joint_spline_prior.pt` is also saved in `<source>/` beside
`ilr_kde.joblib`. Its matching template bank and build diagnostics
stay under `joint_prior/`. Set `density_type: joint_pattern_flow` to use the
spline or `density_type: kde` to use the ILR KDE from the same source path.

Source-specific build tools are organized under [`eazy/`](eazy/) for EAZY
template fits and [`desi/`](desi/) for bases learned directly from DESI spectra.
Runtime selection discovers direct-DESI builds from their
`empirical_prior/<source>/prior_args.yaml` and referenced template files, so
builds such as `desi4`, `desi6`, and `desi8` can be selected without adding
their names to the package.
KDE, flow, simplex, template-loading, and runtime code remains shared here.
Direct-DESI matrices now contain measured pixels only. Training redshift cuts
(`desi.build_matrix --z-min/--z-max`) are independent of the target prior range
(`desi.build_source --z-min/--z-max`). NMF learns on sufficiently
measured wavelength support; only finished templates are extrapolated to LSST
coverage. See the [DESI build guide](desi/README.md) for commands and provenance.
When template edges are extended, DESI builds also save `template_extrapolation.png`
and `.pdf` with edge close-ups and uncertainty bands.

The shared builder is the one-command entry point for a BED prior:

```bash
python -m bedcosmo.num_visits.empirical.build_prior --source desi --rank 8 --method spline
python -m bedcosmo.num_visits.empirical.build_prior --source eazy --template-source eazy12 --method kde
```

For DESI, a missing measured training matrix is built from all eligible spectra,
then a missing coefficient source is fitted. For EAZY, a missing source downloads
the template bank and fits coefficients directly to DESI spectra. Existing
matrix and source inputs are reused. The selected density is then fitted under
`$SCRATCH/bedcosmo/num_visits/empirical_prior/<variant>/`.
`--prior-dir` selects where the source, density and BED config are saved, for
either source family. `--matrix-dir` selects where a new direct-DESI training
matrix and its manifests are saved; `--training-matrix` instead selects an
existing matrix. `--desi-dir` selects the local DESI coadd/Redrock tree when
the source needs raw spectra. `--max-spectra` controls creation of a missing
matrix, and `--n-max` bounds EAZY spectra per patch. If a source is already
complete, source-building options are rejected rather than silently ignored.
Use source-specific `build_source` commands for manual stage reruns.
For a fresh DESI spline build, use `--max-chi2-dof` to set the source quality cut.
When reusing a source, the spline uses the saved cut and rejects a conflicting value.

```bash
python -m bedcosmo.num_visits.empirical.build_prior \
  --source desi --rank 6 --method kde \
  --desi-dir /data/desi --matrix-dir /data/bedcosmo/desi-matrix \
  --prior-dir /data/bedcosmo/desi6
```

The KDE writes `ilr_kde.joblib` beside the coefficient table.
The spline writes `joint_spline_prior.pt` there and keeps its fit split, diagnostics,
and template snapshot under `joint_prior/`. Both use the same source build;
the direct spline uses the source's recorded redshift bounds, which also define
the template extrapolation range. Endpoint observations are moved inward by a
small recorded numerical tolerance for the bounded logit transform.
Physical-space triangles and Gaussianized DESI, KDE and spline-sample triangles
are saved in `joint_prior/`. Gaussian triangles for each active-template count
are under `joint_prior/gaussianized_by_active_count/`; the root-level Gaussian
triangles show the most populous training group. Atoms have no continuous
Gaussian coordinates and are omitted.
For an EAZY coefficient build, use `--source eazy --method kde`. The direct-fit
spline currently requires a DESI-learned source.

Select the completed build by its directory name under
`$SCRATCH/bedcosmo/num_visits/empirical_prior/`. BED reads the features and
default plot bounds from the fitted density. The optional `prior_args.yaml`
can set runtime options and plot overrides. The launcher chooses the spline
with a `MaskNSF` posterior when `joint_spline_prior.pt` is present, or the ILR
KDE with an `NSF` posterior when only the KDE is present. Use
`--prior-density-type kde` to choose the KDE when both have been built.

```bash
./submit.sh train num_visits empirical --prior desi8
./submit.sh train num_visits empirical --prior eazy6
```

To use a build outside the standard scratch directory, pass an explicit
`--prior-args-path` with its `prior_dir` and `density_type`.

Existing checkpoints can be renamed to the current artifact filenames without
refitting. For a joint spline build, rename both the root checkpoint and its
copy under `joint_prior/`, and update the filename key in the
`joint_prior/build_provenance.json` output hashes. Historical run snapshots
can be loaded with the code revision that created them.

### Prior methods

The optional ILR backends use an ILR transform for template fractions and
fits a KDE or normalizing flow in the resulting fixed-dimensional coordinates.
Exact zero fractions are smoothed before the ILR transform. This remains the
optional `flow` backend.

The joint-pattern method keeps exact zero fractions. It samples the observed
activation mask, then models the active fractions, log amplitude and redshift
jointly within that simplex face. It supports either a reflected joint KDE or
a conditional spline flow (`joint_pattern_flow`). The spline flow preserves
exact inactive zeros and singleton patterns; `MaskNSF` is its full-parameter
posterior backend. The two methods share the fitted DESI/EAZY source and
templates, but use different density representations and posterior models.

**ILR parameterization:** isometric log-ratios — the centered
log-ratios \(f_k^{\mathrm{clr}} = \log a_k -
\mathrm{mean}_j\log a_j\) expressed in an orthonormal basis of their sum-zero
hyperplane. A bank of \(K\) components gives \(K-1\) full-rank shape
coordinates plus \(\log s\) and \(z\), or \(K+1\) features total. The configured
`desi8` build therefore has nine features (`f1`…`f7`,
`log_c_scale`, `z`); EAZY12 has thirteen. ILR removes the exact CLR sum-zero
constraint. CLR remains the internal intermediate (`ilr = clr·V`,
`a = softmax(clr)`).

---

### Prerequisites

- `conda activate bedcosmo` with editable install: `pip install -e ".[sed-prior]"`
- To learn a direct DESI basis, install both relevant extras instead:
  `pip install -e ".[sed-prior,desi-basis]"`
- DESI HTTP credentials in `~/.desi_http_user` (`username:password`) for first-time DESI download
- `$SCRATCH` set or writes under `~/scratch/bedcosmo/`

### Build the source data and KDE

For an EAZY12 prior, one command runs both stages:

```bash
python -m bedcosmo.num_visits.empirical.build_prior \
  --source eazy --method kde \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12"
```

Default `--build-name empirical_prior/eazy12` writes:

```text
$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/
  templates/eazy12.param
  templates/component_*.dat
  healpix/hp23040/desi_eazy_empirical_weights.csv
  healpix/hp27257/...
  desi_eazy_empirical_weights.csv
  ilr_kde.joblib
  ilr_kde_gaussianized.joblib
  ilr_kde.json
```

The shared DESI input is `$SCRATCH/bedcosmo/desi/tiny_dr1/`. Every prior build
owns its exact EAZY-compatible bank under `templates/`; the KDE/flow and its
component spectra therefore move and snapshot as one unit.

`eazy.build_source` writes ``build.log`` and ``build_provenance.json`` into that
directory. The provenance records the template bank, template normalization
interval, spectral fitting and selection cuts, and input paths.
Each HEALPix fit also has a ``fit_provenance.json`` beside its CSV. Combining
patches rejects incompatible template/normalization settings, and the build
provenance is embedded in the KDE artifact so NumVisits can validate and reuse
the exact normalization at runtime.

Default HEALPix patches: `23040 27257 27245 27259 27247 27256 27258 27344 26282`.

For the configured `desi8` source, first build the shared full-population
rest-frame matrix, then learn the production basis and coefficient prior:

```bash
python -m bedcosmo.num_visits.empirical.desi.build_matrix \
  --max-spectra 0

python -m bedcosmo.num_visits.empirical.desi.build_source --rank 8
```

This writes the prior to `num_visits/empirical_prior/desi8/` and its template
bank to `num_visits/empirical_prior/desi8/templates/`. See
[`desi/README.md`](desi/README.md) for the split, support, factorization, and
held-out evaluation details. Neither source builder trains the prior flow;
that is the separate [prior-flow step](#step-3-prior-normalizing-flow-train_sed_prior_flowpy).

### DESI extrapolation and performance diagnostics

The current implementation lives in [`desi/extrapolation.py`](desi/extrapolation.py).
NMF and coefficient fitting use measured data. Finished templates are then
extended to cover LSST over the requested prior redshift range; constant is
the production default, using the estimated-template-IVAR-weighted mean of
the nearest 100 rest-frame Å. The
[DESI implementation map](desi/README.md#implementation-map) lists the source
files, saved arrays, normalization and conditional template-IVAR calculation.

After completing a build, regenerate actual template-extension overlays and
evaluate constant against anchored power-law windows with:

```bash
python -m bedcosmo.num_visits.empirical.desi.extrapolation extend \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --output-dir ./desi_extrapolation_comparison \
  --powerlaw-windows 500 2000

python -m bedcosmo.num_visits.empirical.desi.extrapolation response-compare \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --output-dir ./desi_extrapolation_comparison \
  --response-fractions 0.1 0.25 0.5 \
  --powerlaw-windows 500 2000

python -m bedcosmo.num_visits.empirical.desi.extrapolation response-plot \
  --output-dir ./desi_extrapolation_comparison
```

`extend` refits actual tails without hiding learned data. `response-compare`
hides known template values in the blue u/red y wings and measures the effect
on whole-band AB magnitudes, using identical prior draws for each method.
`response-plot` redraws saved evaluation results without fitting or sampling.
These commands preserve the source build and write banks, paired errors,
summaries, provenance and PNG/PDF plots to the comparison directory. See the
[evaluation protocol and output list](desi/README.md#evaluate-hidden-uy-filter-response)
for band-specific coverage, failure accounting and limitations.

### Resume / partial runs

Existing outputs are skipped unless `--force-desi` or `--force-fit` is set.

```bash
# KDE only (fits + combine already done)
python -m bedcosmo.num_visits.empirical.build_prior \
  --source eazy --method kde \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12"

# Single patch source fit
python -m bedcosmo.num_visits.empirical.eazy.build_source \
  --healpix 23040

# Refit all patches after changing fit settings
python -m bedcosmo.num_visits.empirical.eazy.build_source --force-fit

# Classic 6-template EAZY bank (separate scratch tree; 7D ILR prior)
python -m bedcosmo.num_visits.empirical.eazy.build_source --template-source eazy6
```

Train against that build with the same `cosmo_model: empirical`, overriding the
template bank via CLI (or the matching fields in `prior_args_empirical.yaml`):

```bash
./submit.sh train num_visits empirical --prior-args-path prior_args_empirical.yaml \
  --flow-type NSF --prior-template-source eazy6
```

The optional ILR configuration uses `template_source: desi8` with
`reduced_templates: null`. The EAZY builder itself still defaults to EAZY12.
For a direct-DESI build, use its directory name (for example
`--prior-template-source desi6`). Its `prior_args.yaml` supplies the template
parameter file, normalization bounds, and ILR dimensions. The resolver checks
that the parameter file exists under that build's `templates/` directory.

### Key EAZY-build flags

| Flag | Default | Notes |
|------|---------|--------|
| `--template-source` | `eazy12` | Standard bank selector; use `eazy6` for the classic six-template bank. |
| `--build-name` | derived | Advanced output override; otherwise `empirical_prior/<template-source>`. |
| `--template-param` | derived | Advanced custom-bank override; otherwise `<template-source>/<template-source>.param`. |
| `--healpix` | 9 patches above | Override patch list |
| `--desi-dir` | `$SCRATCH/bedcosmo/desi/tiny_dr1` | Local DESI tree root |
| `--n-max` | all candidates | Subsample per patch (testing only) |
| `--z-min` | `0.01` | Redshift floor at candidate selection |
| `--max-chi2-dof` | `1.2` | Quality cut in fits |
| `--force-desi` | off | Re-download DESI even if coadd exists |
| `--force-fit` | off | Re-fit even if per-patch CSV exists |
| `--skip-desi/fit/combine` | off | Run subset of source steps |

---

## Directory layout

| File | Role |
|------|------|
| `eazy/build_source.py` | **EAZY source:** DESI download → fits → combine |
| `desi/build_matrix.py` | DESI selection → manifests → rest-frame training matrix (input to `desi/build_source.py`) |
| `desi/build_source.py` | **Direct DESI source:** basis learning → full-population refit → coefficient table |
| `build_prior.py` | Select the ILR KDE or direct spline density from an existing coefficient source |
| `desi/compare_ranks.py` | Optional diagnostic: held-out error of quick NMF bases at several ranks |
| `paths.py` | Default scratch paths (`get_prior_kde_path`, `get_desi_data_dir`, …) |
| `desi_get_dr_subset.py` | Download DESI DR1 coadd + redrock for selected HEALPix patches |
| `eazy/fit_eazy_weights_to_desi.py` | Per-galaxy NNLS template fit → weights CSV + fit diagnostics |
| `eazy/combine_healpix_weights.py` | Concatenate per-patch CSVs into one training table |
| `fit_sed_prior_kde.py` | Train KDE + gaussianizer (+ offline y-KDE diagnostic) → `ilr_kde.joblib` |
| `train_sed_prior_flow.py` | Train native and gaussianized normalizing flows over the prior → `ilr_flow_*.pt` (used by configured `density_type: flow`). The flow itself (`PriorFlow`, `train_prior_flow`) is the shared `bedcosmo.prior_flow` |
| `validate_prior_flow.py` | A/B the trained flow(s) against the KDE (panels + getdist triangles, both spaces) |
| `eazy/run_healpix_fits.sh` | Batch EAZY fits only (no combine/KDE) |
| `eazy/run_healpix_diagnostic_plots.sh` | Per-patch `--plot-only` triangles + cross-patch comparison |
| `eazy/compare_healpix_prior_params.py` | Cross-patch overlays of EAZY prior coordinates |
| `eazy/reduced/` | EAZY reduced-template search, family discovery, diagnostics, and prior construction; see [`eazy/reduced/README.md`](eazy/reduced/README.md) |
| `diagnostic_plots.py` | Post-build KDE/NumVisits diagnostics |
| `diagnose_transform_input.py` | NumVisits `transform_input` triangle diagnostics |
| `sed_prior.py` | Empirical prior: GPU pool, sampling, log-density scoring, artifact snapshotting, and `density_type` selection (`kde` / `flow`) |
| `simplex.py` | Weight ↔ CLR ↔ ILR maps + parameterization dispatch (numpy + torch) |
| `templates.py` | Materialize EAZY banks and load any EAZY-compatible component bank |

**Typical paths** (under `$SCRATCH/bedcosmo`, or `~/scratch/bedcosmo` when `SCRATCH` is unset)

| What | Path |
|------|------|
| Spectral template banks | `num_visits/empirical_prior/<source>/templates/` |
| DESI tiny DR1 | `desi/tiny_dr1/` |
| Empirical-prior variants | `num_visits/empirical_prior/<source>/` (including `desi4`, `desi6`, `desi8`, EAZY, and reduced EAZY builds) |
| Shared DESI training data (measured-only; 5% IVAR exterior quality cut) | `num_visits/desi_training_data/` |
| **Configured prior build** | `num_visits/empirical_prior/desi8/` |
| Per-patch fits | `num_visits/empirical_prior/eazy12/healpix/hp{HEALPIX}/` |
| Combined weights | `num_visits/empirical_prior/eazy12/desi_eazy_empirical_weights.csv` |
| KDE artifact | `num_visits/empirical_prior/<source>/ilr_kde.joblib` |
| gaussianized KDE (offline diagnostic) | `num_visits/empirical_prior/<source>/ilr_kde_gaussianized.joblib` |
| Training config | [`prior_args_empirical.yaml`](../../../../experiments/num_visits/prior_args_empirical.yaml) (`prior_dir: null` resolves from `template_source` at snapshot) |

`num_visits/desi_training_data/desi_candidate_manifest.csv` is the shared
catalog-level DESI population for both EAZY and directly learned DESI bases.
EAZY continues fitting the native coadd pixels for those targets; direct-DESI
basis learning additionally uses the rest-frame matrix stored beside it.

**Notebook:** `experiments/num_visits/notebooks/empircal_prior.ipynb`

**Environment:** run all pipeline steps in the `bedcosmo` conda env (`pip install -e ".[sed-prior]"` for `fitsio`). Invoke scripts as modules, e.g. `python -m bedcosmo.num_visits.empirical.eazy.build_source`.

---

## Production prior: ILR + smooth KDE

### Coordinates

CSV fits store **`a1`…`aK`**, **`c1`…`cK`**, **`log_c_scale`**, **`z`**.

The KDE is trained on **ILR** features after a small simplex floor:

1. \(a_k \leftarrow (a_k + \varepsilon) / \sum_j (a_j + \varepsilon)\) with default \(\varepsilon = 10^{-5}\)
2. \(f_k^{\mathrm{clr}} = \log a_k - \mathrm{mean}_j \log a_j\) (CLR; row sums to zero, **no** reference template)
3. Project CLR onto an orthonormal basis \(V\) of its sum-zero hyperplane: \(\mathbf{f} = \mathbf{f}^{\mathrm{clr}} V\), giving \(K-1\) full-rank ILR coords
4. KDE in \((f_1,\ldots,f_{K-1}, \log s, z)\); decode weights via \(\mathbf{f}^{\mathrm{clr}} = \mathbf{f} V^\top\), \(a = \mathrm{softmax}(\mathbf{f}^{\mathrm{clr}})\)

Gaussian kernels have unbounded tails. Sampling therefore rejects and redraws
rows outside the per-feature training bounds; it does not clamp outlying draws
onto the bounds. This preserves the bounded empirical support without creating
artificial point masses at the minimum and maximum redshifts (or other feature
endpoints).

For any \(K\)-component bank:

| Feature | Meaning |
|---------|---------|
| `f1`…`f{K-1}` | Isometric log-ratios (\(K{-}1\) orthonormal coords; no sum constraint) |
| `log_c_scale` | \(\log s = \log\sum_k \|c_k\|\) |
| `z` | DESI redrock redshift |

Rest-frame SED: \(c_k = e^{\log s}\, a_k\), \(f_\mathrm{rest}(\lambda) \propto \sum_k c_k T_k(\lambda)\).

**Why ILR over CLR:** the \(K\) CLR coordinates sum to exactly zero, so treating
all of them as independent makes differential entropy ill-posed. ILR expresses
the same composition using \(K-1\) full-rank orthonormal coordinates. The
likelihood is unchanged because it only sees the reconstructed template
weights.

**NNLS** (\(c_k \ge 0\)): many training \(a_k\) are **exactly zero** (inactive templates). The smooth prior keeps tiny positive KDE mass on inactive directions instead of hard support masks.

### End-to-end pipeline

```text
eazy/build_source.py  (one command; steps skip existing outputs)
  Step 1  ensure DESI coadd + redrock under desi/tiny_dr1/
  Step 2  eazy/fit_eazy_weights_to_desi.py  →  num_visits/<build>/healpix/hp*/desi_eazy_empirical_weights.csv
  Step 3  eazy/combine_healpix_weights.py   →  num_visits/<build>/desi_eazy_empirical_weights.csv
empirical/build_prior.py --source eazy --method kde
          fit_sed_prior_kde.py → ilr_kde.joblib
        ↓
diagnostic_plots.py all         →  diagnostics/{clr_triangle,redshift_histograms,...}/
eazy/run_healpix_diagnostic_plots.sh → per-patch fit triangles (optional; skipped during build)
        ↓
NumVisits (empirical)           →  GPU prior pool → SED → LSST magnitudes
```

**Selection cuts (fit):** `SPECTYPE == GALAXY`, `ZWARN == 0`, default **`z >= 0.01`** (`--z-min`, `--no-z-min` to disable).

**Quality cut:** default `chi2/dof <= 1.2` (`quality_pass`). Failed rows stay in the CSV / `dropped_fits.csv` but are excluded from KDE training.

**Scope:** default build uses **9 HEALPix patches** from DESI DR1 `tiny_dr1` (not the full survey sky). Omit `--n-max` to fit all quality-passing galaxies per patch.


---

## Step 0: DESI data (`desi_get_dr_subset.py`)

Usually handled automatically by `build_prior` (step 1) or `fit_eazy_weights_to_desi.py` (`--auto-download-desi`). Use this script directly for custom download layouts.

Downloads coadd + redrock FITS into a tree matching the fit script:

```text
$SCRATCH/bedcosmo/desi/tiny_dr1/spectro/redux/iron/healpix/main/dark/{prefix}/{healpix}/
  coadd-main-dark-{healpix}.fits
  redrock-main-dark-{healpix}.fits
```

Flags: `--healpix ID ...`, `--top-n-healpix N`, `--skip-existing`. See `--help` for tile vs HEALPix modes.

---

## Step 1: Fit EAZY weights (`fit_eazy_weights_to_desi.py`)

### Spectral model

\[
f_\mathrm{DESI}(\lambda_\mathrm{obs})
\approx
\sum_k c_k \,
\frac{T_k(\lambda_\mathrm{obs}/(1+z))}{1+z},
\]

with DESI \(z\). Minimize weighted \(\chi^2\) on unmasked pixels (NNLS: \(c_k \ge 0\)).

### Normalization (`--coeff-norm l1`, default)

\(s = \sum_j |c_j|\), \(a_k = c_k/s\). For NNLS, \(a\) is on the simplex.

### Single HEALPix

```bash
python -m bedcosmo.num_visits.empirical.eazy.fit_eazy_weights_to_desi \
  --healpix 23040 \
  --build-name empirical_prior/eazy12 \
  --fit-method nnls \
  --z-min 0.01
```

Output defaults to `$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/healpix/hp23040/`. Omit `--n-max` to fit **all** passing candidates; use `--n-max 600` for quick tests.

### Multi-patch batch (fits only)

Prefer `build_prior` for the full pipeline. For fits alone:

```bash
./eazy/run_healpix_fits.sh
```

| Env var | Default | Notes |
|---------|---------|--------|
| `BUILD_NAME` | `empirical_prior/eazy12` | Relative path under `$SCRATCH/bedcosmo/num_visits/` |
| `N_MAX` | *(unset)* | If set, subsample per patch (e.g. `600`) |
| `FORCE` | `0` | `FORCE=1` refits even if CSV exists |
| `Z_MIN` | `0.01` | Redshift floor |
| `SEED` | `7` | |

DESI and EAZY paths use Python defaults (`$SCRATCH/bedcosmo/desi/tiny_dr1`, etc.).

### Combine patches

```bash
python -m bedcosmo.num_visits.empirical.eazy.combine_healpix_weights \
  --build-name empirical_prior/eazy12
```

### Compare patches

```bash
python -m bedcosmo.num_visits.empirical.eazy.compare_healpix_prior_params \
  --build-name empirical_prior/eazy12
```

Default output: `num_visits/empirical_prior/eazy12/healpix_prior_comparison/`.

### Fit outputs

| File | Contents |
|------|----------|
| `desi_eazy_empirical_weights.csv` | `a*`, `c*`, `log_c_scale`, `z`, `chi2_dof`, `quality_pass`, … |
| `dropped_fits.csv` | Quality failures |
| `prior_params_triangle.png` | Training \((a_k,\log s,z)\), quality-pass |
| `coeffs_raw_triangle.png` | Raw \(c_k\) vs \(z\) |
| `spectrum_fit_examples*.png` | Spectrum + \(c_k\) bars |
| `chi2_dof_histogram.png` | \(\chi^2/\mathrm{dof}\) |

**Replot only** (per-patch triangles and spectrum examples):

```bash
python -m bedcosmo.num_visits.empirical.eazy.fit_eazy_weights_to_desi \
  --plot-only --healpix 23040 --build-name empirical_prior/eazy12 \
  --plot-n-examples 8 --plot-top-outliers 5
```

Or all patches: `./eazy/run_healpix_diagnostic_plots.sh`

### Key fit flags

| Flag | Default | Notes |
|------|---------|--------|
| `--fit-method` | `nnls` | `wls` for debugging only |
| `--z-min` | `0.01` | `--no-z-min` disables |
| `--max-chi2-dof` | `1.2` | `quality_pass` |
| `--n-max` | all | Subsample cap |
| `--coeff-norm` | `l1` | |

---

## Step 2: KDE prior (`fit_sed_prior_kde.py`)

### Recommended mode (defaults)

| Setting | Value |
|---------|--------|
| `--parameterization` | `ilr` |
| `--support-mode` | `smooth` (no random NNLS support mask) |
| `--simplex-smoothing-eps` | `1e-5` |
| `--bandwidth` | `0.3` (scaled space) |
| `--z-min` | `0.01` |
| training-bound sampling | rejection/redraw (disable with `--no-restrict-to-training-bounds`) |
| `--gaussianizer-fit-source` | `kde` (`--gaussianizer-fit-samples`, default 1e7 reference draws, all used for the CDF tables) |
| `--gaussianizer-whitening` | `cholesky` |
| `--sample` | `20000` (post-save diagnostic triangles) |
| `--no-gaussianized-kde` | off (by default also writes `ilr_kde_gaussianized.joblib`) |
| `--gaussianized-kde-samples` | `50000` |

Legacy **`--support-mode masked`** applies a random training-galaxy zero pattern after sampling; large LSST mag shifts — not recommended for production.

### Build

Normally run via `build_prior` (step 4). Standalone:

```bash
python -m bedcosmo.num_visits.empirical.fit_sed_prior_kde \
  --build-name empirical_prior/eazy12
```

Paths default from `paths.py` (`desi_eazy_empirical_weights.csv` and `ilr_kde.joblib` under the build directory). Requires `torch` (use `bedcosmo` env).

The gaussianizer's per-feature CDF tables (5000 grid points) are built from every reference draw. Each grid segment then holds about draws/5000 of them, and `transform_input=True` posteriors inherit that segment's slope noise, roughly 1/sqrt(draws/5000), as stripes, and as empty slices where a segment gets no draws. With 1e7 draws the noise is ~2%; the old 1e5 draws, capped to 50k rows, gave 25–40%.

To refit only the gaussianizer of an existing build (same KDE and seed, so the prior is unchanged), rewriting `ilr_kde.joblib`, its `.json` and `ilr_kde_gaussianized.joblib` in place:

```bash
python -m bedcosmo.num_visits.empirical.fit_sed_prior_kde refit-gaussianizer \
  $SCRATCH/bedcosmo/num_visits/empirical_prior/desi6/ilr_kde.joblib
```

Anything trained in gaussianized coordinates must then be retrained: `ilr_flow_gaussianized.pt` (`./scripts/train_prior_flow.sh`) and any `transform_input=True` runs on that prior.

### Artifacts

| File | Contents |
|------|----------|
| `ilr_kde.joblib` | KDE, scaler, `training_x`, **NF gaussianizer** (`gaussianizer_state`), bounds, metadata |
| `ilr_kde_gaussianized.joblib` | Offline diagnostic KDE in gaussianized coords (auto-fit at build; not snapshotted / not used at runtime — EIG uses `ilr_flow_gaussianized.pt` or the N(0,I) shortcut) |
| `ilr_kde.json` | Metadata summary |
| `kde_samples_*.png` | Diagnostic triangles when `--sample > 0` |
| `training_gaussianized_triangle.png` | Gaussianized training/coords |

### Python API

```python
from bedcosmo.num_visits.empirical import (
    load_sed_prior_kde,
    sample_sed_prior,
    samples_to_coeffs,
)

from bedcosmo.num_visits.empirical.paths import get_prior_kde_path

artifact = load_sed_prior_kde(get_prior_kde_path())
x = sample_sed_prior(artifact, n_samples=5000, seed=0)  # (N, 13) ILR features
n = artifact["n_templates"]
a, log_s, z = samples_to_coeffs(x, n, parameterization="ilr")
```

---

## Step 3: Prior normalizing flow (`train_sed_prior_flow.py`)

The optional ILR configuration uses `density_type: flow`: the empirical prior
pool is drawn from a trained zuko NSF rather than directly from the KDE. Train
both spaces from the same native KDE artifact and save them beside it:

- **`native`** models the native ILR/scale/redshift rows. It supplies the GPU
  prior-pool samples and scores the prior when `transform_input: false`.
- **`gaussianized`** models those same rows after the production joint
  Gaussianizer, `y = T(x)`. It supplies the prior density used by BED when
  `transform_input: true`, when that ILR configuration enables input transformation.

The gaussianized KDE joblib is only an offline diagnostic; it is not the
gaussianized prior flow. With the ILR configuration (`density_type: flow` and
`transform_input: true`), both `.pt` files are required: native for sampling,
gaussianized for density scoring. Entropy is the Monte Carlo expectation
`H = -E[log p_flow]`; the flow supplies a directly evaluable log density rather
than a high-dimensional KDE or kNN entropy estimate.

### Train

CPU-heavy (NSF). Trains `--space both` concurrently on one node (native +
gaussianized, half the cores each).

```bash
# auto SLURM/local launcher (run from this directory)
./train_prior_flow.sh --space both \
  --kde-path "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8/ilr_kde.joblib" \
  --out-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8"

# or submit the SLURM job directly (CPU node, account desi)
sbatch scripts/slurm/train_prior_flow.sh \
  --space both \
  --kde-path "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8/ilr_kde.joblib" \
  --out-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --n 100000 --epochs 400

# or run the module directly (cap threads on a login node)
python -m bedcosmo.num_visits.empirical.train_sed_prior_flow \
  --kde-path "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8/ilr_kde.joblib" \
  --out-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --space both --threads 8
```

Reads the KDE from `get_prior_kde_path()` (override `--kde-path`) and writes beside it
(override `--out-dir`):

```text
$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8/
  ilr_flow_native.pt              ilr_flow_native_train.log
  ilr_flow_gaussianized.pt        ilr_flow_gaussianized_train.log
  prior_flow_training_native.png        prior_flow_training_gaussianized.png
```

Each `*_train.log` holds that flow's full per-epoch eval-NLL history + hyperparameters
(one file per space, so the concurrent processes don't interleave). The best-eval history
is also stored inside the `.pt` (`meta["train"]`), and a convergence plot is written
automatically per space (`prior_flow_training_<space>.png`) beside each flow right after
it is saved by `plot_training_convergence` — so training a single space in its own job
never clobbers the other's plot. Regenerate one standalone by loading the `.pt` and
calling that function with its path.

### Validate (`validate_prior_flow.py`)

The gate before trusting `density_type: flow`: the flow must reproduce the KDE. Run-free
and read-only. Two axes — `--space {native,gaussianized,both}` and `--plot {panel,triangle,both}`.

```bash
# Everything for the configured DESI8 source (both spaces, panels + triangles).
python -m bedcosmo.num_visits.empirical.validate_prior_flow \
  --artifact "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8/ilr_kde.joblib" \
  --threads 8

# alternate prior build (eazy6, eazy12-t1-t7, …): point at its native KDE joblib;
# flow .pt files are resolved automatically from the same directory
python -m bedcosmo.num_visits.empirical.validate_prior_flow \
  --artifact $SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12-t1-t7/ilr_kde.joblib \
  --threads 8

# just the native panel (fast)
python -m bedcosmo.num_visits.empirical.validate_prior_flow --space native --plot panel --threads 8
```

- **panel** — per-feature KS + covariance + entropy summary with a PASS/REVIEW verdict
  (native gates on feature KS, template-weight KS, cov Frobenius, and the flow NLL gap).
- **triangle** — overlaid getdist contour corner (KDE filled vs flow line). Uses fixed
  smoothing + auto boundary-range detection so sharp ILR edges (e.g. `f10`) don't produce
  blotchy contours.

Writes `validate_prior_flow_{native,gaussianized}{,_triangle}.png` beside the KDE (override
`--out-dir`). Pass `--artifact` to the KDE joblib for non-default builds (`--prior-dir` is
**not** a flag on this script; it is used by `diagnostic_plots` and other tools). The native/
`transform_input: false` path is validated end-to-end (A/B PASS; eval `H_prior` matches the
offline flow entropy).

The flows must exist beside the KDE artifact (train them first with
`--kde-path` / `--out-dir`). Runtime loads the frozen copies from
`artifacts/empirical/` after snapshot. Standalone prior-flow and validation
commands still fall back to the EAZY12 path when no artifact is supplied, so
pass the path explicitly for DESI8 or a reduced EAZY build.

---

## Coverage and template activation (`diagnostics_plots.py`)

For an existing DESI build, `desi.build_source --prior-only` rebuilds the
coefficient-row selection and KDE without retraining the basis. See
[DESI prior-only rebuild](desi/README.md#rebuild-only-the-prior-from-an-existing-basis);
prior flows must then be retrained separately.
DESI `--build-name` takes only a name (for example `desi8`), automatically
placing it under `$SCRATCH/bedcosmo/num_visits/empirical_prior/`; use
`--output-dir` for custom paths.

These figures read existing data files; they do not refit templates or sample
the KDE. The plural `diagnostics_plots.py` module is separate from the prior
diagnostics in `diagnostic_plots.py` below.

```bash
python -m bedcosmo.num_visits.empirical.diagnostics_plots coverage \
  --output desi_coverage.png

python -m bedcosmo.num_visits.empirical.diagnostics_plots template-redshifts \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --output desi8_template_redshifts.png
```

Both commands require an explicit `--output`. `coverage` reads DESI data directly,
without any prior build. It defaults `--training-matrix` to
`$SCRATCH/bedcosmo/num_visits/desi_training_data/desi_rest_frame_training_matrix.npz`.
Pass `--training-matrix /path/to/another_matrix.npz` to use other data (the same
`wave_rest_aa`, `redshift`, and `relative_ivar` arrays are required).
It plots contributor counts per rest-wavelength/redshift bin, then the counts
summed over redshift. By default it also shows the 70% training split (seed 42),
the ≥100 training-contributor threshold, and the longest contiguous wavelength
interval meeting that threshold. No template basis is required.
Optionally pass `--prior-dir` to use a saved DESI build's training split, support
threshold and endpoints, and add its prior redshift cuts.
In that mode it checks the reconstructed training split against the saved
basis contributor counts.
DESI observed edges (3600 and 9824 Å) are reference overlays, not data masks.
Dashed LSST edge curves use the full tabulated `lsst2023-ugrizy` wavelength
extent divided by `1 + z`. Dots at their intersections with the retained
support endpoints show the geometric redshift limits for complete LSST
coverage: `z_min = max(0, lambda_LSST_red / lambda_support_max - 1)` and
`z_max = lambda_LSST_blue / lambda_support_min - 1`. The gray shaded band
shows the derived prior cut by default, matching those geometric limits.
With `--prior-dir` it instead shows the saved build's actual cut, which can
be narrower (including older builds with fixed bounds). These overlays do not modify
the build's selection or prior.

`template-redshifts` defaults `--prior-dir` to the DESI8 build and reads
the template parameter path recorded in build provenance, the build's template
bank and quality-passing fitted
weights. Each column shows the rest-frame shape, one observed-frame panel
overlaying the template at the coefficient-weighted 5th percentile redshift
(blue), median (gray), and 95th percentile (red), and their
redshift distribution versus all passed fits. The top row spans each template's
full retained rest-frame grid. The middle row uses the full tabulated LSST
filter range (approximately 3199–10990 Å), shared across components.
The top row is rest-frame; the middle row is observed-frame.
Blue/red curves have alpha 0.7; the rest-frame shapes and histograms are grayscale.
There is no activation threshold: every quality-passing galaxy contributes its
fitted share `a_k` to its redshift bin and to the middle-row summaries.
Percentiles use the weighted empirical CDF (the first redshift reaching the
requested cumulative share). The gray spectrum uses the same weighted median
as the histogram's dashed line.
The gray filled histogram is coefficient-weighted; the black outline/white fill shows the
unweighted population, and a dashed line marks the weighted median.
Each histogram is separately normalized to unit area. This measures the
redshift distribution of fitted component shares, not absolute flux or a
population count. Components with zero total contribution retain their rest-frame
shape and population histogram, but display "No contribution" instead of
undefined weighted redshift curves or distributions; this does not stop a build.
Histogram bins and x-axis limits span exactly the LSST-compatible redshift
range derived from the template bank's common rest-frame support, without
axis padding or per-component ranges.
Displayed shapes are divided by their full-grid mean, with the same amplitudes in the three
redshifted views (not a physical flux prediction). `--redshift-bins` controls the
heatmap/histogram bin count (defaults 70/24). No build files are modified.
Pass `--log-flux` for logarithmic y-axes in the top and middle template rows.
Nonpositive flux is masked, not replaced by a floor; histograms remain linear.
`--flux-max 20` caps all template panels at 20 in mean-normalized flux units.
DESI `build_source` automatically saves this diagnostic as `template_redshifts.png`
in each build directory, with a cap of 12, including prior-only and skip-KDE builds.
On linear axes their range is 0–20; histogram axes are unaffected. This crops
the display only and does not change template data or normalization.

## Diagnostics (`diagnostic_plots.py`)

Not part of the build pipeline. All subcommands take a **prior build directory** and write under **`diagnostics/<name>/`** (override with `--outdir`).

```bash
python -m bedcosmo.num_visits.empirical.diagnostic_plots all \
  --prior-dir $SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12
```

| Subcommand | Output subdir | What it checks |
|------------|---------------|----------------|
| `clr-triangle` | `clr_triangle/` | Low-weight template highlighting in CLR and Cholesky-whitened gaussianized KDE (and optional training) draws |
| `redshift-histograms` | `redshift_histograms/` | Redrock GALAXY vs STAR vs weights CSV; dashed line at KDE `z_min` |
| `sed-examples` | `sed_examples/` | NumVisits SEDs, LSST mags, weight heatmap, `empirical_seds.npz` |
| `mag-leakage` | `mag_leakage/` | Smooth KDE vs threshold-zeroed vs masked weights → \(\Delta m\) |
| `all` | all of the above | One-shot |

**Mag leakage (typical):** thresholding inactive templates (\(a_k \le 10^{-4}\)) changes LSST mags at the **sub-millimag** level; legacy masked support can shift by \(\sim 1\) mag.

Individual runs:

```bash
python -m bedcosmo.num_visits.empirical.diagnostic_plots clr-triangle \
  --prior-dir $SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12 --also-training
```

---

## Offline sparse-mixture prototype

[`scripts/prototype_empirical_mixture.py`](../../../../scripts/prototype_empirical_mixture.py)
implements the [P0 + bounded-KDE proposal](https://app.notion.com/p/3ada57f3be184b3b83121160e6ef4e71)
as an offline experiment on the fitted normalized coefficients `a1`…`aK`.
It reads a completed build's coefficient CSV and native KDE, and verifies that
CSV selection reproduces the existing KDE training rows before comparing draws.
It does not refit the templates, modify the source build, or write MLflow state.

```bash
python scripts/prototype_empirical_mixture.py \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift" \
  --output-dir experiments/num_visits/plots/mixture_prototype \
  --n-samples 10000 --seed 7 --bandwidth 0.03 --zero-threshold 0
```

For each component, estimate the fraction at or below `--zero-threshold`
(default 0, exact zeros) and fit the remaining fractions with a Gaussian KDE.
`--bandwidth` is an absolute standard deviation in coefficient-fraction units;
Gaussian draws reflect repeatedly at the threshold and 1 to remain bounded.
Independent zero/positive indicators are conditioned on at least one positive
component; sampled rows are then normalized to sum to one. Conditioning changes
the zero probabilities (the report includes the conditional values), and
normalization changes the positive marginal densities. The threshold applies
before normalization; positive final fractions can fall below it.
Scale and redshift are bootstrapped as empirical pairs, independently of the
coefficient draws. This preserves their mutual dependence but loses their
relationship with the coefficients, as well as joint coefficient activation
and amplitude structure. This is a sampling prototype; its atoms on simplex
faces cannot be substituted into continuous ILR/flow entropy calculations.

The output directory must be outside the source build; use a fresh directory
for each comparison. Outputs include `samples.npz` (training, mixture and ILR
KDE draws with named physical features), `mixture_fit.npz` (raw training weights,
fitted P0, bandwidth and threshold), `comparison.json` (input fingerprints,
settings, zero fractions, active counts, KS statistics, correlation errors and
unseen support patterns), and `marginals.png` / `correlations.png`.
Reload the saved fit with `numpy.load`, reconstruct `CoefficientMixture` from
`training_weights`, `bandwidth`, and `zero_threshold`, then call `.sample`.
Diagnostics are descriptive comparisons on the fitted population, not held-out
validation. Exact-zero KS statistics penalize the smooth ILR baseline by
construction; assess dependence and positive marginals alongside zero recovery.

Plot specific dependence failures from the saved draws, without resampling:

```bash
python scripts/plot_empirical_mixture_failures.py \
  --samples-path experiments/num_visits/plots/mixture_prototype/samples.npz \
  --output-dir experiments/num_visits/plots/mixture_prototype/failures
```

This writes `dependence_failures.png/.pdf`: coefficient-pair and coefficient–redshift
histograms with shared axes, population-normalized bin probabilities, Pearson
correlations and conditional means (bins with at least 30 objects).
`zeros_and_positive_values.png/.pdf` compares exact-zero frequencies and
positive-value empirical CDFs for a1/a7. These examples require those named
features in the saved sample file. The ILR positive CDF includes its smoothed
near-zero values, so it is not conditioned on the original fitted active mask.

### Joint activation-pattern experiment

The independent sampler above is a deliberately limited baseline, not a test of
whether all zero-mass mixture priors are suitable. The joint experiment retains
observed template activation patterns and smooths complete coefficient/scale/
redshift rows without CLR, ILR, a gaussianizer or a prior normalizing flow:

```bash
python scripts/prototype_joint_empirical_mixture.py \
  --samples-path experiments/num_visits/plots/mixture_prototype/samples.npz \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift" \
  --output-dir experiments/num_visits/plots/joint_mixture_prototype \
  --bandwidth 0.3 --seed 17 --n-samples 10000
```

This reads the raw fitted population saved by the first experiment, splits it
80/20 using `--seed`, and fits all three models on the training rows only. The
existing ILR KDE is refitted for this comparison; its original artifact has
already seen the held-out rows. The independent baseline retains its original
0.03 absolute coefficient bandwidth; the ILR baseline uses 0.3 standardized units.
Held-out DESI fits are the reference, with a joint empirical bootstrap as a
no-smoothing control. This is a random galaxy split, not independent sky-region
validation.

The joint model samples an observed activation pattern with its empirical
frequency, then chooses a complete fitted row uniformly within that pattern.
This row is the shared center of a product Gaussian KDE kernel across active
fractions, `log_c_scale`, and `z`. Kernel widths are `--bandwidth` times each
feature's within-pattern population standard deviation. This is a joint KDE:
independent noise within a kernel does not make its joint donor coordinates
independent. Coefficients reflect into [0,1], auxiliary coordinates reflect
into global training bounds, inactive coefficients remain exactly zero, and
fractions are normalized. These boundary operations change the raw kernel
density. Singletons and constant coordinates have zero smoothing; `--bandwidth 0` gives a joint empirical bootstrap. Patterns absent from training have zero
probability, including any unseen patterns in the held-out set. No merging or
fallback density is hidden behind sparse patterns. The report lists pattern
counts and the population mass in singleton and fewer-than-20-row patterns;
20 is a descriptive sparsity marker, not a validated sufficiency threshold.

The experiment loads the selected build's actual exported template files from
`prior_args.yaml` and synthesizes noiseless ugrizy AB magnitudes with the full
native `lsst2023` response curves. It uses the DESI flux unit (`1e-17`) and
`f_lambda = exp(log_c_scale) * sum(a_k * template_k) / (1+z)`. Missing wavelength
coverage or nonpositive photometric flux raises an error. LSST colors provide a
physical comparison to the fitted population through the same template bank;
they do not establish agreement with independent observed LSST galaxies.

Use a fresh output directory outside the source build. Outputs are
`comparison.json` (split, input hashes, pattern counts and held-out coefficient/
color diagnostics), `samples.npz` (physical rows and split indices),
`joint_fit.npz` (training rows and bandwidth), `photometry.npz` (ugrizy magnitudes),
and PNG/PDF figures `relationships`, `lsst_colors`, and `pattern_coverage`.
Reconstruct `JointPatternMixture(training_rows, bandwidth=...)` from
`joint_fit.npz` to draw more samples. Neither source artifacts nor MLflow state
are modified. This remains an offline generative sampler: it supplies no scored
simplex density or entropy/EIG integration for BED.

### View the output priors in physical coordinates

```bash
python scripts/plot_empirical_output_priors.py \
  --comparison-dir experiments/num_visits/plots/joint_mixture_bandwidth01 \
  --output-dir experiments/num_visits/plots/output_prior_comparison
```

This reads the saved joint samples, matched ILR h=0.3 samples, held-out fitted
rows, and training rows from a joint experiment. It also refits ILR at h=0.05
on those same training rows, using the saved split seed. No source prior or
normalizing flow is modified. Choose a fresh output directory.

Outputs are `physical_marginals.png/.pdf` (all template fractions, log scale,
and redshift; y-axis is population percentage per equal-width bin),
`physical_corner.png/.pdf` (a3, a6, log scale and redshift with approximate
68%/95% sample contours), and `zero_structure.png/.pdf` (exact-zero frequencies
and the number of nonzero template fractions). All histograms include every
sample; the first fraction bin includes exact zeros and small positive weights.
The separate zero plot distinguishes these. Corner contours use identical
0.7-bin Gaussian smoothing for display only and do not change prior samples.
This is a KDE-stage comparison before any trained prior-flow approximation.
`physical_prior_samples.npz` and `plot_metadata.json` record physical draws,
labels, bandwidths, and population sizes. Bandwidth units differ between the
joint and ILR models.

### Joint-color robustness and density audit

Run the broader comparison with:

```bash
python scripts/validate_joint_empirical_mixture.py \
  --samples-path experiments/num_visits/plots/mixture_prototype/samples.npz \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift" \
  --output-dir experiments/num_visits/plots/joint_mixture_validation \
  --n-samples 1000
```

The fixed protocol uses fresh random 80/20 split seeds 37, 71, and 109, plus
leave-one-region-out for the three most populated HEALPix regions in the source
CSV. It verifies that the saved raw population matches that CSV's quality
selection. Both joint-mixture and ILR KDE models are refitted on each training
subset at bandwidths 0.05, 0.1, 0.3, and 0.6; these numbers have different
coordinate units in the two families. Every bandwidth is reported. This is an
exploratory sweep, not nested bandwidth selection followed by an untouched final
test. The NMF template bank was learned earlier and is shared, so the region
holdouts test the coefficient prior rather than an independent end-to-end NMF
pipeline.

Full five-dimensional color structure is measured with RBF MMD squared and
sliced Wasserstein distance over 64 fixed random directions. Scales and kernel
length are determined from training colors only. These joint metrics use equal
subsamples of at most 500 objects per population, with identical reference
subsamples and directions within each split. The nonnegative biased MMD
estimator has a finite-sample floor; a matched empirical-bootstrap control
provides context. Marginal color KS, color correlation error and coefficient
correlation error are also reported. Differences are descriptive, not formal
significance claims.

Outputs are `validation.json`, per-split JSON reports and NPZ color draws/split
indices, `reference.npz` containing full raw fitted rows and synthetic
photometry, and `robustness.png/.pdf` plus `color_color.png/.pdf`. Source files
remain read-only. All output directories must be new and outside the source
prior build.

Audit continuous-pattern density evaluation separately:

```bash
python scripts/audit_empirical_mixture_density.py \
  --fit-path experiments/num_visits/plots/joint_mixture_bandwidth01/joint_fit.npz \
  --output-dir experiments/num_visits/plots/joint_mixture_density_audit_refined
```

The fit path selects the previously saved joint model; the example uses its
0.1-bandwidth sensitivity run. For a pattern with m active fractions,
pre-normalized reflected coefficients satisfy `x_i = t*a_i`. The induced density
in the first m−1 active-fraction coordinates integrates the product kernel
against `t**(m-1)` over `0 < t < 1/max(a)`, then multiplies by the scale/redshift
kernels. Summing donor contributions with weight `1/N` includes the discrete
pattern probability. This radial integration is necessary: evaluating the raw
Gaussian KDE at normalized fractions gives the wrong density.

The audit checks numerical convergence at quadrature orders 128, 256, 512,
and 1024 on 24 sampled eligible rows, and independently checks normalization
on a two-component simplex. Outputs are `density_audit.json` and
`density_queries.npz`. Exact unseen patterns receive zero density. Patterns
with zero-width auxiliary kernels or degenerate coefficient kernels deliberately
raise an error; atoms are never replaced with arbitrary finite densities.
The audit reports their population mass. A one-component active simplex is
zero-dimensional and its coefficient mass is handled explicitly.

This is not a complete EIG implementation. The reference measure counts
activation patterns and uses continuous fraction coordinates within each
nondegenerate face. Singleton and other singular components need additional
measure-aware treatment. The current all-parameter posterior flow uses
continuous ILR coordinates, in which exact-zero faces have no finite
coordinates. Prior and posterior densities must share a compatible measure
before their entropy terms can be combined. Numerical density convergence on
a small subset is not evidence of correct prior entropy or EIG.

### Coefficient-first validation and production verification

For the primary goal of recovering the fitted DESI coefficient population,
compare priors directly in `(a1,...,aK,log_c_scale,z)` rather than choosing a
method by its color agreement:

```bash
python scripts/validate_empirical_coefficient_prior.py \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift" \
  --output-dir experiments/num_visits/plots/coefficient_prior_validation \
  --n-samples 4000
```

Use `--prior-dir .../desi8` and a different new output directory to check the
currently configured production source. Add optional
`--mlruns-dir "$SCRATCH/bedcosmo/num_visits/mlruns"` to audit frozen run settings
and initialization logs alongside the comparison. The command reads existing data only;
it does not submit training, alter prior builds, or update MLflow. It audits
frozen run artifacts directly from the local tracking directory, avoiding
tracking-client calls that could write metadata. `production_audit.json`
records the KDE object's actual kernel/bandwidth, parameterization, source,
training count, snapshot hash, and prior-pool initialization log evidence when
available. A configured flow backend means the frozen native prior flow
supplies the actual prior pool; the KDE is its target distribution. The flow
approximation itself is not evaluated by this coefficient-KDE comparison.

The fixed outer protocol uses random seeds 503, 811, and 1297 for 80/20
train-development/test splits, plus three leave-one-region-out tests for the
most populated HEALPix regions. Each development subset reserves 20% for
bandwidth selection, giving approximately 64/16/20 fit/validation/test for
random splits. Each method searches `[0.01,0.025,0.05,0.1,0.2,0.3,0.6]` using
mean validation RBF MMD squared across metric seeds 304, 401, and 509.
The selected bandwidth is then refitted on the complete development subset
and evaluated once on the outer test set. Selection at the grid's lowest
value is a boundary result, not proof of a global bandwidth optimum.

The primary coordinates are physical fractions plus natural-log scale and
redshift, standardized using the fitting subset only during selection, and
the development subset only during testing. RBF kernel length is also estimated
from those training coordinates. Secondary metrics use raw coefficients
`c_k=exp(log_c_scale)*a_k` together with redshift. Both spaces report joint
MMD squared, sliced Wasserstein distance (128 directions), correlation error,
and marginal KS. Discrete pattern total variation and exact-zero probability
errors are reported separately so they do not masquerade as continuous density
agreement. ILR has no exact-zero coefficient atoms by construction.

All candidates use equal metric subsamples of at most 700 objects. Three metric
subsamples average sampling variation but are not independent experimental
replicates. A paired empirical-bootstrap control and ILR h=0.3 reference are
also scored on every outer split. MMD is the biased nonnegative estimator with
a finite-sample floor; differences are descriptive, not significance claims.
The fixed NMF bank was learned before these splits, so this evaluates the prior
fit conditional on that bank, not an independent NMF training pipeline or the
accuracy of its extrapolated tails.

The comparison records fit-plus-sampling wall time for each candidate, including
coordinate preprocessing and boundary handling. Outer test timings are measured
after validation has warmed imports and exclude file reads, metric calculations,
plotting, density scoring and prior-NF training. The report records Python,
NumPy and platform details. Use the same machine and thread settings for timing
comparisons, for example `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. These timings
measure the offline prior sampler rather than end-to-end BED performance.

Outputs are `comparison.md` (mean outer-test fidelity and runtime, selected
bandwidths and limitations), `coefficient_validation.json`, optional
`production_audit.json` when `--mlruns-dir` is supplied, per-split
JSON/NPZ files with all three index sets and generated/test physical rows, and
`coefficient_quality.png/.pdf`. The outer test rows never choose bandwidth,
feature scaling or kernel length. These tests do not establish prior-flow
approximation quality or posterior/EIG sensitivity.

### Pattern-preserving joint NF prior

Build the direct-fit spline from an existing direct-DESI build's fitted
coefficients and extrapolated templates, keeping the checkpoint beside its KDE:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
python -m bedcosmo.num_visits.empirical.build_prior --source desi --method spline \
  --prior-dir "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8" \
  --epochs 100 --direct-multiscale-steps 1000 --seed 197
```

This rebuilds the joint KDE, trains the NF, exposes its Gaussianization, validates
fresh draws and LSST photometry, and creates physical and conditional-Gaussian
sample triangles. It snapshots the coefficient table, template bank and upstream
provenance; writes its own `build_provenance.json`, `request.json` and `build.log`;
and fingerprints source and output artifacts. The `joint_prior/` output must
be new; on success the checkpoint is also saved as `<source>/joint_spline_prior.pt`
beside the KDE. The builder does not rerun NMF, coefficient fitting or template extension.
An active-count group without eligible validation rows keeps its training rows
and uses the final epoch. Its provenance records zero validation rows and no
validation NLL.
`source_prior_args.yaml` preserves the upstream ILR configuration as history;
it is not a runtime configuration for the alternative method.

Defaults are bandwidth 0.1, 120,000 NF training draws, 100 epochs per group,
20,000 fresh draws per validation population, 2,000 draws per triangle plot,
two CPU threads and seed 197. Set these with `--bandwidth`, `--n-samples`,
`--epochs`, `--validation-samples`, `--plot-samples`, `--threads`, and `--seed`.
The shared NF architecture and checkpoint-selection settings match the defaults
of the standalone flow stage below. This command runs locally on CPU, without
SLURM, GPU allocation or MLflow writes.

The new NF stage retains empirical activation-pattern probabilities, trains
conditional spline flows on the active simplex faces, and preserves singleton
patterns as explicit point masses. It uses stick-breaking and bounded auxiliary
logits for the NF coordinates, without CLR/ILR or empirical gaussianization.
Networks are shared by active-template count and conditioned on the full mask.

The NF prior can be saved, sampled and scored independently, or used by
`NumVisits` with `density_type: joint_pattern_flow` and `flow_type: MaskNSF`.
The ordinary `flow` backend continues to use ILR. The same saved NF provides
`gaussianize(rows)` and `degaussianize(pattern_ids, gaussian_groups)` without
retraining. Validation writes Gaussian Q–Q plots, moment/KS/covariance
diagnostics, inverse errors and Jacobian checks.

For full-parameter training with the complete scratch build:

```bash
./submit.sh train num_visits empirical \
  --prior-args-path prior_args_joint.yaml \
  --flow-type MaskNSF --transform-input true \
  --total-steps 88000 --n-particles-per-device 25
```

`prior_args_joint.yaml` explicitly selects the joint NF build, physical
`a1..a8, log_c_scale, z` parameter names and template normalization. The
posterior predicts a categorical pattern and a conditional Gaussian-coordinate
flow for each active count; singleton patterns retain exact point masses.
Gaussianization is internal to this posterior with `transform_input: true`,
and `target_params` must include the complete row. A fixed visits/magnitude
normalization conditions the networks; it does not alter parameter densities.
The prior is sampled from its saved NF into the GPU pool, and both prior and
posterior are scored in the same physical mixed measure for joint EIG. The
continuous k-NN marginal-EIG estimator is unsupported for this backend.
Frozen source artifacts live under each run's `artifacts/empirical/`;
posterior checkpoints include the prior transform weights and geometry, making
guide reconstruction independent of external prior files.

## `NumVisits` integration (`empirical`)

### ILR config

- **Parameters:** taken at runtime from the KDE artifact’s `feature_names` (not hardcoded from `models.yaml`). DESI8 uses `f1`…`f7`, `log_c_scale`, `z`; EAZY12 uses `f1`…`f11`, `log_c_scale`, `z`; EAZY6 uses `f1`…`f5`, `log_c_scale`, `z`.
- **Prior build dir:** [`prior_args_empirical.yaml`](../../../../experiments/num_visits/prior_args_empirical.yaml). Set `template_source` to an EAZY selector (`eazy12` or `eazy6`) or the name of a direct-DESI build with `prior_args.yaml` (such as `desi4`, `desi6`, or `desi8`). For EAZY only, optional `reduced_templates` accepts `null` or `"t7,t10"`. Direct-DESI metadata is read from the selected build directory and validated against its template files. Trained runs load the frozen copies from `artifacts/empirical/`.

```yaml
template_source: desi8       # or eazy12 / eazy6
reduced_templates: null      # EAZY only: e.g. "t7,t10"
density_type: flow           # flow needs ilr_flow_*.pt in prior_dir; kde also available
```

CLI overrides:

```bash
./submit.sh train num_visits empirical --prior-args-path prior_args_empirical.yaml \
  --flow-type NSF --prior-template-source eazy6
./submit.sh train num_visits empirical --prior-args-path prior_args_empirical.yaml \
  --flow-type NSF --prior-template-source eazy12 --prior-reduced-templates t7,t10
./submit.sh train num_visits empirical --prior-args-path prior_args_empirical.yaml \
  --flow-type NSF --prior-density-type kde
```

Any `prior_args.yaml` field can be overridden with `--prior-<field>` (dashes for
underscores). Reserved top-level flags: `--prior-args-path`, `--prior-flow-path`.
Fields that already start with `prior_` accept a short form (`--prior-pool-size` →
`prior_pool_size`).
With the ILR `density_type: flow` configuration, the trained flows are
snapshotted into the run's `artifacts/empirical/` alongside the KDE. The native
flow drives the prior pool; the density is scored by the native flow without
input transformation or by the gaussianized flow with `transform_input: true`.
Set `density_type: kde` for the pre-flow KDE baseline. See [Step
3](#step-3-prior-normalizing-flow-train_sed_prior_flowpy) to train and validate both flow
spaces.

- **Training:** [`train_args.yaml`](../../../../experiments/num_visits/train_args.yaml) `empirical` block:

```yaml
transform_input: true                    # transform all cosmo_params
input_transform_type: joint              # use build-prior gaussianizer joint block
logit_flow_scale: 8.0                    # unused when all params are joint-transformed
```

For empirical runs, **`param_bijector` is loaded from the KDE artifact** (`build_prior` gaussianizer), not rebuilt from GPU pool samples at train init. Checkpoints still store `bijector_state` for resume/eval. Eval never refits the bijector.

`NumVisits` decodes ILR rows → CLR → simplex \(a_k\) → `_calculate_magnitudes`. Rebuild the KDE after changing parameterization or `feature_names`.

### `transform_input` diagnostics

```bash
python -m bedcosmo.num_visits.empirical.diagnose_transform_input \
  --kde-path $SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/ilr_kde.joblib
```

Writes physical \((a_k, \log s, z)\) and post-transform Gaussian triangles.

### Submit training with the default joint spline

```bash
./submit.sh train num_visits empirical
```

---

## Legacy / comparison notes

### Parameterizations

| Mode | Features | Status |
|------|----------|--------|
| **ILR + smooth** | `f1`…`f_{K-1}`, `log_s`, `z` | **Production** |
| CLR + smooth | `f1`…`fK`, `log_s`, `z` | Internal intermediate; buildable (`--parameterization clr`) for A/B |
| Logits / raw weights / masked support | — | Removed |

Use `diagnostic_plots sed-examples` for production-pipeline SED checks (KDE-sampled weights, not synthetic mixtures).

To connect majority-T1 and majority-T7 subsets back to their actual DESI
coadds, run:

```bash
python -m bedcosmo.num_visits.empirical.eazy.reduced.plot_eazy_dominant_cohort_traits
```

This writes a physical-traits figure plus a TARGETID/HEALPix-level CSV. The
measurements include narrow Dn4000 and local-continuum emission equivalent
widths for [O II], Hβ, [O III], and Hα. `--min-anchor-weight` controls cohort
purity (default: the dominant anchor must carry at least 50% of the fitted
weight).

### Discover fixed-size reduced-template cohorts

To refit every quality-passing DESI spectrum with every size-N subset of the
12-template bank:

```bash
python -m bedcosmo.num_visits.empirical.eazy.reduced.discover_template_cohorts \
  --n-templates 3 \
  --max-chi2-dof 1.2 \
  --max-delta-chi2-dof 0.05 \
  --max-color-rms 0.02 \
  --min-component-weight 0.01 \
  --min-cohort-size 100
```

The first run caches each spectrum's weighted 12-template sufficient
statistics; searches with other values of N reuse that cache. Outputs under
`<prior-dir>/reduced_template_cohorts/nN/` are:

| File | Contents |
|------|----------|
| `subset_summary.csv` | Independent total coverage, strictly exclusive coverage, and fit-quality distribution summaries for every subset |
| `subset_memberships.csv` | Every passing spectrum-subset pair, including that subset's reduced coefficients, scale, fit degradation, and LSST color RMS |
| `spectrum_assignments.csv` | Optional disjoint view that selects the best passing subset per spectrum |
| `subset_quality_matrices.npz` | Per-spectrum quality and pass mask for every candidate subset |
| `subset_discovery.png` | Largest independent cohorts with distributions of DESI fit degradation, absolute reduced-fit quality, and disjoint-assignment redshift |
| `discovery_parameters.json` | Exact thresholds and template settings |

`--min-component-weight` prevents an N-template cohort from being padded with
an unused template. Set it to zero to interpret N as "at most N"; leave it
positive when discovering physically distinct exact-N cohorts.
`exclusive_count` means spectra that pass exactly one candidate subset of the
requested N; it is distinct from `assigned_count`, which selects the best
passing subset even when several subsets pass.

To inspect what the templates contribute for explicit subsets or the largest
cohorts, generate example-fit galleries from a discovery directory:

```bash
python -m bedcosmo.num_visits.empirical.eazy.reduced.plot_template_subset_examples \
  --cohort-dir experiments/num_visits/plots/reduced_template_cohorts/eazy12/n3 \
  --templates T1+T7+T9 \
  --top-sets 3
```

For comparisons at fixed redshift, pass `--z-min` and `--z-max`. Add
`--distinct-across-subsets` when plotting several subsets to prevent the same
DESI target from appearing in more than one gallery.

Each gallery includes a representative member and one member rich in each
selected template. It overlays the observed DESI coadd, full-basis fit,
reduced fit, and each reduced template contribution; the side bars show the
normalized reduced coefficients. For EAZY6, also pass
`--build-name empirical_prior/eazy6 --template-param eazy6.param`.
By default, every trace is divided by the same continuum estimated from the
DESI coadd with a 250-rest-Angstrom Gaussian and then smoothed by 8 observed
Angstroms for display. Defining the broad continuum scale in the rest frame
makes physical feature comparisons consistent across redshift while keeping
the additive template decomposition intact. The continuum estimate is weighted
by the DESI inverse variance so very noisy pixels cannot control the displayed
normalization. The wavelength axis defaults to
the observed frame. The continuum smoother reflects the
measured spectrum at its endpoints rather than extending a potentially noisy
last pixel. Values below 5% of the spectrum's 75th-percentile continuum or
below continuum S/N 3 are masked to prevent unstable display division. Use
`--no-continuum-normalize` for the
original flux view; there, the DESI measurements default to independent
inverse-variance-weighted 25-Angstrom bins with one-sigma error bars, and
`--display-bin-aa 0` shows every original pixel. The fits and quoted chi-square
values always use every original pixel, so none of these display transforms
affect cohort membership or fit quality. `--wavelength-frame rest` switches
the plotted coordinates, and `--shared-x` enables a shared union range.

### Build a prior from one reduced-template cohort

Turn the passing members of any discovered subset into a standalone empirical
prior with:

```bash
python -m bedcosmo.num_visits.empirical.eazy.reduced.build_template_prior \
  --templates T1+T7
```

`--cohort-dir` is optional: when omitted, the builder looks under the source
full-template build (`--source-build-name`, default `empirical_prior/eazy12`)
at `reduced_template_cohorts/nN/` for the subset size. This writes a reduced
EAZY `.param` file, a compatible coefficient table, complete selection/template
provenance, and the native and gaussianized KDEs. For T1+T7 the prior has three
features: one ILR shape coordinate, `log_c_scale`, and `z`. Train with:

```bash
./submit.sh train num_visits empirical --prior-args-path prior_args_empirical.yaml \
  --flow-type NSF --prior-template-source eazy12 --prior-reduced-templates t1,t7 \
  --prior-density-type kde
```

The prior is conditioned on passing the cohort discovery thresholds; it does
not represent DESI galaxies that require other template directions.

### Older scratch trees

Legacy layouts (`desi_eazy_hp*` at scratch root, `desi_eazy_empirical_prior_full`, etc.) are still discovered by `find_healpix_weights_csv()` for backward compatibility. New builds should use `num_visits/<build-name>/healpix/hp*/`.

---

## Quick reference

| Step | Command / setting |
|------|-------------------|
| **Configured source** | `desi8` (`empirical_prior/desi8`, including `templates/`) |
| **DESI8 build** | `desi.build_matrix --max-spectra 0`, then `desi.build_source --rank 8` |
| **EAZY12 build** | `python -m bedcosmo.num_visits.empirical.eazy.build_source` |
| EAZY fit | **NNLS**, **L1** norm, **`z_min=0.01`**, all candidates (no `--n-max`) |
| KDE | **ILR**, **smooth**, \(\varepsilon=10^{-5}\), bandwidth **0.3** |
| NF bijector | **`gaussianizer_state` in KDE artifact** (not rebuilt at train/eval) |
| y-KDE (offline) | **`ilr_kde_gaussianized.joblib`** beside KDE (diagnostic only; runtime uses prior flows) |
| **Prior flow** | `prior_flow --kde-path <source>/ilr_kde.joblib --out-dir <source> --space both` → both `ilr_flow_*.pt` files |
| Validate flow | `validate_prior_flow --threads 8` (non-default build: `--artifact …/ilr_kde.joblib`) |
| Training | `template_source` / `reduced_templates` at snapshot; runtime uses `artifacts/empirical/` |
| Fit diagnostics | `./eazy/run_healpix_diagnostic_plots.sh` |
| KDE diagnostics | `diagnostic_plots all --prior-dir .../empirical_prior/eazy12` |

---

## References

- EAZY: [gbrammer/eazy-photoz](https://github.com/gbrammer/eazy-photoz),
  materialized by default as `empirical_prior/eazy12/templates/eazy12.param`
- DESI DR1 coadd + redrock under `$SCRATCH/bedcosmo/desi/tiny_dr1`

### Audit simplex kernels against reflection

```bash
python scripts/audit_dirichlet_empirical_kde.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --output-dir experiments/num_visits/plots/dirichlet_audit
```

This offline audit uses a 60/20/20 galaxy split, tunes the Dirichlet
concentration and the within-mask ILR bandwidth using validation sliced
Wasserstein distance, then compares with the saved Gaussian bandwidth and a
donor bootstrap on the test split. The ILR Gaussian kernel uses a separate
OAS shrunk covariance matrix for each mask. Validation tunes a common scale
multiplier and includes zero smoothing of fractions. All KDEs share donors
and amplitude and redshift draws. The metrics
restrict the reference to masks seen in training and report exclusions.
The figure zooms in on near-zero fractions for the most common mask.

### Compare a prior flow fitted directly to DESI rows

```bash
python scripts/compare_direct_joint_prior_flow.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --output-dir experiments/num_visits/plots/direct_flow_audit
```

The CPU audit trains two prior NFs on a 60/20/20 galaxy split. One uses only
observed training rows and the other uses the same number of reflected KDE
draws from those rows. Both use the same spline architecture, mask masses,
singleton policy, auxiliary transform bounds derived from the padded training
range, and real DESI validation rows for checkpoint selection. The KDE itself
continues to reflect at the unpadded training ranges. This is a matched-size
comparison rather than a replica of the full 120,000-draw prior build.

The output contains both loadable flow checkpoints, saved split indices,
held-out density and sample scores, and near-zero CDF plots. Held-out density
is averaged over rows on the common modeled support, with exclusions reported.
Sample scores compare against the full held-out population. No survey
posterior or EIG is fitted by this command.

To compare likelihood and sample based checkpoint selection on the same split
saved by that audit, run:

```bash
python scripts/audit_joint_flow_checkpoint_selection.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --baseline-dir experiments/num_visits/plots/direct_flow_audit \
  --output-dir experiments/num_visits/plots/sample_selection_audit
```

Pass the original split seed if it differs from 23. The optimizer, likelihood
loss, and likelihood based stopping rule stay fixed. The audit verifies the
training trajectory against the saved baseline. For each active count with
at least 30 eligible validation galaxies, checkpoint selection minimizes
sliced Wasserstein distance to those galaxies in standardized physical
coordinates. It checks every fifth epoch and every likelihood best, reusing
2,048 fixed Gaussian draws and empirical masks per count. Smaller groups
retain likelihood selection. The full test split is used only for scoring
the saved models and the raw reflected KDE.

### Fine-tune direct spline priors for sample fidelity

```bash
python scripts/tune_joint_prior_sample_loss.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --output-dir experiments/num_visits/plots/sample_loss_audit \
  --full-reference --batch-size 2048 --nll-weight 0.08 --seed 197
```

This CPU audit starts from a direct DESI prior flow. It minimizes the distance
between projected physical samples and fitted DESI rows, together with a
weighted likelihood term. Synthetic draws are generated by the candidate
flow during optimization. Validation selects a checkpoint by sample distance
within 0.15 nats per galaxy of the starting model's validation log density.
The experimental `--low-noise` option stratifies mask draws, uses scrambled
Sobol Gaussian draws, and decays the learning rate. The experimental
`--moment-weight` adds a penalty on standardized physical covariances. Use `--baseline-dir` to
reuse a compatible direct-flow split and `--warm-start` to continue from
a checkpoint fitted on that split. The script saves test metrics, model
checkpoints, and the exact split indices for comparison with the raw KDE
and whole-row resampling.

To compare the combined sample and likelihood loss from initialization with a
likelihood warm start at matched CPU time, run:

```bash
python scripts/compare_joint_flow_training_schedules.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --splits experiments/num_visits/plots/sample_loss_audit/splits.npz \
  --output-dir experiments/num_visits/plots/training_schedule_audit \
  --seed 197
```

Both schedules start from identical random network weights and use the same
architecture and training-set coordinate standardization. The warm schedule
uses likelihood training followed by `--warm-steps` combined updates
(default 180). The combined-only schedule uses its measured CPU time, with a
final validation check when that budget is exhausted. Set `--cold-learning-rate`
to check whether the combined loss benefits from faster updates when starting
from random weights. Both select for
validation sample distance subject to the same floor of 0.15 nats below the
likelihood-only model. If no checkpoint meets the floor, the audit reports
that outcome and scores the available checkpoint with highest validation
likelihood. The output includes both fitted flows, the likelihood-only
checkpoint, and validation and test scores.

### Train the direct spline in a single optimizer run

```bash
python scripts/audit_joint_flow_single_run.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --output-dir experiments/num_visits/plots/single_run_prior \
  --seed 197 --cpu-seconds 250
```

This command initializes from the training galaxies alone. It retains the
same Adam optimizer throughout. The first 22% of the CPU budget uses
likelihood only and skips the sampling pass. The loss weights change smoothly
until 45% of the budget, reaching the sample loss plus 0.08 times the
negative log likelihood. The learning rate declines from 0.001 to 0.0002
during the same transition. Validation chooses a checkpoint for sample
fidelity within 0.15 nats of the best likelihood observed in the early
period. The command saves a reloadable prior, its metrics, and split indices.
Use `--group-warmup` to draw likelihood batches from one active-count group
at a time during the first 22% of training.

Pass `--splits` to reuse saved galaxy split indices or `--baseline-dir`
with an output from the matched schedule audit to reuse its CPU budget and
validation density floor for a controlled comparison.

Use `--schedule switch` to run the established likelihood-then-combined
recipe in the same command. The trainer selects the likelihood checkpoint
internally and saves only the final prior. This recipe uses the fixed 100 epoch
likelihood cap and 180 combined updates. Omit `--cpu-seconds`,
`--baseline-dir`, and `--group-warmup` with this schedule.

### Audit fine structure in the direct spline

```bash
python scripts/tune_joint_prior_local_detail.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --baseline-dir experiments/num_visits/plots/training_schedule_audit \
  --output-dir experiments/num_visits/plots/local_detail_audit
```

The audit reloads the direct spline from the likelihood-to-combined recipe.
It compares equal numbers of additional updates with and without a local
histogram loss. Adjust the local term with `--local-weight` (default 0.55).
The pilot updates only the all-eight-active flow and targets
the two physical pairs highlighted in the distribution plots: fractions 3
and 8, and log amplitude and redshift. The two Gaussian bin widths and grids
are set using training rows. Both fits select by local validation distance,
with a conditional validation likelihood floor. The audit scores the fitted
checkpoints on both the all-active test rows and the full test distribution.

### Audit the full-dimensional multiscale loss

```bash
python scripts/audit_multiscale_joint_prior_flow.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --baseline-dir experiments/num_visits/plots/training_schedule_audit \
  --variant current_multiscale \
  --output-dir experiments/num_visits/plots/multiscale_audit
```

Run with `--variant current_old`, `current_multiscale`, and
`larger_multiscale`. The first two share a saved likelihood checkpoint;
the larger flow uses five transforms, 12 bins, and 96 hidden units per
layer. It fits its own likelihood checkpoint on the same training split,
or can reload one with `--large-init`. The three fits use the same number
of combined updates (default 120) and full batch size (default 2048).

The multiscale loss uses Gaussian kernels over standardized **full physical
rows within each exact mask**. Bandwidths are half, one, and twice the
training mask's typical tenth-neighbor distance. The local penalty uses
masks with at least 75 training galaxies and caps each mask at 128 sampled
rows per update by default. Adjust the per-mask cap with `--mask-batch-cap`. All variants use the same validation selection rule and
likelihood floor. Reports give full-population scores and a per-scale
score for common masks, with the number of rated test galaxies.

Use `--device cuda` (optionally with `--batch-size` to change the sample
count) for the combined optimization. The saved prior, validation, test
audit, and any initial likelihood fit run on CPU.


To emphasize broad joint structure, set `--scale-weights FINE MEDIUM BROAD`.
The three weights are normalized before training so that a common
multiplier does not change the overall objective. They default to equal
weights. `--mmd-weight` sets the total strength of that loss term
(default 4), while the likelihood term and validation checkpoint score
stay fixed for comparison.

### Audit a within-mask spline mixture

```bash
PYTHONPATH=src:scripts python scripts/audit_mask_spline_mixture.py \
  --fit "$SCRATCH/bedcosmo/num_visits/empirical_prior/desi8_full_redshift_joint_v2/joint_kde_fit.npz" \
  --baseline-dir experiments/num_visits/plots/training_schedule_audit \
  --multiscale-prior experiments/num_visits/plots/multiscale_audit/prior_flow.pt \
  --output-dir experiments/num_visits/plots/mask_spline_mixture
```

The training-schedule audit supplies the galaxy partitions and the
likelihood-only comparator. The mixture shares a spline network by active
count and conditions it on the exact mask and a binary component indicator.
Masks with at least `--min-mask-count` fitted rows (default 75) have two
components with learned mask-specific weights and locations. A Gaussian
mixture initialized on encoded training rows sets their starting locations.
Rare masks use one component, and singleton masks retain their point mass.
The spline mixture then fits the marginal likelihood on observed rows in
one pass through the training schedule, with early stopping by held-out
likelihood. The maximum is `--epochs` (default 100).

The audit saves a sampling and density-scoring checkpoint and compares the
mixture, likelihood-only spline, multiscale spline, and raw KDE on the same
validation and test galaxies. The mixture artifact does not provide a
component-free Gaussianization transform for the survey runtime.

To compare both architectures with the same multiscale objective, replace
`--multiscale-prior` with `--mixture-init PATH`, passing the mixture
checkpoint from the likelihood-only audit. This runs 120 updates by default
(`--steps`), starting the single spline at the likelihood-only checkpoint
in the baseline directory. Both fits use the same batches, sample loss,
likelihood term, validation score, and allowable validation likelihood
drop from their respective starting checkpoints. Mixture training simulates
hard component draws and uses a straight-through gradient for the component
weights. The likelihood term still marginalizes the components exactly.
The audit writes both selected checkpoints and their validation histories.

Use `python -m bedcosmo.num_visits.empirical.build_prior --source desi --method spline --direct-multiscale-steps 1000`
to write a runnable build of the larger direct-fit spline. The default
branch of that builder fits the prior NF to KDE draws. See the
[NumVisits run commands](../../../../experiments/num_visits/README.md#build-and-run-the-direct-multiscale-desi-spline)
for the required source artifacts and runtime configuration.
