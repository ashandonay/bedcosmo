# EAZY spectral-template prior

This package builds the NumVisits empirical SED prior by fitting nonnegative
mixtures of EAZY templates to DESI galaxy spectra. It is the EAZY-template
counterpart to the directly learned [DESI basis](../desi/README.md).

The EAZY workflow:

1. downloads the requested EAZY template bank when it is first needed;
2. loads DESI B/R/Z coadd spectra and their inverse variances and masks;
3. fixes each galaxy redshift to its DESI Redrock value;
4. fits nonnegative template coefficients to each spectrum;
5. separates the normalized template mixture from its overall flux scale;
6. applies the configured spectrum-quality cuts across the selected HEALPix
   patches and combines the fitted coefficients.

The shared [`empirical.build_prior`](../README.md) command then fits the ILR
KDE over the mixture coordinates, `log_c_scale`, and redshift.

## Self-contained prior layout

Every empirical-prior build owns the exact template bank used by its
coefficient distribution:

```text
$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/
├── templates/
│   ├── eazy12.param
│   └── component_01.dat ... component_12.dat
├── desi_eazy_empirical_weights.csv
└── sed_prior_kde_native.joblib
```

The upstream EAZY repository uses several nested template directories. The
loader downloads those spectra and materializes them into the build's flat
`templates/` directory:

| Source | Parameter file | Components |
|---|---|---:|
| EAZY12 | `eazy12.param` | 12 |
| EAZY6 | `eazy6.param` | 6 |

No separate download command is required. Calling the full builder or loading
one of these banks downloads any missing files. Use `overwrite=True` in the
Python loader when the local files should be refreshed from upstream.

Both standard EAZY banks are normalized to unit integrated template flux over
4000--8000 Angstrom. The fitted `log_c_scale` parameter carries the removed
overall amplitude, so this normalization convention does not restrict galaxy
brightness.

## Build an EAZY12 source and KDE

The shared entry point downloads missing inputs, fits every requested HEALPix
patch, combines the successful fits, records provenance, and trains the KDE:

```bash
python -m bedcosmo.num_visits.empirical.build_prior \
  --source eazy --template-source eazy12 --method kde
```

`eazy.build_source` remains available to rerun the source stage directly.
Its `--output-dir` places the bank, per-patch fits, combined table, candidate
manifest and provenance under a custom directory. The shared builder exposes
this location as `--prior-dir` and accepts a custom DESI tree with `--desi-dir`.
The completed KDE build also writes `prior_args.yaml` in that directory for
`./submit.sh train num_visits empirical --prior-args-path <absolute-path>`.

Its principal outputs are written under:

```text
$SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/
├── templates/eazy12.param
├── templates/component_*.dat
├── healpix/hp*/desi_eazy_empirical_weights.csv
├── desi_eazy_empirical_weights.csv
├── build_provenance.json
├── sed_prior_kde_native.joblib
├── sed_prior_kde_gaussianized.joblib
└── build.log
```

Useful bounded or partial builds include:

```bash
# Small pipeline test
python -m bedcosmo.num_visits.empirical.eazy.build_source \
  --build-name empirical_prior/eazy12-test \
  --n-max 600

# Fit one patch
python -m bedcosmo.num_visits.empirical.eazy.build_source --healpix 23040
```

## Build an EAZY6 prior

Select the six-component bank; the builder derives both its template path and
its `empirical_prior/eazy6` output directory:

```bash
python -m bedcosmo.num_visits.empirical.build_prior \
  --source eazy --template-source eazy6 --method kde
```

At runtime, `template_source: eazy6` or `template_source: eazy12` in
`experiments/num_visits/prior_args_empirical.yaml` resolves the matching prior,
template bank, parameter count, and normalization settings.

DESI coadd flux is stored in units of
`10^-17 erg / (s cm^2 Angstrom)`. NumVisits therefore uses
`flux_unit_scale: 1.0e-17` when converting either EAZY/DESI fitted-prior source
to physical flux units.

## Individual tools

| Module or script | Purpose |
|---|---|
| `build_source` | Download inputs, fit spectra, combine coefficients, and record provenance. |
| `../build_prior` | Fit the KDE density from the completed coefficient source. |
| `fit_eazy_weights_to_desi` | Fit or plot a single DESI HEALPix patch. |
| `combine_healpix_weights` | Combine patch-level coefficient tables. |
| `compare_healpix_prior_params` | Compare coefficient distributions between patches. |
| `run_healpix_fits.sh` | Run patch fits sequentially with shell-configurable settings. |
| `run_healpix_diagnostic_plots.sh` | Regenerate plots from existing patch fits. |

The shell helpers are optional; `build_source` is the recommended entry point
for a reproducible EAZY source.

## Reduced EAZY banks

Subset searches, family discovery, spectral-feature diagnostics, and reduced
prior construction live under [`reduced/`](reduced/README.md). A generated bank
is copied into its reduced prior build, for example:

```text
empirical_prior/eazy12-t1-t7/templates/eazy12_t1-t7.param
```

The selected component files are copied too, so the reduced build remains
self-contained and cannot silently pick up a different parent bank.

For shared KDE/flow runtime details, artifact snapshotting, and the broader
NumVisits empirical-prior architecture, see the parent
[empirical-prior README](../README.md).
