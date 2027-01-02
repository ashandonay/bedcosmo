# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): every PR bumps the version in
`pyproject.toml` and `src/bedcosmo/__init__.py` and adds an entry here (see `AGENTS.md`).

## [0.18.0] - 2027-01-02

### Added

- num_tracers: `apply_desi_syst` works with `analysis: shapefit` and `emulator_covariance: fiducial`. It adds the effect of
  DESI's published systematic covariance of the power spectrum (HOD, window and imaging terms) at each design's tracer counts.

### Changed

- num_tracers: `train_args.yaml` turns `apply_desi_syst` on in every block, so new emulator-mode runs include DESI's systematic
  errors. ShapeFit's optimal designs move away from QSO and their gains fall; BAO's barely change. Earlier runs load as they
  were trained, and `--apply-desi-syst false` gives the statistical errors alone.
- num_tracers: for BAO, `apply_desi_syst` adds the budget DESI states, 0.245% in q_iso and 0.3% in q_ap for every tracer, as a
  fixed covariance. It used to scale each sigma by a constant ratio, so the systematic part shrank as tracers were added. It has no effect with
  `likelihood_mode: scaling`, whose errors are DESI's published ones. Needs the tracer-forecast-emulator version with `desi_syst.py` (0.8.2).

### Fixed

- num_tracers: `generate_ref_cov.py` failed because it never set the emulators' forecast space. It now takes
  `--emulator-space` (default `fourier`).

## [0.17.1] - 2026-12-29

### Added

- num_visits: `galaxy_sigma: desi` (`--galaxy-sigma desi`) makes each galaxy's size an unknown with a prior: the sizes of the
  empirical prior's DESI galaxies at the galaxy's r magnitude. Training draws a size per galaxy, and the likelihood that `nmc`,
  `vnmc` and the grid score is averaged over it. A number still gives every galaxy that width, and the default is still 2.0.
  `plot_diagnostics.py` takes the same values. `scripts/fit_desi_galaxy_sizes.py` fits the size prior.
- `nmc` and `vnmc` accept a likelihood that is a mixture of Gaussians with one mean, for an unknown that only changes the noise:
  `BaseExperiment.likelihood` may return `(mean, covariance, log_weights)`.

## [0.17.0] - 2026-12-28

### Changed

- `nmc` and `vnmc` report the lower and the upper bound, each with its error, in the log, `eig_data` and MLflow
  (`optimal_eig_upper`, `nominal_eig_upper`, `optimized_eig_upper`) and no longer their midpoint. The best design is the one
  with the highest lower bound. A few undersampled observations can raise the mean upper bound by any amount: on one
  num_visits pool the midpoint's best design was 0.12 bits worse than the nominal one, the lower bound's 0.13 better.
  `eigs_avg`, `optimal_eig` and `nominal_eig` now hold the lower bound, so they are lower than an earlier run's by half the
  bracket.
- `nmc --optimize-design` picks its starts and its answer, and runs the swap check, by the lower bound, which it already
  climbed. `--budget` sizes the outer sample from the lower bound's spread.

## [0.16.0] - 2026-12-28

### Added

- `./submit.sh vnmc`: variational nested Monte Carlo. It trains a flow like `train`, then estimates the EIG like `nmc` with
  the inner draws taken from that flow and weighted by prior over flow density. Posteriors far narrower than the prior then
  need hundreds of draws and not millions, and both bounds hold however well the flow was trained. `--proposal-run RUN_ID`
  uses a finished training run's flow and skips the training, `--proposal-step` picks the checkpoint, and `eig_data`'s
  `proposal` block records the flow, the effective number of draws and the unresolved fraction.
- `BaseExperiment.prior_log_prob`: the prior's normalized log-density at any parameter values, for all three experiments.

### Removed

- `pyro_oed_src.vnmc_eig`, which nothing called. With `contrastive=True` it replaced the draw that generated the data by a
  new one, so its "lower bound" could exceed the EIG by any amount. `nmc.vnmc_eig` replaces it.

## [0.15.2] - 2026-12-28

### Added

- num_visits: `galaxy_sigma` (`--galaxy-sigma`, arcsec) sets the Gaussian width of the galaxies in the noise model. It was
  fixed at 2.0, which is still the default.
- num_visits: `mag_err_sys` (`--mag-err-sys`, mag) adds a systematic error in quadrature to every band's magnitude error. It
  does not shrink with visits, and `mag_err_cap` bounds the total. The default of 0.0 leaves the errors as they were.
- `plot_diagnostics.py`'s `sigma-decomposition` and `degeneracy` plots take both flags, put them in the file name, and
  `sigma-decomposition` shows the systematic part.

## [0.15.1] - 2026-12-28

### Changed

- The full-range posterior plot is readable with many parameters. Past 5 parameters the figure grows instead of its panels
  shrinking, and text is sized to fit its panel. The counts of samples outside the prior and the window sit above the
  histograms on short lines, the count axes read "counts per <bin width>", and the legend lists prior bounds only when
  there are any.

### Fixed

- `eval` draws the full-range posterior plot for num_visits runs on the released priors. It used to fail with
  `KeyError: 'parameters'`, because those priors' `prior_args.yaml` has no `parameters` block.

## [0.15.0] - 2026-12-27

### Changed

- num_visits' empirical prior gives every row out once, in training and evaluation. A pool of `prior_pool_size` rows is
  drawn again when it runs out, where one pool used to serve the whole run and the posterior flow memorized it. This adds
  about 25 ms per training step at the defaults on an RTX 3090.
- `eval` scores num_visits flows on prior rows drawn with seeds that training never uses. Runs trained on a fixed pool get
  a lower EIG than their earlier evaluations: 6.5 bits instead of 12.2 at the nominal design for one 88,000-step run.
- Prior flows run on the experiment's device. They used to draw their rows on the CPU.
- The default central galaxy of the joint spline priors is a typical row of the prior's most common template pattern. It
  used to be the first row of the pool, so it changed with the pool seed.

### Removed

- `prior_pool_seed` in `prior_args`, and `--prior-pool-seed`. The rows follow `pyro_seed` in training and `--seed` in
  evaluation. Saved `prior_args.yaml` files that still have it load, and it has no effect.
- `EmpiricalPriorPool`, `build_gpu_prior_pool`, `sample_prior_batch`, `sample_prior_pool_unique` and
  `EmpiricalSedPrior.sample_fresh`. Use `EmpiricalSedPrior.draw(n, seed)` or `sample_batch(n)`.
- `--prior-pool-size` and `--prior-pool-seed` of `diagnostic_plots.py`, and `--prior-pool-size` of
  `visualize_central_sed.py`.

## [0.14.1] - 2026-12-27

### Fixed

- `./submit.sh eval ... --eval-step N` evaluates step N. It used to evaluate the last step, because submit.sh kept every
  `--eval-*` flag for the auto-eval after training. An `eval` job now takes them all, with or without the prefix.
- `--eval-step N` on a train, resume or restart job reaches its auto-eval. It used to arrive as `--step N`, which turned on
  the step diagnostics and evaluated the last step.
- README and the submit.sh help no longer show `--eval-grid` and `--eval-param-pts`, which `evaluate.py` does not have.

## [0.14.0] - 2026-12-27

### Added

- `train --optimize-design`: trains the designs along with the flow. Each starting design climbs the flow's EIG bound over
  design_args' region, using the bound's gradient through the simulated data, so no likelihood is evaluated. It needs
  data that are differentiable in the design and stops with an error otherwise. `--optimize-hold-fraction` (0.2) sets how
  long the starting designs are kept, `--optimize-lr` (1e-4) how fast they move. The path is logged to MLflow, the run's
  `designs.npz` follows the designs, and checkpoints hold their state, so resume continues the climb.
- `eval` of such a run scores the designs its flow ended at and leaves nominal out. Loading one of its earlier
  checkpoints, trained at other designs, warns.

### Changed

- `nmc --optimize` is now `nmc --optimize-design`, the same flag as in `train`. The old name stops with an error. Its
  settings (`--optimize-starts`, `--optimize-lr`, ...) keep their names.
- `nmc.design_region` takes the device before an optional `provenance_path`.

## [0.13.10] - 2026-12-27

### Changed

- num_visits' photometric errors are computed in torch on the experiment's device, from a closed form of the
  matched-filter sum over the postage stamp instead of a rendered 31x31 stamp per (draw, design, band). Errors agree
  with the old code to 1e-15 relative. For 10,000 draws of the DESI8 prior x 101 designs, the errors take 6 ms and
  0.2 GB on an RTX 3090 shared with another job, where the old code took about 70 us per (draw, design) pair on the CPU
  and 47 GB per temporary array.

### Fixed

- `nmc --optimize` runs on num_visits: the errors are now differentiable in the visits, with a finite gradient at the
  `mag_err_cap` and for bands with no visits.

### Removed

- The `threshold` argument of `NumVisits`, a per-pixel detection cut in units of the sky noise. Every config and saved
  run used the default of 0, which keeps every pixel.

## [0.13.9] - 2026-12-27

### Fixed

- `nmc` draws num_visits' empirical prior fresh from its fitted density (joint spline, ILR flow or KDE). It used to pick
  outer and inner draws from the 65,536 rows (`prior_pool_size`) that training reuses, so the row that generated the data
  was also among the inner draws: the NMC bound was no longer an upper bound, the EIG could not exceed 16 bits, and the
  PCE–NMC bracket closed on a value that was too low. For the DESI8 prior at the nominal design, 10^6 inner draws gave
  14.0 bits with a 0.05-bit bracket, where 4x10^6 fresh draws put the EIG above 15.9 bits. Empirical num_visits EIGs
  from `nmc` are not comparable to earlier ones, and their bracket is now wide. Training and eval still use the pool.

## [0.13.8] - 2026-12-27

### Added

- NumVisits downloads versioned DESI4, DESI6, and DESI8 joint-spline priors on first use. Fitted priors in scratch take precedence.
- The launcher reports when it downloads a prebuilt empirical prior and shows its cache destination.

## [0.13.7] - 2026-12-26

### Changed

- `prior_args_shapefit.yaml` sets the `matter_de_equality` constraint at z = 10, so ShapeFit `base_w_wa` runs that use it
  draw only cosmologies where matter outweighs dark energy at every z > 10. This removes 2.2% of the prior, where the
  emulators extrapolate and a few draws could dominate the EIG. New `base_w_wa` EIGs under this prior are not comparable
  to earlier ones. Existing runs keep the prior saved with them, ShapeFit `base` ignores the constraint and draws the
  same samples as before, and the tempered ShapeFit priors are unchanged.

## [0.13.6] - 2026-12-25

### Added

- num_tracers: an optional prior constraint for ShapeFit `base_w_wa`, `matter_de_equality`, that keeps only cosmologies
  where matter outweighs dark energy at every redshift above its `upper` bound. Rejected draws are redrawn jointly in the
  five parameters it couples, and the prior density is renormalized. It applies only when a `prior_args` file sets it
  (none does), so existing configs give the same draws.
- `models.yaml` models can list `optional_constraints`: used when the `prior_args` file defines them, not required.

## [0.13.5] - 2026-12-25

### Changed

- num_tracers' emulator networks run in float32, the dtype they were trained and saved in, instead of bedcosmo's float64
  default. Inputs are still standardized, outputs decoded and covariances assembled in float64. On an RTX 3090 shared
  with another job, a theta-dependent likelihood (`emulator_covariance: cosmology`) is 8.7x faster for ShapeFit `base`,
  5x for ShapeFit `base_w_wa`, 2.5x for BAO `base_omegak_w_wa` and 1.6x for BAO `base`.
- This applies to training and eval as well as `nmc`, and moves num_tracers emulator-mode results slightly.
  Log-likelihoods of prior draws change by 2e-6 to 2e-5 bits (median) and by under 0.01 bits for 99.9% of them; `nmc`
  EIGs on the same draws changed by under 1e-4 bits. In ShapeFit `base_w_wa`, about 1 prior draw in 6000 changes by over
  0.1 bits, up to thousands: there the `mean` networks are so steep (mostly at w0 + wa just below 0) that the float64
  networks move as much when their inputs change by 1 part in 10^7.

## [0.13.4] - 2026-12-25

### Added

- num_tracers' ShapeFit analysis reports unphysical mean predictions. `frac_f_sigmar_nonpositive`, the fraction of
  likelihood evaluations where a mean network gives f_sigmar <= 0 (or NaN) in any tracer bin, is logged during training
  and by `nmc`, with one warning that gives the fraction for each bin. Predictions and EIGs are unchanged.
- `BaseExperiment.prediction_stats`: checks an experiment runs on its own predictions. `nmc` saves them in `eig_data`
  (`prediction_stats`) and logs them to MLflow.

## [0.13.3] - 2026-12-24

### Fixed

- `nmc` works with num_tracers' `vary_z_eff`. `cosmology.D_M_func` repeated its integral for every design, which ran out
  of GPU memory at the default `--chunk-size` (50 designs, 24 GB), and had no gradient in redshift, which crashed
  `--optimize`. It now integrates once per set of cosmological parameters and evaluates that at each redshift.

### Changed

- `D_M_func` and `D_V_func` values move by about 3e-7 (relative) for every experiment that uses them, toward the converged
  integral: merging the requested redshifts into the integration grid had made its spacing uneven, which Simpson's rule
  does not allow for.

## [0.13.2] - 2026-12-24

### Added

- The num_tracers README documents `vary_z_eff`: what it changes, how far z_eff moves with a bin's tracer count, and what
  it requires.

### Fixed

- The num_tracers README said the BAO means are identical in both likelihood modes. That holds only with `vary_z_eff` off.

## [0.13.1] - 2026-12-23

### Fixed

- `nmc --optimize`'s swap check no longer passes when the noise is too large to tell. It passes only if every swap's
  gain plus 3 standard errors is at most 0.01 bits; otherwise, unless a swap is measurably better, `swap_checks` records
  `passed: false` and the new `inconclusive: true`, and the job warns. In num_tracers BAO `base_omegak_w_wa` runs with
  `emulator_covariance: cosmology`, a few bad draws gave best swaps like +78 ± 79 bits, recorded as passed.

## [0.13.0] - 2026-12-22

### Added

- `nmc --optimize` ends with a swap check: it moves 2-40% of the design's sum between every two coordinates of the best
  design and scores the results on shared fresh draws. If one is better (by over 0.001 bits and 3 standard errors), it
  climbs from there and checks again, up to 5 times. This finds gains that a gradient climb cannot see because a small
  move loses. `eig_data`'s `optimized` block records the checks in `swap_checks`, and `n_pool_starts`: any swaps climbed
  from follow the pool's starts in `starts`.

### Changed

- `nmc --optimize` picks its starts, after the pool's best design, from the better half of the designs above every
  lower bound instead of the better half of the whole pool, so existing commands climb from different starts. Climbs
  that began with a tracer at its minimum often stayed there: in the num_tracers runs with the 0.11.0 emulators, 9 of
  26 such starts (BGS, LRG or QSO at its bound) reached the run's best design, against 14 of 14 others.

## [0.12.0] - 2026-12-21

### Added

- **num_tracers ShapeFit `likelihood_mode: scaling`.** Each bin's covariance is DESI DR1's published ShapeFit 4x4 block
  (in the emulators' q_iso, q_ap, f_σr, m basis) times N_nominal / N, so σ ∝ 1/sqrt(N) as in BAO's scaling mode. The
  means still come from the `mean` networks; the `covar` networks are not loaded. `analysis: shapefit` previously
  rejected anything but `emulator`.
- `NumTracers.desi_shapefit_covariance_blocks()` returns those DESI blocks; `covariance_fiducials.desi_covariance` now
  uses it.

### Fixed

- `experiments/num_tracers/README.md`: the ShapeFit emulator versions (mean `v3`, covar `v1`) and the emulator-mode
  sigma ratios at 1.2x nominal, re-measured with 0.11.0's `v1` networks, replace values from earlier networks.

## [0.11.0] - 2026-12-20

### Changed

- **num_tracers emulators → tracer-forecast-emulator 0.7.x `v1`.** Every emulator that predicts a forecast
  covariance is swapped for the `v1` networks: trained on 20,000-row prior-box sets whose labels take the galaxy
  bias from DR1's measured clustering (N enters only through shot noise) and, for BAO, hold σ8 at its fiducial
  value.
  - BAO `base` fourier: `v3_sigma_hrdrag_scaled` → `v1_sigma_hrdrag_scaled` (also used by the extended models that
    reuse `base`'s networks).
  - BAO `base_omegak_w_wa` fourier: `v4_sigma_hrdrag_scaled_cap100` → `v1_sigma_hrdrag_scaled`. These networks
    carry no σ cap.
  - Lyα (`base` and `base_omegak_w_wa`): same path, `lya/v1_sigma_hrdrag_scaled`, now holding the new networks.
  - ShapeFit `base` and `base_w_wa` covar: `v3` → `v1`. ShapeFit `mean` and the BAO `config` networks are
    unchanged.
- The previous networks were trained on tempered-prior data with the earlier bias rule; away from DR1's
  tracer counts they differ from the new labels by tens of percent. Runs that load these emulators now compute
  different likelihood covariances wherever N_tracers or the cosmology moves away from the fiducial.
- `tests/test_num_tracers_lya_accounting.py` compares the Lyα network with the fiducial table `lya/v1_absolute`,
  built from the current Lyα forecast (`v3_absolute` predates it by 0.5% in σ(D_M/r_d)).

## [0.10.0] - 2026-12-15

### Added

- `nmc --budget` now combines with `--optimize`. The pilot chooses n_outer and n_inner for the pool
  screen and the final scoring, and for the climb with `--optimize-method fixed`.
- `nmc --optimize-method {stochastic,fixed}`. `stochastic` climbs on fresh draws every step (projected
  Adam on the gradient's feasible part, step `--optimize-lr`), stops once every start has converged and
  returns the average of the last 50 iterates; `fixed` is the previous climb on one draw of theta and noise.
- `nmc --optimize-n-outer`: outer draws per climb step (default 2000, or n_outer with `fixed`).
- `eig_data`'s `optimized` block records `method`, `steps`, `n_outer`, `converged_at` and
  `endpoint_spread`. The job warns when a start has not converged or the starts' endpoints disagree.

### Changed

- `nmc --optimize` climbs with the `stochastic` method by default, so existing commands find a slightly
  different optimum; `--optimize-method fixed` restores the previous climb.
- `nmc --optimize` starts from well-separated designs in the better half of the pool (the best one
  first) instead of its `--optimize-starts` best designs, with either method.
- `--optimize-steps` defaults to 200 (100 with `fixed`). `--optimize-n-inner` defaults to 25000 per
  `stochastic` climb step; the pool screen keeps 100000, or the chosen n_inner under `--budget`.

## [0.9.0] - 2026-12-14

### Added

- The NumVisits and NumTracers design generators print their effective arguments before building designs and ask before replacing an existing pool in an interactive terminal.
- The NumVisits generator supports a fixed whole-visit grid spacing with `--design-step` and exact-size sampling with `--exact-target`.

### Changed

- NumVisits `--n-target` specifies a minimum pool size. With automatic spacing, the generator checks whole-visit steps from 10 down to 1 and saves the entire first fixed-budget grid that reaches the target.
- The NumVisits summary shows configured per-band bounds before grid generation and observed visit ranges after writing the pool.

### Removed

- The NumVisits grid supersedes the standalone generator's `--n-levels` and `--no-corners` options.

## [0.8.0] - 2026-12-11

### Changed

- `num_tracers` emulator likelihood: a checkpoint that records the label cap it was trained under
  (`sigma_cap`, written by tracer-forecast-emulator 0.4.5) has its output held to that cap. Per evaluation,
  where s = max_j sigma_j * sqrt(N / n_ref) over the sigma targets exceeds the cap, every sigma is multiplied by
  cap / s, the rule the training labels were capped with; rho and evaluations below the cap are unchanged.
  Of the deployed emulators only `base_omegak_w_wa` Fourier (`v4_sigma_hrdrag_scaled_cap100`) records a cap.
  Its networks overshot the cap of 100 on about 0.2-0.9% of uniform prior-box draws, by up to ~1e7, which
  gave the flow simulated observations far outside the rest of its training data. Those draws now sit on the
  cap. Every other checkpoint keeps the fixed 1e8 sigma ceiling alone.
- The emulator summary printed at start-up shows each network's sigma cap.

## [0.7.5] - 2026-12-11

### Changed

- `nmc` jobs and `num_tracers` experiments without `transform_input` no longer build the input-transform
  bijectors, which drew 1e7 prior samples each and that nothing in those jobs used. Under a prior flow this
  takes `nmc` start-up from about 70 s to about 13 s on an idle GPU (minutes on a busy one). `nmc` sets
  `transform_input=False` whatever `train_args.yaml` says; its prior draws, and so its EIGs, are unchanged.

### Removed

- The `always_build` argument of `_init_param_bijector`: the bijector is built only when `transform_input` is set.

## [0.7.4] - 2026-12-10

### Fixed

- `compare_eig_by_design_dim` for runs whose nominal design was added to the pool: `max_gap` failed with an
  `IndexError`, and the triangle's diagonal panels left out the nominal marker.

## [0.7.3] - 2026-12-10

### Changed

- `compare_eig_by_design_dim(triangle=True)` no longer draws contour lines by default (`contour_step=0`).
  `contour_step=None` draws them at an automatic spacing.

## [0.7.2] - 2026-12-10

### Added

- `ComparisonPlotter.compare_eig_by_design_dim(triangle=True)`: panels for every pair of design dimensions below
  the one-dimension plots, for one run or two side by side on a shared color scale. The pair panels average the EIG (or take
  its median or best, with `trend`) over the designs sharing that pair of values. `cmap`, `color_limits` and
  `contour_step` set the colors. It needs a grid pool; off-grid designs such as an added optimum are marked but
  not averaged in.
- `compare_eig_by_design_dim` options for both layouts: `y="best"` (EIG minus each run's best), `trend="max"`, and
  `max_gap`, which drops an nmc run's outer draws with a blown-up NMC − PCE gap before averaging.

### Fixed

- `nmc` runs out of GPU memory when the covariance depends on cosmology and n_outer is large: it
  kept every outer draw's Cholesky factors for every design on the GPU (ShapeFit, 121 designs:
  out of memory above ~15k outer draws on 24 GB, while `--budget 2e9` chose 46k for
  `base_w_wa`). The outer draws now run in blocks of at most `_OUTER_BLOCK_ELEMENTS` likelihood
  elements, each against every inner chunk, so memory no longer grows with n_outer. Results are
  unchanged; with a cosmology-dependent covariance the inner chunks are evaluated once per block.
- `nmc` with a fixed covariance copied the Cholesky factors for every outer draw when adding the
  noise (24 GB for ShapeFit at 46k outer draws and 123 designs); it no longer does.
- `compare_eig_by_design_dim` drew its legend over `title`; the legend is now below the panels.

## [0.7.1] - 2026-12-10

### Changed

- The ShapeFit `base` emulator paths in `experiments/num_tracers/emulators.yaml` move from `mean/v7` and
  `covar/v7` to `mean/v3` and `covar/v3`. The networks are the same files: tracer-forecast-emulator's
  ShapeFit `base` datasets were renumbered to match `base_w_wa` (v1 uniform prior box, v2 tempered prior,
  v3 the two combined). Results do not change.

## [0.7.0] - 2026-12-10

### Added

- `./submit.sh nmc --budget T`: the job chooses `n_outer` and `n_inner` itself. A pilot run on 10% of T measures the outer spread σ and the inner bias b, and the rest of T goes to the split that minimises the pool-mean EIG's mean squared error, n_inner = (2b²T/σ²)^(1/3). `eig_data` records the pilot and the choice under `budget`.
- `bedcosmo.nmc.nmc_allocation` and `choose_n_outer_n_inner`. Every `nmc` job also prints σ, b and the optimal split for its own budget, and saves them under `allocation` in `eig_data`.
- Every `nmc` job with an `allocation` saves `nmc_allocation_<stamp>.png`: its error budget against n_inner (outer noise, fitted and measured inner bias, RMSE, optimum).
- `scripts/plot_nmc_sweep.py` (`plotting.plot_nmc_sweep`): the fixed-budget error curve from a sweep of `nmc` runs over `--n-inner`, using each run's measured NMC − PCE gap.

### Changed

- `nmc_eig` returns `(lower, upper, inner)`: `inner` holds the NMC terms at nested inner sample sizes and the inner likelihoods' squared coefficient of variation.
- `--chunk-size` no longer has to divide `--n-inner`: the last chunk takes the remainder.
- The outer draws go through the likelihood in batches of `--chunk-size`, so large `n_outer` no longer runs an emulator out of GPU memory. Results are unchanged.

## [0.6.1] - 2026-12-10

### Changed

- **ShapeFit `base` covar emulators: v5 → v7**, trained on v5's uniform-box data together with v6's (drawn 80% from
  the tempered chain behind `prior_args_dr1_tempered_shapefit_base.yaml`, T = 16), same architecture, epochs and
  log-N input. Inside that prior's 68% region the median worst σ error falls from 0.068% to 0.021% and the median
  worst |ρ error| from 5.8e-4 to 2.1e-4; over v5's uniform-box test split the median worst σ error goes from 0.102%
  to 0.094% and the 99th percentile from 10.3% to 7.0%.
- Runs that load `base` now compute slightly different likelihood covariances; nothing else changes.

## [0.6.0] - 2026-12-09

### Added

- **`./submit.sh nmc --optimize`**: continuous design optimization. The job runs projected
  gradient ascent on the PCE bound, with fixed draws, from the best pool designs over design_args'
  `lower`/`upper`/`sum_lower`/`sum_upper`. It scores the result on fresh draws and records it
  under `optimized` in `eig_data`, with the paired gain over the pool. The pool itself is only
  screened, at `--optimize-n-inner` inner draws, to pick the starts. Flags: `--optimize-starts`,
  `--optimize-n-inner`, `--optimize-steps`. num_tracers emulators need
  tracer-forecast-emulator >= 0.3.3.
- `bedcosmo.nmc.optimize_designs`, `project_designs` and `design_region`.

### Changed

- `nmc_eig` draws every prior sample up front and takes its noise from its own seeded generator,
  so the same draws can be scored again. As a result, a given `pyro_seed` produces different
  (equally valid) Monte Carlo estimates than in 0.5.1.

## [0.5.1] - 2026-12-09

### Added

- Select a built NumVisits empirical prior by its scratch directory name with `--prior`. Training chooses the posterior type from the snapshotted density.

### Changed

- Empirical prior artifacts supply parameter names and default plot bounds. The build's `prior_args.yaml` can provide runtime settings and plot overrides.
- Prior artifact filenames identify the representation. Joint splines use `joint_spline_prior.pt`. ILR artifacts use `ilr_kde.joblib`, `ilr_flow_native.pt`, and `ilr_flow_gaussianized.pt`. Historical run snapshots can be loaded with their original code revision.

## [0.5.0] - 2026-12-09

### Added

- Added a unified DESI and EAZY empirical prior builder and a DESI joint spline that preserves exact template activation masks.
- Added the `MaskNSF` posterior, which uses the saved prior's Gaussian coordinates on each continuous face, and diagnostics for empirical template activation.

### Changed

- NumVisits empirical training defaults to the DESI8 joint spline and trains over the physical fractions, log amplitude, and redshift. The default prior path resolves from the active scratch directory.
- Design generators save labeled `designs.npz` archives. NumVisits training defaults to the bundled pool via `design_input_path`.

### Removed

- Design pool readers require `.npz` archives with a `designs` array. Older run snapshots with `.npy` pools need conversion before reuse.

### Fixed

- Direct-fit DESI spline priors use the source's recorded redshift bounds so their support agrees with the extrapolated template bank.
- Explicit design pool overrides take effect alongside grid settings, and NumVisits uses the archive's band order. Run snapshots preserve the complete design archive.
- Fresh DESI spline builds accept a custom source quality cut and train sparse activation groups even when those groups have no held-out rows.

## [0.4.0] - 2026-12-09

### Changed

- **ShapeFit `base_w_wa` mean emulators: v1 → v3.** v3 is trained on v1's data (16,000 rows per tracer uniform over
  the prior box) together with v2's (drawn 80% from the tempered DR1 ShapeFit chain behind
  `prior_args_dr1_tempered_shapefit_base_w_wa.yaml`, T = 2), same architecture and epochs. On held-out rows inside
  that prior's 68% highest-density region, its median error is about 4× below v1's (worst |error| over qiso, qap,
  f_sigmar and m: 3.4e-5 against 1.35e-4); over the uniform box it matches v1.
- **ShapeFit `base_w_wa` covar emulators: v1 → v3**, trained the same way (v1's uniform-box data with v2's tempered
  data, same architecture, epochs and log-N input). Inside the T = 2 prior's 68% region the median worst σ error
  falls from 0.27% to 0.063% and the median worst |ρ error| from 2.0e-3 to 6.5e-4; over v1's uniform-box test split
  both match or beat v1.
- **ShapeFit `base` mean emulators: v5 → v7**, trained on v5's uniform-box data together with v6's (drawn 80% from
  the tempered chain behind `prior_args_dr1_tempered_shapefit_base.yaml`, T = 16), same architecture and epochs.
  Inside that prior's 68% region the median worst error falls from 2.8e-5 to 7.7e-6; over v5's uniform-box test
  split it falls from 4.5e-5 to 3.5e-5.
- Runs that load `base_w_wa` now compute slightly different likelihood means and covariances, and runs that load
  `base` slightly different likelihood means; nothing else changes. The `base` covar emulators stay at v5.

## [0.3.1] - 2026-12-08

### Added

- `python -m bedcosmo.num_tracers.covariance_split` splits the EIG that `emulator_covariance: cosmology` adds
  over `fiducial` into error volume and θ-dependence. It runs paired NMC/PCE on the fiducial covariance, the
  fiducial covariance rescaled to the cosmology covariance's mean volume (`matched`), the cosmology covariance,
  and the cosmology covariance rescaled to the fiducial volume (`scaled`), so the split can be read in both orders.

## [0.3.0] - 2026-12-05

### Added

- **Tempered DESI DR1 ShapeFit priors**: `prior_args_dr1_tempered_shapefit_base.yaml` (T = 16) and
  `prior_args_dr1_tempered_shapefit_base_w_wa.yaml` (T = 2) put a `PriorFlow` fit to
  `π_box · L_SF^(1/T)` over `prior_args_shapefit.yaml`'s box, where `L_SF` is DESI 2024 V's compressed
  ShapeFit-alone likelihood. The new `bedcosmo.num_tracers.shapefit_prior` builds the chain's surrogate of
  tracer-forecast-emulator's `shapefit.dr1_likelihood` theory (`design`, `fit`) and checks the chain by exact
  importance reweighting (`reweight`). It needs tracer-forecast-emulator 0.4.1 or later.
- `prior.py --analysis shapefit --surrogate` samples the ShapeFit target. `fit_prior_flow.py` takes the chain's
  analysis and fits parameter sets without `hrdrag`.

### Changed

- **Unconditional `PriorFlow` priors work with `analysis: shapefit`**: they used to raise `NotImplementedError`.
  The `omega_m_domain` constraint truncates the flow on the derived Ωm, as the ShapeFit box defines it, rather
  than as a sum of parameters.

## [0.2.4] - 2026-12-04

### Added

- **NMC/PCE bounds plot**: `ComparisonPlotter.compare_eig_bounds` draws NMC runs on one design pool in three tiers
  ranked by the first run's EIG: EIG with ±1σ and the PCE-to-NMC band, the bound gap (log scale) and the design
  values. Runs line up by design, so pools in a different order compare directly.

### Changed

- **`nmc` defaults to CUDA** (`--device cuda`) and stops with an error when torch sees no GPU, instead of
  silently running on CPU. Two BAO runs had fallen back to CPU this way (about 21x slower: 579 s vs 27 s for 34
  designs). Pass `--device cpu` to run on CPU.

## [0.2.3] - 2026-12-03

### Added

- **Paired EIG differences per design dimension**: `ComparisonPlotter.compare_eig_by_design_dim(y="paired")`
  plots, for every run after the first, its EIG minus the first run's EIG on the same design, against each
  design dimension. Runs must share the reference's design pool; error bars add the two stds in quadrature.
  `colors` now has one entry per drawn run, so with `y="paired"` it skips the reference.

### Changed

- **Versioning rule** (`AGENTS.md`): MINOR is for meaningful behavior changes; an extra flag or option, a new
  plot mode or reformatting is PATCH.

## [0.2.2] - 2026-12-03

### Added

- **ShapeFit `base_w_wa`** (`analysis: shapefit`, `cosmo_model: base_w_wa`): w0waCDM with native mean and
  covar emulators (`dr1/base_w_wa` mean v1, covar v1) that take `w0` and `wa` as inputs, so the covariance
  follows them under `emulator_covariance: cosmology`. `prior_args_shapefit.yaml` gains `w0` ∈ [−3, 1],
  `wa` ∈ [−3, 2] and the `high_z_matter_dom` constraint (w0 + wa < 0), the emulators' training box and
  cut. The pair is drawn uniform on the constrained region, as in the BAO models. The ShapeFit fiducial
  gains w0 = −1, wa = 0, which only the `base_w_wa` networks read. There is no DESI ShapeFit reference
  chain for this model, so its plots carry no DESI posterior.

### Changed

- **ShapeFit `base` emulators: mean and covar v4 → v5.** v5 is trained over tracer-forecast-emulator's
  full design N box (N ≈ 2.7e3–8.4e6), against v4's N ≈ 1.4e5–1.9e6, so designs that move a bin far
  from nominal no longer evaluate the networks outside their training range, where v4 extrapolated. v5
  records its training box, so N below it is held at its floor and the cosmology is clipped into it, as for
  the BAO emulators. The covar labels are σ/ρ of the mean labels' quantities in DESI's fiducial coordinates,
  and the covar networks take log N as their input. ShapeFit runs from this version on get a different
  likelihood from runs made with v4.

## [0.2.1] - 2026-12-01

### Changed

- **EIG prior term for a `transform_input=True` prior flow under a `transform_input=False` run.**
  Since fb137a3 (0.1.x) the prior flow was scored at raw theta and its Jacobian was dropped, because
  `params_to_unconstrained` and `_bijector_param_names` short-circuited on the *current* experiment's
  `transform_input` even when given the prior flow's bijector. The prior flow is now scored at
  `T_pf(theta)` with `+ log|dT_pf/dtheta|`, as before fb137a3. Runs with that combination get a
  different prior entropy, and therefore different EIG. Other combinations are unchanged.

### Fixed

- `params_to_unconstrained` / `params_from_unconstrained` apply an explicitly passed `bijector_class`
  regardless of `transform_input`. The default (`param_bijector`) is still the identity when
  `transform_input=False`, and num_tracers `get_nominal_samples` keeps its `desi_bijector` transform
  gated on `transform_input`, so its output is unchanged.
- Quick-suite tests out of date with the code: the coverage-diagnostic fixtures now carry `targetid`
  and `coverage_kind` (and `export_wave_rest_aa` for a saved build) and assert the current LSST demand
  curves. The `get_prior_samples` prior-flow mock now returns one sample per context row, matching
  direct sampling since f1d9e2f.

## [0.2.0] - 2026-11-30

Changes merged between 0.1.0 and this release were not recorded here.

### Added

- **`likelihood(parameters, designs) -> (mean, covariance)` on every experiment** (`BaseExperiment`,
  `NumTracers`, `VariableRedshift`, `NumVisits`): the single definition of each experiment's Gaussian
  data model. `pyro_model` samples its observation from it, `grid_calc` evaluates it through
  `unnorm_lfunc`, and `bedcosmo.nmc` scores it. Contract:
  - `parameters` holds `sample_parameters`-shaped tensors, `batch_theta + (1,)`; `designs` is
    `batch_d + (n_design_dims,)`; the two batches broadcast.
  - It returns the mean `(..., n_data)` and covariance `(..., n_data, n_data)`, each keeping only the
    batch axes it depends on. A covariance with no theta axes (num_tracers `emulator_covariance:
    fiducial` or scaling mode, variable_redshift with constant errors) lets NMC factor it once per
    design; one that follows theta takes NMC's per-(draw, design) path.
- **`nmc` job: nested Monte Carlo EIG without training a flow** (`src/bedcosmo/nmc.py`,
  `./submit.sh nmc <cosmo_exp> <cosmo_model>`, `scripts/slurm/nmc.sh`). Reads the same
  `train_args.yaml` block as `train`, pre-creates and snapshots its MLflow run the same way, and writes
  `eig_data_*.json` (bits, under `step_0`) with the PCE lower and NMC upper bounds, their midpoint and
  the outer-sample error, plus `nmc_samples_*.npz` for paired comparisons. Inner prior draws are fresh
  (the prior-flow cache is bypassed). Options: `--n-outer`, `--n-inner`, `--chunk-size`,
  `--exclude-nominal`.
- `util.load_train_config`, `util.add_config_args` and `artifacts.save_design_array`, shared by `train`
  and `nmc`.

### Changed

- `VariableRedshift.unnorm_lfunc` and `NumVisits.unnorm_lfunc` are built on `likelihood()`.
  variable_redshift's grid now uses the error table's fractional errors when the table is loaded, as
  `pyro_model` does (it used the constant sigmas), and no longer reads only the first design label
  (grids with more than one redshift are untested).
- `cosmology.D_H_func` / `D_M_func` broadcast the parameters' batch against the redshifts' own batch
  (unchanged when the shapes already matched).
- `NumVisits.sample_parameters` honors `use_prior_flow` for the z prior flow, as its callers (joint
  transform fit, Bijector CDFs) assumed; it returned analytic-prior draws. This changes those fits
  for runs with a z `prior_flow_path`.
- The BAO emulator covariance in cosmology mode broadcasts theta against the design; the ShapeFit
  covariance is no longer allocated at the full theta x design batch when it does not follow theta.

### Removed

- `pyro_oed_src.nmc_eig` (no callers in the package; superseded by `bedcosmo.nmc`). The notebooks
  `experiments/variable_redshift/notebooks/{dense_guide,model}.ipynb` still import it.

### Fixed

- `grid_calc` for variable_redshift, which failed: `D_H_func` rejected bayesdesign's padded
  redshift array, and the likelihood's axes did not match bayesdesign's layout.
- num_tracers tests that looked for emulator checkpoints under `$SCRATCH/bedcosmo/num_tracers/emulator/`
  now use tracer-forecast-emulator's data root, so 75 of them run instead of skipping.
- `grid_calc --adaptive-features`, which raised a `TypeError` while building the num_visits
  feature grid: the call passed `feature_errors=` to `_adaptive_axis`, whose parameter is `errors`.

## [0.1.0] - 2026-02-03

### Added

- **BaseExperiment abstract base class** (`src/bedcosmo/base.py`)
  - Defines common interface for all experiment classes
  - Abstract methods: `__init__`, `init_designs`, `init_prior`, `pyro_model`, `sample_valid_parameters`
  - Shared implementations: `params_to_unconstrained`, `params_from_unconstrained`, `get_guide_samples`, `sample_data`, `sample_params_from_data_samples`
  - Prior flow sampling methods with caching support: `_sample_prior_flow`, `_sample_prior_flow_direct`, `_init_prior_flow_cache`, `clear_prior_flow_cache`

- **CosmologyMixin class** (`src/bedcosmo/cosmology.py`)
  - Shared cosmology distance calculations extracted from experiment classes
  - Methods: `D_H_func`, `D_M_func`, `D_V_func`, `_E_of_z`
  - Helper functions: `_interp1`, `_infer_plate_shape`, `_cumsimpson`
  - `_NeutrinoTableCache` for efficient neutrino density evolution calculations

- **Local job submission scripts** (`scripts/local/`)
  - Non-SLURM scripts for running jobs directly (renamed from `scripts/entropy/`)
  - Same interface as SLURM scripts: `submit.sh train|eval|resume|restart`

- **New subpackages in num_tracers**
  - `src/bedcosmo/num_tracers/cobaya/` - Contains `plot_cosmo_chains.py`
  - `src/bedcosmo/num_tracers/cosmopower/` - Contains `prep_data.py`, `train_cp.py`

### Changed

- **NumTracers** now inherits from `BaseExperiment` and `CosmologyMixin`
  - Removed duplicate cosmology methods (now inherited)
  - Removed duplicate prior flow methods (now inherited from BaseExperiment)

- **VariableRedshift** now inherits from `BaseExperiment` and `CosmologyMixin`
  - Removed duplicate cosmology methods and `_NeutrinoTableCache` (now in CosmologyMixin)
  - Removed duplicate helper functions

- **NumVisits** now inherits from `BaseExperiment` and `CosmologyMixin`
  - Removed duplicate `_cumsimpson` function
  - Replaced `_sample_from_prior_flow` with base class `_sample_prior_flow`
  - Added `sample_valid_parameters` stub to satisfy BaseExperiment interface

- **Package exports** (`src/bedcosmo/__init__.py`)
  - Now exports `BaseExperiment` and `CosmologyMixin`

- **Documentation updates**
  - `README.md`: Added local script examples, updated all `submit.sh` paths to use full paths
  - `CLAUDE.md`: Added `scripts/local/` to project structure, added local job submission section

### Removed

- Duplicate code across experiment classes:
  - Cosmology distance functions
  - Neutrino table caching
  - Prior flow sampling methods
  - Helper functions (`_interp1`, `_cumsimpson`, `_infer_plate_shape`)

### Fixed

- Consistent prior flow attribute names across all experiments:
  - `prior_flow`, `prior_flow_nominal_context`, `prior_flow_transform_input`
  - `prior_flow_batch_size`, `prior_flow_cache_size`, `prior_flow_use_cache`
  - `_prior_flow_cache`, `_prior_flow_cache_idx`
