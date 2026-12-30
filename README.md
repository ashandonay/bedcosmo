# bedcosmo

Bayesian Experimental Design for Cosmology

## Overview

bedcosmo provides a framework for optimizing cosmological surveys for parameter inference. The goal is to estimate the Expected Information Gain (EIG) by training normalizing flows to approximate densities with variational inference, enabling data-driven optimization of galaxy redshift surveys like LSST/DESI.

The core approach:
1. Train a conditional normalizing flow to approximate the posterior distribution p(θ|x, d) where θ are cosmological parameters, x is observed data, and d is the experimental design
2. Use the trained flow to compute EIG across different designs
3. Identify optimal survey configurations that maximize information about cosmological parameters

## Installation

Dependencies are defined in `pyproject.toml`. Install the package in editable mode with dev extras (tests, linting, notebooks):

```bash
git clone https://github.com/ashandonay/bedcosmo.git
cd bedcosmo
pip install -e ".[dev]"
```

This installs all runtime and development dependencies (PyTorch, JAX, MLflow, cobaya, etc.) from PyPI.

### Optional: Conda environment

If you use conda, create an env with Python 3.10 and install the project (deps come from `pyproject.toml`):

```bash
conda create -n bedcosmo python=3.10 libstdcxx-ng -y
conda activate bedcosmo
pip install -e ".[dev]"
```

**Requirements:** Python 3.8+, PyTorch 2.0+, CUDA 12.4+ (for GPU training)

## Quick Start

### Training a Model

```bash
./submit.sh train num_tracers base
```

This trains a neural flow for the `base` cosmology model (Omega_m, H_0rd parameters) on the `num_tracers` experiment. The script auto-detects whether SLURM is available (submits via `sbatch`) or runs locally (via `torchrun`).

```bash
# SLURM with custom time and queue
./submit.sh train num_tracers base --time 04:00 --queue regular

# Separate train/eval time and queue
./submit.sh train num_tracers base --train-time 04:00 --eval-time 00:30

# Force local execution
./submit.sh train num_tracers base --local --gpus 1

# Debug mode (uses SLURM debug queue / 'debug' MLflow experiment, no auto-eval)
./submit.sh train num_tracers base --debug
```

Run `./submit.sh` with no arguments for the full list of job types and flags.

#### What happens at submission

- `submit.sh` reads the `cosmo_model` block of `train_args.yaml` (or `eval_args.yaml` for eval) and turns each key into a `--kebab-case` flag. CLI flags replace the YAML values. The resulting argv is fixed when you submit.
- For train, nmc and vnmc jobs, `scripts/create_run.py` runs before submission (twice for a vnmc job that trains: it has two runs). It pre-creates the MLflow run, tags it `queued`, and copies the referenced prior/design YAMLs and data files (emulator checkpoints, SED KDE, prior flow) into the run's artifacts. The job attaches to that run with `--attach-run-id`. Edits to those files while the job waits in the queue therefore don't affect it.
- Restart jobs also get their new run pre-created, without a snapshot (the job copies config from the source run). So every job knows its MLflow run at submission, which is where its log goes (see [Job logs](#job-logs)).
- The snapshot covers config and data only, **not code**. Jobs import `bedcosmo` from disk when the process starts, so editing `src/` while a job is queued or running changes what that job runs.

### Optimizing the Design During Training

`--optimize-design` trains the designs along with the flow. The loss is minus the flow's lower bound on the EIG (up to the prior entropy), so its gradient through the simulated data also says which way each design should move. No likelihood is evaluated: the experiment only has to simulate data that are differentiable in the design, and training stops with an error if they are not. `nmc --optimize-design` (see [Optimizing the design](#optimizing-the-design)) climbs the likelihood's own bound instead, and is the cheaper choice where NMC resolves the draws.

```bash
# From the nominal design, with each class free down to about 1% of its nominal share
./submit.sh train num_tracers base --optimize-design --n-particles-per-device 6500 \
    --design-input-type nominal \
    --design-lower [0.0004,0.003,0.0043,0.0025] --design-upper [1.0,1.0,1.0,1.0]
```

- **Starts.** The starting designs are the usual pool (`--design-input-type nominal` for nominal alone). Every row climbs independently under the one flow, and the batch is `n_particles_per_device` × rows, so use a few rows with many particles rather than a grid.
- **Region.** Designs stay inside design_args' `lower`/`upper` and `[sum_lower, sum_upper]`; a start outside is projected onto it. `upper` must be set. Check these bounds first: the ones in num_tracers' `design_args_dr1.yaml` cap QSO at 0.29.
- **Hold.** The designs stay at their starts for the first `--optimize-hold-fraction` of training (default 0.2), because an untrained flow's gradient can point the wrong way.
- **Step size.** After that each coordinate moves by up to about `--optimize-lr` design units per step (default 1e-4), decaying with the flow's learning rate. The default suits designs that are fractions, so scale it for designs in other units.
- **Outputs.** MLflow gets `design_{row}_{label}` every 100 steps. The run's `designs.npz` and `design_args.yaml` are rewritten with the current designs at every checkpoint, and checkpoints hold the designs and their optimizer state, so resume continues the climb and a restart begins at the last designs.
- **Evaluation.** The flow knows only the designs it ended at. `eval` therefore scores those, leaves nominal out, and warns when `--eval-step` picks a checkpoint trained at other designs; `log_nominal_area` is off during training. To compare with nominal or with another run's design, score both with one `nmc` job.

The flow's gradient is only as good as the flow, and nothing corrects it. On BAO `base` (box prior, fiducial covariance), a prototype of this option ended 50,000 steps from nominal 0.009 bits below the best design's exact EIG, 98% of the gain over nominal. The rest was ELG, left at 1.25% of the budget instead of its 0.43% floor: once a class is that small, the flow barely responds to its data and its gradient is near zero.

### Resuming/Restarting Training

```bash
# Resume from a checkpoint (continues the same run)
./submit.sh resume num_tracers <run_id> <step>

# Restart from a checkpoint (creates a new run)
./submit.sh restart num_tracers <run_id> <step>
```

- **Resume** restores the model, optimizer, scheduler and RNG state from the checkpoint. It first runs `scripts/truncate_metrics.py`, which drops any MLflow metrics logged after `<step>`.
- **Restart** loads only the model weights into a new run, and copies the old run's prior/design args. Use it to branch off with changed hyperparameters. The optimizer starts fresh. `--restart-optimizer` loads the checkpoint's optimizer state instead, with the learning rate reset to `initial_lr`.
- For both, `cosmo_model` is inferred from the MLflow run.

### Auto-Evaluation

Evaluation runs automatically after train/restart/resume jobs complete. The eval job gets the run ID from `submit.sh` and loads defaults from `eval_args.yaml`.

Pass eval-specific arguments with the `--eval-` prefix:

```bash
# Evaluate with fewer repeats
./submit.sh train num_tracers base --eval-n-evals 5

# Custom eval time for SLURM
./submit.sh train num_tracers base --eval-time 01:00

# Disable auto-eval
./submit.sh train num_tracers base --no-eval
```

An `eval` job takes the same flags, with or without the prefix. `--eval-step` is the flag's full name in `evaluate.py`, so it is always written that way: `./submit.sh eval num_tracers <run_id> --eval-step 5000` evaluates the checkpoint at step 5000 instead of the last one.

Auto-eval is disabled by default in `--debug` mode. Use `--auto-eval` to force it on.

For SLURM, the eval job is submitted as a dependent job (`afterany`) and checks if training completed successfully before running. `scripts/slurm/eval.sh` looks for a line ending in `completed.` in the training job's log (in the run's `artifacts/logs/`); if it's missing, the eval records `SKIPPED` in the jobs log and exits. `nmc.sh` makes the same check for the estimate of a [`vnmc`](#variational-nmc) job. Update both if you change that line in `train.py`.

### Job logs

Each job's full stdout/stderr goes into the run it belongs to: `<run>/artifacts/logs/{jobname}_{slurm_jobid}.log` (local: `{jobname}_{timestamp}.log`), where `jobname` is `train`, `resume`, `restart`, `debug`, `eval`, `grid`, `nmc` or `vnmc`. A standalone grid job has no run, so its log goes into `<grid output dir>/logs/`.

`$SCRATCH/bedcosmo/{cosmo_exp}/jobs.log` is an append-only record of every job for that experiment. Each job gets timestamped entries:

```
[2026-10-08 14:03:12] QUEUED    train empirical run=3f2a9c1e job=41234567
    note: bins16, compare to 38be41a6
    cmd:  ./submit.sh train num_visits empirical --time 04:00
    log:  $SCRATCH/bedcosmo/num_visits/mlruns/12/3f2a9c1e.../artifacts/logs/train_41234567.log
[2026-10-08 14:03:12] QUEUED    eval empirical run=3f2a9c1e job=41234568
    auto-eval after train job 41234567
    log:  .../artifacts/logs/eval_41234568.log
[2026-10-08 15:10:02] STARTED   train empirical run=3f2a9c1e job=41234567 node=nid001234
[2026-10-08 19:28:44] COMPLETED train empirical run=3f2a9c1e job=41234567 exit=0 elapsed=4h18m
```

- `--note "<text>"` adds a reminder to the job's first entry. `cmd` is the `submit.sh` invocation as typed; the fully resolved argv is printed at the top of the job log.
- End states: `COMPLETED` (exit 0), `FAILED` (non-zero exit), `STOPPED` (SIGTERM/SIGINT: `scancel`, the SLURM time limit, or Ctrl-C locally), `SKIPPED` (auto-eval or a `vnmc` estimate after a failed training job). A job killed outright (SIGKILL, node failure) never writes an end entry and stays `STARTED`; check `sacct -j <job>`.
- `run=` shows the first 8 characters of the MLflow run ID; the `log:` path has the full ID. Debug jobs show as e.g. `train [debug]`.
- Local jobs have no `QUEUED` entry; their note, cmd and log go on the `STARTED` entry, with `job=local-<pid>` and no `node=`.

### Manual Evaluation

To evaluate a specific run manually:

```bash
./submit.sh eval num_tracers <run_id>
```

The `run_id` is the MLflow run ID printed when training starts (or find it in the MLflow UI).

```bash
# Also launch a sibling grid job; --grid-<arg> goes to the grid job only
./submit.sh eval num_visits <run_id> --grid --grid-param-pts 2000 --grid-feature-pts 800

# Run only the marginal EIG over parameter subsets
./submit.sh eval num_visits <run_id> --marginal --marginal-eig-subsets '[["log_c_scale","z"]]'
```

The nominal design is part of the evaluated design pool. When the experiment defines one and the pool doesn't already contain it, eval appends it, so it gets its EIG from the same pass as every other design. It is marked at its place in the EIG ranking, and the optimal design can be the nominal one. `eig_data` stores its row as the top-level `nominal_index`, so the nominal EIG is `step_{N}["variable"]["eigs_avg"][nominal_index]`; the same index applies to the grid and marginal arrays. The top-level `nominal_eig`/`nominal_eig_std` repeat it for the eval step. `--exclude-nominal` leaves the pool as configured and sets `nominal_index` to null. Grid EIG takes the same flag, and an NF/grid pair must use the same setting, because their overlay checks that both describe the same pool. Older `eig_data` files that store the nominal EIG in a separate `step_{N}["nominal"]` block still plot. `nominal_added` records whether eval added nominal to the pool, as opposed to it already being part of the configured pool. Cross-run comparisons (`compare_eigs`, `compare_eig_correlation`) drop an added row, so a new eval lines up with older evals of the same pool, and nominal still appears as its EIG line.

The EIG-per-design plots draw each design as a point with its eval std as an error bar when the configured pool has fewer than 50 designs, before nominal is added. Larger pools get a line with a std band. `--eigs-scatter true` or `--eigs-scatter false` overrides this on the command line. In `eval_args.yaml`, `eigs_scatter: true` works, but `submit.sh` drops `false` values, so a YAML `false` falls back to the size rule.

## Experiments

### num_tracers

Optimizes the allocation of observing time across DESI tracer types (BGS, LRG, ELG, QSO) for BAO measurements.

**Design space:** Fractional allocation to each tracer type

### variable_redshift

Optimizes redshift-dependent survey strategy for measuring cosmological distance parameters.

**Design space:** Redshift of observations

### num_visits

Optimizes the number of visits per field for photometric surveys such as LSST.

## Cosmology Models

Each experiment supports multiple cosmological parameter spaces:

| Model | Parameters | Description |
|-------|------------|-------------|
| `base` | Ωm, H₀rd | Flat ΛCDM with matter density and sound horizon |
| `base_omegak` | Ωm, Ωk, H₀rd | Non-flat ΛCDM with curvature |
| `base_w` | Ωm, w₀, H₀rd | Flat wCDM with constant dark energy EoS |
| `base_w_wa` | Ωm, w₀, wa, H₀rd | Flat w₀waCDM with evolving dark energy |
| `base_omegak_w_wa` | Ωm, Ωk, w₀, wa, H₀rd | Full model with curvature and evolving dark energy |

## Configuration

Training is configured via YAML files in each experiment directory:

- `train_args.yaml` - Training hyperparameters per cosmology model
- `models.yaml` - Parameter definitions and constraints
- `prior_args.yaml` - Prior distributions for cosmological parameters
- `design_args.yaml` - Design space specifications

### Overriding Configuration

CLI arguments override YAML defaults. Unprefixed args are assumed to be for training. Use `--train-` or `--eval-` prefixes to be explicit:

```bash
# These are equivalent for training args
./submit.sh train num_tracers base --initial-lr 0.0001 --total-steps 300000
./submit.sh train num_tracers base --train-initial-lr 0.0001 --train-total-steps 300000

# Download the prebuilt DESI8 spline on first use
./submit.sh train num_visits empirical

# Or select a custom build under $SCRATCH/bedcosmo/num_visits/empirical_prior/
./submit.sh train num_visits empirical --prior desi6
./submit.sh train num_visits empirical --prior eazy6

# Select a pool, or override the bounds in a grid YAML
./submit.sh train num_visits empirical \
    --design-input-path "$SCRATCH/bedcosmo/num_visits/designs/my_designs"
./submit.sh train num_visits empirical --design-args-path design_args_2d.yaml \
    --design-lower '[50,80]'

# Mix train and eval args
./submit.sh train num_tracers base --train-initial-lr 0.0001 --eval-n-evals 5
```

### Key Training Parameters

Boolean training flags accept an explicit value, including overrides of true
YAML defaults: `--transform-input false`, `--verbose false`. A bare boolean
flag still enables it (for example `--transform-input`).

| Parameter | Description | Default |
|-----------|-------------|---------|
| `total_steps` | Total training iterations | 200000 |
| `initial_lr` | Initial learning rate | 0.0005 |
| `final_lr` | Final learning rate (cosine decay) | 0.00001 |
| `n_transforms` | Number of flow transforms | 4-6 |
| `cond_hidden_size` | Conditioning network hidden size | 128-512 |
| `n_particles_per_device` | Batch size per GPU | 30-100 |
| `checkpoint_step_freq` | Steps between checkpoints | 2000 |

## Storage (`$SCRATCH`)

All runs, logs, outputs and large input data live under `$SCRATCH/bedcosmo/`, outside the repository. `submit.sh` sets `SCRATCH=$HOME/scratch` if it is unset. Python entry points read `$SCRATCH` directly, so export it before running them without `submit.sh`:

```bash
export SCRATCH=${SCRATCH:-$HOME/scratch}
```

Layout:

```
$SCRATCH/bedcosmo/
  {cosmo_exp}/           # num_tracers, num_visits, variable_redshift
    mlruns/              # MLflow runs; checkpoints, config snapshots and job logs (logs/) are in each run's artifacts/
    grid_calc/           # grid EIG outputs, one directory per timestamp (job log in logs/)
    jobs.log             # every job's queue/start/end entries (see Job logs)
  num_visits/empirical_prior/  # empirical SED prior builds (see src/bedcosmo/num_visits/empirical/README.md)
  desi/, eazy/           # shared DESI spectra and EAZY templates for the SED prior
```

Emulator checkpoints are tracer-forecast-emulator's, under `$SCRATCH/tracer-forecast-emulator/`.

Runs and prior builds can take hours to regenerate, so don't delete or change them by hand.

## MLflow Tracking

All experiments are tracked with MLflow. Runs are stored at:
```
$SCRATCH/bedcosmo/{cosmo_exp}/mlruns/
```

To view the MLflow UI:
```bash
cd $SCRATCH/bedcosmo/num_tracers
mlflow ui --port 5000
```

Then open `http://localhost:5000` in your browser.

### Logged Artifacts

- Model checkpoints (`checkpoint_rank0_step*.pt`)
- Training metrics (loss, learning rate)
- Training-health metrics, every 10 steps beside the loss. The mean loss hides a single extreme draw, which can sit at a loss of hundreds for thousands of steps before it overflows to NaN.
  - `loss_max`: the largest per-sample loss in the batch, over all ranks
  - `context_abs_max`: the largest |flow context| in the batch, over all ranks
  - `grad_norm`: the total gradient norm before any clipping
  - experiment-specific stats from `training_batch_stats`, averaged over ranks. NumTracers in emulator mode logs `frac_sigma_ceiling`: the fraction of draws outside the emulators' domain, whose σ sits at the 1e8 ceiling. Its ShapeFit analysis logs `frac_f_sigmar_nonpositive` in every likelihood mode (see its README).
- `nan_dump/checkpoint_rank_{rank}_{step}.pt`, if training stops on a NaN/Inf loss. The failing step's update is skipped, so this holds the model, optimizer and scheduler state that produced the NaN, plus the rank's batch (`additional_state`: `samples`, `context`, `loss`). Load it like a checkpoint to replay the failure.
- Hyperparameters
- EIG evaluation results (JSON)
- `transform_input=True` runs only: `plots/input_transform.png` and `input_transform/{param}/*` metrics, written once at the start of training (not on resume). They show each marginal CDF table's segment-slope noise and empty segments, and prior draws pushed through the input transform against N(0, 1). Training prints a warning when a table's slope scatter exceeds 10% or it has empty segments: posterior samples mapped back through such a table show stripes and empty slices. Tables built from prior draws (every parameter under a prior flow, only the constrained ones otherwise) differ between DDP ranks by Monte Carlo noise. After start-up, every rank switches to rank 0's tables, joint whitening and prior-flow log-acceptance, so all ranks train under the transform the checkpoint saves.

## Adding a New Experiment

1. Write the experiment class in `src/bedcosmo/my_experiment/experiment.py`, subclassing `BaseExperiment` (and `CosmologyMixin` for cosmological distances). It defines the designs, the prior and `sample_parameters`, and the data model:

```python
class MyExperiment(BaseExperiment):
    def likelihood(self, parameters, designs):
        """Gaussian data model: return (mean, covariance).

        parameters: {name: tensor}, sample_parameters-shaped, batch_theta + (1,)
        designs:    tensor, batch_d + (n_design_dims,); the two batches broadcast.
        Returns mean (..., n_data) and covariance (..., n_data, n_data). Keep only the
        batch axes each output depends on: a covariance with no theta axes lets nmc
        factor it once per design.
        """

    def pyro_model(self, designs):
        batch_shape = designs.shape[:-1]
        with pyro.plate_stack("plate", batch_shape):
            parameters = self.sample_parameters(batch_shape)
            mean, covariance = self.likelihood(parameters, designs)
            return pyro.sample(self.observation_labels[0], dist.MultivariateNormal(mean, covariance))
```

   `likelihood` is the single definition of the model: `pyro_model` samples from it (training and flow eval), `unnorm_lfunc` evaluates it on bayesdesign grids (`grid_calc`), and `bedcosmo.nmc` scores it (`./submit.sh nmc`). Don't compute the mean or covariance anywhere else. Build `unnorm_lfunc` on it as `VariableRedshift` and `NumVisits` do, and test that broadcasting theta against designs matches evaluating each pair alone (see `tests/test_*_likelihood.py`).

2. Register it in `util.init_experiment`.

3. Create the configuration in `experiments/my_experiment/`:
   - `train_args.yaml`, keyed by cosmology model
   - `models.yaml`: parameter definitions and constraints
   - `prior_args.yaml`: prior distributions
   - `design_args.yaml`: design space

4. Run it: `./submit.sh train my_experiment base`, or `./submit.sh nmc my_experiment base` for nested Monte Carlo EIG without a flow.

## Development

### Running Tests

```bash
pytest                      # All tests with coverage
pytest -m "not slow"        # Skip slow tests
pytest tests/test_util.py   # Specific test file
```

### Code Quality

```bash
black .                     # Format code
ruff check .                # Lint
ruff check --fix .          # Auto-fix lint issues
mypy .                      # Type checking
```

## Troubleshooting

### Job Fails Immediately

Find the job in `$SCRATCH/bedcosmo/{cosmo_exp}/jobs.log`; its entries link to the full log in the run's `artifacts/logs/`.

### Out of Memory

Reduce `n_particles_per_device` in the training args or via CLI:
```bash
./submit.sh train num_tracers base --n-particles-per-device 20
```

### MLflow Connection Issues

Ensure the tracking URI is set correctly. The framework uses file-based tracking:
```python
mlflow.set_tracking_uri(f"file:{storage_path}/mlruns")
```

### Resuming from Wrong Checkpoint

Use `--restart-checkpoint` to specify an exact checkpoint file:
```bash
./submit.sh restart num_tracers <run_id> --restart-checkpoint /path/to/checkpoint.pt
```

## Nested Monte Carlo EIG

For a Gaussian likelihood, `bedcosmo.nmc` computes each design's EIG directly by nested Monte Carlo, with no flow to train. It is an alternative to a train + eval pair: it reads the same `train_args.yaml` block, takes the same overrides, pre-creates and snapshots its MLflow run the same way, and writes an `eig_data_*.json` (in bits, under `step_0`) that the comparison plots read like a flow eval's.

```bash
./submit.sh nmc num_tracers base_omegak_w_wa --emulator-covariance fiducial \
    --design-input-path $SCRATCH/bedcosmo/num_tracers/designs/<pool>
./submit.sh nmc num_tracers base_omegak_w_wa --debug --local --n-inner 100000
```

How it works: `p(y | d)` is averaged over `--n-inner` prior draws, shared by every design, for each of `--n-outer` simulated observations (also shared, so differences between designs carry little noise). Two estimators come from the same draws and bracket the true EIG in expectation: PCE (lower; the inner average includes the draw that generated `y`) and NMC (upper; it does not). The job reports both, each with its outer-sample standard error: `eigs_lower`/`eigs_upper` in `eig_data`, and the best and nominal designs' in the log and MLflow metrics (`optimal_eig`, `optimal_eig_upper`, and the same for `nominal_eig`). The best design is the one with the highest lower bound, which is also what `eigs_avg`/`eigs_std` hold, the names every EIG plot reads. The upper bound does not rank designs, because a few undersampled observations can raise its mean by any amount. When the bracket (`max_bracket_width` in the job log and MLflow metrics) is not small next to the differences between designs, raise `--n-inner`. `nmc_samples_*.npz` holds the per-outer-sample terms for paired comparisons between designs. `eig_data`'s `prediction_stats` holds the experiment's checks on its own predictions (`BaseExperiment.prediction_stats`), also logged to MLflow; it is empty for experiments without any.

Choosing the sample sizes: the pool-mean EIG's error is the outer standard error (≈ σ/√n_outer) plus the inner bias (≈ b/n_inner), and at a fixed budget T = n_outer × n_inner it is smallest at n_inner* = (2b²T/σ²)^(1/3), where the outer error is √2 times the bias (Rainforth et al. 2018). `--budget T` (in place of `--n-outer`/`--n-inner`) has the job choose them: a pilot run on 10% of T (2000 outer draws, inner draws in at least 8 chunks) measures σ and b, and the rest of T goes to that split (with `--chunk-size` capped at n_inner/8 so the main run measures them too). b comes from the NMC estimate on nested subsets of the inner draws, the whole chunks nearest a half, quarter and eighth, whose differences do not involve the true EIG: U(m) − U(n_inner) = b(1/m − 1/n_inner). Every run with two or more chunks prints this estimate and the optimal split for its own budget, and `eig_data`'s `allocation` holds it in bits; with `--budget`, `eig_data`'s `budget` holds the pilot's estimate and the chosen sizes. `status` is `resolved`, or `bound` when the drop is within its noise: `bias` is then an upper bound and the chosen n_inner errs high. The 1/n_inner rate is asymptotic: when rare prior draws dominate the inner sum (base_omegak_w_wa in the BAO sweep fell nearer n_inner^-½) the bias above the measured range is underestimated and n_inner* reads low. `alpha_fit` is the local rate that fits the last two drops, logged as a warning sign only, since it is too noisy to use. Expect a factor ~2 on b; the BAO sweep in `$SCRATCH/bedcosmo/num_tracers/offline/nmc_nm_sweep_20261209/` found the optimum near n_inner ≈ 6×10⁴, n_outer ≈ 3.5×10⁴ for `base` at the 2000 × 10⁶ production budget (error 0.013 bits against 0.045 for production), and `--budget 2e9` runs chose 5–7×10⁴.

Every run with an `allocation` also saves `nmc_allocation_<stamp>.png` beside its `eig_data`: error against n_inner at the run's own budget, with the outer noise σ√(n_inner/T), the fitted inner bias b/n_inner with the bias it measured at each nested subset (points off the line mean the bias does not fall as 1/n_inner), their RMSE and its minimum, the run itself, and with `--budget` the pilot's choice. To check the 1/n_inner assumption across a sweep, `scripts/plot_nmc_sweep.py` draws the same curve at a fixed budget from several runs at different `--n-inner`, using each one's measured NMC − PCE gap as the bias (no rate assumed; the runs need not be at that budget, since the bias depends only on n_inner):

```bash
python scripts/plot_nmc_sweep.py --budget 2e9 --out rmse_vs_n_inner.png \
    --group base RUN_DIR [RUN_DIR ...] --group base_omegak_w_wa RUN_DIR [...]
```

`ComparisonPlotter.compare_eig_bounds` draws NMC runs on one design pool in three tiers, designs ranked by the first run's EIG: the EIG (the lower bound) with its ±1σ error and a band up to the upper bound, the bound gap on a log scale, and the design values. Runs on the same pool in any order line up by design (for example `emulator_covariance` fiducial vs cosmology):

```python
from bedcosmo.plotting import ComparisonPlotter
ComparisonPlotter(cosmo_exp="num_tracers", mlflow_exp="<exp>").compare_eig_bounds(runs=[
    {"run_id": "<fiducial nmc run>", "label": "fiducial C"},
    {"run_id": "<cosmology nmc run>", "label": "cosmology C"},
], colors=["tab:blue", "tab:orange"])
```

The experiment supplies `likelihood(parameters, designs) -> (mean, covariance)`, which `pyro_model` also samples from. Its output shapes say what depends on what: a covariance without theta axes (num_tracers `emulator_covariance: fiducial`, or scaling mode) is factored once per design and the inner sum is a matrix product, so a design takes under a second on one RTX 3090 at `--n-outer 2000 --n-inner 1000000` (34 designs in 27 s; ~17 s per design on CPU). A covariance that follows theta (`emulator_covariance: cosmology`) needs a Cholesky factor per (draw, design) pair and costs far more; use a GPU and fewer inner draws, checking the bracket. Prior draws are always fresh: the prior-flow cache, which training reuses, is bypassed.

| Flag | Description | Default |
|------|-------------|---------|
| `--n-outer` | Simulated observations per design | 2000 |
| `--n-inner` | Prior draws for `p(y \| d)` | 1000000 |
| `--chunk-size` | Inner draws per prior call and likelihood evaluation; the last chunk takes the remainder of `--n-inner` | 10000 |
| `--exclude-nominal` | Leave the nominal design out of the pool, as in eval | off |
| `--device` | Torch device. With `cuda` the job stops if torch sees no GPU instead of silently running on CPU; pass `cpu` to run there | `cuda` |
| `--optimize-design` | Screen the pool, then optimize the design continuously (below) | off |
| `--optimize-starts` | Starting designs: the pool's best, then widely separated good ones above every lower bound (below) | 5 |
| `--optimize-n-inner` | Inner draws for the pool screen and per climb step | Screen: 100000, or the chosen n_inner with `--budget`. Climb: 25000; the screen's with `fixed` |
| `--optimize-method` | `stochastic`: fresh draws every step, projected Adam until every start converges, last iterates averaged. `fixed`: one draw for the whole climb, with a line search; fewer steps (below) | `stochastic` |
| `--optimize-steps` | Maximum ascent steps per start | 200; 100 with `fixed` |
| `--optimize-n-outer` | Outer draws per climb step | 2000; `--n-outer` with `fixed` |
| `--optimize-lr` | Initial per-coordinate step, in design units, for `stochastic` | 0.02 |

### Variational NMC

When the posterior is a tiny part of the prior, almost no prior draw explains a simulated observation and the bracket stays open at any affordable `--n-inner`. `./submit.sh vnmc` draws the inner samples from a trained flow q(θ | y, d) instead and weights each by p(θ)/q(θ | y, d), which leaves `p(y | d)` unchanged (variational nested Monte Carlo, [Foster et al. 2019](https://arxiv.org/abs/1903.05480)):

```bash
# Train a flow, then estimate the EIG with it
./submit.sh vnmc num_visits empirical --time 06:00 --eval-time 01:30

# Take the flow of a finished training run instead, here with more draws at the nominal design alone
./submit.sh vnmc num_visits empirical --proposal-run <run_id> --n-inner 4096 \
    --design-args-path design_args_nominal.yaml
```

The first form is a `train` job followed by an `nmc` job, each with its own MLflow run. The estimate's run records the training run as `proposal_run`. Both runs are created at submission from the same arguments, so they share the likelihood, prior and designs. `vnmc` takes `train`'s flags and these:

| Flag | Description | Default |
|------|-------------|---------|
| `--proposal-run` | Training run whose flow to use; no training | off |
| `--proposal-step` | Checkpoint of the flow: a step (the nearest saved one is used) or `last` | `last` |
| `--n-outer`, `--n-inner`, `--chunk-size`, `--exclude-nominal` | As for `nmc`; `--n-inner` counts flow draws | 2000, 256, 10000, off |
| `--eval-time` | SLURM time limit of the estimate; `--time` is the training's (with `--proposal-run`, `--time` is the estimate's) | 00:30 |

If the training fails, the estimate is skipped. The training run is an ordinary one without auto-eval: `eval` can score it, and another `vnmc --proposal-run` can redo the estimate with more draws or another checkpoint. `--budget` and `--optimize-design` are for `nmc` only.

The outputs are those of an `nmc` run, with `eig_method: vnmc`. The likelihood, prior and designs are the estimate's own and the flow only proposes, so the two bounds hold however well it was trained. That is what this adds to the flow's own EIG, a lower bound whose gap is unknown. The lower bound also averages in the draw that generated `y`, weighted the same way ([Foster et al. 2020](https://arxiv.org/abs/1911.00294)), so posterior mass the flow misses opens the bracket rather than going unnoticed.

- **What differs from the paper.** The estimator is the paper's. Its flow is not trained the paper's way, by minimizing the upper bound itself, but with `train`'s usual loss: the mean of -log q(θ₀ | y, d) over simulated pairs. That loss penalizes a flow that misses part of the posterior, the failure that hurts a proposal most. The choice affects how tight the bounds are, not whether they hold.
- **Reading it.** `eig_data`'s `proposal` block and the log give the median number of effective draws and `frac_unresolved`, the fraction of (observation, design) pairs with fewer than 10. Those pairs rest on a few draws. If many are unresolved, train the flow longer before raising `--n-inner`.
- **The flow must not have seen the estimate's draws.** The bounds need a flow that does not depend on θ₀, so the estimate draws every θ₀ fresh, from another seed than training's. Scoring on the prior rows a flow was trained on breaks the lower bound.
- **What must match.** The flow has to infer the same parameters, in the same order and units, from the same data vector; the job stops otherwise. Flows for a subset of the parameters (`target_params`) are refused.
- **The prior's density** is needed at every flow draw (`BaseExperiment.prior_log_prob`). It covers the explicit priors with their constraints, num_tracers' unconditional `PriorFlow`, and num_visits' joint spline prior. It raises for a trained checkpoint used as the prior and for num_visits' KDE and ILR-flow densities. That happens when the estimate starts, after the training.
- **Cost.** Inner draws depend on `y`, so unlike prior draws they are not shared: designs × `--n-outer` × `--n-inner` flow draws. One RTX 3090 makes about 7,500 a second with num_tracers' default NAF and 18,000 with num_visits' MaskNSF, so a design takes about a minute or half a minute at the default sizes. Set `--eval-time` for the size of the pool.

On a BAO `base` flow trained at one design, 64 draws per observation put both bounds within 0.002 bits of the exact EIG there (7.14 bits, from quadrature on the same 8000 observations). At the nominal design, which that flow never saw, the same 64 draws gave −0.30 and +0.15 bits: still a bracket, and visibly open.

### Optimizing the design

With `--optimize-design` the pool is a set of starting points, not the answer. The job scores it with 10⁵ inner draws (or `--optimize-n-inner`) instead of `--n-inner`, enough to rank the starts, and `eig_data`'s pool EIGs and `n_inner` are that screen's. It then climbs the PCE bound by projected gradient ascent from `--optimize-starts` pool designs over the region design_args defines: per-dimension `lower`/`upper`, with the coordinate sum inside `[sum_lower, sum_upper]` (a null sum bound is open). The first start is the pool's best design. The others are picked one by one, each the farthest from those already picked, among the better half of the pool designs above `lower` in every coordinate (coordinates with a single value in the pool don't count); if there are too few of those, the best remaining designs fill in. A climb that starts on a lower bound can stay there, because a class with almost no targets gains little from a few more even when many more would pay; one that starts inside still reaches the bound if the optimum is there. In a coarse simplex pool most designs are on a bound: 100 of the 120 in a four-class grid with seven steps. The starts climb independently, so use several: a climb can stay at a local optimum. `endpoint_spread` in the `optimized` block is the largest difference between their endpoints in any coordinate, and the job warns when it passes 0.02. The job then scores the optimized designs and their starts on fresh draws with `--n-inner` inner draws (`score_n_inner`). `eig_data`'s `optimized` block holds the designs, their fresh-draw EIGs (bits; designs then starts), the `optimal_design`, and `gain_over_pool`: the paired difference to the best pool start, with its standard error. The per-sample terms are `optimized_lower`/`optimized_upper` in `nmc_samples_*.npz`.

A climb follows the gradient, so it cannot see a gain that only a large enough move pays for. The job therefore ends with a swap check of the best design: it moves 2, 5, 10, 20 and 40% of the design's sum from each coordinate to each other one (less where a bound is in the way; pairs with under 2% of room are skipped), and scores all of these on the same fresh `--n-outer` draws, with the pool screen's inner draws. For four classes that is at most 60 designs, about half a 121-design pool. If a swap is better by more than 0.001 bits and 3 standard errors, the job climbs from the best one, scores everything again and repeats the check, at most 5 times. `swap_checks` in the `optimized` block records each check: the design, the best swap, its paired `gain`, and whether it `passed`, meaning no swap is better and the noise leaves no room for one that is by more than 0.01 bits (gain plus 3 standard errors). If the noise does, the check is `inconclusive`: the job warns, keeps the design and does not restart. Run another `--pyro-seed`, or more `--n-outer`, to settle it. The check, the choice among the starts' endpoints and `gain_over_pool` all compare lower bounds, as the climb does. The swaps climbed from follow the `n_pool_starts` pool starts in `starts`. A pass covers single transfers of these sizes, not every possible move, and the swaps keep the design's sum, so it says nothing about changing the sum where the bounds allow that.

`--optimize-method stochastic`, the default, draws new theta and noise every step, takes the bound's gradient on them, keeps its feasible part (the direction a small projected step moves, so a gradient that raises every coordinate is not projected away by the sum bound), and moves each start by Adam with a step of about `--optimize-lr` design units, decaying as 1/√(1 + step/10). A start has converged once its average position over 25 steps is within `--optimize-lr`/4 of the 25 before, in every coordinate. The climb stops 25 steps after the last start converges, and the answer is each start's average over the last 50 steps, which averages the draws out. `converged_at` lists the step at which each start converged, with null and a warning for one that had not by `--optimize-steps`.

The number of steps depends on how far the starts are. From five spread-out starts, ShapeFit `base_w_wa` climbs converged after 50-150 steps under either covariance (2 seeds each). The starts share each step's draws, so a small `endpoint_spread` shows that they found the same optimum, not how precisely: for that, repeat with another `--pyro-seed`.

`--optimize-method fixed` draws theta and the noise once, which makes the bound a smooth, deterministic function of the design, and climbs it with a line search until the moves are negligible (25-60 steps in the ShapeFit runs). It is cheaper at small n_outer, but its optimum fits that one sample: the error falls as 1/√n_outer. On ShapeFit (2000 × 10⁵ draws, 3 seeds), its endpoints scattered by 0.001-0.008 per tracer against 0.0001-0.0016 for `stochastic`. For `base_w_wa` with the cosmology covariance, 2 of its 3 climbs from a start on the ELG lower bound stayed there, 0.02 bits below the optimum; all 3 `stochastic` climbs left it.

A step's cost is set mostly by the inner draws and the number of starts. On one RTX 3090, a `base_w_wa` step from five starts takes 8 s (fiducial covariance) or 20 s (cosmology covariance) with the default 25000 inner draws, and 29 s or 77 s with 10⁵ (timed before 0.13.5, with the emulator networks in float64; they now run in float32, so a step is faster). The 10⁵ draws moved the ShapeFit optimum by about 0.001 per tracer.

With `--budget` as well, the pilot chooses n_outer and n_inner first, and the pool screen and the final scoring use them. A `stochastic` climb keeps its own `--optimize-n-outer` × `--optimize-n-inner` draws per step, since it averages over steps; a `fixed` climb uses the chosen n_outer and n_inner, which makes each of its steps far more expensive. The budget sets the split, not the job's total cost.

```bash
./submit.sh nmc num_tracers base_omegak_w_wa --optimize-design \
    --design-input-path $SCRATCH/bedcosmo/num_tracers/designs/<pool>
```

A design directory's `provenance.json` records the bounds its pool was drawn from, and `--optimize-design` refuses design_args bounds that differ from them, because the gain would then compare regions as well as designs. Override `--design-lower`, `--design-upper` or `--design-sum-lower`/`--design-sum-upper` to match the pool. For num_tracers emulators, gradients need tracer-forecast-emulator 0.3.3 or later; earlier versions decode the network output in place and autograd fails.

Every experiment implements `likelihood`, the single definition of its Gaussian model that `pyro_model` samples from and the grid calculation evaluates. `nmc` and `vnmc` need the likelihood in closed form, so it does not apply to EIG over a parameter subset (nuisances would need their own inner integral) or to simulator-only likelihoods; those need the flow's own EIG. The exception is an unknown that only changes the noise, such as a galaxy's size in num_visits: `likelihood` then returns a mixture of Gaussians, already averaged over it.

## Grid EIG Calculation

The grid calculator (`bedcosmo.grid_calc`) computes Expected Information Gain by brute-force enumeration over discretized parameter, feature, and design grids using https://github.com/dkirkby/bayesdesign. This serves as a ground-truth reference for validating the neural flow approach.

### Running

```bash
# Via submit.sh (auto-detects SLURM, like train/eval)
./submit.sh grid num_visits --param-pts 1000 --feature-pts 500
./submit.sh grid num_visits --design-args-path design_args_2d.yaml --time 01:00
./submit.sh grid num_visits --param-pts 1000 --feature-pts 500 --local

# Directly
python -m bedcosmo.grid_calc num_visits \
    --design-args-path design_args_2d.yaml \
    --prior-args-path prior_args_uniform.yaml \
    --param-pts 1000 --feature-pts 500
```

Grid jobs are CPU-only. Via `submit.sh`, the output directory is created at submission and passed as `--out-dir`, so the job log is written to its `logs/` from the start. Run directly, `grid_calc` creates a new timestamped directory.

Key CLI flags:

| Flag | Description |
|------|-------------|
| `--design-args-path` | Design space config (e.g. `design_args_2d.yaml`) |
| `--prior-args-path` | Prior config (e.g. `prior_args_uniform.yaml`). Defaults to the path in `train_args.yaml` |
| `--prior` | NumVisits empirical prior name (default `desi8`, downloaded on first use). The launcher prefers a fitted build of that name in scratch and snapshots it for the run. |
| `--use-experiment-prior` | Use the experiment's built-in prior instead of a YAML file |
| `--param-pts` | Points per parameter axis (default 75) |
| `--feature-pts` | Points per feature axis (default 35) |
| `--adaptive-features` | Concentrate feature grid points around detectable features |
| `--feature-range NAME:LO,HI` | Override feature axis bounds (e.g. `--feature-range u:-10,60`) |
| `--feature-dense-range NAME:LO,HI` | Dense sub-region for a feature axis (e.g. `--feature-dense-range u:20,30`) |
| `--param-dense-range NAME:LO,HI` | Dense sub-region for a parameter axis (e.g. `--param-dense-range z:0.5,1.5`) |
| `--feature-dense-fraction` | Fraction of feature grid points in the dense region (default 0.6) |
| `--param-dense-fraction` | Fraction of parameter grid points in the dense region (default 0.6) |
| `--exclude-nominal` | Leave the nominal design out of the design grid (by default it is added, as in eval) |
| `--no-plots` | Skip plot generation |
| `--out-dir` | Existing output directory (`submit.sh` sets it). Not with `--run-id` |

Outputs are saved to `$SCRATCH/bedcosmo/{cosmo_exp}/grid_calc/{timestamp}/` and include `eig_data_grid.json`, posterior and marginal plots, and the feature grid diagnostic.

### How the Grids Are Built

**Parameter grid:** For each cosmological parameter, the axis spans the prior support (or the 1%–99% quantile range for unbounded priors) with `param-pts` evenly spaced points. If `--param-dense-range` is given for a parameter, a patched-grid strategy places `param-dense-fraction` of the points in the dense sub-region and the rest across the full range, then merges them.

**Design grid:** Taken directly from the experiment's `designs_grid` attribute, which is configured by the design args YAML.

**Feature grid:** Bounds are determined in priority order:

1. **Explicit ranges** (`--feature-range`): used directly if provided for all features.
2. **Auto-inferred:** The experiment's forward model predicts features (e.g. magnitudes) across the parameter grid. Feature errors are computed at the worst-case (minimum-visit) design. The axis spans `feature ± 4σ` (with σ capped at 3.0 to prevent blow-up from non-detections), plus 10% padding on each side.

With `--adaptive-features`, 60% of the point budget is placed in a dense region around detectable features (error < 3) and the remaining 40% spans the full range, then the two grids are merged. Alternatively, `--feature-dense-range` lets you specify the dense sub-region explicitly per feature, with `--feature-dense-fraction` controlling the point allocation (default 0.6). Explicit dense ranges take priority over `--adaptive-features`.

### Prior PDF

The prior PDF is evaluated as the product of independent marginals over the parameter grid. Sources (in priority order): a `prior_args` YAML file, the experiment's built-in prior (`--use-experiment-prior`), or uniform (if neither is given).

