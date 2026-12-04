# AGENTS.md

bedcosmo is a Bayesian Experimental Design framework for cosmology and astronomical surveys. A conditional normalizing flow `q(θ | y, d)` is trained across a pool of survey designs `d`. The trained flow then scores each design by its Expected Information Gain (EIG). Jobs run either locally on GPUs or queued through SLURM, and everything is tracked in MLflow under `$SCRATCH/bedcosmo/{cosmo_exp}/`.

## Rules

**Always**
- Read the README for the area you're touching before changing it (see [Where details live](#where-details-live)).
- Run the relevant tests before calling work done, and add a test in `tests/` for new behavior.
- Don't add tests whose only job is to assert that removed functionality is gone (e.g. `assert not hasattr(...)`). Cover the remaining behavior instead.
- Report anything you couldn't verify, such as a job you didn't run, and say why.
- Update the matching README when you change YAML fields, CLI flags or documented behavior.
- Version every PR with [Semantic Versioning](https://semver.org): bump `version` in `pyproject.toml` and `__version__` in `src/bedcosmo/__init__.py` together, add a `CHANGELOG.md` entry for the new version (Keep a Changelog sections: Added, Changed, Deprecated, Removed, Fixed), and state the bump in the PR description.
  - MAJOR: incompatible changes to the CLI, YAML fields, artifact formats (`eig_data`, checkpoints) or the public Python API. While the version is 0.x, these bump MINOR instead.
  - MINOR: new functionality that changes behavior in a meaningful way (a new job type, experiment or likelihood, or a change to what existing configs compute) while keeping existing configs and runs working.
  - PATCH: bug fixes, internal changes, and small additions such as an extra flag or option, a new plot mode, or reformatting.
  - Record behavior changes that alter results of existing configs (a different prior draw, a different likelihood) under Changed, even when no interface changes.

**Ask first**
- Before submitting, cancelling, resuming or restarting jobs. They use GPU time or SLURM allocation and write to MLflow state. For quick checks, use `--debug` or `--local`.
- Before editing `src/` while jobs are queued or running. Jobs import the package from disk when the process starts, so a queued job picks up whatever is there at that moment. A half-finished edit can silently corrupt results.
- Before deleting or changing anything under `$SCRATCH/bedcosmo/`. It holds MLflow runs and prior builds that take hours to regenerate.

## Commands

```bash
conda activate bedcosmo && pip install -e ".[dev]"
conda activate bedcosmo               # every shell: python, pytest and gh (gh is installed in this env)
pytest -m "not slow"                  # quick suite; `pytest tests/test_x.py -k name` for one test
black . && ruff check --fix .         # format + lint
export SCRATCH=${SCRATCH:-$HOME/scratch}  # needed when running python directly; submit.sh sets it
./submit.sh                           # prints full job usage (submit.sh is the source of truth for flags)
./submit.sh train num_visits empirical --debug --local
```

## Where details live

| Read | For |
|---|---|
| `README.md` | Install, and everything about `submit.sh`: job types, what happens at submission (argv freeze, config snapshot), resume vs. restart, auto-eval, argument prefixes. Also `$SCRATCH` storage layout, MLflow and grid EIG |
| `experiments/num_tracers/README.md` | DESI tracer allocation: BAO likelihood, emulator vs. scaling modes, YAML fields |
| `experiments/variable_redshift/README.md` | Redshift-choice toy problem: D_H/D_M likelihood, the error-table switch, grid limits, YAML fields |
| `experiments/num_visits/README.md` | LSST visits per filter: photometric forward model, SED priors, YAML fields |
| `src/bedcosmo/num_visits/empirical/README.md` | Empirical SED prior build: DESI + EAZY fits, ILR coordinates, KDE / prior flow, provenance |
| `src/bedcosmo/num_visits/empirical/eazy/reduced/README.md` | Reduced EAZY template bases |

## Architecture

- **Experiments** (`src/bedcosmo/{num_tracers,num_visits,variable_redshift}/experiment.py`) subclass `BaseExperiment` (`base.py`), and cosmological ones also use `CosmologyMixin` (`cosmology.py`). Each one defines its designs, prior, parameter sampling and `pyro_model`. Experiment-specific physics lives here and nowhere else.
- **`util.init_experiment` / `util.init_nf`** build the experiment and the flow from run args. Train, eval and grid all construct them through these functions.
- **`train.py` (`Trainer`)**: DDP training loop, checkpoints in the run's `artifacts/checkpoints/`, MLflow logging.
- **`evaluate.py` (`Evaluator`)**: loads a run, computes joint and marginal EIG over the design pool, writes `eig_data*.json` and plots.
- **`grid_calc.py`**: brute-force grid EIG, the ground-truth reference for low-dimensional problems.
- **`transform.py` (`Bijector`)**: Gaussianizes flow inputs. Its state is stored in checkpoints.
- **`plotting.py`, `profiling.py`**: figures, and timing instrumentation that only runs with `--profile`.
- **Config** (`experiments/{cosmo_exp}/`): `train_args.yaml` and `eval_args.yaml` are keyed by cosmology model, and they name a `prior_args*.yaml` and a `design_args*.yaml`. Precedence: code defaults < YAML < CLI.

## Code practices

Aim for the simplest, most elegant implementation that stays readable.

- **Solve the task in front of you.** Don't add speculative options or abstractions "for later". Repeating a few similar lines is better than an early helper.
- **Call things directly.** Don't write functions that only rename or forward another call. Add an abstraction only when it removes real duplication.
  ```python
  # Don't
  def get_prior_samples(experiment, n):
      return experiment.sample_parameters((n,))
  # Do: call experiment.sample_parameters((n,)) at the call site
  ```
- **No backward compatibility unless asked.** When you rename or restructure, update every caller and delete the old path. Leave no aliases, shims, re-exports, or fallback branches for old formats.
- **Delete what your change leaves unused**: functions, parameters, flags, imports. Don't comment code out.
- **Fail loudly.** Don't use broad `try/except`, silent defaults, or `getattr(..., None)` guards for states that shouldn't happen. Raise a clear error instead. Validate at boundaries (CLI, YAML, file loading) and trust internal invariants.
- **Match the file you're in**: naming, idioms, comment density. Comments should explain why, units and shapes, not narrate the code.
- **Keep changes focused.** If you notice unrelated cleanup, mention it instead of doing it in the same change.
