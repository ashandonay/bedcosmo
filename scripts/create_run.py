#!/usr/bin/env python3
"""
Pre-create an MLflow run at submission time and snapshot the referenced config into its artifacts.

On SLURM a train job can sit queued for a long time. The values in train_args.yaml are already
frozen at submission (submit.sh flattens them into argv), but the *referenced files*
(prior_args.yaml, design_args.yaml, and the emulator checkpoints) were historically read at job
start, so edits during the queue window leaked in. This script closes that gap: it creates the
MLflow run now, copies the referenced config into the run's artifacts, tags the run
``submit_status=queued``, and prints the run_id. submit.sh then passes ``--attach-run-id <id>`` to
the job, which attaches to this run (see bedcosmo.train._init_run) instead of creating a new one.

Snapshotted artifacts:
  - prior_args.yaml   (from --prior-args-path, or from --prior-flow-path's run when set;
                       ``--prior-<field>`` CLI overrides are applied before freeze)
  - design_args.yaml  (from --design-args-path and/or --design-input-path;
                       ``--design-<field>`` CLI overrides are applied before freeze)
  - ref_cov.npy       (scaling mode only; the reference covariance, from --ref-cov or the dataset default)
  - emulators/<tracer_bin>.pt  (bao, when --likelihood-mode == emulator)
  - emulators/{mean,covar}/<tracer_bin>.pt  (shapefit, always emulator mode)
  - empirical/ilr_kde.joblib  (num_visits empirical; loaded from artifacts/empirical/)
  - empirical/ilr_flow_*.pt   (num_visits empirical, density_type=flow; beside the KDE)

restart (``--restart-id``) also pre-creates its new run, so the job's log location is known at
submission, but snapshots nothing: bedcosmo.train copies the config from the source run at job
start. resume/eval/grid attach to existing runs.

Usage (args mirror the resolved train argv; extras are ignored via parse_known_args):
    python create_run.py --cosmo-exp num_tracers --mlflow-exp base --cosmo-model base \
        --dataset dr1 --analysis bao --likelihood-mode emulator \
        --prior-args-path prior_args_hrdrag.yaml --design-args-path design_args_dr1.yaml
"""

import argparse
import datetime
import os
import shutil
import sys

import mlflow
import yaml
from mlflow.tracking import MlflowClient

from bedcosmo.artifacts import (
    default_pool_design_args,
    merge_design_overrides,
    snapshot_design_args,
    snapshot_design_args_config,
)
from bedcosmo.util import (
    apply_prior_cli_overrides,
    extract_run_info_from_checkpoint_path,
    get_experiment_config_path,
    parse_design_cli_overrides,
    parse_prior_cli_overrides,
    resolve_design_input_path_arg,
)


def _parse_args():
    parser = argparse.ArgumentParser(description="Pre-create an MLflow run and snapshot config")
    parser.add_argument("--cosmo-exp", type=str, default="num_tracers")
    parser.add_argument("--mlflow-exp", type=str, default=None)
    parser.add_argument("--cosmo-model", type=str, default="base")
    parser.add_argument("--dataset", type=str, default="dr2")
    parser.add_argument("--analysis", type=str, default="bao")
    parser.add_argument("--likelihood-mode", type=str, default="scaling")
    # Required when the emulators.yaml entry is keyed by forecast space (bao's is:
    # config | fourier). Snapshotting happens here, so this must be threaded through
    # or submission aborts -- which is how the omission surfaced.
    parser.add_argument("--emulator-space", type=str, default=None)
    parser.add_argument("--prior", help="Name of a built NumVisits empirical prior")
    parser.add_argument("--prior-args-path", type=str, default=None)
    parser.add_argument("--design-args-path", type=str, default=None)
    parser.add_argument(
        "--design-input-path",
        type=str,
        default=None,
        help="Design pool .npz archive or its directory (train_args design_input_path)",
    )
    parser.add_argument("--prior-flow-path", type=str, default=None)
    parser.add_argument("--ref-cov", type=str, default=None)
    parser.add_argument("--restart-id", type=str, default=None)
    args, unknown = parser.parse_known_args()
    args.design_cli_overrides, unknown = parse_design_cli_overrides(unknown)
    prior_overrides, _ = parse_prior_cli_overrides(unknown)
    args.prior_cli_overrides = prior_overrides
    return args


def _resolve_config_path(cosmo_exp, path):
    """Resolve a config path: absolute as-is, else relative to the experiment config dir."""
    if os.path.isabs(path):
        return path
    return str(get_experiment_config_path(cosmo_exp, path))


def _snapshot_prior_args(args, storage_path, artifacts_dir):
    dest = os.path.join(artifacts_dir, "prior_args.yaml")
    if args.prior is not None:
        if (args.cosmo_exp, args.cosmo_model) != ("num_visits", "empirical"):
            raise ValueError("--prior is for num_visits empirical runs")
        if args.prior_args_path or args.prior_flow_path:
            raise ValueError("Use --prior by itself or select a prior with an explicit path")
        from bedcosmo.num_visits.empirical.sed_prior import named_empirical_prior_args

        prior_args = named_empirical_prior_args(args.prior, args.prior_cli_overrides)
        with open(dest, "w") as f:
            yaml.safe_dump(prior_args, f, sort_keys=False)
        return
    if args.prior_flow_path:
        # prior_args come from the prior-flow run's artifacts (mirrors train.py:852-863).
        run_id, exp_id, _ = extract_run_info_from_checkpoint_path(args.prior_flow_path)
        src = f"{storage_path}/mlruns/{exp_id}/{run_id}/artifacts/prior_args.yaml"
        if not os.path.exists(src):
            raise FileNotFoundError(f"prior_args.yaml not found for prior-flow run {run_id}: {src}")
        shutil.copy2(src, dest)
    elif args.prior_args_path:
        src = _resolve_config_path(args.cosmo_exp, args.prior_args_path)
        if not os.path.exists(src):
            raise FileNotFoundError(f"prior_args file not found: {src}")
        shutil.copy2(src, dest)
    else:
        print("Warning: no prior_args_path/prior_flow_path; skipping prior_args.yaml snapshot", file=sys.stderr)
        return

    if not os.path.exists(dest):
        return

    with open(dest) as f:
        prior_args = yaml.safe_load(f) or {}
    prior_args = apply_prior_cli_overrides(prior_args, getattr(args, "prior_cli_overrides", None))
    with open(dest, "w") as f:
        yaml.dump(prior_args, f, default_flow_style=False, sort_keys=False)


def _snapshot_design_args(args, artifacts_dir):
    dest = os.path.join(artifacts_dir, "design_args.yaml")
    design_input_path = resolve_design_input_path_arg(
        args.cosmo_exp, args.design_input_path
    )
    if args.design_args_path:
        src = _resolve_config_path(args.cosmo_exp, args.design_args_path)
        if not os.path.exists(src):
            raise FileNotFoundError(f"design_args file not found: {src}")
        with open(src) as stream:
            design_args = yaml.safe_load(stream) or {}
        overrides = merge_design_overrides(
            design_args,
            args.design_cli_overrides,
            design_input_path=design_input_path,
        )
        frozen = snapshot_design_args_config(src, dest, overrides=overrides)
    elif design_input_path is not None:
        design_args = default_pool_design_args()
        overrides = merge_design_overrides(
            design_args,
            args.design_cli_overrides,
            design_input_path=design_input_path,
        )
        frozen = snapshot_design_args(
            dest,
            design_args,
            overrides=overrides,
            source_name="design_input_path",
        )
    else:
        print(
            "Warning: no design_args_path/design_input_path; skipping design_args.yaml snapshot",
            file=sys.stderr,
        )
        return
    if frozen.get("input_path") is not None:
        print(
            f"Snapshotted explicit designs -> {frozen['input_path']}",
            file=sys.stderr,
        )


def _snapshot_ref_cov(args, artifacts_dir):
    # Scaling mode scales a reference covariance, so freeze it into the run: a queued job
    # (and all later eval/resume) then uses exactly the cov present at submission -- the
    # default desi_cov.npy is as editable as a custom one. Only meaningful for scaling
    # mode; emulator mode predicts the covariance from its (separately snapshotted)
    # checkpoints. Source is --ref-cov when given (absolute/user path as-is, else relative
    # to the dataset data dir, mirroring NumTracers' resolution), otherwise the dataset's
    # default desi_cov.npy. Snapshot as ref_cov.npy.
    if args.cosmo_exp != "num_tracers" or args.likelihood_mode != "scaling":
        return
    default_cov_dir = os.path.join(os.environ["HOME"], f"data/desi/bao_{args.dataset}")
    if args.ref_cov:
        ref_cov = os.path.expanduser(args.ref_cov)
        src = ref_cov if os.path.isabs(ref_cov) else os.path.join(default_cov_dir, ref_cov)
    else:
        src = os.path.join(default_cov_dir, "desi_cov.npy")
    if not os.path.exists(src):
        raise FileNotFoundError(f"Reference covariance file not found: {src}")
    shutil.copy2(src, os.path.join(artifacts_dir, "ref_cov.npy"))
    print(f"Snapshotted reference covariance {src} -> artifacts/ref_cov.npy", file=sys.stderr)


def _snapshot_emulators(args, artifacts_dir):
    # Only num_tracers emulator mode has checkpoints; resolve and copy each non-null .pt.
    # bao loads one forecast space (emulators/<bin>.pt); shapefit loads both its mean and
    # covar emulators (emulators/<quantity>/<bin>.pt), matching NumTracers' artifact lookup.
    if args.cosmo_exp != "num_tracers" or args.likelihood_mode != "emulator":
        return
    from bedcosmo.num_tracers.experiment import NumTracers

    if args.analysis == "shapefit":
        subdirs = {q: q for q in NumTracers._SHAPEFIT_QUANTITIES}
    else:
        subdirs = {args.emulator_space: ""}
    emu_dir = os.path.join(artifacts_dir, "emulators")
    copied = []
    for quantity, subdir in subdirs.items():
        checkpoints = NumTracers.resolve_emulator_checkpoints(
            args.analysis, args.cosmo_model, args.dataset, quantity,
        )
        os.makedirs(os.path.join(emu_dir, subdir), exist_ok=True)
        for tracer_bin, ckpt_path in checkpoints.items():
            if ckpt_path is None:
                continue
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(
                    f"Emulator checkpoint for '{tracer_bin}' not found: {ckpt_path}"
                )
            # Keep the extension: a .npz is a table, which NumTracers loads differently.
            ext = os.path.splitext(ckpt_path)[1] or ".pt"
            shutil.copy2(ckpt_path, os.path.join(emu_dir, subdir, f"{tracer_bin}{ext}"))
            copied.append(os.path.join(subdir, tracer_bin))
    print(f"Snapshotted emulator checkpoints: {copied}", file=sys.stderr)


def _snapshot_sed_prior(args, artifacts_dir):
    if args.cosmo_exp != "num_visits" or args.cosmo_model != "empirical":
        return
    prior_path = os.path.join(artifacts_dir, "prior_args.yaml")
    if not os.path.exists(prior_path):
        print("Warning: prior_args.yaml missing; skipping empirical prior snapshot", file=sys.stderr)
        return
    from bedcosmo.num_visits.empirical.sed_prior import (
        PRIOR_SOURCE_FLOW,
        config_density_type,
        normalize_prior_source,
        sed_prior_kde_artifact_path,
        snapshot_sed_prior,
    )

    with open(prior_path) as f:
        prior_args = yaml.safe_load(f) or {}
    prior_args = snapshot_sed_prior(prior_args, artifacts_dir, cosmo_exp=args.cosmo_exp)
    with open(prior_path, "w") as f:
        yaml.dump(prior_args, f, default_flow_style=False, sort_keys=False)
    density = normalize_prior_source(config_density_type(prior_args))
    kind = {"kde": "KDE", PRIOR_SOURCE_FLOW: "KDE + prior flow(s)",
            "joint_pattern_flow": "joint-pattern NF + KDE inputs + provenance"}[density]
    print(
        f"Snapshotted empirical prior ({kind}) -> "
        f"{sed_prior_kde_artifact_path(artifacts_dir).parent}",
        file=sys.stderr,
    )


def main():
    args = _parse_args()
    if args.restart_id and args.prior:
        raise ValueError("A restarted run uses the prior frozen in the original run")
    mlflow_exp = args.mlflow_exp or args.cosmo_model

    storage_path = os.environ["SCRATCH"] + f"/bedcosmo/{args.cosmo_exp}"
    mlflow.set_tracking_uri(f"file:{storage_path}/mlruns")
    experiment = mlflow.set_experiment(mlflow_exp)

    client = MlflowClient()
    run = client.create_run(experiment.experiment_id, run_name=args.cosmo_model)
    run_id = run.info.run_id

    artifact_uri = run.info.artifact_uri
    artifacts_dir = artifact_uri[7:] if artifact_uri.startswith("file://") else artifact_uri
    os.makedirs(artifacts_dir, exist_ok=True)

    if not args.restart_id:
        _snapshot_prior_args(args, storage_path, artifacts_dir)
        _snapshot_design_args(args, artifacts_dir)
        _snapshot_ref_cov(args, artifacts_dir)
        _snapshot_emulators(args, artifacts_dir)
        _snapshot_sed_prior(args, artifacts_dir)

    client.set_tag(run_id, "submit_status", "queued")
    client.set_tag(run_id, "submit_time", datetime.datetime.now().isoformat(timespec="seconds"))

    # The MLflow run directory (parent of artifacts/), then run_id on the last stdout
    # line for submit.sh to capture.
    print(f"RUN_PATH={os.path.dirname(artifacts_dir)}")
    print(run_id)


if __name__ == "__main__":
    main()
