"""Prepare an empirical SED source and fit its BED prior density."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from .paths import (
    SED_PRIOR_KDE_NATIVE_FILENAME,
    get_desi_training_data_dir,
    get_prior_build_dir,
)
from .template_config import default_empirical_parameters
from .templates import read_template_param


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("desi", "eazy"), required=True)
    parser.add_argument("--method", choices=("kde", "spline"), required=True)
    parser.add_argument(
        "--prior-dir",
        type=Path,
        default=None,
        help="Source, density, and BED config directory (default: scratch empirical_prior/<variant>)",
    )
    parser.add_argument(
        "--matrix-dir",
        type=Path,
        default=None,
        help="New direct-DESI matrix and manifest directory (default: scratch desi_training_data)",
    )
    parser.add_argument(
        "--desi-dir",
        type=Path,
        default=None,
        help="DESI coadd and Redrock input/download tree when raw spectra are needed",
    )
    parser.add_argument("--rank", type=int, default=None, help="DESI template rank (default: 8)")
    parser.add_argument(
        "--template-source",
        choices=("eazy6", "eazy12"),
        default=None,
        help="EAZY template bank (default: eazy12)",
    )
    parser.add_argument("--training-matrix", type=Path, default=None)
    parser.add_argument(
        "--max-spectra", type=int, default=None, help="DESI matrix size (default: all)"
    )
    parser.add_argument("--n-max", type=int, default=None, help="EAZY spectra per HEALPix patch")
    parser.add_argument("--z-max", type=float, default=None, help="DESI prior redshift upper bound")
    parser.add_argument("--sample", type=int, default=2000, help="KDE diagnostic draws")
    parser.add_argument("--seed", type=int, default=197)
    parser.add_argument("--max-chi2-dof", type=float, default=None)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--no-z-filter", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--direct-multiscale-steps", type=int, default=1000)
    parser.add_argument("--bandwidth", type=float, default=None)
    parser.add_argument("--n-samples", type=int, default=120000)
    parser.add_argument("--validation-samples", type=int, default=20000)
    parser.add_argument("--plot-samples", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.source == "eazy" and args.method == "spline":
        parser.error("The direct-fit spline requires a DESI-learned template source")
    if args.method == "spline" and args.no_z_filter:
        parser.error("Spline selection uses the redshift bounds saved by build_source")
    if args.source == "desi":
        if args.template_source is not None or args.n_max is not None:
            parser.error("--template-source and --n-max apply only to EAZY sources")
        if args.matrix_dir is not None and args.training_matrix is not None:
            parser.error("Use --matrix-dir to build a matrix or --training-matrix to reuse one")
        variant = f"desi{args.rank or 8}"
    else:
        if any(
            value is not None
            for value in (
                args.rank,
                args.training_matrix,
                args.matrix_dir,
                args.max_spectra,
                args.z_max,
            )
        ):
            parser.error("DESI matrix, rank, and prior redshift options do not apply to EAZY")
        variant = args.template_source or "eazy12"
    source = (
        args.prior_dir.expanduser().resolve()
        if args.prior_dir is not None
        else get_prior_build_dir(f"empirical_prior/{variant}").resolve()
    )
    weights = source / "desi_eazy_empirical_weights.csv"
    provenance = source / "build_provenance.json"
    required_inputs = (weights, provenance)
    if args.source == "desi":
        required_inputs += (source / "prior_args.yaml",)
    source_complete = all(required.is_file() for required in required_inputs)
    if source_complete and any(
        value is not None
        for value in (
            args.training_matrix,
            args.matrix_dir,
            args.desi_dir,
            args.max_spectra,
            args.n_max,
            args.z_min if args.source == "desi" else None,
            args.z_max,
        )
    ):
        parser.error("Source-building options were provided, but this source already exists")
    if not source_complete:
        if args.source == "desi":
            matrix_dir = (
                args.matrix_dir.expanduser().resolve()
                if args.matrix_dir is not None
                else get_desi_training_data_dir().resolve()
            )
            matrix = (
                args.training_matrix.expanduser().resolve()
                if args.training_matrix is not None
                else matrix_dir / "desi_rest_frame_training_matrix.npz"
            )
            if matrix.is_file() and args.desi_dir is not None:
                parser.error(
                    "--desi-dir applies when creating a matrix; this matrix already exists"
                )
            if matrix.is_file() and args.max_spectra is not None:
                parser.error(
                    f"--max-spectra applies when creating a new matrix; {matrix} already exists"
                )
            if not matrix.is_file():
                if args.training_matrix is not None:
                    parser.error(f"Training matrix does not exist: {matrix}")
                matrix_command = [
                    sys.executable,
                    "-m",
                    "bedcosmo.num_visits.empirical.desi.build_matrix",
                    "--output-dir",
                    str(matrix_dir),
                    "--max-spectra",
                    str(args.max_spectra if args.max_spectra is not None else 0),
                ]
                if args.desi_dir is not None:
                    matrix_command.extend(("--desi-dir", str(args.desi_dir.expanduser().resolve())))
                subprocess.run(matrix_command, check=True)
            command = [
                sys.executable,
                "-m",
                "bedcosmo.num_visits.empirical.desi.build_source",
                "--rank",
                str(args.rank or 8),
                "--output-dir",
                str(source),
                "--training-matrix",
                str(matrix),
            ]
            if args.z_min is not None:
                command.extend(("--z-min", str(args.z_min)))
            if args.z_max is not None:
                command.extend(("--z-max", str(args.z_max)))
        else:
            command = [
                sys.executable,
                "-m",
                "bedcosmo.num_visits.empirical.eazy.build_source",
                "--template-source",
                variant,
                "--build-name",
                f"empirical_prior/{variant}",
                "--output-dir",
                str(source),
            ]
            if args.n_max is not None:
                command.extend(("--n-max", str(args.n_max)))
            if args.desi_dir is not None:
                command.extend(("--desi-dir", str(args.desi_dir.expanduser().resolve())))
        if args.max_chi2_dof is not None:
            command.extend(("--max-chi2-dof", str(args.max_chi2_dof)))
        subprocess.run(command, check=True)
    for required in required_inputs:
        if not required.is_file():
            parser.error(f"Source build did not produce: {required}")
    source_metadata = json.loads(provenance.read_text())
    expected_kind = {
        "desi": "direct_desi_empirical_sed_prior_build",
        "eazy": "empirical_sed_prior_build",
    }[args.source]
    if source_metadata["kind"] != expected_kind:
        parser.error(
            f"--source {args.source} requires provenance kind {expected_kind!r}; "
            f"found {source_metadata['kind']!r}"
        )
    if args.source == "desi" and args.rank is not None:
        if source_metadata["template"]["rank"] != args.rank:
            parser.error("--rank does not match the existing DESI source")
    if args.source == "eazy" and args.template_source is not None:
        if source_metadata["template"]["template_param"] != f"{args.template_source}.param":
            parser.error("--template-source does not match the existing EAZY source")
    if args.method == "kde":
        command = [
            sys.executable,
            "-m",
            "bedcosmo.num_visits.empirical.fit_sed_prior_kde",
            "--weights-csv",
            str(weights),
            "--out",
            str(source / SED_PRIOR_KDE_NATIVE_FILENAME),
            "--build-provenance",
            str(provenance),
            "--sample",
            str(args.sample),
            "--seed",
            str(args.seed),
        ]
        max_chi2_dof = args.max_chi2_dof
        z_min = args.z_min if args.source == "eazy" else None
        if args.source == "desi":
            if max_chi2_dof is None:
                max_chi2_dof = source_metadata["selection"]["max_chi2_dof"]
            if z_min is None and not args.no_z_filter:
                command.append("--no-z-filter")
        else:
            if max_chi2_dof is None:
                max_chi2_dof = source_metadata["quality"]["max_chi2_dof"]
            if z_min is None:
                z_min = source_metadata["selection"]["z_min"]
        if max_chi2_dof is not None:
            command.extend(("--max-chi2-dof", str(max_chi2_dof)))
        if z_min is not None and not args.no_z_filter:
            command.extend(("--z-min", str(z_min)))
        if args.no_z_filter:
            command.append("--no-z-filter")
        if args.bandwidth is not None:
            command.extend(("--bandwidth", str(args.bandwidth)))
    else:
        if (
            source_complete
            and args.max_chi2_dof is not None
            and args.max_chi2_dof != source_metadata["selection"]["max_chi2_dof"]
        ):
            parser.error("--max-chi2-dof must match the existing DESI source quality cut")
        script = Path(__file__).resolve().parents[4] / "scripts" / "build_joint_prior_impl.py"
        if not script.is_file():
            parser.error(f"Spline builder is missing from this checkout: {script}")
        command = [
            sys.executable,
            str(script),
            "--prior-dir",
            str(source),
            "--output-dir",
            str(source / "joint_prior"),
            "--epochs",
            str(args.epochs),
            "--direct-multiscale-steps",
            str(args.direct_multiscale_steps),
            "--n-samples",
            str(args.n_samples),
            "--validation-samples",
            str(args.validation_samples),
            "--plot-samples",
            str(args.plot_samples),
            "--threads",
            str(args.threads),
            "--seed",
            str(args.seed),
        ]
        if args.bandwidth is not None:
            command.extend(("--bandwidth", str(args.bandwidth)))
    subprocess.run(command, check=True)
    if args.method == "spline" and (source / "joint_prior_flow.pt").is_file():
        config = yaml.safe_load((source / "prior_args.yaml").read_text())
        config["density_type"] = "joint_pattern_flow"
        config["parameters"] = {
            f"a{i + 1}": {
                "distribution": {"type": "empirical"},
                "plot": {"lower": 0.0, "upper": 1.0},
            }
            for i in range(source_metadata["template"]["rank"])
        } | {name: config["parameters"][name] for name in ("log_c_scale", "z")}
        (source / "prior_args_spline.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    elif args.source == "eazy" and (source / SED_PRIOR_KDE_NATIVE_FILENAME).is_file():
        template_param = source_metadata["template"]["template_param"]
        rank = len(read_template_param(source / "templates" / template_param))
        normalization = source_metadata["template"]["normalization"]
        config = {
            "density_type": "kde",
            "prior_dir": str(source),
            "template_param": template_param,
            "template_norm_min": normalization["wave_min_aa"],
            "template_norm_max": normalization["wave_max_aa"],
            "flux_unit_scale": 1.0e-17,
            "prior_pool_size": 65536,
            "prior_pool_seed": 7,
            "parameters": default_empirical_parameters(rank),
            "constraints": {},
        }
        (source / "prior_args.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
