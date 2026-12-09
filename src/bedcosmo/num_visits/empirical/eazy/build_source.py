#!/usr/bin/env python3
"""
Build an EAZY coefficient source: DESI download → NNLS fits → combine.

Default output tree (``--build-name empirical_prior/eazy12``)::

    $SCRATCH/bedcosmo/num_visits/empirical_prior/eazy12/
      templates/eazy12.param
      templates/component_*.dat
      healpix/hp23040/desi_eazy_empirical_weights.csv
      healpix/hp27257/...
      desi_eazy_empirical_weights.csv   # combined
      build_provenance.json             # fit/template/source settings
      build.log

Shared inputs::

    $SCRATCH/bedcosmo/desi/tiny_dr1/

Example::

  python -m bedcosmo.num_visits.empirical.eazy.build_source
  python -m bedcosmo.num_visits.empirical.eazy.build_source --build-name empirical_prior_test --n-max 600
  python -m bedcosmo.num_visits.empirical.eazy.build_source --healpix 23040
  python -m bedcosmo.num_visits.empirical.eazy.build_source \\
    --template-source eazy6
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ..desi.training_matrix import discover_desi_manifest
from ..desi_data import ensure_desi_healpix
from ..paths import (
    BUILD_PROVENANCE_FILENAME,
    DEFAULT_EMPIRICAL_PRIOR_DIR,
    DEFAULT_HEALPIX,
    DESI_CANDIDATE_MANIFEST_FILENAME,
    HEALPIX_FITS_SUBDIR,
    ZWARN_UNSTABLE_BIT,
    add_desi_dir_argument,
    get_desi_candidate_manifest_path,
    get_prior_build_dir,
    healpix_dir_name,
    resolve_desi_dir,
)
from ..provenance import write_provenance
from ..template_config import (
    empirical_prior_build_name,
    normalize_template_source,
    resolve_template_param,
)
from ..templates import (
    DEFAULT_TEMPLATE_NORM_MAX_AA,
    DEFAULT_TEMPLATE_NORM_MIN_AA,
    DEFAULT_TEMPLATE_PARAM_6D,
    DEFAULT_TEMPLATE_PARAM_12D,
    materialize_eazy_template_bank,
)
from .combine_healpix_weights import combine_healpix_weights

DEFAULT_MAX_CHI2_DOF = 1.2
DEFAULT_Z_MIN = 0.01
EAZY_TEMPLATE_SOURCES = ("eazy12", "eazy6")

FIT_MODULE = "bedcosmo.num_visits.empirical.eazy.fit_eazy_weights_to_desi"


def resolve_eazy_build_selection(
    template_source: str,
    *,
    build_name: str | None = None,
    template_param: str | None = None,
) -> tuple[str, str]:
    """Resolve standard source defaults while preserving explicit overrides."""
    source = normalize_template_source(template_source)
    if source not in EAZY_TEMPLATE_SOURCES:
        raise ValueError(
            f"EAZY builder template_source must be one of {EAZY_TEMPLATE_SOURCES}, "
            f"got {template_source!r}"
        )
    return (
        build_name or empirical_prior_build_name(source),
        template_param or resolve_template_param(source),
    )


def _run(cmd: list[str], *, step: str) -> None:
    print(f"\n{'=' * 72}\n{step}\n{'=' * 72}")
    print(" ".join(cmd), flush=True)
    # Capture child stdout/stderr so it goes through the build.log tee.
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", flush=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)


class _TeeStream:
    """Write to the original stream and a log file (line-buffered)."""

    def __init__(self, primary, log_file) -> None:
        self._primary = primary
        self._log = log_file

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._log.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._log.flush()

    def fileno(self):
        return self._primary.fileno()

    def isatty(self) -> bool:
        return False


def build_source(
    *,
    build_name: str = DEFAULT_EMPIRICAL_PRIOR_DIR,
    output_dir: Path | None = None,
    healpix: list[int] | tuple[int, ...] = DEFAULT_HEALPIX,
    desi_dir: Path | None = None,
    force_desi: bool = False,
    force_fit: bool = False,
    n_max: int | None = None,
    seed: int = 7,
    z_min: float = DEFAULT_Z_MIN,
    z_max: float | None = None,
    fit_method: str = "nnls",
    coeff_norm: str = "l1",
    template_param: str = DEFAULT_TEMPLATE_PARAM_12D,
    norm_min: float = DEFAULT_TEMPLATE_NORM_MIN_AA,
    norm_max: float = DEFAULT_TEMPLATE_NORM_MAX_AA,
    wave_obs_min: float | None = None,
    wave_obs_max: float | None = None,
    min_good_pixels: int = 200,
    target_spectype: str = "GALAXY",
    skip_desi: bool = False,
    skip_fit: bool = False,
    skip_combine: bool = False,
    max_chi2_dof: float = DEFAULT_MAX_CHI2_DOF,
    allow_nonzero_zwarn: bool = False,
    zwarn_forbid_mask: int | None = None,
) -> dict[str, Path]:
    """
    Build the EAZY template bank and fitted coefficient table for ``build_name``.

    Returns paths to the source directory and combined CSV.
    Console output is also written to ``<prior_dir>/build.log``.
    """
    if norm_min >= norm_max:
        raise ValueError(f"norm_min must be < norm_max, got {norm_min:g} >= {norm_max:g}")
    if min_good_pixels <= 0:
        raise ValueError(f"min_good_pixels must be positive, got {min_good_pixels}")
    desi_dir = resolve_desi_dir(desi_dir)
    prior_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else get_prior_build_dir(build_name)
    )
    prior_dir.mkdir(parents=True, exist_ok=True)
    template_dir = prior_dir / "templates"
    if template_param in {DEFAULT_TEMPLATE_PARAM_6D, DEFAULT_TEMPLATE_PARAM_12D}:
        materialize_eazy_template_bank(template_param, template_dir=template_dir)
    elif not (template_dir / template_param).is_file():
        raise FileNotFoundError(
            f"Custom template bank must already exist inside this build: "
            f"{template_dir / template_param}"
        )
    weights_csv = prior_dir / "desi_eazy_empirical_weights.csv"
    log_path = prior_dir / "build.log"
    fit_python = sys.executable
    candidate_manifest_path = (
        prior_dir / DESI_CANDIDATE_MANIFEST_FILENAME
        if output_dir is not None
        else get_desi_candidate_manifest_path()
    )

    provenance_path = prior_dir / BUILD_PROVENANCE_FILENAME
    write_provenance(
        provenance_path,
        {
            "kind": "empirical_sed_prior_build",
            "build_name": build_name,
            "template": {
                "template_param": template_param,
                "template_dir": template_dir,
                "normalization": {
                    "method": "integral",
                    "wave_min_aa": float(norm_min),
                    "wave_max_aa": float(norm_max),
                },
            },
            "fit": {
                "fit_method": fit_method,
                "coeff_norm": coeff_norm,
                "wave_obs_min_aa": wave_obs_min,
                "wave_obs_max_aa": wave_obs_max,
                "min_good_pixels": int(min_good_pixels),
            },
            "selection": {
                "healpix": [int(hp) for hp in healpix],
                "target_spectype": target_spectype,
                "z_min": z_min,
                "z_max": z_max,
                "allow_nonzero_zwarn": bool(allow_nonzero_zwarn),
                "zwarn_forbid_mask": zwarn_forbid_mask,
                "n_max_per_healpix": n_max,
                "seed": int(seed),
            },
            "quality": {"max_chi2_dof": max_chi2_dof},
            "coefficient_scale": {"runtime_flux_unit_scale_cgs": 1e-17},
            "inputs": {
                "desi_dir": desi_dir,
                "candidate_manifest": candidate_manifest_path,
            },
            "fit_python": fit_python,
        },
    )

    orig_out, orig_err = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8") as log_file:
        sys.stdout = _TeeStream(orig_out, log_file)
        sys.stderr = _TeeStream(orig_err, log_file)
        try:
            print(f"Logging to {log_path}")
            _build_source_body(
                prior_dir=prior_dir,
                weights_csv=weights_csv,
                desi_dir=desi_dir,
                build_name=build_name,
                healpix=healpix,
                force_desi=force_desi,
                force_fit=force_fit,
                n_max=n_max,
                seed=seed,
                z_min=z_min,
                z_max=z_max,
                fit_method=fit_method,
                coeff_norm=coeff_norm,
                template_param=template_param,
                template_dir=template_dir,
                norm_min=norm_min,
                norm_max=norm_max,
                wave_obs_min=wave_obs_min,
                wave_obs_max=wave_obs_max,
                min_good_pixels=min_good_pixels,
                target_spectype=target_spectype,
                skip_desi=skip_desi,
                skip_fit=skip_fit,
                skip_combine=skip_combine,
                max_chi2_dof=max_chi2_dof,
                fit_python=fit_python,
                allow_nonzero_zwarn=allow_nonzero_zwarn,
                zwarn_forbid_mask=zwarn_forbid_mask,
                candidate_manifest_path=candidate_manifest_path,
            )
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

    return {
        "prior_dir": prior_dir,
        "weights_csv": weights_csv,
        "build_log": log_path,
        "build_provenance": provenance_path,
        "candidate_manifest": candidate_manifest_path,
        "template_dir": template_dir,
    }


def _build_source_body(
    *,
    prior_dir: Path,
    weights_csv: Path,
    desi_dir: Path,
    build_name: str,
    healpix: list[int] | tuple[int, ...],
    force_desi: bool,
    force_fit: bool,
    n_max: int | None,
    seed: int,
    z_min: float,
    z_max: float | None,
    fit_method: str,
    coeff_norm: str,
    template_param: str,
    template_dir: Path,
    norm_min: float,
    norm_max: float,
    wave_obs_min: float | None,
    wave_obs_max: float | None,
    min_good_pixels: int,
    target_spectype: str,
    skip_desi: bool,
    skip_fit: bool,
    skip_combine: bool,
    max_chi2_dof: float,
    fit_python: str,
    allow_nonzero_zwarn: bool,
    zwarn_forbid_mask: int | None,
    candidate_manifest_path: Path,
) -> None:
    if not skip_desi:
        print(f"\nStep 1/3: ensure DESI coadd + redrock under {desi_dir}")
        for hp in healpix:
            coadd, redrock = ensure_desi_healpix(
                hp,
                desi_dir=desi_dir,
                skip_existing=not force_desi,
            )
            print(f"  HEALPIX {hp}: OK ({coadd.name}, {redrock.name})")
    else:
        print("\nStep 1/3: skipped (--skip-desi)")

    print(f"\nShared DESI population → {candidate_manifest_path}")
    candidate_manifest = discover_desi_manifest(
        healpix,
        desi_dir=desi_dir,
        target_spectype=target_spectype,
        z_min=z_min,
        z_max=z_max,
        allow_nonzero_zwarn=allow_nonzero_zwarn,
        zwarn_forbid_mask=zwarn_forbid_mask,
    )
    if candidate_manifest.empty:
        raise ValueError("No DESI spectra passed the shared candidate selection")
    candidate_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_manifest.to_csv(candidate_manifest_path, index=False)
    print(f"  wrote {len(candidate_manifest):,} shared candidates")

    if not skip_fit:
        print(f"\nStep 2/3: fit EAZY template weights → {prior_dir}/healpix/hp*/")
        print(f"  template_param={template_param}")
        print(f"  template_dir={template_dir}")
        for hp in healpix:
            outdir = prior_dir / HEALPIX_FITS_SUBDIR / healpix_dir_name(hp)
            csv_path = outdir / "desi_eazy_empirical_weights.csv"
            if csv_path.exists() and not force_fit:
                print(f"  HEALPIX {hp}: skip existing {csv_path}")
                continue

            cmd = [
                fit_python,
                "-m",
                FIT_MODULE,
                "--healpix",
                str(hp),
                "--desi-dir",
                str(desi_dir),
                "--outdir",
                str(outdir),
                "--template-param",
                str(template_param),
                "--template-dir",
                str(template_dir),
                "--fit-method",
                fit_method,
                "--coeff-norm",
                coeff_norm,
                "--norm-min",
                str(norm_min),
                "--norm-max",
                str(norm_max),
                "--min-good-pixels",
                str(min_good_pixels),
                "--target-spectype",
                target_spectype,
                "--target-manifest",
                str(candidate_manifest_path),
                "--z-min",
                str(z_min),
                "--seed",
                str(seed),
                "--plot-n-examples",
                "0",
                "--no-triangle-plots",
                "--no-raw-coeff-triangle",
                "--max-chi2-dof",
                str(max_chi2_dof),
                "--no-auto-download-desi",
            ]
            if n_max is not None:
                cmd.extend(["--n-max", str(n_max)])
            if z_max is not None:
                cmd.extend(["--z-max", str(z_max)])
            if wave_obs_min is not None:
                cmd.extend(["--wave-obs-min", str(wave_obs_min)])
            if wave_obs_max is not None:
                cmd.extend(["--wave-obs-max", str(wave_obs_max)])
            if zwarn_forbid_mask is not None:
                cmd.extend(["--zwarn-forbid-mask", str(zwarn_forbid_mask)])
            elif allow_nonzero_zwarn:
                cmd.append("--allow-nonzero-zwarn")
            _run(cmd, step=f"Fitting HEALPIX {hp}")
    else:
        print("\nStep 2/3: skipped (--skip-fit)")

    if not skip_combine:
        print(f"\nStep 3/3: combine patch CSVs → {weights_csv}")
        combine_healpix_weights(
            healpix,
            build_name=build_name,
            prior_dir=prior_dir,
            out=weights_csv,
        )
    else:
        print("\nStep 3/3: skipped (--skip-combine)")

    print(f"\nDone. EAZY source directory: {prior_dir}")
    if weights_csv.exists():
        print(f"  Combined weights: {weights_csv}")
    print(f"  Build log:        {prior_dir / 'build.log'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an EAZY template and coefficient source from DESI spectra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--template-source",
        choices=EAZY_TEMPLATE_SOURCES,
        default="eazy12",
        help="Standard EAZY bank; derives --build-name and --template-param when omitted.",
    )
    parser.add_argument(
        "--build-name",
        default=None,
        help=(
            "Advanced output override under $SCRATCH/bedcosmo/num_visits/ "
            "(default: empirical_prior/<template-source>)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Save the complete EAZY source under this directory instead of scratch/<build-name>",
    )
    parser.add_argument("--healpix", type=int, nargs="+", default=list(DEFAULT_HEALPIX))
    add_desi_dir_argument(parser)
    parser.add_argument(
        "--force-desi",
        action="store_true",
        help="Re-download DESI patches even if coadd files exist.",
    )
    parser.add_argument(
        "--force-fit",
        action="store_true",
        help="Re-fit HEALPix patches even if weights CSV exists.",
    )
    parser.add_argument(
        "--n-max",
        type=int,
        default=None,
        help="Max spectra per HEALPix patch (default: fit all passing candidates).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--z-min", type=float, default=DEFAULT_Z_MIN)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--target-spectype", default="GALAXY")
    parser.add_argument("--fit-method", choices=("nnls", "wls"), default="nnls")
    parser.add_argument("--coeff-norm", choices=("l1", "max"), default="l1")
    parser.add_argument(
        "--template-param",
        default=None,
        help=(
            "Advanced template-bank filename relative to this build's templates/ "
            "(default: derived from --template-source)."
        ),
    )
    parser.add_argument(
        "--max-chi2-dof",
        type=float,
        default=DEFAULT_MAX_CHI2_DOF,
        help="Quality cut used in spectral fits.",
    )
    parser.add_argument("--norm-min", type=float, default=DEFAULT_TEMPLATE_NORM_MIN_AA)
    parser.add_argument("--norm-max", type=float, default=DEFAULT_TEMPLATE_NORM_MAX_AA)
    parser.add_argument("--wave-obs-min", type=float, default=None)
    parser.add_argument("--wave-obs-max", type=float, default=None)
    parser.add_argument("--min-good-pixels", type=int, default=200)
    parser.add_argument(
        "--allow-nonzero-zwarn",
        action="store_true",
        help="Include all redrock ZWARN values (default: require ZWARN == 0).",
    )
    parser.add_argument(
        "--zwarn-forbid-mask",
        type=int,
        default=None,
        metavar="BITS",
        help=(
            "Drop rows with forbidden ZWARN bits set, e.g. 2048=UNSTABLE. "
            "Overrides --allow-nonzero-zwarn."
        ),
    )
    parser.add_argument(
        "--drop-unstable-zwarn",
        action="store_true",
        help=f"Shorthand for --zwarn-forbid-mask {ZWARN_UNSTABLE_BIT} (drop UNSTABLE only).",
    )
    parser.add_argument("--skip-desi", action="store_true")
    parser.add_argument("--skip-fit", action="store_true")
    parser.add_argument("--skip-combine", action="store_true")
    args = parser.parse_args()
    build_name, template_param = resolve_eazy_build_selection(
        args.template_source,
        build_name=args.build_name,
        template_param=args.template_param,
    )
    zwarn_forbid_mask = args.zwarn_forbid_mask
    if args.drop_unstable_zwarn:
        if zwarn_forbid_mask is not None and zwarn_forbid_mask != ZWARN_UNSTABLE_BIT:
            parser.error(
                "Use only one of --drop-unstable-zwarn and --zwarn-forbid-mask, "
                "or pass --zwarn-forbid-mask 2048 explicitly."
            )
        zwarn_forbid_mask = ZWARN_UNSTABLE_BIT

    build_source(
        build_name=build_name,
        output_dir=args.output_dir,
        healpix=args.healpix,
        desi_dir=args.desi_dir,
        force_desi=args.force_desi,
        force_fit=args.force_fit,
        n_max=args.n_max,
        seed=args.seed,
        z_min=args.z_min,
        z_max=args.z_max,
        fit_method=args.fit_method,
        coeff_norm=args.coeff_norm,
        template_param=template_param,
        norm_min=args.norm_min,
        norm_max=args.norm_max,
        wave_obs_min=args.wave_obs_min,
        wave_obs_max=args.wave_obs_max,
        min_good_pixels=args.min_good_pixels,
        target_spectype=args.target_spectype,
        skip_desi=args.skip_desi,
        skip_fit=args.skip_fit,
        skip_combine=args.skip_combine,
        max_chi2_dof=args.max_chi2_dof,
        allow_nonzero_zwarn=args.allow_nonzero_zwarn,
        zwarn_forbid_mask=zwarn_forbid_mask,
    )


if __name__ == "__main__":
    main()
