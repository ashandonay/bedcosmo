"""Tests for selecting and freezing empirical priors into MLflow run directories."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from bedcosmo.num_visits.empirical.paths import JOINT_SPLINE_PRIOR_FILENAME
from bedcosmo.num_visits.empirical.sed_prior import (
    SED_PRIOR_KDE_GAUSSIANIZED_FILENAME,
    SED_PRIOR_KDE_NATIVE_FILENAME,
    copy_sed_prior_artifacts,
    named_empirical_prior_args,
    resolve_prior_dir,
    resolve_runtime_prior_root,
    sed_prior_kde_artifact_path,
    snapshot_sed_prior,
)


def _write_template_bank(prior_dir: Path) -> None:
    templates = prior_dir / "templates"
    templates.mkdir(parents=True)
    (templates / "component_01.dat").write_text("1000 1\n")
    (templates / "test.param").write_text("1 component_01.dat 1.0\n")


@pytest.mark.parametrize("name", ["desi4", "desi6", "desi8"])
def test_release_prior_download_and_cache(monkeypatch, tmp_path, name, capsys):
    from bedcosmo.num_visits.empirical import sed_prior

    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    archive_path = tmp_path / "prior.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("joint_spline_prior.pt", b"checkpoint")
        archive.writestr("joint_kde_fit.npz", b"fit")
        archive.writestr("build_provenance.json", "{}")
        archive.writestr(f"templates/{name}.param", "template")
    monkeypatch.setitem(sed_prior.RELEASE_PRIORS, name, hashlib.sha256(archive_path.read_bytes()).hexdigest())
    calls = []

    def download(url, destination):
        calls.append(url)
        Path(destination).write_bytes(archive_path.read_bytes())

    monkeypatch.setattr(sed_prior.urllib.request, "urlretrieve", download)
    from bedcosmo.num_visits.empirical.joint_prior_flow import JointPriorFlow

    metadata = {"build_provenance": {
        "template": {"template_param": f"{name}.param"},
        "coefficient_scale": {"runtime_flux_unit_scale_cgs": 1e-17},
    }}
    monkeypatch.setattr(JointPriorFlow, "load", lambda path: SimpleNamespace(metadata=metadata))
    args = named_empirical_prior_args(name)
    message = capsys.readouterr().err
    assert f"Downloading empirical prior {name}" in message
    assert f"Prior cache destination: {args['prior_dir']}" in message
    artifacts = tmp_path / "run"
    snapshot_sed_prior(args, artifacts)
    assert (artifacts / "empirical" / JOINT_SPLINE_PRIOR_FILENAME).read_bytes() == b"checkpoint"
    assert (artifacts / "empirical" / "templates" / f"{name}.param").is_file()
    assert named_empirical_prior_args(name)["prior_dir"] == args["prior_dir"]
    assert "Downloading empirical prior" not in capsys.readouterr().err
    assert len(calls) == 1


def test_release_prior_cached_by_another_process(monkeypatch, tmp_path):
    from bedcosmo.num_visits.empirical import sed_prior

    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    archive_path = tmp_path / "prior.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("joint_spline_prior.pt", b"checkpoint")
        archive.writestr("joint_kde_fit.npz", b"fit")
        archive.writestr("build_provenance.json", "{}")
        archive.writestr("templates/desi8.param", "template")
    monkeypatch.setitem(
        sed_prior.RELEASE_PRIORS, "desi8", hashlib.sha256(archive_path.read_bytes()).hexdigest()
    )
    cached = tmp_path / "scratch/bedcosmo/num_visits/empirical_prior/.release-v1/desi8"

    def download(url, destination):
        Path(destination).write_bytes(archive_path.read_bytes())
        cached.mkdir()
        (cached / "joint_spline_prior.pt").write_bytes(b"cached first")

    monkeypatch.setattr(sed_prior.urllib.request, "urlretrieve", download)
    assert sed_prior.download_release_prior("desi8") == cached
    assert (cached / "joint_spline_prior.pt").read_bytes() == b"cached first"
    assert [path.name for path in cached.parent.iterdir()] == ["desi8"]


def test_local_desi8_takes_precedence(monkeypatch, tmp_path):
    from bedcosmo.num_visits.empirical import sed_prior
    from bedcosmo.num_visits.empirical.joint_prior_flow import JointPriorFlow

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    local = tmp_path / "bedcosmo/num_visits/empirical_prior/desi8"
    local.mkdir(parents=True)
    (local / JOINT_SPLINE_PRIOR_FILENAME).write_bytes(b"local")
    metadata = {"build_provenance": {
        "template": {"template_param": "desi8.param"},
        "coefficient_scale": {"runtime_flux_unit_scale_cgs": 1e-17},
    }}
    monkeypatch.setattr(JointPriorFlow, "load", lambda path: SimpleNamespace(metadata=metadata))
    monkeypatch.setattr(sed_prior, "download_release_prior", lambda name: pytest.fail("unexpected download"))
    assert named_empirical_prior_args("desi8")["prior_dir"] == str(local)


def test_resolve_prior_dir_null_uses_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("SCRATCH", str(scratch))
    default = scratch / "bedcosmo" / "num_visits" / "empirical_prior" / "eazy12"
    default.mkdir(parents=True)

    assert resolve_prior_dir({"prior_dir": None}) == default


def test_resolve_runtime_prior_root_prefers_frozen_artifacts(tmp_path: Path) -> None:
    artifacts = tmp_path / "run" / "artifacts"
    frozen = artifacts / "empirical" / SED_PRIOR_KDE_NATIVE_FILENAME
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(b"frozen")

    prior_dir = tmp_path / "build"
    prior_dir.mkdir()
    (prior_dir / SED_PRIOR_KDE_NATIVE_FILENAME).write_bytes(b"scratch")

    root = resolve_runtime_prior_root(
        artifacts_dir=artifacts,
        prior_dir=str(prior_dir),
    )
    assert root == frozen.parent.resolve()


def test_resolve_runtime_prior_root_falls_back_to_prior_dir(tmp_path: Path) -> None:
    prior_dir = tmp_path / "build"
    prior_dir.mkdir()
    (prior_dir / SED_PRIOR_KDE_NATIVE_FILENAME).write_bytes(b"scratch")

    root = resolve_runtime_prior_root(prior_dir=str(prior_dir))
    assert root == prior_dir.resolve()


def test_incomplete_run_snapshot_does_not_use_the_current_build(tmp_path: Path) -> None:
    snapshot = tmp_path / "artifacts" / "empirical"
    snapshot.mkdir(parents=True)
    prior_dir = tmp_path / "build"
    prior_dir.mkdir()
    (prior_dir / "ilr_kde.joblib").write_bytes(b"current-built-kde")

    root = resolve_runtime_prior_root(artifacts_dir=snapshot.parent, prior_dir=prior_dir)

    assert root == snapshot


def test_snapshot_sed_prior_copies_from_prior_dir(tmp_path: Path) -> None:
    prior_dir = tmp_path / "build"
    src = prior_dir / SED_PRIOR_KDE_NATIVE_FILENAME
    prior_dir.mkdir(parents=True)
    src.write_bytes(b"physical-kde-bytes")
    _write_template_bank(prior_dir)

    artifacts = tmp_path / "run" / "artifacts"
    prior_args = {
        "prior_dir": str(prior_dir),
        "template_param": "test.param",
        "prior_pool_size": 1024,
    }

    out = snapshot_sed_prior(prior_args, artifacts)

    dest = sed_prior_kde_artifact_path(artifacts, space="native")
    assert dest.is_file()
    assert dest.read_bytes() == b"physical-kde-bytes"
    assert out["prior_dir"] == str(prior_dir)
    assert out["prior_pool_size"] == 1024
    assert (dest.parent / "templates" / "test.param").is_file()


def test_sed_prior_kde_gaussianized_artifact_path(tmp_path: Path) -> None:
    artifacts = tmp_path / "run" / "artifacts"
    path = sed_prior_kde_artifact_path(artifacts, space="gaussianized")
    assert path == artifacts / "empirical" / SED_PRIOR_KDE_GAUSSIANIZED_FILENAME


def test_snapshot_sed_prior_does_not_copy_gaussianized_kde(tmp_path: Path) -> None:
    """Only the native KDE is snapshotted; gaussianized KDE beside it is skipped."""
    prior_dir = tmp_path / "build"
    src = prior_dir / SED_PRIOR_KDE_NATIVE_FILENAME
    gauss_src = prior_dir / SED_PRIOR_KDE_GAUSSIANIZED_FILENAME
    prior_dir.mkdir(parents=True)
    src.write_bytes(b"physical-kde-bytes")
    gauss_src.write_bytes(b"gauss-kde-bytes")
    _write_template_bank(prior_dir)

    artifacts = tmp_path / "run" / "artifacts"
    prior_args = {
        "prior_dir": str(prior_dir),
        "template_param": "test.param",
        "prior_pool_size": 1024,
    }

    snapshot_sed_prior(prior_args, artifacts)

    kde_dest = sed_prior_kde_artifact_path(artifacts, space="native")
    assert kde_dest.read_bytes() == b"physical-kde-bytes"
    assert not (kde_dest.parent / SED_PRIOR_KDE_GAUSSIANIZED_FILENAME).exists()


def test_copy_sed_prior_artifacts(tmp_path: Path) -> None:
    old_run = tmp_path / "old" / "artifacts"
    new_run = tmp_path / "new" / "artifacts"
    src_kde = old_run / "empirical" / SED_PRIOR_KDE_NATIVE_FILENAME
    src_kde.parent.mkdir(parents=True)
    src_kde.write_bytes(b"frozen")

    assert copy_sed_prior_artifacts(old_run, new_run)
    assert sed_prior_kde_artifact_path(new_run, space="native").read_bytes() == b"frozen"
