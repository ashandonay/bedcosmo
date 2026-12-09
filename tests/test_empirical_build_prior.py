"""The shared prior entry point selects the requested density builder."""

import json
import sys

import pytest
import yaml

from bedcosmo.num_visits.empirical import build_prior


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "desi8"
    directory.mkdir()
    (directory / "desi_eazy_empirical_weights.csv").write_text("a1,log_c_scale,z\n")
    (directory / "build_provenance.json").write_text(
        json.dumps(
            {
                "kind": "empirical_sed_prior_build",
                "quality": {"max_chi2_dof": 1.2},
                "selection": {"z_min": 0.01},
            }
        )
    )
    (directory / "prior_args.yaml").write_text("template_param: desi8.param\n")
    return directory


@pytest.mark.parametrize("method", ["kde", "spline"])
def test_method_dispatches_to_matching_artifact(source, monkeypatch, method):
    (source / "build_provenance.json").write_text(
        json.dumps(
            {"kind": "direct_desi_empirical_sed_prior_build", "selection": {"max_chi2_dof": 1.5}}
        )
    )
    calls = []
    monkeypatch.setattr(
        build_prior.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_prior",
            "--source",
            "desi",
            "--method",
            method,
            "--prior-dir",
            str(source),
            "--seed",
            "19",
        ],
    )
    build_prior.main()
    command, options = calls[0]
    assert options == {"check": True}
    assert command[0] == sys.executable
    assert command[command.index("--seed") + 1] == "19"
    if method == "kde":
        assert "bedcosmo.num_visits.empirical.fit_sed_prior_kde" in command
        assert str(source / "ilr_kde.joblib") in command
    else:
        assert command[1].endswith("/scripts/build_joint_prior_impl.py")
        assert command[command.index("--output-dir") + 1] == str(source / "joint_prior")


def test_spline_uses_saved_selection(source, monkeypatch):
    (source / "build_provenance.json").write_text(
        json.dumps({"kind": "direct_desi_empirical_sed_prior_build"})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_prior",
            "--source",
            "desi",
            "--method",
            "spline",
            "--prior-dir",
            str(source),
            "--z-min",
            "0.2",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        build_prior.main()


def test_spline_uses_custom_quality_cut_from_fresh_source(tmp_path, monkeypatch, capsys):
    source = tmp_path / "desi8"
    matrix = tmp_path / "matrix.npz"
    matrix.touch()
    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)
        if command[2] == "bedcosmo.num_visits.empirical.desi.build_source":
            cut = float(command[command.index("--max-chi2-dof") + 1])
            source.mkdir()
            (source / "desi_eazy_empirical_weights.csv").touch()
            (source / "prior_args.yaml").touch()
            (source / "build_provenance.json").write_text(json.dumps({
                "kind": "direct_desi_empirical_sed_prior_build",
                "selection": {"max_chi2_dof": cut},
            }))

    monkeypatch.setattr(build_prior.subprocess, "run", run)
    args = ["build_prior", "--source", "desi", "--method", "spline", "--prior-dir", str(source)]
    monkeypatch.setattr(sys, "argv", [*args, "--training-matrix", str(matrix), "--max-chi2-dof", "1.3"])
    build_prior.main()
    assert calls[0][calls[0].index("--max-chi2-dof") + 1] == "1.3"
    assert calls[1][1].endswith("/scripts/build_joint_prior_impl.py")

    monkeypatch.setattr(sys, "argv", [*args, "--max-chi2-dof", "1.4"])
    with pytest.raises(SystemExit, match="2"):
        build_prior.main()
    assert "must match the existing DESI source quality cut" in capsys.readouterr().err
    assert len(calls) == 2


def test_eazy_spline_is_rejected(source, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "eazy", "--method", "spline", "--prior-dir", str(source)],
    )
    with pytest.raises(SystemExit, match="2"):
        build_prior.main()


def test_eazy_kde_source_needs_no_prior_args(source, monkeypatch):
    (source / "prior_args.yaml").unlink()
    calls = []
    monkeypatch.setattr(
        build_prior.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "eazy", "--method", "kde", "--prior-dir", str(source)],
    )
    build_prior.main()
    assert len(calls) == 1
    assert calls[0][calls[0].index("--max-chi2-dof") + 1] == "1.2"
    assert calls[0][calls[0].index("--z-min") + 1] == "0.01"


def test_direct_kde_reuses_saved_selection(source, monkeypatch):
    (source / "build_provenance.json").write_text(
        json.dumps(
            {
                "kind": "direct_desi_empirical_sed_prior_build",
                "selection": {"max_chi2_dof": 1.5},
            }
        )
    )
    calls = []
    monkeypatch.setattr(
        build_prior.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "desi", "--method", "kde", "--prior-dir", str(source)],
    )
    build_prior.main()
    assert "--no-z-filter" in calls[0]
    assert calls[0][calls[0].index("--max-chi2-dof") + 1] == "1.5"


def test_source_must_match_build_provenance(source, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "desi", "--method", "kde", "--prior-dir", str(source)],
    )
    with pytest.raises(SystemExit, match="2"):
        build_prior.main()


def test_source_build_options_cannot_be_silently_ignored(source, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_prior",
            "--source",
            "eazy",
            "--method",
            "kde",
            "--prior-dir",
            str(source),
            "--n-max",
            "100",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        build_prior.main()


@pytest.mark.parametrize("source_kind", ["desi", "eazy"])
def test_missing_source_runs_source_stages_before_density(tmp_path, monkeypatch, source_kind):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)
        if "bedcosmo.num_visits.empirical.desi.build_matrix" in command:
            matrix = (
                tmp_path
                / "bedcosmo/num_visits/desi_training_data/desi_rest_frame_training_matrix.npz"
            )
            matrix.parent.mkdir(parents=True)
            matrix.touch()
        if "build_source" in " ".join(command):
            variant = "desi8" if source_kind == "desi" else "eazy12"
            directory = tmp_path / "bedcosmo/num_visits/empirical_prior" / variant
            directory.mkdir(parents=True)
            (directory / "desi_eazy_empirical_weights.csv").write_text("a1,log_c_scale,z\n")
            if source_kind == "desi":
                metadata = {
                    "kind": "direct_desi_empirical_sed_prior_build",
                    "selection": {"max_chi2_dof": 1.5},
                    "template": {"rank": 8},
                }
                (directory / "prior_args.yaml").write_text("template_param: desi8.param\n")
            else:
                metadata = {
                    "kind": "empirical_sed_prior_build",
                    "quality": {"max_chi2_dof": 1.2},
                    "selection": {"z_min": 0.01},
                    "template": {"template_param": "eazy12.param"},
                }
            (directory / "build_provenance.json").write_text(json.dumps(metadata))

    monkeypatch.setattr(build_prior.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", source_kind, "--method", "kde"],
    )
    build_prior.main()
    modules = [command[2] for command in calls if command[1] == "-m"]
    if source_kind == "desi":
        assert modules == [
            "bedcosmo.num_visits.empirical.desi.build_matrix",
            "bedcosmo.num_visits.empirical.desi.build_source",
            "bedcosmo.num_visits.empirical.fit_sed_prior_kde",
        ]
        assert calls[0][calls[0].index("--max-spectra") + 1] == "0"
    else:
        assert modules == [
            "bedcosmo.num_visits.empirical.eazy.build_source",
            "bedcosmo.num_visits.empirical.fit_sed_prior_kde",
        ]


def test_eazy_kde_writes_bed_runtime_config(source, monkeypatch):
    provenance = json.loads((source / "build_provenance.json").read_text())
    provenance["template"] = {
        "template_param": "eazy2.param",
        "normalization": {"wave_min_aa": 4000.0, "wave_max_aa": 8000.0},
    }
    (source / "build_provenance.json").write_text(json.dumps(provenance))
    bank = source / "templates"
    bank.mkdir()
    (bank / "eazy2.param").write_text("1 component_01.dat 1.0\n2 component_02.dat 1.0\n")
    (source / "ilr_kde.joblib").touch()
    monkeypatch.setattr(build_prior.subprocess, "run", lambda command, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "eazy", "--method", "kde", "--prior-dir", str(source)],
    )
    build_prior.main()
    config = yaml.safe_load((source / "prior_args.yaml").read_text())
    assert config["density_type"] == "kde"
    assert config["prior_dir"] == str(source)
    assert config["template_param"] == "eazy2.param"
    assert config["flux_unit_scale"] == 1e-17


def test_desi_spline_preserves_source_config(source, monkeypatch):
    (source / "build_provenance.json").write_text(
        json.dumps({"kind": "direct_desi_empirical_sed_prior_build", "template": {"rank": 2}})
    )
    (source / "prior_args.yaml").write_text(
        yaml.safe_dump(
            {
                "density_type": "kde",
                "template_param": "desi2.param",
                "parameters": {
                    "f1": {"distribution": {"type": "empirical"}},
                    "log_c_scale": {"distribution": {"type": "empirical"}},
                    "z": {"distribution": {"type": "empirical"}},
                },
            }
        )
    )
    source_config = (source / "prior_args.yaml").read_bytes()
    (source / "joint_spline_prior.pt").touch()
    monkeypatch.setattr(build_prior.subprocess, "run", lambda command, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_prior", "--source", "desi", "--method", "spline", "--prior-dir", str(source)],
    )
    build_prior.main()
    assert (source / "prior_args.yaml").read_bytes() == source_config


@pytest.mark.parametrize("source_kind", ["desi", "eazy"])
def test_custom_output_paths_reach_source_stages(tmp_path, monkeypatch, source_kind):
    monkeypatch.setenv("SCRATCH", str(tmp_path / "unused-scratch"))
    prior_dir = tmp_path / "outputs" / "prior"
    matrix_dir = tmp_path / "outputs" / "matrix"
    desi_dir = tmp_path / "inputs" / "desi"
    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)
        if "bedcosmo.num_visits.empirical.desi.build_matrix" in command:
            matrix_dir.mkdir(parents=True)
            (matrix_dir / "desi_rest_frame_training_matrix.npz").touch()
        if "build_source" in " ".join(command):
            prior_dir.mkdir(parents=True)
            (prior_dir / "desi_eazy_empirical_weights.csv").write_text("a1,log_c_scale,z\n")
            if source_kind == "desi":
                (prior_dir / "prior_args.yaml").write_text("template_param: desi8.param\n")
                metadata = {
                    "kind": "direct_desi_empirical_sed_prior_build",
                    "selection": {"max_chi2_dof": 1.5},
                }
            else:
                metadata = {
                    "kind": "empirical_sed_prior_build",
                    "quality": {"max_chi2_dof": 1.2},
                    "selection": {"z_min": 0.01},
                }
            (prior_dir / "build_provenance.json").write_text(json.dumps(metadata))

    monkeypatch.setattr(build_prior.subprocess, "run", run)
    argv = [
        "build_prior",
        "--source",
        source_kind,
        "--method",
        "kde",
        "--prior-dir",
        str(prior_dir),
        "--desi-dir",
        str(desi_dir),
    ]
    if source_kind == "desi":
        argv.extend(("--matrix-dir", str(matrix_dir), "--z-min", "0.2", "--z-max", "1.4"))
    monkeypatch.setattr(sys, "argv", argv)
    build_prior.main()
    source_command = next(command for command in calls if "build_source" in " ".join(command))
    assert source_command[source_command.index("--output-dir") + 1] == str(prior_dir)
    if source_kind == "desi":
        assert source_command[source_command.index("--z-min") + 1] == "0.2"
        assert source_command[source_command.index("--z-max") + 1] == "1.4"
        matrix_command = calls[0]
        assert matrix_command[matrix_command.index("--output-dir") + 1] == str(matrix_dir)
        assert matrix_command[matrix_command.index("--desi-dir") + 1] == str(desi_dir)
    else:
        assert source_command[source_command.index("--desi-dir") + 1] == str(desi_dir)


def test_named_kde_build_reads_features_and_bounds_from_artifact(tmp_path, monkeypatch):
    import numpy as np

    from bedcosmo.num_visits import NumVisits
    from bedcosmo.num_visits.empirical.fit_sed_prior_kde import (
        fit_sed_prior_kde,
        pack_kde_artifact,
        save_sed_prior_kde,
    )
    from bedcosmo.num_visits.empirical.sed_prior import (
        named_empirical_prior_args,
        snapshot_sed_prior,
    )

    monkeypatch.setenv("SCRATCH", str(tmp_path))
    root = tmp_path / "bedcosmo/num_visits/empirical_prior/eazy2"
    bank = root / "templates"
    bank.mkdir(parents=True)
    (bank / "eazy.param").write_text("1 c1.dat 1.0\n2 c2.dat 1.0\n")
    for i in (1, 2):
        np.savetxt(bank / f"c{i}.dat", [[900.0, 1.0], [15000.0, 1.0]])
    names = ["f1", "log_c_scale", "z"]
    rows = np.random.default_rng(17).uniform([-2.0, 0.0, 0.1], [2.0, 5.0, 1.0], (200, 3))
    kde, scaler = fit_sed_prior_kde(rows)
    artifact = pack_kde_artifact(
        kde,
        scaler,
        names,
        rows,
        metadata={
            "build_provenance": {
                "template": {"template_param": "eazy.param"},
                "coefficient_scale": {"runtime_flux_unit_scale_cgs": 1e-17},
            },
        },
    )
    save_sed_prior_kde(root / "ilr_kde.joblib", artifact)
    (root / "prior_args.yaml").write_text(
        yaml.safe_dump({"parameters": {"z": {"plot": {"upper": 1.25}}}})
    )
    args = named_empirical_prior_args("eazy2", {"prior_pool_size": 128})
    assert args["density_type"] == "kde"
    artifacts_dir = tmp_path / "run/artifacts"
    snapshot_sed_prior(args, artifacts_dir)
    experiment = NumVisits(
        prior_args=args,
        artifacts_dir=artifacts_dir,
        design_args={"input_type": "nominal"},
        cosmo_model="empirical",
        device="cpu",
    )
    assert experiment.cosmo_params == names
    assert experiment.prior_args["parameters"]["z"]["plot"] == {
        "lower": rows[:, -1].min(),
        "upper": 1.25,
    }
