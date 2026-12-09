from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from bedcosmo.artifacts import (
    DESIGN_DIRNAME,
    default_pool_design_args,
    load_designs_array,
    merge_design_overrides,
    resolve_design_args_input_path,
    resolve_design_input_path,
    snapshot_design_args,
    snapshot_design_args_config,
    write_designs_archive,
)
from bedcosmo.util import (
    finalize_train_run_args,
    parse_design_cli_overrides,
    resolve_design_input_path_arg,
)


def test_resolve_design_input_path_expands_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DESIGN_ROOT", str(tmp_path))
    write_designs_archive(tmp_path / "designs.npz", np.ones((2, 2)), labels=["u", "g"])

    resolved = resolve_design_args_input_path(
        {"input_path": "$DESIGN_ROOT/designs.npz"}
    )

    assert resolved["input_path"] == str((tmp_path / "designs.npz").resolve())
    assert resolved["labels"] == ["u", "g"]


def test_resolve_design_input_path_relative_to_yaml(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    arrays = tmp_path / "arrays"
    arrays.mkdir()
    write_designs_archive(arrays / "extreme.npz", np.ones((2, 6)))
    config_path = config_dir / "design_args.yaml"

    resolved = resolve_design_args_input_path(
        {"input_path": "../arrays/extreme.npz"},
        config_path,
    )

    assert resolved["input_path"] == str(
        (tmp_path / "arrays" / "extreme.npz").resolve()
    )
    assert "labels" not in resolved


def test_snapshot_design_args_freezes_referenced_array(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    designs = np.arange(12, dtype=float).reshape(2, 6)
    write_designs_archive(source_dir / "extreme.npz", designs, labels=list("ugrizy"))
    monkeypatch.setenv("DESIGN_FILE", "extreme.npz")
    source_yaml = source_dir / "design_args.yaml"
    source_yaml.write_text(
        "input_type: variable\ninput_path: $DESIGN_FILE\nlabels: [u, g, r, i, z, y]\n"
    )
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    snapshot_design_args_config(source_yaml, destination_yaml)

    frozen = yaml.safe_load(destination_yaml.read_text())
    frozen_path = Path(frozen["input_path"])
    assert frozen_path == (destination_yaml.parent / "designs.npz").resolve()
    np.testing.assert_array_equal(load_designs_array(frozen_path), designs)
    assert frozen["labels"] == ["u", "g", "r", "i", "z", "y"]


def test_parse_design_cli_overrides_parses_yaml_values():
    overrides, remaining = parse_design_cli_overrides(
        [
            "--design-args-path", "design_args_ratio.yaml",
            "--design-sum-lower", "1000",
            "--design-lower", "[50,80.5]",
            "--design-input-path", "null",
            "--design-chunk-size", "8",
            "--n-transforms", "4",
        ]
    )

    # design_input_path is a top-level train arg, not a design_args.yaml field.
    assert overrides == {"sum_lower": 1000, "lower": [50, 80.5]}
    assert remaining == [
        "--design-args-path", "design_args_ratio.yaml",
        "--design-input-path", "null",
        "--design-chunk-size", "8",
        "--n-transforms", "4",
    ]


def test_merge_design_overrides_uses_design_input_path(tmp_path):
    pool = tmp_path / "design"
    write_designs_archive(pool / "designs.npz", np.ones((2, 6)), labels=list("ugrizy"))
    overrides = merge_design_overrides(
        {"input_type": "variable", "input_path": None},
        design_input_path=str(pool),
    )
    assert overrides == {"input_path": str(pool)}


def test_merge_design_overrides_selects_explicit_pool_over_grid():
    overrides = merge_design_overrides(
        {"input_type": "variable", "input_path": None, "step": [5.0, 5.0]},
        design_input_path="/some/design",
    )
    assert overrides == {"input_path": "/some/design"}


def test_create_run_freezes_explicit_pool_with_num_tracers_yaml(tmp_path, monkeypatch):
    import sys

    from scripts.create_run import _parse_args, _snapshot_design_args

    pool = tmp_path / "chosen.npz"
    designs = np.array([[0.1, 0.2, 0.3, 0.4]])
    write_designs_archive(pool, designs, labels=["BGS", "LRG", "ELG", "QSO"])
    monkeypatch.setattr(sys, "argv", [
        "create_run", "--cosmo-exp", "num_tracers", "--design-args-path",
        "design_args_dr1.yaml", "--design-input-path", str(pool),
    ])
    artifacts = tmp_path / "run"
    _snapshot_design_args(_parse_args(), artifacts)
    np.testing.assert_array_equal(load_designs_array(artifacts / "designs.npz"), designs)


def test_explicit_design_yaml_suppresses_only_the_default_pool():
    config = {"design_input_path": "experiments/num_visits/default_design"}
    grid_args = {"design_args_path": "design_args_2d.yaml"}
    assert not finalize_train_run_args(grid_args, config).get("design_input_path")
    via_extra = finalize_train_run_args({}, config, ["--design-args-path", "design_args_2d.yaml"])
    assert not via_extra.get("design_input_path")
    explicit = finalize_train_run_args({**grid_args, "design_input_path": "/chosen"}, config)
    assert explicit["design_input_path"] == "/chosen"


def test_resolve_design_input_path_arg_repo_relative():
    resolved = resolve_design_input_path_arg(
        "num_visits", "experiments/num_visits/default_design"
    )
    assert resolved.endswith("/experiments/num_visits/default_design")
    assert (Path(resolved) / "designs.npz").is_file()


def test_parse_design_cli_overrides_requires_value():
    with pytest.raises(ValueError, match="--design-sum-lower needs a value"):
        parse_design_cli_overrides(["--design-sum-lower", "--n-transforms", "4"])


def test_finalize_train_run_args_collects_design_overrides():
    run_args = finalize_train_run_args(
        {"cosmo_exp": "num_visits"},
        {"design_args_path": "design_args.yaml"},
        unknown_argv=["--design-args-path", "design_args_ratio.yaml", "--design-sum-upper", "1030"],
    )

    assert run_args["design_args_path"] == "design_args_ratio.yaml"
    assert run_args["design_cli_overrides"] == {"sum_upper": 1030}
    assert "design_sum_upper" not in run_args


def test_snapshot_design_args_applies_overrides(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_yaml = source_dir / "design_args.yaml"
    source_yaml.write_text(
        "input_type: variable\ninput_path: null\nlower: [1.0, 2.0]\nsum_lower: 10\n"
        "labels: [u, g]\n"
    )
    designs = np.ones((3, 2))
    write_designs_archive(tmp_path / "cli.npz", designs)
    # A relative override path is anchored to the cwd, not the YAML directory.
    monkeypatch.chdir(tmp_path)
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    snapshot_design_args_config(
        source_yaml,
        destination_yaml,
        overrides={"sum_lower": 6, "input_path": "cli.npz"},
    )

    frozen = yaml.safe_load(destination_yaml.read_text())
    assert frozen["sum_lower"] == 6
    assert frozen["lower"] == [1.0, 2.0]
    assert Path(frozen["input_path"]) == (destination_yaml.parent / "designs.npz").resolve()
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)
    assert frozen["labels"] == ["u", "g"]


def test_snapshot_design_args_rejects_unknown_override(tmp_path):
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text("input_type: variable\nsum_lower: 10\n")

    with pytest.raises(ValueError, match="sum_lowr"):
        snapshot_design_args_config(
            source_yaml, tmp_path / "artifacts" / "design_args.yaml", overrides={"sum_lowr": 6}
        )


def test_resolve_design_input_path_accepts_old_key(tmp_path):
    write_designs_archive(tmp_path / "designs.npz", np.ones((2, 2)))
    resolved = resolve_design_args_input_path(
        {"input_type": "variable", "input_designs_path": "designs.npz"},
        tmp_path / "design_args.yaml",
    )

    assert "input_designs_path" not in resolved
    assert resolved["input_path"] == str((tmp_path / "designs.npz").resolve())


def test_resolve_design_input_path_rejects_both_keys():
    with pytest.raises(ValueError, match="both input_path"):
        resolve_design_args_input_path({"input_path": None, "input_designs_path": None})


def test_snapshot_old_key_yaml_accepts_input_path_override(tmp_path):
    # A pre-rename YAML can still be submitted, including with --design-input-path.
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text("input_type: variable\ninput_designs_path: null\nsum_lower: 10\n")
    designs = np.ones((3, 2))
    write_designs_archive(tmp_path / "cli.npz", designs)
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    snapshot_design_args_config(
        source_yaml, destination_yaml, overrides={"input_path": str(tmp_path / "cli.npz")}
    )

    frozen = yaml.safe_load(destination_yaml.read_text())
    assert "input_designs_path" not in frozen
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)


@pytest.mark.parametrize("single_design", [False, True])
def test_snapshot_design_dir_freezes_array_and_provenance(tmp_path, single_design):
    import hashlib
    import json

    import torch

    from bedcosmo.artifacts import save_design_array

    design_dir = tmp_path / "designs" / "pool"
    design_dir.mkdir(parents=True)
    designs = np.arange(6, dtype=float).reshape(3, 2)
    if single_design:
        designs = designs[0]
    source_archive = write_designs_archive(
        design_dir / "designs.npz", designs, labels=["r", "i"], nominal=[230, 230]
    )
    provenance = {"sha256": hashlib.sha256(source_archive.read_bytes()).hexdigest()}
    (design_dir / "provenance.json").write_text(json.dumps(provenance))
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text(
        f"input_type: variable\ninput_path: {design_dir}\nlabels: [u, g, r, i, z, y]\n"
    )
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    snapshot_design_args_config(source_yaml, destination_yaml)

    frozen = yaml.safe_load(destination_yaml.read_text())
    assert frozen["input_path"] == str((tmp_path / "artifacts" / "designs.npz").resolve())
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)
    assert frozen["labels"] == ["r", "i"]
    assert json.loads((destination_yaml.parent / "design_provenance.json").read_text()) == provenance
    save_design_array(destination_yaml.parent, torch.from_numpy(np.atleast_2d(designs)), frozen)
    assert hashlib.sha256(Path(frozen["input_path"]).read_bytes()).hexdigest() == provenance["sha256"]
    with np.load(frozen["input_path"]) as archive:
        np.testing.assert_array_equal(archive["nominal"], [230, 230])


def test_snapshot_input_path_override_skips_legacy_yaml_pool(tmp_path):
    """CLI --design-input-path must not resolve the YAML default pool first."""
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    np.save(legacy / "designs.npy", np.ones((2, 6)))
    modern = tmp_path / "modern"
    modern.mkdir()
    designs = np.arange(8, dtype=float).reshape(2, 4)
    write_designs_archive(modern / "designs.npz", designs, labels=list("ugri"))
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text(f"input_type: variable\ninput_path: {legacy / 'designs.npy'}\n")
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    frozen = snapshot_design_args_config(
        source_yaml,
        destination_yaml,
        overrides={"input_path": str(modern)},
    )

    assert frozen["labels"] == ["u", "g", "r", "i"]
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)


def test_snapshot_rejects_design_labels_mismatch_with_archive(tmp_path):
    design_dir = tmp_path / "pool"
    design_dir.mkdir()
    write_designs_archive(design_dir / "designs.npz", np.ones((2, 2)), labels=["u", "g"])
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text(
        f"input_type: variable\ninput_path: {design_dir}\nlabels: [u, g]\n"
    )

    with pytest.raises(ValueError, match="--design-labels"):
        snapshot_design_args_config(
            source_yaml,
            tmp_path / "artifacts" / "design_args.yaml",
            overrides={"labels": ["r", "i"]},
        )


def test_resolve_design_input_path_expands_dir_with_env_var(monkeypatch, tmp_path):
    # Experiments call this directly, so a raw "$SCRATCH/.../<dir>" from a YAML loads.
    pool = tmp_path / "pool"
    pool.mkdir()
    write_designs_archive(pool / "designs.npz", np.ones((2, 4)), labels=list("ugri"))
    monkeypatch.setenv("DESIGN_ROOT", str(tmp_path))

    assert resolve_design_input_path("$DESIGN_ROOT/pool") == str((pool / "designs.npz").resolve())
    assert resolve_design_input_path(None) is None


def test_snapshot_requires_design_archive_in_pool_directory(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    np.save(pool / "designs.npy", np.ones((2, 4)))

    with pytest.raises(FileNotFoundError, match=r"designs\.npz"):
        snapshot_design_args(tmp_path / "run/design_args.yaml", {"input_path": pool})


def test_design_pool_requires_npz_with_named_designs(tmp_path):
    bare = tmp_path / "bare.npy"
    np.save(bare, np.ones((2, 4)))
    for load in (resolve_design_input_path, load_designs_array):
        with pytest.raises(ValueError, match=r"Design pool must be a \.npz archive"):
            load(bare)

    unnamed = tmp_path / "unnamed.npz"
    np.savez(unnamed, np.ones((2, 4)))
    with pytest.raises(ValueError, match="missing 'designs' array"):
        load_designs_array(unnamed)


def test_npz_labels_replace_yaml_labels(tmp_path):
    write_designs_archive(tmp_path / "designs.npz", np.ones((3, 4)), labels=list("ugri"))

    resolved = resolve_design_args_input_path(
        {
            "input_type": "variable",
            "input_path": str(tmp_path / "designs.npz"),
            "labels": ["u", "g", "r", "i", "z", "y"],
        }
    )

    assert resolved["labels"] == ["u", "g", "r", "i"]


def test_sibling_default_design_dir_is_used_when_input_path_null(tmp_path):
    design_dir = tmp_path / DESIGN_DIRNAME
    design_dir.mkdir()
    designs = np.arange(12, dtype=float).reshape(2, 6)
    write_designs_archive(design_dir / "designs.npz", designs, labels=list("ugrizy"))
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text("input_type: variable\ninput_path: null\n")

    resolved = resolve_design_args_input_path(
        {"input_type": "variable", "input_path": None},
        source_yaml,
    )

    assert resolved["input_path"] == str((design_dir / "designs.npz").resolve())
    assert resolved["labels"] == list("ugrizy")


def test_sibling_design_dir_skipped_for_grid_yaml(tmp_path):
    design_dir = tmp_path / DESIGN_DIRNAME
    design_dir.mkdir()
    write_designs_archive(design_dir / "designs.npz", np.ones((2, 6)), labels=list("ugrizy"))
    source_yaml = tmp_path / "design_args.yaml"

    resolved = resolve_design_args_input_path(
        {
            "input_type": "variable",
            "input_path": None,
            "step": [5.0, 5.0],
            "lower": [50.0, 80.0],
            "upper": [90.0, 120.0],
        },
        source_yaml,
    )

    assert resolved["input_path"] is None


def test_snapshot_uses_sibling_default_design_by_default(tmp_path):
    design_dir = tmp_path / DESIGN_DIRNAME
    design_dir.mkdir()
    designs = np.arange(8, dtype=float).reshape(2, 4)
    write_designs_archive(design_dir / "designs.npz", designs, labels=list("ugri"))
    source_yaml = tmp_path / "design_args.yaml"
    source_yaml.write_text("input_type: variable\ninput_path: null\n")
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    frozen = snapshot_design_args_config(source_yaml, destination_yaml)

    assert frozen["labels"] == ["u", "g", "r", "i"]
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)


def test_snapshot_from_design_input_path_only(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    designs = np.arange(8, dtype=float).reshape(2, 4)
    write_designs_archive(pool / "designs.npz", designs, labels=list("ugri"))
    destination_yaml = tmp_path / "artifacts" / "design_args.yaml"

    frozen = snapshot_design_args(
        destination_yaml,
        default_pool_design_args(),
        overrides=merge_design_overrides(
            default_pool_design_args(),
            design_input_path=str(pool),
        ),
        source_name="design_input_path",
    )

    assert frozen["labels"] == ["u", "g", "r", "i"]
    np.testing.assert_array_equal(load_designs_array(frozen["input_path"]), designs)
