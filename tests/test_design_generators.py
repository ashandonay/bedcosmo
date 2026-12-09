from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from bedcosmo.artifacts import load_designs_array, read_design_pool_labels, resolve_design_args_input_path
from bedcosmo.num_tracers import design as tracers_design
from bedcosmo.num_visits import design as visits_design
from bedcosmo.num_visits.experiment import fiducial_nvisits


def test_num_visits_band_subset_sums_to_subset_budget():
    visits = visits_design.generate_designs(
        bands=["g", "r", "i"], n_target=20, ratio_min=0.7, ratio_max=1.3
    )
    nominal = np.array([fiducial_nvisits[b] for b in "gri"])

    assert visits.shape == (20, 3)
    assert np.all(visits.sum(axis=1) == nominal.sum())
    assert np.any(np.all(visits == nominal, axis=1))


def test_num_visits_rejects_unknown_band():
    with pytest.raises(ValueError, match="Unknown bands"):
        visits_design.nominal_visits(["g", "q"])


def test_num_visits_main_writes_design_dir(tmp_path):
    designs_dir = tmp_path / "designs"

    visits = visits_design.main([
        "--bands", "ri", "--n-target", "5", "--name", "ri_test", "--designs-dir", str(designs_dir),
    ])

    design_dir = designs_dir / "ri_test"
    assert sorted(p.name for p in design_dir.iterdir()) == ["designs.npz", "designs.png", "provenance.json"]
    # The pipeline resolves a design dir to its designs.npz and inherits labels.
    resolved = resolve_design_args_input_path({"input_path": str(design_dir)})
    assert resolved["input_path"] == str(design_dir / "designs.npz")
    assert resolved["labels"] == ["r", "i"]
    np.testing.assert_array_equal(load_designs_array(resolved["input_path"]), visits)
    assert read_design_pool_labels(resolved["input_path"]) == ["r", "i"]

    provenance = json.loads((design_dir / "provenance.json").read_text())
    assert provenance["command"].startswith("python -m bedcosmo.num_visits.design --bands ri")
    assert provenance["args"]["n_target"] == 5
    assert provenance["labels"] == ["r", "i"]
    assert provenance["budget"] == int(sum(fiducial_nvisits[b] for b in "ri"))
    assert provenance["shape"] == [5, 2]
    assert provenance["sha256"] == hashlib.sha256((design_dir / "designs.npz").read_bytes()).hexdigest()
    assert len(provenance["git"]["commit"]) == 40


def test_num_tracers_pool_writes_design_dir(tmp_path):
    designs_dir = tmp_path / "designs"

    pool = tracers_design.main([
        "--designs-dir", str(designs_dir), "--no-plot",
        "pool", "--sum-lower", "1.0", "--sum-upper", "1.0", "--n-target", "10",
        "--name", "pool_test",
    ])

    design_dir = designs_dir / "pool_test"
    assert sorted(p.name for p in design_dir.iterdir()) == ["designs.npz", "provenance.json"]
    np.testing.assert_array_equal(load_designs_array(design_dir / "designs.npz"), pool)
    assert read_design_pool_labels(design_dir / "designs.npz") == tracers_design.LABELS
    provenance = json.loads((design_dir / "provenance.json").read_text())
    assert provenance["command"].startswith("python -m bedcosmo.num_tracers.design --designs-dir")
    assert provenance["args"]["mode"] == "pool"
    assert provenance["args"]["n_target"] == 10
    assert provenance["labels"] == tracers_design.LABELS


def test_num_tracers_pool_include_pins_off_grid_designs(tmp_path):
    designs_dir = tmp_path / "designs"
    anchors = [[0.05, 0.36, 0.44, 0.15], [0.0585, 0.382, 0.4595, 0.10]]

    pool = tracers_design.main([
        "--designs-dir", str(designs_dir),
        "pool", "--sum-lower", "1.0", "--sum-upper", "1.0", "--n-target", "5",
        *[a for row in anchors for a in ["--include", *map(str, row)]],
        "--name", "pool_include",
    ])

    assert pool.shape == (5, 4)
    for row in anchors:
        assert (np.isclose(pool, row).all(1)).sum() == 1
    provenance = json.loads((designs_dir / "pool_include" / "provenance.json").read_text())
    assert provenance["args"]["include"] == anchors
    assert (designs_dir / "pool_include" / "designs.png").exists()


def test_num_tracers_pool_include_respects_the_sum_range():
    with pytest.raises(AssertionError, match="escape"):
        tracers_design.budget_pool(sum_lower=1.0, sum_upper=1.0, include=[[0.1, 0.4, 0.4, 0.2]])


def test_num_tracers_pool_include_needs_four_classes():
    with pytest.raises(ValueError, match="4 entries"):
        tracers_design.budget_pool(sum_lower=1.0, sum_upper=1.0, include=[[0.5, 0.5]])


def test_num_tracers_scaled_writes_one_design_dir_per_scale(tmp_path):
    designs_dir = tmp_path / "designs"

    tracers_design.main(["--designs-dir", str(designs_dir), "scaled", "--scales", "1.0", "1.1"])

    for tag, scale in (("00", 1.0), ("10", 1.1)):
        design_dir = designs_dir / f"nominal_scaled_p{tag}"
        assert load_designs_array(design_dir / "designs.npz").sum() == pytest.approx(scale)
        assert (design_dir / "designs.png").exists()
        assert json.loads((design_dir / "provenance.json").read_text())["scale"] == scale


def test_num_visits_refuses_to_overwrite_design_dir(tmp_path):
    args = ["--bands", "ri", "--n-target", "5", "--name", "ri_test", "--designs-dir", str(tmp_path)]
    visits_design.main(args)
    before = (tmp_path / "ri_test" / "provenance.json").read_text()

    with pytest.raises(FileExistsError):
        visits_design.main([*args, "--seed", "1"])

    assert (tmp_path / "ri_test" / "provenance.json").read_text() == before


def test_num_tracers_refuses_to_overwrite_design_dir(tmp_path):
    args = ["--designs-dir", str(tmp_path), "--no-plot",
            "pool", "--sum-lower", "1.0", "--sum-upper", "1.0", "--n-target", "10", "--name", "pool_test"]
    tracers_design.main(args)

    with pytest.raises(FileExistsError):
        tracers_design.main(args)
