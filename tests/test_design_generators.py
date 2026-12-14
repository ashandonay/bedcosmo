from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from bedcosmo.artifacts import (
    load_designs_array,
    read_design_pool_labels,
    resolve_design_args_input_path,
)
from bedcosmo.num_tracers import design as tracers_design
from bedcosmo.num_visits import design as visits_design
from bedcosmo.num_visits.experiment import fiducial_nvisits


@pytest.fixture
def tracer_catalog(tmp_path, monkeypatch):
    data_root = tmp_path / "desi"
    dataset = data_root / "bao_dr1"
    dataset.mkdir(parents=True)
    (dataset / "desi_tracers.csv").write_text(
        "tracer,class,observed,targets,passed\n"
        "BGS,BGS,50000,100000,50000\n"
        "LRG,LRG,350000,550000,350000\n"
        "ELG,ELG,500000,850000,500000\n"
        "QSO,QSO,100000,250000,100000\n"
        "Lya QSO,QSO,709565,800000,709565\n"
    )
    monkeypatch.setattr(tracers_design, "_DATA_ROOT", str(data_root))


def test_num_visits_band_subset_sums_to_subset_budget():
    visits = visits_design.generate_designs(
        bands=["g", "r", "i"], n_target=20, ratio_min=0.7, ratio_max=1.3, exact_target=True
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
        "--bands", "ri", "--n-target", "5", "--exact-target", "--name", "ri_test",
        "--designs-dir", str(designs_dir),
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


def test_num_visits_reports_defaults_before_generation(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        visits_design.main(["--bands", "ug"])

    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "target 100" in output.err
    assert output.out.splitlines() == [
        "Design arguments",
        "  --bands = ug",
        "  --name = automatic (<bands>_<n>_<YYYYMMDD_HHMMSS>)",
        f"  --designs-dir = {tmp_path / 'bedcosmo/num_visits/designs'}",
        "  --n-target = 100",
        "  --design-step = automatic (10 down to 1)",
        "  --exact-target = False",
        "  --ratio-min = 0.75",
        "  --ratio-max = 1.25",
        "  --seed = 0",
        "bands: ['u', 'g']  nominal: [70, 100]",
        "Configured per-band bounds: u 50–90, g 80–120",
    ]


def test_num_visits_minimum_target_refines_grid_and_keeps_every_design(tmp_path, capsys):
    visits = visits_design.main([
        "--bands", "ug", "--n-target", "50", "--ratio-min", "0.5", "--ratio-max", "1.5",
        "--name", "ug", "--designs-dir", str(tmp_path),
    ])

    u_visits = np.arange(40, 101)
    np.testing.assert_array_equal(visits, np.column_stack([u_visits, 170 - u_visits]))
    provenance = json.loads((tmp_path / "ug" / "provenance.json").read_text())
    assert provenance["design_step"] == 1
    assert provenance["shape"] == [61, 2]
    output = capsys.readouterr().out
    assert output.startswith("Design arguments\n")
    assert "  --ratio-min = 0.5\n" in output
    assert "wrote 61 designs on a 1-visit grid" in output


def test_num_visits_reports_configured_bounds_before_results(tmp_path, capsys):
    visits_design.main([
        "--bands", "ugr", "--n-target", "50", "--name", "ugr_50", "--designs-dir", str(tmp_path),
    ])

    output = capsys.readouterr().out
    configured = output.index("Configured per-band bounds: u 50–90, g 80–120, r 170–290")
    written = output.index("wrote 81 designs on a 5-visit grid")
    observed = output.index("Observed per-band ranges: u 50–90, g 80–120, r 190–270")
    assert configured < written < observed


def test_num_visits_exact_target_samples_from_same_grid():
    ratios = {"ratio_min": 0.5, "ratio_max": 1.5}
    grid = visits_design.generate_designs("ug", n_target=50, **ratios)
    exact = visits_design.generate_designs("ug", n_target=50, exact_target=True, **ratios)

    assert exact.shape == (50, 2)
    assert len(np.unique(exact, axis=0)) == 50
    assert set(map(tuple, exact)) <= set(map(tuple, grid))
    assert np.any(np.all(exact == [70, 100], axis=1))


def test_num_visits_explicit_step_keeps_nominal_and_respects_bounds():
    ratios = {"ratio_min": 0.5, "ratio_max": 1.5}
    visits = visits_design.generate_designs("ug", design_step=7, **ratios)

    u_visits = np.arange(42, 99, 7)
    np.testing.assert_array_equal(visits, np.column_stack([u_visits, 170 - u_visits]))
    with pytest.raises(ValueError, match="7-visit grid has only 9 feasible designs"):
        visits_design.generate_designs("ug", n_target=50, design_step=7, **ratios)
    with pytest.raises(ValueError, match="1-visit grid has only 61 feasible designs"):
        visits_design.generate_designs("ug", n_target=62, **ratios)


def test_num_tracers_pool_writes_design_dir(tmp_path, tracer_catalog, capsys):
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
    output = capsys.readouterr().out
    assert output.startswith("Design arguments (pool)\n")
    assert "  --dataset = dr1\n" in output
    assert "  --lya-accounting = qso_coupled\n" in output
    assert "  --sum-lower = 1.0\n" in output
    assert "  --seed = 0\n" in output
    assert output.index(f"  --lower = {provenance['args']['lower']}") < output.index("wrote 10 designs")
    assert output.index(f"  --upper = {provenance['args']['upper']}") < output.index("wrote 10 designs")


def test_num_tracers_pool_include_pins_off_grid_designs(tmp_path, tracer_catalog):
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


def test_num_tracers_scaled_writes_one_design_dir_per_scale(tmp_path, tracer_catalog, capsys):
    designs_dir = tmp_path / "designs"

    tracers_design.main(["--designs-dir", str(designs_dir), "scaled", "--scales", "1.0", "1.1"])

    for tag, scale in (("00", 1.0), ("10", 1.1)):
        design_dir = designs_dir / f"nominal_scaled_p{tag}"
        assert load_designs_array(design_dir / "designs.npz").sum() == pytest.approx(scale)
        assert (design_dir / "designs.png").exists()
        assert json.loads((design_dir / "provenance.json").read_text())["scale"] == scale
    output = capsys.readouterr().out
    assert output.startswith("Design arguments (scaled)\n")
    assert "  --dataset = dr1\n" in output
    assert "  --no-plot = False\n" in output
    assert output.index("  --scales = [1.0, 1.1]") < output.index("nominal v0=")


def test_num_visits_requires_confirmation_to_overwrite(tmp_path, monkeypatch, capsys):
    args = ["--bands", "ri", "--n-target", "5", "--name", "ri_test", "--designs-dir", str(tmp_path)]
    visits_design.main(args)
    design_dir = tmp_path / "ri_test"
    provenance = design_dir / "provenance.json"
    before = provenance.read_text()

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit) as noninteractive:
        visits_design.main([*args, "--exact-target"])
    assert noninteractive.value.code == 2
    assert "rerun in a terminal to confirm replacement" in capsys.readouterr().err
    assert provenance.read_text() == before

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    responses = iter(["", "yes"])

    def answer(prompt):
        assert str(design_dir) in prompt
        assert "[y/N]" in prompt
        return next(responses)

    monkeypatch.setattr("builtins.input", answer)
    with pytest.raises(SystemExit) as declined:
        visits_design.main([*args, "--exact-target"])
    assert declined.value.code == 0
    assert provenance.read_text() == before

    replacement = visits_design.main([*args, "--exact-target"])
    assert json.loads(provenance.read_text())["shape"] == [5, 2]
    np.testing.assert_array_equal(load_designs_array(design_dir / "designs.npz"), replacement)
    assert (design_dir / "designs.png").is_file()
    assert list(tmp_path.iterdir()) == [design_dir]


def test_num_visits_failed_replacement_preserves_existing_pool(tmp_path, monkeypatch):
    args = ["--bands", "ri", "--n-target", "5", "--name", "ri_test", "--designs-dir", str(tmp_path)]
    visits_design.main(args)
    design_dir = tmp_path / "ri_test"
    before = {file.name: file.read_bytes() for file in design_dir.iterdir()}

    def fail_plot(*args, **kwargs):
        raise OSError("plot failed")

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    monkeypatch.setattr(visits_design, "plot_designs", fail_plot)
    with pytest.raises(OSError, match="plot failed"):
        visits_design.main([*args, "--exact-target"])

    assert {file.name: file.read_bytes() for file in design_dir.iterdir()} == before
    assert list(tmp_path.iterdir()) == [design_dir]


def test_num_tracers_pool_confirms_overwrite(tmp_path, tracer_catalog, monkeypatch, capsys):
    args = ["--designs-dir", str(tmp_path), "--no-plot",
            "pool", "--sum-lower", "1.0", "--sum-upper", "1.0", "--n-target", "10", "--name", "pool_test"]
    tracers_design.main(args)
    pool_dir = tmp_path / "pool_test"
    provenance = pool_dir / "provenance.json"
    before = provenance.read_bytes()

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit) as noninteractive:
        tracers_design.main(args)
    assert noninteractive.value.code == 2
    assert "rerun in a terminal to confirm replacement" in capsys.readouterr().err
    assert provenance.read_bytes() == before

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    result = tracers_design.main([*args, "--n-target", "8"])
    assert result.shape == (8, 4)
    np.testing.assert_array_equal(load_designs_array(pool_dir / "designs.npz"), result)
    assert json.loads(provenance.read_text())["args"]["n_target"] == 8


def test_num_tracers_scaled_prompts_for_each_collision(tmp_path, tracer_catalog, monkeypatch):
    args = ["--designs-dir", str(tmp_path), "scaled", "--scales", "1.0", "1.1"]
    tracers_design.main(args)
    kept = tmp_path / "nominal_scaled_p00" / "provenance.json"
    replaced = tmp_path / "nominal_scaled_p10" / "provenance.json"
    before = kept.read_bytes()
    prompts = []
    answers = iter(["", "y"])

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    result = tracers_design.main([*args, "1.2"])

    assert len(prompts) == 2
    assert str(kept.parent) in prompts[0]
    assert str(replaced.parent) in prompts[1]
    assert kept.read_bytes() == before
    assert json.loads(replaced.read_text())["args"]["scales"] == [1.0, 1.1, 1.2]
    assert (replaced.parent / "designs.png").is_file()
    np.testing.assert_allclose(result.sum(axis=1), [1.1, 1.2])
