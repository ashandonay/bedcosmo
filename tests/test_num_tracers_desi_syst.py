"""NumTracers ``apply_desi_syst``: DESI's systematic covariance added to the emulators', for both analyses.

The added part must equal tracer-forecast-emulator's `desi_syst` times the model's own values:
the same for every design for BAO, at the design's counts for ShapeFit. Needs the emulator checkpoints under $SCRATCH; skipped
when they are absent.
"""
import os

import numpy as np
import pytest
import torch

from bedcosmo.util import finalize_train_run_args, init_experiment, load_train_config

desi_syst = pytest.importorskip("tracer_forecast_emulator.desi_syst")

_MODELS = os.path.join(os.environ.get("SCRATCH", ""), "tracer-forecast-emulator", "{}", "models", "dr1", "base")
pytestmark = pytest.mark.skipif(
    not all(os.path.isdir(_MODELS.format(a)) for a in ("bao", "shapefit")),
    reason="dr1/base emulator checkpoints not available")

_PRIOR = {"bao": "prior_args_hrdrag.yaml", "shapefit": "prior_args_shapefit.yaml"}


def _make_exp(analysis, **overrides):
    kwargs = dict(cosmo_exp="num_tracers", prior_args_path=_PRIOR[analysis], design_args_path="design_args_dr1.yaml",
                  dataset="dr1", analysis=analysis, cosmo_model="base", likelihood_mode="emulator",
                  emulator_space="fourier", emulator_covariance="fiducial", device="cpu", mode="eval")
    return init_experiment(**{**kwargs, **overrides})


def _added(analysis, designs, parameters, **overrides):
    """(mean, systematic part of the covariance) over designs."""
    off, on = (_make_exp(analysis, apply_desi_syst=flag, **overrides) for flag in (False, True))
    mean, stat = off.likelihood(parameters, designs)
    _, total = on.likelihood(parameters, designs)
    return on, mean, total - stat


_BAO_FID = {"Om": torch.tensor([[0.3152]], dtype=torch.float64), "hrdrag": torch.tensor([[0.9908]], dtype=torch.float64)}


@pytest.mark.parametrize("covariance", ["fiducial", "cosmology"])
def test_bao_adds_the_table_times_the_distances(covariance):
    designs = torch.tensor([[0.039, 0.278, 0.431, 0.252], [0.05, 0.25, 0.1, 0.6]], dtype=torch.float64)
    exp, mean, added = _added("bao", designs, _BAO_FID, emulator_covariance=covariance)
    torch.testing.assert_close(added[0], added[1], rtol=1e-6, atol=1e-10)        # not design dependent
    expected = np.zeros(added.shape[-2:])
    for tracer_bin, name in exp._EMULATOR_TRACER_TO_DESI.items():
        rows = exp.desi_data[exp.desi_data["tracer"] == name]
        order = ["DV_over_rs"] if len(rows) == 1 else ["DH_over_rs", "DM_over_rs"]
        idx = [rows.index[rows["quantity"] == q][0] for q in order]
        zero = np.zeros((len(idx),) * 2)
        expected[np.ix_(idx, idx)] = desi_syst.add_desi_syst(zero, "bao", tracer_bin, mean[0].numpy()[idx])
    np.testing.assert_allclose(added[0].numpy(), expected, rtol=1e-5, atol=1e-9)


def test_bao_systematic_part_follows_theta_only_with_the_cosmology_covariance():
    designs = torch.tensor([[0.039, 0.278, 0.431, 0.252]], dtype=torch.float64)
    moved = {"Om": torch.tensor([[0.36]], dtype=torch.float64), "hrdrag": _BAO_FID["hrdrag"]}
    _, _, fixed_a = _added("bao", designs, _BAO_FID)
    _, _, fixed_b = _added("bao", designs, moved)
    torch.testing.assert_close(fixed_a, fixed_b)
    _, _, theta = _added("bao", designs, moved, emulator_covariance="cosmology")
    assert not torch.allclose(theta, fixed_b, rtol=1e-3, atol=0.0)


def _shapefit_fiducial(exp):
    return {n: torch.tensor([[exp._SHAPEFIT_FIDUCIAL[n]]], dtype=torch.float64) for n in exp.cosmo_params}


def test_shapefit_adds_the_table_at_each_designs_counts():
    designs = torch.tensor([[0.039, 0.278, 0.431, 0.252], [0.05, 0.25, 0.1, 0.6]], dtype=torch.float64)
    exp, mean, added = _added("shapefit", designs, _shapefit_fiducial(_make_exp("shapefit")))
    counts = exp._shapefit_n_tracers(designs)
    expected = np.zeros(added.shape)
    for d in range(2):
        for i, tracer_bin in enumerate(exp.shapefit_bins):
            s = slice(4 * i, 4 * i + 4)
            values = np.append(mean[d, s].numpy()[:3], 1.0)
            expected[d, s, s] = desi_syst.add_desi_syst(
                np.zeros((4, 4)), "shapefit", tracer_bin, values, N_tracers=float(counts[d, i]))
    np.testing.assert_allclose(added.numpy(), expected, rtol=1e-5, atol=1e-12)


def test_shapefit_systematics_match_numpy_and_carry_gradients():
    exp = _make_exp("shapefit", apply_desi_syst=True)
    for tracer_bin in exp.shapefit_bins:
        grid, _ = desi_syst.shapefit_table()[tracer_bin]
        n = torch.tensor(np.geomspace(grid[0] / 2, grid[-1] * 2, 12).reshape(3, 4), requires_grad=True)
        got = exp._shapefit_syst_fraction(tracer_bin, n)
        np.testing.assert_allclose(got.detach().numpy(), desi_syst.desi_syst_cov("shapefit", tracer_bin, n.detach().numpy()),
                                   rtol=1e-9, atol=1e-15)
        got[..., 0, 0].sum().backward()
        assert torch.isfinite(n.grad).all() and (n.grad != 0).any()


@pytest.mark.parametrize("covariance", ["cosmology", {"omega_cdm": 0.13}])
def test_shapefit_systematics_need_the_fiducial_covariance(covariance):
    with pytest.raises(ValueError, match="needs emulator_covariance='fiducial'"):
        _make_exp("shapefit", apply_desi_syst=True, emulator_covariance=covariance)


@pytest.mark.parametrize("analysis", ["bao", "shapefit"])
def test_scaling_mode_adds_nothing(analysis):
    """Its covariance is DESI's published one, which already includes the systematics."""
    designs = torch.tensor([[0.039, 0.278, 0.431, 0.252]], dtype=torch.float64)
    exp = _make_exp(analysis)
    fid = _BAO_FID if analysis == "bao" else {
        n: torch.tensor([[exp._SHAPEFIT_FIDUCIAL[n]]], dtype=torch.float64) for n in exp.cosmo_params}
    _, _, added = _added(analysis, designs, fid, likelihood_mode="scaling", emulator_covariance="cosmology")
    assert torch.count_nonzero(added) == 0


@pytest.mark.parametrize("cosmo_model", ["base", "base_omegak", "base_w", "base_w_wa", "base_omegak_w_wa"])
def test_new_runs_default_to_on_and_the_flag_turns_it_off(cosmo_model):
    config = load_train_config("num_tracers", cosmo_model)
    assert finalize_train_run_args({}, config)["apply_desi_syst"] is True
    argv = ["--apply-desi-syst", "false"]
    assert finalize_train_run_args({}, config, argv)["apply_desi_syst"] is False


@pytest.mark.parametrize("analysis", ["bao", "shapefit"])
def test_runs_that_do_not_record_it_load_with_it_off(analysis):
    assert _make_exp(analysis).apply_desi_syst is False
