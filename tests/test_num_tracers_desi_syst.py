"""NumTracers ``apply_desi_syst``: DESI's systematic errors as a fixed covariance, for both analyses.

The added part must equal tracer-forecast-emulator's table times the model's own values, and
must not change with the design. Needs the emulator checkpoints under $SCRATCH; skipped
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


@pytest.mark.parametrize("covariance", ["fiducial", "cosmology"])
def test_shapefit_adds_a_fixed_block_per_bin(covariance):
    designs = torch.tensor([[0.039, 0.278, 0.431, 0.252], [0.05, 0.25, 0.1, 0.6]], dtype=torch.float64)
    exp = _make_exp("shapefit")
    fid = {n: torch.tensor([[exp._SHAPEFIT_FIDUCIAL[n]]], dtype=torch.float64) for n in exp.cosmo_params}
    exp, mean, added = _added("shapefit", designs, fid, emulator_covariance=covariance)
    expected = np.zeros(added.shape)
    for d in range(2):
        for i, tracer_bin in enumerate(exp.shapefit_bins):
            s = slice(4 * i, 4 * i + 4)
            values = np.append(mean[d, s].numpy()[:3], 1.0)
            expected[d, s, s] = desi_syst.add_desi_syst(np.zeros((4, 4)), "shapefit", tracer_bin, values)
    np.testing.assert_allclose(added.numpy(), expected, rtol=1e-5, atol=1e-12)
    # z_eff(N) moves f_sigmar by a few percent; otherwise the block ignores the design.
    np.testing.assert_allclose(added[0].numpy(), added[1].numpy(), rtol=0.1, atol=1e-9)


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
