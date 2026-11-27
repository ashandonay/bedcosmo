"""The tempered DR1 ShapeFit prior: its box, surrogate and target (shapefit_prior)."""

import json
import os

import numpy as np
import pytest
import torch

from bedcosmo.num_tracers.prior import sample_tempered_posterior, tempered_target
from bedcosmo.num_tracers.shapefit_prior import (
    ShapeFitBox,
    TemperedDR1ShapeFitPosterior,
    design,
    fit_surrogate,
    omega_m,
    reweight,
)

PRIOR_ARGS = {
    "base": "prior_args_dr1_tempered_shapefit_base.yaml",
    "base_w_wa": "prior_args_dr1_tempered_shapefit_base_w_wa.yaml",
}


def _toy_theory(x):
    """A smooth stand-in for the 24 DR1 ShapeFit observables."""
    a = np.column_stack([x[:, 0] / x[:, 2] ** 2, x[:, 2], x[:, 3], x[:, 4]])
    return np.tile(a, (1, 6)) * np.repeat(np.linspace(1.0, 2.0, 6), 4)


def _theory_file(tmp_path, n=600, seed=0):
    box = ShapeFitBox("base", PRIOR_ARGS["base"])
    rng = np.random.default_rng(seed)
    centre = np.array([0.12, 0.022, 0.68, 3.0, 0.965])
    x = centre * (1 + 0.05 * rng.uniform(-1, 1, size=(n, 5)))
    y = _toy_theory(x)
    mean = _toy_theory(centre[None])[0]
    cov = np.diag((0.01 * mean) ** 2)
    path = tmp_path / "theory.npz"
    np.savez(path, thetas=x, param_names=np.array(box.param_names), theory=y,
             data_mean=mean, data_cov=cov, z=np.zeros(6), metadata="{}")
    return path


def test_box_cuts_derived_omega_m_and_adds_gaussian_terms():
    box = ShapeFitBox("base", PRIOR_ARGS["base"])
    assert box.param_names == ["omega_cdm", "omega_b", "h", "ln10A_s", "n_s"]
    ok = torch.tensor([[0.12, 0.022, 0.68, 3.0, 0.965]], dtype=torch.float64)
    heavy = torch.tensor([[0.9, 0.022, 0.5, 3.0, 0.965]], dtype=torch.float64)  # Omega_m 3.7
    assert omega_m(0.9, 0.022, 0.5) > 0.99
    assert box.in_support(ok).item() and not box.in_support(heavy).item()
    assert box.log_density(heavy).item() == -np.inf
    off = ok.clone()
    off[0, 1] += 0.000534  # one sd of the BBN omega_b
    z_old = (0.022 - 0.021976) / 0.000534
    assert box.log_density(off).item() - box.log_density(ok).item() == pytest.approx(
        -0.5 * ((z_old + 1) ** 2 - z_old**2), abs=1e-9
    )


def test_w0wa_box_has_the_high_z_constraint():
    box = ShapeFitBox("base_w_wa", PRIOR_ARGS["base_w_wa"])
    x = torch.tensor([[0.12, 0.022, 0.68, 3.0, 0.965, -0.5, 0.8]], dtype=torch.float64)
    assert not box.in_support(x).item()  # w0 + wa > 0
    x[0, 6] = 0.3
    assert box.in_support(x).item()


def test_design_points_lie_in_the_support():
    box = ShapeFitBox("base_w_wa", PRIOR_ARGS["base_w_wa"])
    x = design(box, 300, seed=1)
    assert x.shape == (300, 7) and box.in_support(torch.as_tensor(x)).all()
    narrow = design(box, 200, seed=2, from_samples=x[:50], uniform_fraction=0.2)
    assert box.in_support(torch.as_tensor(narrow)).all()


def test_surrogate_reproduces_a_smooth_theory_and_the_target_tempers(tmp_path):
    path = _theory_file(tmp_path)
    surrogate = tmp_path / "s.pt"
    _, meta = fit_surrogate([path], surrogate, epochs=1500, width=64, depth=3, threads=2)
    assert meta["validation"]["held_out_rms_sigma"] < 0.05

    cold = TemperedDR1ShapeFitPosterior("base", 1, PRIOR_ARGS["base"], surrogate)
    hot = TemperedDR1ShapeFitPosterior("base", 16, PRIOR_ARGS["base"], surrogate)
    theta = torch.tensor([[0.121, 0.022, 0.69, 3.02, 0.97], [0.118, 0.0221, 0.67, 2.95, 0.96]],
                         dtype=torch.float64)
    prior = cold.box.log_density(theta)
    torch.testing.assert_close(hot.log_prob(theta) - prior, (cold.log_prob(theta) - prior) / 16)
    assert tempered_target("shapefit", "base", 4, PRIOR_ARGS["base"], surrogate).temperature == 4


def test_exact_reweight_of_surrogate_rows(tmp_path):
    """Rows whose exact theory is the surrogate's training function reweight to ESS ~1."""
    path = _theory_file(tmp_path)
    surrogate = tmp_path / "s.pt"
    fit_surrogate([path], surrogate, epochs=1500, width=64, depth=3, threads=2)
    rng = np.random.default_rng(3)
    rows = np.array([0.12, 0.022, 0.68, 3.0, 0.965]) * (1 + 0.01 * rng.standard_normal((200, 5)))
    chain = tmp_path / "chain.npz"
    meta = {"cosmo_model": "base", "temperature": 16.0, "surrogate": str(surrogate),
            "prior_args_path": PRIOR_ARGS["base"]}
    np.savez(chain, samples=rows, metadata=json.dumps(meta))
    check = tmp_path / "check.npz"
    with np.load(path) as f:
        np.savez(check, thetas=rows, param_names=f["param_names"], theory=_toy_theory(rows),
                 data_mean=f["data_mean"], data_cov=f["data_cov"])
    out = reweight(chain, check)
    assert out["n"] == 200 and out["ess_fraction"] > 0.9


def test_sampler_runs_on_the_shapefit_target(tmp_path):
    path = _theory_file(tmp_path)
    surrogate = tmp_path / "s.pt"
    fit_surrogate([path], surrogate, epochs=200, width=32, depth=2, threads=2)
    with pytest.raises(RuntimeError, match="autocorrelation times"):
        sample_tempered_posterior("base", 16, n_walkers=32, n_steps=40,
                                  prior_args_path=PRIOR_ARGS["base"], analysis="shapefit",
                                  surrogate=surrogate)


_PRIORS = os.path.join(os.environ.get("SCRATCH", ""), "bedcosmo", "num_tracers", "priors",
                       "dr1_tempered_shapefit")
_EMULATORS = os.path.join(os.environ.get("SCRATCH", ""), "tracer-forecast-emulator", "shapefit",
                          "models", "dr1")


# slow: the experiment draws the bijector's 1e7 CDF samples from the flow, which takes
# seconds on a GPU and tens of minutes on CPU.
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("cosmo_model,flow", [("base", "base_T16_flow.pt"),
                                              ("base_w_wa", "base_w_wa_T2_flow.pt")])
def test_experiment_uses_the_tempered_flow_as_its_prior(cosmo_model, flow):
    if not os.path.isfile(os.path.join(_PRIORS, flow)):
        pytest.skip(f"{flow} not available")
    if not os.path.isdir(os.path.join(_EMULATORS, cosmo_model)):
        pytest.skip(f"shapefit dr1/{cosmo_model} emulator checkpoints not available")
    from bedcosmo.prior_flow import PriorFlow
    from bedcosmo.util import init_experiment

    exp = init_experiment(cosmo_exp="num_tracers", prior_args_path=PRIOR_ARGS[cosmo_model],
                          design_args_path="design_args_dr1.yaml", dataset="dr1",
                          analysis="shapefit", cosmo_model=cosmo_model,
                          likelihood_mode="emulator", device="cuda", mode="eval")
    assert isinstance(exp.prior_flow, PriorFlow)
    params = exp.sample_parameters((20000,))
    x = torch.cat([params[p] for p in exp.cosmo_params], dim=-1)
    assert exp._in_prior_support(x).all()
    assert torch.isfinite(exp.prior_flow_log_prob(x)).all()
    x = x.cpu()
    # The tempered prior is shaped by DR1, not by the box: Omega_m stays well inside (0.01, 0.99).
    om = omega_m(*(x[..., exp.cosmo_params.index(p)].numpy() for p in ("omega_cdm", "omega_b", "h")))
    assert 0.1 < np.quantile(om, 0.001) and np.quantile(om, 0.999) < 0.6
