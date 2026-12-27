"""NumTracers emulator networks run in their checkpoint's float32 under a float64 default dtype.

bedcosmo sets torch's default dtype to float64, in which tracer_forecast_emulator's
``load_model`` would build the networks. Only the network pass is float32: inputs are
standardized and outputs decoded in float64. Compared here with the same networks cast to
float64, whose log-likelihoods, nmc bounds and design gradients they must reproduce.

The likelihood tests need the trained checkpoints under $SCRATCH; skipped when absent.
"""

import math
import os

import pytest
import torch

pytest.importorskip("tracer_forecast_emulator")
from tracer_forecast_emulator.util import build_model  # noqa: E402

from bedcosmo.nmc import _nmc_bounds, _sample_prior  # noqa: E402
from bedcosmo.num_tracers.experiment import NumTracers  # noqa: E402
from bedcosmo.util import init_experiment  # noqa: E402

_MODELS_DIR = os.path.join(os.environ.get("SCRATCH", ""), "tracer-forecast-emulator")


@pytest.fixture(params=[torch.float32, torch.float64])
def default_dtype(request):
    before = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield request.param
    torch.set_default_dtype(before)


def test_network_keeps_the_checkpoint_dtype(tmp_path, default_dtype):
    kwargs = {"width": 8, "n_blocks": 1}
    model = build_model("bao", "resnet", in_dim=2, out_dim=2, **kwargs).float()
    path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_kwargs": kwargs,
            "param_names": ["N_tracers", "Om"],
            "target_names": ["sigma_DH_over_rd", "rho_DH_DM"],
            "x_mu": torch.tensor([[1.0e4, 0.3]]),
            "x_sigma": torch.tensor([[5.0e3, 0.1]]),
            "y_mu": torch.zeros(1, 2),
            "y_sigma": torch.ones(1, 2),
            # Recorded label range: the network comes back wrapped in OutputClamp, buffers included.
            "y_train_norm_min": torch.full((2,), -3.0),
            "y_train_norm_max": torch.full((2,), 3.0),
        },
        path,
    )
    stub = NumTracers.__new__(NumTracers)
    stub.device = torch.device("cpu")
    emu = stub._load_emulator(path)
    tensors = [*emu["model"].parameters(), *emu["model"].buffers()]
    assert {t.dtype for t in tensors} == {torch.float32}
    assert torch.get_default_dtype() == default_dtype

    x = torch.tensor([[1.2e4, 0.31]], dtype=torch.float64, requires_grad=True)
    y = stub._emulator_predict(emu, x)
    assert y.dtype == torch.float64
    y.sum().backward()
    assert x.grad.dtype == torch.float64 and (x.grad != 0).all()


# (analysis, cosmo_model, prior): each analysis's base model, and BAO's native extended one.
CASES = [
    ("bao", "base", "prior_args_hrdrag.yaml"),
    ("bao", "base_omegak_w_wa", "prior_args_hrdrag.yaml"),
    ("shapefit", "base", "prior_args_shapefit.yaml"),
]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: "-".join(c[:2]))
def exp(request):
    analysis, cosmo_model, prior = request.param
    if not os.path.isdir(os.path.join(_MODELS_DIR, analysis, "models", "dr1", cosmo_model)):
        pytest.skip(f"{analysis} dr1/{cosmo_model} emulator checkpoints not available")
    bao = {"emulator_space": "fourier", "include_D_M": True, "include_D_V": True}
    return init_experiment(
        cosmo_exp="num_tracers",
        prior_args_path=prior,
        design_args_path="design_args_dr1.yaml",
        dataset="dr1",
        analysis=analysis,
        cosmo_model=cosmo_model,
        likelihood_mode="emulator",
        emulator_covariance="cosmology",
        device="cpu",
        mode="eval",
        **(bao if analysis == "bao" else {}),
    )


def _in_each_dtype(exp, f):
    """f() with the networks as loaded (float32), then cast to float64."""
    by_quantity = (
        exp._shapefit_emulators.values() if exp.analysis == "shapefit" else [exp._emulators]
    )
    networks = [emu["model"] for by_bin in by_quantity for emu in by_bin.values()]
    assert {p.dtype for net in networks for p in net.parameters()} == {torch.float32}
    single = f()
    try:
        for net in networks:
            net.double()
        double = f()
    finally:
        for net in networks:
            net.float()
    return single, double


def _log_lik(y, mean, L):
    z = torch.linalg.solve_triangular(L, (y - mean).unsqueeze(-1), upper=False).squeeze(-1)
    return -0.5 * z.pow(2).sum(-1) - torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)


def test_log_likelihoods_match_float64(exp):
    """Tolerance in bits at each draw's own data: 1e-4 median, 0.02 for 99.9% of prior draws.

    The largest changes sit in ShapeFit correlation blocks at the eigenvalue floor (1e-6),
    which magnify any error in the mean or rho a thousandfold.
    """
    torch.manual_seed(0)
    n = 4000
    parameters = _sample_prior(exp, n)
    design = exp.nominal_design.to(torch.float64).view(1, -1)
    with torch.no_grad():
        (mean, cov), (mean_64, cov_64) = _in_each_dtype(
            exp, lambda: exp.likelihood(parameters, design)
        )
        assert mean.dtype == cov.dtype == torch.float64
        L, L_64 = torch.linalg.cholesky(cov), torch.linalg.cholesky(cov_64)
        y = mean_64 + (L_64 @ torch.randn(n, mean.shape[-1], 1, dtype=torch.float64)).squeeze(-1)
        change = (_log_lik(y, mean, L) - _log_lik(y, mean_64, L_64)).abs() / math.log(2)
    assert change.median() < 1e-4
    assert change.quantile(0.999) < 0.02


def test_nmc_bounds_and_design_gradients_match_float64(exp):
    """What ``nmc --optimize-design`` climbs: EIG within 1e-3 bits and its gradient within 0.5%."""
    torch.manual_seed(1)
    outer, inner = _sample_prior(exp, 100), [_sample_prior(exp, 2000)]

    def eig_and_gradient():
        design = exp.nominal_design.to(torch.float64).view(1, -1).clone().requires_grad_()
        lower, upper, *_ = _nmc_bounds(exp.likelihood, outer, inner, 0, design)
        eig = 0.5 * (lower + upper).mean() / math.log(2)
        return eig.detach(), torch.autograd.grad(eig, design)[0]

    (eig, grad), (eig_64, grad_64) = _in_each_dtype(exp, eig_and_gradient)
    assert (eig - eig_64).abs() < 1e-3
    assert grad.dtype == torch.float64 and grad_64.norm() > 0
    assert (grad - grad_64).norm() < 5e-3 * grad_64.norm()
