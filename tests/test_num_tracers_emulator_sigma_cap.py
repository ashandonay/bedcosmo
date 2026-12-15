"""NumTracers emulator output under a checkpoint's training label cap (``sigma_cap``).

A network trained on capped labels (tracer-forecast-emulator ``scale_data.py
--sigma-cap``) records the cap: per row s = max_j sigma_j * sqrt(N / n_ref) was
brought down to the cap. ``_emulator_predict`` applies the same rule to the
output, so a prediction never sits above the cap, its sigma ratios and rho are
kept, rows below the cap are untouched, and checkpoints without a cap are not
affected. Runs on a stub instance with a small random network.
"""
import math

import pytest
import torch

pytest.importorskip("tracer_forecast_emulator")
from tracer_forecast_emulator.util import build_model  # noqa: E402

from bedcosmo.num_tracers.experiment import NumTracers  # noqa: E402

PARAMS = ["N_tracers", "Om", "hrdrag"]
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]
N_REF = 1.0e5


def _ckpt(tmp_path, cap):
    torch.manual_seed(0)
    kwargs = {"width": 8, "n_blocks": 1}
    model = build_model("bao", "resnet", in_dim=3, out_dim=3, **kwargs)
    ckpt = {
        "state_dict": model.state_dict(),
        "model_kwargs": kwargs,
        "architecture": "resnet",
        "analysis": "bao",
        "param_names": PARAMS,
        "target_names": TARGETS,
        "x_mu": torch.tensor([[0.5 * (math.log(1e3) + math.log(1e6)), 0.3, 100.0]]),
        "x_sigma": torch.tensor([[2.0, 0.1, 10.0]]),
        # Scaled sigma labels around 50 (sigma ~ 0.5 at hrdrag 100), rho around 0.
        "y_mu": torch.tensor([[50.0, 50.0, 0.0]]),
        "y_sigma": torch.tensor([[10.0, 10.0, 1.0]]),
        "log_normalize": False,
        "y_linthresh": None,
        "scale_expressions": ["sigma_*:hrdrag"],
        "log_inputs": ["N_tracers"],
        # The recorded training box, as production checkpoints have: N below it
        # (N = 0 included) is evaluated at its floor.
        "x_train_min": torch.tensor([1.0e3, 0.01, 1.0]),
        "x_train_max": torch.tensor([1.0e6, 0.99, 1000.0]),
    }
    if cap is not None:
        ckpt["sigma_cap"] = {"value": cap, "definition": "test", "data_release": "dr1",
                             "n_ref": N_REF}
    path = tmp_path / f"ckpt_{cap}.pt"
    torch.save(ckpt, path)
    return path


@pytest.fixture
def stub():
    exp = NumTracers.__new__(NumTracers)
    exp.device = torch.device("cpu")
    exp._n_extrap_warned = set()
    return exp


def _x(n, hrdrag=100.0):
    return torch.tensor([[n, 0.3, hrdrag]], dtype=torch.float32)


def _s(y, x):
    return y[..., :2].amax(-1) * torch.sqrt(x[..., 0] / N_REF)


def test_capped_output_lands_on_the_cap_and_keeps_ratios_and_rho(tmp_path, stub):
    free = stub._load_emulator(_ckpt(tmp_path, None))
    capped = stub._load_emulator(_ckpt(tmp_path, 1.0))
    assert free["sigma_cap"] is None and capped["sigma_cap"] == 1.0
    # hrdrag 1 makes the physical sigma ~ 50, far above a cap of 1 at N = N_REF.
    x = _x(N_REF, hrdrag=1.0)
    with torch.no_grad():
        a, b = stub._emulator_predict(free, x), stub._emulator_predict(capped, x)
    assert _s(a, x).item() > 1.0
    assert _s(b, x).item() == pytest.approx(1.0, rel=1e-5)
    assert (b[0, 0] / b[0, 1]).item() == pytest.approx((a[0, 0] / a[0, 1]).item(), rel=1e-5)
    assert b[0, 2].item() == a[0, 2].item()


def test_rows_below_the_cap_are_untouched(tmp_path, stub):
    free = stub._load_emulator(_ckpt(tmp_path, None))
    capped = stub._load_emulator(_ckpt(tmp_path, 1.0e4))
    x = torch.cat([_x(n) for n in (1e3, 1e4, 1e5, 1e6)])
    with torch.no_grad():
        a = stub._emulator_predict(free, x)
        b = stub._emulator_predict(capped, x)
    assert (_s(a, x) < 1.0e4).all()
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_cap_is_differentiable_and_safe_at_zero_n(tmp_path, stub):
    capped = stub._load_emulator(_ckpt(tmp_path, 1.0))
    x = torch.tensor([[N_REF, 0.3, 1.0], [N_REF, 0.3, 100.0], [0.0, 0.3, 100.0]],
                     requires_grad=True)
    y = stub._emulator_predict(capped, x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_cap_without_n_ref_is_rejected(tmp_path, stub):
    path = _ckpt(tmp_path, 1.0)
    ckpt = torch.load(path, weights_only=False)
    ckpt["sigma_cap"].pop("n_ref")
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="n_ref"):
        stub._load_emulator(path)
