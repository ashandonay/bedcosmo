"""CosmologyMixin's transverse distance D_M: accuracy, per-design redshifts, design gradients."""

import math

import pytest
import torch
from scipy.integrate import quad

from bedcosmo.cosmology import CosmologyMixin

DTYPE = torch.float64
Z = [0.01, 0.295, 0.51, 0.93, 1.317, 2.33]


class Distances(CosmologyMixin):
    device = "cpu"
    c = 299792.458
    hrdrag_multiplier = 100.0


def _column(*values):
    return torch.tensor(values, dtype=DTYPE).unsqueeze(-1)


# Flat LCDM, and open and closed w0wa cosmologies.
PARAMS = {
    "Om": _column(0.3152, 0.28, 0.35),
    "Ok": _column(0.0, 0.12, -0.15),
    "w0": _column(-1.0, -0.7, -1.2),
    "wa": _column(0.0, -0.9, 0.4),
    "hrdrag": _column(0.9908, 1.02, 0.95),
}


def _row(i):
    return {name: float(values[i]) for name, values in PARAMS.items()}


@pytest.mark.parametrize("i", range(3))
def test_matches_adaptive_quadrature(i):
    """D_M is the curved-space map of the line-of-sight integral of D_H."""
    cosmo, params = Distances(), _row(i)
    dh0 = cosmo.c / (cosmo.hrdrag_multiplier * params["hrdrag"])
    expected = []
    for z in Z:
        chi = quad(lambda x: float(cosmo.D_H_func(x, **params)), 0.0, z, epsrel=1e-10, limit=200)[0]
        root = math.sqrt(abs(params["Ok"]))
        if params["Ok"] > 0:
            chi = dh0 / root * math.sinh(root * chi / dh0)
        elif params["Ok"] < 0:
            chi = dh0 / root * math.sin(root * chi / dh0)
        expected.append(chi)
    torch.testing.assert_close(
        cosmo.D_M_func(torch.tensor(Z, dtype=DTYPE), **params),
        torch.tensor(expected, dtype=DTYPE),
        rtol=1e-8,
        atol=0,
    )


def test_zero_redshift_is_zero_distance():
    assert Distances().D_M_func(0.0, **_row(1)).tolist() == [0.0]


def _per_design(z):
    """Parameters (theta, 1, 1) against redshifts (1, D, n_z), as bedcosmo.nmc calls it."""
    return Distances().D_M_func(z[None], **{k: v.unsqueeze(1) for k, v in PARAMS.items()})


def test_per_design_redshifts_match_one_design_at_a_time():
    z = torch.tensor(Z, dtype=DTYPE) * torch.linspace(0.97, 1.03, 7, dtype=DTYPE)[:, None]
    joint = _per_design(z)
    assert joint.shape == (3, 7, len(Z))
    alone = torch.stack([Distances().D_M_func(row, **PARAMS) for row in z], dim=1)
    torch.testing.assert_close(joint, alone, rtol=1e-9, atol=0)


def test_integrates_once_per_theta(monkeypatch):
    """The integrand's size does not grow with the number of designs."""
    sizes = []
    integrand = Distances.D_H_func

    def record(self, *args, **kwargs):
        out = integrand(self, *args, **kwargs)
        sizes.append(out.numel())
        return out

    monkeypatch.setattr(Distances, "D_H_func", record)
    for n_designs in (1, 50):
        _per_design(torch.tensor(Z, dtype=DTYPE).expand(n_designs, -1))
    assert sizes[0] == sizes[1] == 3 * 1025


def test_redshift_gradient_is_the_integrand():
    """dD_M/dz = D_H sqrt(1 + Ok (D_M/D_H0)^2), D_H itself in flat space."""
    z = torch.tensor(Z, dtype=DTYPE).expand(2, -1).clone().requires_grad_(True)
    for i in range(3):
        cosmo, params = Distances(), _row(i)
        d_m = cosmo.D_M_func(z, **params)
        (grad,) = torch.autograd.grad(d_m.sum(), z)
        ratio = d_m.detach() * cosmo.hrdrag_multiplier * params["hrdrag"] / cosmo.c
        expected = cosmo.D_H_func(z.detach(), **params) * torch.sqrt(1 + params["Ok"] * ratio**2)
        torch.testing.assert_close(grad, expected, rtol=1e-6, atol=0)
